"""Source-glyph verified OCR refinement for legacy Telugu PDF text.

The font shapes and printed character positions are evidence. OCR observations
supply Telugu Unicode. No benchmark article text participates in correction.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO, StringIO
import csv
import json
import math
import os
from os.path import commonprefix
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
from unicodedata import normalize

import pymupdf
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen
from PIL import Image, ImageOps

from andhra_hybrid_v11 import key, similarity, recognize_words, prepared_crop, words_text

JSON = dict[str, Any]
FONT = "Mudrika-5"
NUM = re.compile(r"[0-9]+(?:[.,/-][0-9]+)*")
LATIN = re.compile(r"[A-Za-z]")
TELUGU = re.compile(r"[\u0c05-\u0c39]")
# Calibrated against the embedded Mudrika-5 digit and punctuation outlines.
# These are font shape fingerprints, independent of issue dates and article text.
DIGIT_GLYPHS = {
    "0": ("zero", "26bda0e168f393e6aac7f9d8cd3a00b823d167eada0123ecd5efa751a89738ca"),
    "1": ("one", "edcd262483bdbb54e4cb634461267b18877abfb9fe57d2d29bbed9fab6859619"),
    "2": ("two", "b5bdfc89645089472c94f2d409aa539cc4a4a7afbe603989d08fbdf01a2da6ad"),
    "3": ("three", "4233786211c3832e18a0c0fc682ecbfdfd1501692a8783e2cdc0163415da9f78"),
    "4": ("four", "df3e3ba61c0304f735d526651b42fff6d0536c1871c0ec28c997c45b190245b8"),
    "5": ("five", "fc1a4cbdc37500894265a4a791d436e0be95b04a96c2acb91f2332d19cc1d25f"),
    "6": ("six", "8a17a6a3ce5234f8a384ed2a21e58d79a63339ff600e4b1e56db5f5c07203836"),
    "7": ("seven", "6dc0a01af3c803bb294f462554058407e5d6eca2294916e95f69af6265fe38d9"),
    "8": ("eight", "eaae0fddff6733e15b2cd6f47b3feef1124088518d985d0ec99d8bd377298654"),
    "9": ("nine", "20e9500c78def068defcea65c1567b07e581167855ef629204eca98d45cce7c8"),
    ".": ("period", "4e4c1ead0cc9654378b0c0576d92f02479d443b15eaa76a0d41b16f18304fb47"),
    ",": ("comma", "6f7de400d03fcd03f86a923d3af93f8c6d3c239ed35dc310bbeb1fecb308b783"),
    "/": ("slash", "f107f3a8e727c12f4016b4fa9c9c4ec5255c27b00dcfa574b0be02c6f913d25b"),
    "-": ("hyphen", "26b84d5a3b784972bccac8060f030c503f70c2be8af5da716e4e14f06cdfcdfe"),
}


@dataclass(frozen=True)
class SourceToken:
    identity: tuple
    raw: str
    box: tuple[float, float, float, float]
    glyphs: tuple[tuple[str, str], ...]

    @property
    def signature(self) -> tuple:
        return tuple(zip(self.raw, self.glyphs))

    @property
    def numeric(self):
        matches = list(NUM.finditer(self.raw))
        if len(matches) != 1:
            return None
        match = matches[0]
        for i in range(match.start(), match.end()):
            if DIGIT_GLYPHS.get(self.raw[i]) != self.glyphs[i]:
                return None
        return match


@dataclass(frozen=True)
class Observation:
    method: str
    text: str
    confidence: float


@dataclass
class Evidence:
    region: JSON
    current: list[JSON]
    links: dict[int, SourceToken]
    observations: dict[tuple, list[Observation]]
    tokens: dict[tuple, SourceToken] = field(default_factory=dict)
    changes: list[JSON] = field(default_factory=list)


def bounds(boxes) -> tuple:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def glyph_profile(page: pymupdf.Page) -> dict[int, tuple[str, str]]:
    """Allow only an unambiguous embedded CFF body font on this page."""
    xrefs = {f[0] for f in page.get_fonts(full=True) if f[3].split("+")[-1] == FONT and f[1] == "cff"}
    if len(xrefs) != 1:
        return {}
    _, _, _, blob = page.parent.extract_font(next(iter(xrefs)))
    cff = CFFFontSet()
    cff.decompile(BytesIO(blob), None)
    top = cff[cff.fontNames[0]]
    result = {}
    for gid, name in enumerate(top.charset):
        try:
            pen = RecordingPen()
            top.CharStrings[name].draw(pen)
            digest = sha256(json.dumps(pen.value, separators=(",", ":")).encode()).hexdigest()
            result[gid] = (name, digest)
        except (KeyError, ValueError, TypeError, IndexError):
            continue
    return result


def origin_key(char, origin):
    return round(origin[0], 3), round(origin[1], 3), char


def source_tokens(page: pymupdf.Page, edition: str) -> list[SourceToken]:
    profile = glyph_profile(page)
    if not profile:
        return []
    positions = defaultdict(set)
    for span in page.get_texttrace():
        if span["font"] != FONT:
            continue
        for code, gid, origin, _ in span["chars"]:
            if gid in profile:
                positions[origin_key(code, origin)].add(gid)
    result = []
    data = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    for bi, block in enumerate(data["blocks"]):
        for li, line in enumerate(block.get("lines", [])):
            if abs(line["dir"][0]) < 0.98:
                continue
            for si, span in enumerate(line["spans"]):
                if span["font"] != FONT:
                    continue
                chars = span["chars"]
                text = "".join(c["c"] for c in chars)
                for match in re.finditer(r"\S+", text):
                    group = chars[match.start():match.end()]
                    glyphs = []
                    for char in group:
                        ids = positions.get(origin_key(ord(char["c"]), char["origin"]), set())
                        if len(ids) != 1:
                            break
                        glyphs.append(profile[next(iter(ids))])
                    if len(glyphs) == len(group):
                        result.append(SourceToken((edition, page.number + 1, bi, li, si, match.start(), match.end()),
                                                  match.group(), bounds([c["bbox"] for c in group]), tuple(glyphs)))
    return result


def overlap_score(a: list, b: tuple) -> float:
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    aw, bw, ah, bh = a[2] - a[0], b[2] - b[0], a[3] - a[1], b[3] - b[1]
    if min(aw, bw, ah, bh) <= 0:
        return 0
    if x / max(aw, bw) < 0.68 or y / min(ah, bh) < 0.35:
        return 0
    if abs(a[1] + a[3] - b[1] - b[3]) > 1.1 * max(ah, bh):
        return 0
    return x / max(aw, bw)


def bind(words: list[JSON], tokens: list[SourceToken]) -> dict[int, SourceToken]:
    matched = {}
    for i, word in enumerate(words):
        choices = [(overlap_score(word["pdfbox"], token.box), token) for token in tokens]
        choices = sorted((row for row in choices if row[0]), key=lambda row: row[0], reverse=True)
        if len(choices) == 1 or len(choices) > 1 and choices[0][0] - choices[1][0] >= 0.2:
            matched[i] = choices[0][1]
    counts = Counter(token.identity for token in matched.values())
    return {i: token for i, token in matched.items() if counts[token.identity] == 1}


def reconstruct_v11(region: JSON, primary: list[JSON]) -> list[JSON] | None:
    words = deepcopy(primary)
    prior = region.get("v11_ocr", {})
    for change in prior.get("word_changes", []):
        for word in words:
            if word["box"] == change["box"] and word["text"] == change["before"]:
                word["text"] = change["after"]
                word["confidence"] = change["alternative_confidence"]
    for change in prior.get("number_trials", []):
        if change["accepted"]:
            for word in words:
                if word["box"] == change["ocr_word_box"] and word["text"] == change["before"]:
                    word["text"] = change["proposed"]
    return words if comparable_text(words_text(words)) == comparable_text(region["text"]) else None


def physical_lines(region: JSON, tokens: list[SourceToken], page_size: tuple) -> list[JSON]:
    if region.get("source_native_lines"):
        return region["source_native_lines"]
    box = [v * dim for v, dim in zip(region["bbox_normalized"], page_size * 2)]
    by_line = defaultdict(list)
    for token in tokens:
        by_line[token.identity[2:4]].append(token)
    rows = []
    for source, line in by_line.items():
        area = bounds([t.box for t in line])
        if box[0] - 3 <= area[0] and area[2] <= box[2] + 3 and box[1] <= (area[1] + area[3]) / 2 <= box[3]:
            rows.append({"block": source[0], "line": source[1], "bbox_pdf_points": area})
    return rows


def line_boxes(lines: list[JSON]) -> list[list]:
    groups: list[list] = []
    for line in sorted(lines, key=lambda row: (row["bbox_pdf_points"][1], row["bbox_pdf_points"][0])):
        b = list(line["bbox_pdf_points"])
        if groups and abs(b[1] - groups[-1][1]) < 2 and b[0] - groups[-1][2] < 24 and b[2] > groups[-1][0]:
            groups[-1] = list(bounds([groups[-1], b]))
        else:
            groups.append(b)
    for a, b in zip(groups, groups[1:]):
        if b[1] > a[1] + 2 and b[1] < a[3] and max(a[0], b[0]) < min(a[2], b[2]):
            a[3] = b[1] = (a[3] + b[1]) / 2
    return groups


def high_res(page: pymupdf.Page, scale: int) -> Image.Image:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def batched_ocr(image: Image.Image, boxes: list, scale: int, pad: int,
                data_dir: Path, psm: int, language: str) -> list[list[JSON]]:
    """OCR one precise source crop per Tesseract input page, with position metadata."""
    output = [[] for _ in boxes]
    if not boxes:
        return output
    with TemporaryDirectory(prefix="andhra-glyph-ocr-") as directory:
        paths, origins = [], []
        for i, b in enumerate(boxes):
            px = (max(0, math.floor(b[0] * scale)), max(0, math.floor(b[1] * scale)),
                  min(image.width, math.ceil(b[2] * scale)), min(image.height, math.ceil(b[3] * scale)))
            if px[0] >= px[2] or px[1] >= px[3]:
                raise ValueError("Invalid native OCR crop")
            crop = ImageOps.expand(ImageOps.autocontrast(image.crop(px).convert("L"), cutoff=1), border=pad, fill=255)
            path = Path(directory) / f"{i:05d}.png"
            crop.save(path)
            paths.append(str(path))
            origins.append(px)
        listing = Path(directory) / "list.txt"
        listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
        proc = subprocess.run(["tesseract", str(listing), "stdout", "--tessdata-dir", str(data_dir),
                               "-l", language, "--psm", str(psm), "-c", "tessedit_create_tsv=1"],
                              capture_output=True, check=True, timeout=max(600, 3 * len(paths)),
                              env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        rows = csv.DictReader(StringIO(proc.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)
        if not {"level", "page_num", "text", "conf"} <= set(rows.fieldnames or ()):
            raise RuntimeError("Tesseract did not return crop positions")
        for row in rows:
            if row["level"] != "5" or not row.get("text", "").strip():
                continue
            i = int(row["page_num"]) - 1
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
            origin = origins[i]
            pdfbox = [(v - pad + origin[j % 2]) / scale for j, v in enumerate((x, y, x+w, y+h))]
            output[i].append({"text": row["text"], "confidence": float(row["conf"]), "pdfbox": pdfbox})
    return output


def original_words(region: JSON, image: Image.Image, data: Path) -> list[JSON]:
    if region.get("v11_ocr"):
        return recognize_words(prepared_crop(image, region["bbox"]), data, "tel+eng")
    words = recognize_words(image.crop(region["bbox"]), data, "tel+eng")
    for word in words:
        word["box"] = [v + 12 for v in word["box"]]
    return words


def pdf_word_positions(words: list[JSON], region: JSON, page_size: tuple, image_size: tuple) -> list[JSON]:
    result = deepcopy(words)
    x0, y0, _, _ = region["bbox"]
    for word in result:
        word["pdfbox"] = [(v - 12 + (x0 if i % 2 == 0 else y0)) * page_size[i % 2] / image_size[i % 2]
                          for i, v in enumerate(word["box"])]
    return result


def collect_page(page: pymupdf.Page, mapped: JSON, edition: str, image: Image.Image,
                 primary: Path, best: Path) -> list[Evidence]:
    """Reproduce the previous source word positions, then gather line/word alternatives."""
    tokens = source_tokens(page, edition)
    if not tokens:
        return []
    evidence = []
    pending = []
    all_boxes = []
    page_size = page.rect.width, page.rect.height
    for region in mapped["regions"]:
        if (region.get("kind") != "text" or not region.get("article_id")
                or region.get("text_source") != "tesseract" or not region.get("text")):
            continue
        lines = physical_lines(region, tokens, page_size)
        if not lines:
            continue
        identities = {(line["block"], line["line"]) for line in lines}
        local = [t for t in tokens if t.identity[2:4] in identities]
        if not local:
            continue
        first = original_words(region, image, primary)
        current = reconstruct_v11(region, first)
        if current is None:
            region["v12_status"] = "source_ocr_reproduction_mismatch"
            continue
        second = original_words(region, image, best)
        current = pdf_word_positions(current, region, page_size, image.size)
        links = bind(current, local)
        if not links:
            continue
        observed = defaultdict(list)
        for name, words in (("base_fast", first), ("base_best", second)):
            words = pdf_word_positions(words, region, page_size, image.size)
            for i, token in bind(words, local).items():
                observed[token.identity].append(Observation(name, words[i]["text"], words[i]["confidence"]))
        item = Evidence(region, current, links, observed, {t.identity: t for t in local})
        evidence.append(item)
        start = len(all_boxes)
        all_boxes.extend(line_boxes(lines))
        pending.append((item, local, start, len(all_boxes)))
    if not evidence:
        return []
    line_image = high_res(page, 5)
    for name, data in (("line_fast", primary), ("line_best", best)):
        results = batched_ocr(line_image, all_boxes, 5, 15, data, 7, "tel+eng")
        for item, local, start, end in pending:
            words = [word for group in results[start:end] for word in group]
            for i, token in bind(words, local).items():
                item.observations[token.identity].append(Observation(name, words[i]["text"], words[i]["confidence"]))
    del line_image
    selected: dict[tuple, SourceToken] = {}
    for item in evidence:
        for i, token in item.links.items():
            if NUM.search(token.raw):
                continue
            word = item.current[i]
            votes = item.observations[token.identity]
            variants = {key(v.text) for v in votes if v.text}
            if (LATIN.search(word["text"]) or word["confidence"] < 65
                    or len(variants) > 1 and any(v.confidence >= 70 and key(v.text) != key(word["text"]) for v in votes)):
                selected[token.identity] = token
    if selected:
        word_image = high_res(page, 7)
        rows = list(selected.values())
        for name, data in (("word_fast", primary), ("word_best", best)):
            results = batched_ocr(word_image, [t.box for t in rows], 7, 18, data, 8, "tel")
            lookup = {}
            for token, words in zip(rows, results):
                text = " ".join(w["text"] for w in words)
                conf = sum(w["confidence"] for w in words) / len(words) if words else 0.0
                lookup[token.identity] = Observation(name, text, conf)
            for item in evidence:
                for token in item.links.values():
                    if token.identity in lookup:
                        item.observations[token.identity].append(lookup[token.identity])
        del word_image
    return evidence


def grouped_votes(values: list[Observation], *, telugu_only: bool = False) -> dict[str, list[Observation]]:
    result = defaultdict(list)
    for value in values:
        if not value.text or not key(value.text):
            continue
        if telugu_only and (not TELUGU.search(value.text) or LATIN.search(value.text)):
            continue
        if not any(v.method == value.method for v in result[key(value.text)]):
            result[key(value.text)].append(value)
    return result


def digit_strings(text: str) -> list[str]:
    return re.findall(r"\d+", text)


def register_change(item: Evidence, index: int, token: SourceToken, text: str,
                    reason: str, votes: list[Observation] = (), proof: dict | None = None) -> None:
    word = item.current[index]
    if key(word["text"]) == key(text):
        return
    old = word["text"]
    item.changes.append({"before": old, "after": text, "reason": reason, "source_id": list(token.identity),
                         "source_raw": token.raw, "source_bbox_pdf_points": list(token.box),
                         "source_glyphs": [list(g) for g in token.glyphs],
                         "observations": [{"method": v.method, "text": v.text, "confidence": v.confidence}
                                          for v in votes],
                         "additional_proof": proof or {}})
    word["text"] = text
    supporting = [v.confidence for v in votes if key(v.text) == key(text)]
    if supporting:
        word["v12_confidence"] = max(supporting)


def collect_votes(evidence: list[Evidence]) -> tuple[dict, dict]:
    tokens = {}
    observations = defaultdict(list)
    for item in evidence:
        for identity, values in item.observations.items():
            if identity in item.tokens:
                tokens[identity] = item.tokens[identity]
                observations[identity].extend(values)
        for token in item.links.values():
            tokens[token.identity] = token
            observations.setdefault(token.identity, [])
    return tokens, observations


def repeated_words(tokens: dict, all_votes: dict, *, strong: bool) -> dict:
    records = defaultdict(list)
    for identity, values in all_votes.items():
        token = tokens[identity]
        for text, group in grouped_votes(values, telugu_only=not strong).items():
            if strong:
                supported = len({v.method for v in group if v.confidence >= 70}) >= 2
            else:
                supported = (len({v.method for v in group if v.confidence >= 35}) >= 2
                             and max(v.confidence for v in group) >= 70)
            if supported:
                records[token.signature].append((identity, text, group))
    return records


def repeated_choice(records: list, minimum: int = 2):
    if not records:
        return None
    groups = defaultdict(set)
    for identity, text, _ in records:
        groups[text].add(identity)
    counts = Counter({text: len(ids) for text, ids in groups.items()})
    text, count = counts.most_common(1)[0]
    if count < minimum or count / sum(counts.values()) < 0.8:
        return None
    supporting = [v for _, normalized, group in records if normalized == text for v in group]
    return text, count, supporting


def initial_consensus(evidence: list[Evidence], tokens: dict, observations: dict) -> None:
    lexicon = repeated_words(tokens, observations, strong=True)
    for item in evidence:
        for index, token in item.links.items():
            word = item.current[index]
            current = word["text"]
            options = []
            groups = grouped_votes(observations[token.identity])
            for text, group in groups.items():
                if text == key(current):
                    continue
                strong = [v for v in group if v.confidence >= 75]
                old_support = sum(v.confidence >= 75 for v in groups.get(key(current), []))
                if (len(strong) >= 2 and any(v.method.startswith("line_") for v in strong)
                        and len(strong) > old_support and (word["confidence"] < 80 or len(strong) >= 3 or LATIN.search(current))
                        and similarity(current, strong[0].text) >= 0.55):
                    options.append((len(strong), max(v.confidence for v in strong), strong[0].text,
                                    "same_location_agreement", group, {}))
            choice = repeated_choice(lexicon.get(token.signature, []))
            if choice:
                text, count, group = choice
                best = max(group, key=lambda v: v.confidence)
                if (text != key(current) and (word["confidence"] < 85 or count >= 3)
                        and similarity(current, best.text) >= 0.55):
                    options.append((count + 1, best.confidence, best.text, "repeated_glyph_word", group,
                                    {"distinct_source_occurrences": count}))
            if options:
                _, _, text, reason, group, proof = max(options, key=lambda row: row[:3])
                if digit_strings(text) == digit_strings(current):
                    register_change(item, index, token, text, reason, group, proof)


def exact_numbers(evidence: list[Evidence]) -> None:
    for item in evidence:
        for index, token in item.links.items():
            source = token.numeric
            if source is None:
                continue
            word = item.current[index]["text"]
            observed = list(NUM.finditer(word))
            if len(observed) == 1:
                match = observed[0]
                if (match.group() != source.group()
                        and len(re.sub(r"\D", "", match.group())) == len(re.sub(r"\D", "", source.group()))):
                    text = word[:match.start()] + source.group() + word[match.end():]
                    register_change(item, index, token, text, "certified_embedded_numeric_glyphs",
                                    proof={"value": source.group()})
            elif not observed and token.raw == source.group() and len(word) <= 6:
                register_change(item, index, token, source.group(), "certified_numeric_only_token",
                                proof={"value": source.group()})


def numeric_affix_lexicon(tokens: dict, observations: dict) -> dict:
    lexicon = defaultdict(lambda: defaultdict(list))
    for identity, values in observations.items():
        token = tokens[identity]
        number = token.numeric
        if not number:
            continue
        for v in values:
            matches = list(NUM.finditer(v.text))
            if v.confidence < 70 or len(matches) != 1 or matches[0].group() != number.group():
                continue
            o = matches[0]
            pieces = ((token.signature[:number.start()], v.text[:o.start()]),
                      (token.signature[number.end():], v.text[o.end():]))
            for glyphs, text in pieces:
                if glyphs and text and TELUGU.search(text) and not re.search(r"[A-Za-z0-9]", text):
                    lexicon[glyphs][identity].append(Observation(v.method, text, v.confidence))
    result = {}
    for glyphs, locations in lexicon.items():
        counts = defaultdict(set)
        values = defaultdict(list)
        for identity, observations_at_location in locations.items():
            for observation in observations_at_location:
                text = key(observation.text)
                counts[text].add(identity)
                values[text].append(observation)
        ranked = sorted((len(ids), text) for text, ids in counts.items())
        count, top = ranked[-1]
        if count >= 2 and count / sum(len(ids) for ids in counts.values()) >= 0.8:
            result[glyphs] = max(values[top], key=lambda v: v.confidence).text, count
    return result


def numeric_affixes(evidence: list[Evidence], tokens: dict, observations: dict) -> None:
    lexicon = numeric_affix_lexicon(tokens, observations)
    for item in evidence:
        for index, token in item.links.items():
            number = token.numeric
            if number is None or len(list(NUM.finditer(item.current[index]["text"]))) != 1:
                continue
            prefix, suffix = token.signature[:number.start()], token.signature[number.end():]
            if prefix and prefix not in lexicon or suffix and suffix not in lexicon:
                continue
            before, pc = lexicon.get(prefix, ("", 0))
            after, sc = lexicon.get(suffix, ("", 0))
            register_change(item, index, token, before + number.group() + after, "numeric_glyph_and_learned_affixes",
                            proof={"prefix_occurrences": pc, "suffix_occurrences": sc})


def targeted_word_consensus(evidence: list[Evidence], tokens: dict, observations: dict) -> None:
    repeated = repeated_words(tokens, observations, strong=False)
    for item in evidence:
        for index, token in item.links.items():
            if NUM.search(token.raw):
                continue
            word = item.current[index]
            old = word["text"]
            groups = grouped_votes(observations[token.identity], telugu_only=True)
            latin = bool(LATIN.search(old))
            candidates = []
            for text, group in groups.items():
                if text == key(old):
                    continue
                if latin:
                    if len({v.method for v in group if v.confidence >= 35}) >= 2 and max(v.confidence for v in group) >= 70:
                        best = max(group, key=lambda v: v.confidence)
                        candidates.append((len(group), best.confidence, best.text, "legacy_latin_word_recovery", group, {}))
                else:
                    good = [v for v in group if v.confidence >= 60]
                    old_support = sum(v.confidence >= 60 for v in groups.get(key(old), []))
                    if (len(good) >= 2 and max(v.confidence for v in good) >= 75 and len(good) > old_support
                            and len({v.method.split("_")[1] for v in good}) >= 2
                            and similarity(old, good[0].text) >= 0.65 and len(key(text)) >= 0.70 * len(key(old))):
                        best = max(good, key=lambda v: v.confidence)
                        candidates.append((len(good), best.confidence, best.text,
                                           "independent_crop_model_consensus", group, {}))
            if latin:
                choice = repeated_choice(repeated.get(token.signature, []))
                if choice:
                    _, count, group = choice
                    best = max(group, key=lambda v: v.confidence)
                    candidates.append((count + 2, best.confidence, best.text, "repeated_printed_glyph_word", group,
                                       {"distinct_source_occurrences": count}))
            if candidates:
                _, _, text, reason, supporting, proof = max(candidates, key=lambda row: row[:3])
                if not digit_strings(text):
                    register_change(item, index, token, text, reason, supporting, proof)


def learned_subwords(tokens: dict, observations: dict) -> dict:
    """Derive fragment-to-Unicode evidence from different printed word types."""
    trusted = defaultdict(list)
    for identity, obs in observations.items():
        token = tokens[identity]
        for text, group in grouped_votes(obs, telugu_only=True).items():
            if len({v.method for v in group if v.confidence >= 75}) >= 2:
                trusted[token.signature].append(text)
    profiles = defaultdict(dict)
    for signature, readings in trusted.items():
        top, count = Counter(readings).most_common(1)[0]
        if count / len(readings) < 0.9:
            continue
        for n in range(1, min(12, len(signature)-1) + 1):
            profiles["prefix", signature[:n]][signature] = top
            profiles["suffix", signature[-n:]][signature] = top
    result = {}
    for (side, pattern), words in profiles.items():
        if len(words) < 2:
            continue
        neighbors = {full[len(pattern)] if side == "prefix" else full[-len(pattern)-1] for full in words}
        if len(neighbors) < 2:
            continue
        texts = list(words.values())
        shared = commonprefix(texts if side == "prefix" else [text[::-1] for text in texts])
        shared = shared if side == "prefix" else shared[::-1]
        if shared and len(shared) <= 10 and TELUGU.search(shared) and not re.search("[0-9A-Za-z]", shared):
            result[side, pattern] = shared, len(words)
    return result


def fragment_consensus(evidence: list[Evidence], tokens: dict, observations: dict) -> None:
    lexicon = learned_subwords(tokens, observations)
    for item in evidence:
        for index, token in item.links.items():
            word = item.current[index]["text"]
            sig = token.signature
            if NUM.search(token.raw):
                number = token.numeric
                if number is None or len(list(NUM.finditer(word))) != 1:
                    continue
                p, s = sig[:number.start()], sig[number.end():]
                prefix, pc = lexicon.get(("prefix", p), ("", 0))
                suffix, sc = lexicon.get(("suffix", s), ("", 0))
                if p and pc < 3 or s and sc < 3:
                    continue
                register_change(item, index, token, prefix + number.group() + suffix,
                                "certified_digit_and_glyph_fragment", proof={"prefix_word_types": pc, "suffix_word_types": sc})
                continue
            splits = []
            for i in range(1, len(sig)):
                p, s = lexicon.get(("prefix", sig[:i])), lexicon.get(("suffix", sig[i:]))
                if p and s and min(p[1], s[1]) >= 2:
                    splits.append((p[0] + s[0], p[1], s[1]))
            options = {candidate for candidate, _, _ in splits}
            if len(options) != 1:
                continue
            goal = next(iter(options))
            if goal == key(word):
                continue
            matches = [v for v in observations[token.identity] if key(v.text) == goal]
            if not matches:
                continue
            best = max(matches, key=lambda v: v.confidence)
            if best.confidence < 20 or (not LATIN.search(word) and similarity(word, best.text) < 0.65):
                continue
            register_change(item, index, token, best.text, "observed_word_with_glyph_prefix_suffix_proof", matches,
                            {"consistent_splits": len(splits), "word_type_support": [[p, s] for _, p, s in splits]})


def refine_all(evidence: list[Evidence]) -> dict:
    tokens, observations = collect_votes(evidence)
    initial_consensus(evidence, tokens, observations)
    exact_numbers(evidence)
    numeric_affixes(evidence, tokens, observations)
    targeted_word_consensus(evidence, tokens, observations)
    fragment_consensus(evidence, tokens, observations)
    reasons = Counter()
    for item in evidence:
        if item.changes:
            item.region["v12_ocr"] = {"original_text": item.region["text"],
                                      "original_ocr_confidence": item.region.get("ocr_confidence"),
                                      "changes": item.changes,
                                      "bound_words": len(item.links), "total_words": len(item.current)}
            item.region["text"] = words_text(item.current)
            item.region["ocr_confidence"] = round(sum(w.get("v12_confidence", w["confidence"]) for w in item.current) / len(item.current), 1)
            reasons.update(c["reason"] for c in item.changes)
    return {"source_tokens": len(tokens), "regions_checked": len(evidence),
            "regions_changed": sum(bool(item.changes) for item in evidence), "corrections": dict(reasons)}


def refresh_article_text(mapping: JSON) -> None:
    for page in mapping["pages"]:
        regions = {r["id"]: r for r in page["regions"]}
        for article in page["articles"]:
            if any("v12_ocr" in regions[rid] for rid in article["block_ids"]):
                article["text"] = "\n\n".join(regions[rid].get("text", "") for rid in article["block_ids"])


def comparable_text(text: str) -> str:
    return normalize("NFC", " ".join(text.split()))


def separate_display_headings(mapping: JSON, extracted: JSON, pages: set[int] | None = None) -> JSON:
    """Keep subheadings as structured metadata while body chunks contain prose."""
    report = deepcopy(extracted)
    regions = {r["id"]: r for p in mapping["pages"] for r in p["regions"]}
    changed = 0
    for article in report["articles"]:
        if pages is not None and not set(article["pages"]) <= pages:
            continue
        result = []
        headings = []
        article_changed = 0
        for chunk in article["chunks"]:
            heading = chunk.get("subheading")
            if not heading:
                result.append(chunk)
                continue
            portions = []
            for source in chunk["source_regions"]:
                region = regions.get(source["region_id"])
                if region is None or "text" not in region:
                    portions = []
                    break
                start, end = source.get("start", 0), source.get("end", len(region["text"]))
                if not (0 <= start <= end <= len(region["text"])):
                    portions = []
                    break
                text = region["text"][start:end]
                display = (region["kind"] == "section_header" and start == 0 and end == len(region["text"])
                           and comparable_text(text) == comparable_text(heading))
                portions.append((source, text, display))
            if (not portions or not any(part[2] for part in portions)
                    or comparable_text("\n\n".join(part[1] for part in portions)) != comparable_text(chunk["text"])):
                result.append(chunk)
                continue
            head_sources = [part[0] for part in portions if part[2]]
            body = [part for part in portions if not part[2]]
            article_changed += 1
            if body:
                chunk["v12_display_cleanup"] = {"original_text": chunk["text"],
                                                 "separated_source_region_ids": [r["region_id"] for r in head_sources]}
                chunk["subheading_source_regions"] = head_sources
                chunk["text"] = "\n\n".join(part[1] for part in body)
                chunk["source_regions"] = [part[0] for part in body]
                chunk["pages"] = sorted({part[0]["page"] for part in body})
                result.append(chunk)
            else:
                headings.append({"text": heading, "source_regions": head_sources,
                                                                   "original_chunk_id": chunk["id"],
                                                                   "original_position": chunk["position"]})
        # Do not turn a heading-only article into a published body-less story.
        if result:
            changed += article_changed
            if headings:
                article.setdefault("display_headings", []).extend(headings)
            article["chunks"] = result
            for i, chunk in enumerate(result, 1):
                chunk["position"] = i
    report["summary"]["chunks"] = sum(len(a["chunks"]) for a in report["articles"])
    report.setdefault("diagnostics", {})["glyph_v12"] = {"display_chunks_separated": changed}
    return report


def structured_mapping_records(mapping: JSON) -> list[JSON]:
    """Report body-only candidates using explicitly owned display headings."""
    rows = []
    for page in mapping["pages"]:
        regions = {r["id"]: r for r in page["regions"]}
        for article in page["articles"]:
            heading = regions[article["headline_region_id"]]
            display_ids = {
                section["subheading_region_id"] for section in article.get("sections", [])
                if section.get("subheading_region_id") in regions
                and regions[section["subheading_region_id"]]["kind"] == "section_header"
                and comparable_text(regions[section["subheading_region_id"]].get("text", ""))
                    == comparable_text(section.get("subheading") or "")
            }
            body = "\n".join(regions[r].get("text", "") for r in article["block_ids"] if r not in display_ids)
            rows.append({"id": article["id"], "page": page["number"], "headline": article["headline"],
                         "headline_box": heading["bbox_normalized"], "body": body})
    return rows
