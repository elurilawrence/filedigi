"""Assemble article chunks from the existing newspaper mapper's JSON."""

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[2])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
from collections import Counter, defaultdict
from datetime import date
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from unicodedata import normalize

HEADINGS = {"section_header", "title"}
BODY = {"text", "list_item"}
TEXT = HEADINGS | BODY
REVIEW_KINDS = TEXT | {"picture", "caption", "table"}
EXCLUDED_LABELS = {"advertisement_label", "publisher_masthead", "publisher_metadata", "duplicate_detection"}
MARKER = re.compile(
    r"(?:మిగతా|తరువాయి|తరువాతి|కొనసాగింపు|వివరాలు)\s*"
    r"(?:(\d+)\s*(?:వ\s*)?(?:పే|లో)|(?:పేజీ|పేజిలో)\s*(\d+))"
)
MARKER_ONLY = re.compile(r"^[\W_]*" + MARKER.pattern + r"(?:జీ)?[\W_]*$")
OCR_TABLE_HEADER = re.compile(r"\blevel\s+page_num\s+block_num\s+par_num\s+line_num\s+word_num\b")
OCR_TABLE_ROW = re.compile(r"(?<!\S)[1-5] (?:[0-9]+ ){8}-?[0-9]+(?:\.[0-9]+)?(?=\s|$)")
EENADU_DATELINE = re.compile(r"న్యూస్[\s\u200c]*ట[ుూ][డద][ేె]|^ఈనాడు\s*[-–]")
EENADU_FOOTER = re.compile(r"^[\W_]*(?:[c0o][\W_]+)?eenadu[\W_]*$", re.IGNORECASE)


def contains_ocr_table(text):
    flat = " ".join(text.split())
    return bool(OCR_TABLE_HEADER.search(flat) or len(OCR_TABLE_ROW.findall(flat)) >= 2)


def stable_id(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def clean(value):
    return normalize("NFC", value.strip())


def headline_key(value):
    value = clean(value).casefold().replace("\u200c", "").replace("\u200d", "")
    return " ".join(re.sub(r"[^\w\u0c00-\u0c7f]", " ", value).split())


def ref(region):
    return {
        "region_id": region["id"], "page": region["page"], "bbox": region["bbox"],
        "bbox_normalized": region["bbox_normalized"], "text_source": region.get("text_source"),
        "ocr_confidence": region.get("ocr_confidence"),
        **({"ocr_recovery": region["ocr_recovery"]} if region.get("ocr_recovery") else {}),
        **({"pixel_ocr_recovery": region["pixel_ocr_recovery"]} if region.get("pixel_ocr_recovery") else {}),
    }


def overlap(first, second):
    ax, ay, ar, ab = first["bbox"]
    bx, by, br, bb = second["bbox"]
    intersection = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    return intersection / min((ar - ax) * (ab - ay), (br - bx) * (bb - by))


def publisher_metadata(region):
    _, top, _, bottom = region["bbox_normalized"]
    if bottom > 0.15 and top < 0.89:
        return False
    first = region["text"].split("\n", 1)[0].casefold().strip()
    return bool(re.search(r"\b(?:published from|prabhanews\.com|circulation|volume\s*[:)])", first)
                or re.fullmatch(r"\d{1,2}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{4}(?:\s+\S+)?", first)
                or re.fullmatch(r"పత్రిక\s*కోసం(?:\s*[:.]*)", first)
                or "పత్రిక అందకపోతే" in first)


def duplicate_text(first, second):
    coverage = overlap(first, second)
    if coverage < 0.78:
        return False
    a, b = sorted((headline_key(first["text"]), headline_key(second["text"])), key=len)
    if not a:
        return False
    if a == b:
        return True
    if len(a) >= 18 and len(a) / len(b) >= 0.86:
        match = SequenceMatcher(None, a, b, autojunk=False)
        return match.quick_ratio() >= 0.93 and match.ratio() >= 0.93
    # OCR may put a duplicate edge line slightly outside the paragraph box.
    # Keep the stronger containment check for all other nested detections.
    if first["kind"] not in BODY or second["kind"] not in BODY or len(a.split()) < 4:
        return False
    if coverage >= 0.94:
        return (len(a.split()) >= 5 and f" {a} " in f" {b} ") or nested_body_repeat(first, second)
    return coverage >= 0.80 and nested_body_repeat(first, second, single_edge_line=True)


def nested_body_repeat(first, second, *, single_edge_line=False):
    """Recognize a nested first or last paragraph with small OCR differences."""
    if first.get("verified_layout") or second.get("verified_layout"):
        return False
    short, full = sorted((first, second), key=lambda region: len(headline_key(region["text"])))
    if MARKER.search(short["text"]):
        return False
    sx0, sy0, sx1, sy1 = short["bbox"]
    fx0, fy0, fx1, fy1 = full["bbox"]
    width = fx1 - fx0
    if (sy1 - sy0 > 0.85 * (fy1 - fy0)
            or max(abs(sx0 - fx0), abs(sx1 - fx1)) > 0.10 * width):
        return False
    short_lines, full_lines = (
        [key for line in region["text"].splitlines() if (key := headline_key(line))]
        for region in (short, full)
    )
    count = len(short_lines)
    if not 0 < count < len(full_lines) or (single_edge_line and count != 1):
        return False
    similarity = 0.93 if single_edge_line else 0.87
    tolerance = 0.5 * (fy1 - fy0) / len(full_lines)
    aligned = []
    if abs(sy0 - fy0) <= tolerance:
        aligned.append(full_lines[:count])
    if abs(sy1 - fy1) <= tolerance:
        aligned.append(full_lines[-count:])
    for lines in aligned:
        a, b = " ".join(short_lines), " ".join(lines)
        # Do not resolve disagreements about numbers or drop a distinct sentence.
        prefix = " ".join(a.split()[:3])
        if (len(prefix) >= 18 and b.startswith(prefix + " ")
                and re.findall(r"\d+", a) == re.findall(r"\d+", b)
                and min(len(a), len(b)) >= 0.85 * max(len(a), len(b))
                and SequenceMatcher(None, a, b, autojunk=False).ratio() >= similarity):
            return True
    return False


def slices(text, limit):
    start = 0
    while len(text) - start > limit:
        end = start + limit
        window = text[start:end]
        paragraph = window.rfind("\n\n")
        whitespace = max((match.start() for match in re.finditer(r"\s+", window)), default=-1)
        cut = paragraph if paragraph >= limit // 2 else whitespace
        if cut <= 0:
            later = re.search(r"\s", text[end:])
            if not later:
                break
            cut = end - start + later.start()
        yield start, start + cut
        start += cut
        while start < len(text) and text[start].isspace():
            start += 1
    if start < len(text):
        yield start, len(text)


def chunk_article(article_id, fragments, limit):
    chunks = []
    pending = []
    length = 0
    subheading = None

    def flush():
        if not pending:
            return
        number = len(chunks) + 1
        sources = [source for _, source in pending]
        chunks.append({
            "id": stable_id(article_id, number), "position": number, "subheading": subheading,
            "text": "\n\n".join(text for text, _ in pending), "source_regions": sources,
            "pages": list(dict.fromkeys(source["page"] for source in sources)),
        })
        pending.clear()

    for fragment in fragments:
        for region in fragment["blocks"]:
            body = region["text"]
            if region["kind"] in HEADINGS:
                flush()
                length = 0
                subheading = body
            for start, end in slices(body, limit):
                piece = body[start:end].rstrip()
                if not piece:
                    continue
                if pending and length + len(piece) + 2 > limit:
                    flush()
                    length = 0
                length += len(piece) + (2 if pending else 0)
                pending.append((piece, {**ref(region), "start": start, "end": start + len(piece)}))
    flush()
    return chunks


def read_review(path, mapping_sha):
    if not path:
        return {}
    review = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(review, dict) or review.get("mapping_sha256") != mapping_sha:
        raise ValueError("Review file must name the SHA-256 of this exact mapping.json.")
    lists = {"discard_articles", "exclude_regions", "verified_regions"}
    objects = {"text_corrections", "article_overrides", "continuations"}
    if review.keys() - lists - objects - {"mapping_sha256"}:
        raise ValueError("Unknown review settings.")
    for key in lists:
        if not isinstance(review.get(key, []), list) or any(
            not isinstance(item, str) for item in review.get(key, [])
        ):
            raise ValueError(f"{key} must be a list of IDs.")
    for key in objects:
        if not isinstance(review.get(key, {}), dict):
            raise ValueError(f"{key} must be a JSON object.")
    return review


def prepare_mapping(mapping, path):
    settings = mapping["settings"]
    issue = settings["issue"]
    identity = [clean(issue[key]) for key in ("publisher", "kind", "edition", "issue_date")]
    if any(not part for part in identity) or any(len(value) > 255 for value in identity[:3]):
        raise ValueError("Publisher, kind, edition, and date are required issue metadata.")
    date.fromisoformat(identity[3])
    pages = sorted(mapping["pages"], key=lambda page: page["number"])
    total = mapping["summary"]["source_pages"]
    numbers = [page["number"] for page in pages]
    if len(set(numbers)) != len(numbers) or any(not 1 <= number <= total for number in numbers):
        raise ValueError("Mapping contains invalid or duplicate page numbers.")
    return {
        "id": stable_id(*(part.casefold() for part in identity)), "publisher": identity[0],
        "kind": identity[1], "edition": identity[2], "issue_date": identity[3],
        "source_url": issue.get("source"), "source_pdf": mapping["source_pdf"],
        "pdf_sha256": settings["pdf_sha256"], "mapping_path": str(path),
        "source_pages": total, "mapped_pages": len(pages),
        "complete": bool(total) and numbers == list(range(1, total + 1))
        and all(page["regions"] for page in pages),
    }, pages


def index_mapping(pages):
    regions, candidates = {}, {}
    for page in pages:
        for raw in page["regions"]:
            region = {**raw, "text": clean(raw.get("text", ""))}
            x0, y0, x1, y1 = region["bbox"]
            if region["id"] in regions or region["page"] != page["number"] or x1 <= x0 or y1 <= y0:
                raise ValueError(f"Invalid or duplicate region: {region['id']}")
            regions[region["id"]] = region
        for candidate in page["articles"]:
            if candidate["id"] in candidates or candidate["page"] != page["number"]:
                raise ValueError(f"Invalid or duplicate candidate: {candidate['id']}")
            candidates[candidate["id"]] = candidate
    return regions, candidates


def check_overlaps(claims, regions, fragments, verified, notes, *, eenadu=False):
    text_by_page = defaultdict(list)
    pictures_by_page = defaultdict(list)
    for rid, owners in claims.items():
        if len(owners) > 1:
            for candidate_id in owners:
                fragments[candidate_id]["errors"].add(f"multiple_owners:{rid}")
        if regions[rid]["kind"] in TEXT:
            text_by_page[regions[rid]["page"]].append(regions[rid])
    for region in regions.values():
        if region["kind"] == "picture" and notes(region) != "excluded":
            pictures_by_page[region["page"]].append(region)
    for page, page_text in text_by_page.items():
        for first, second in combinations(page_text, 2):
            rids = (first["id"], second["id"])
            if not all(rid in verified for rid in rids) and overlap(first, second) >= 0.50:
                for region in (first, second):
                    if region.get("verified_layout"):
                        continue
                    rid = region["id"]
                    for candidate_id in claims[rid]:
                        fragments[candidate_id]["conflicts"][rid].add("overlapping_text:" + ":".join(rids))
        for region in page_text:
            if region["id"] in verified or region.get("verified_layout"):
                continue
            if region["kind"] in BODY:
                check_intervening_headline(region, page_text, claims, fragments, notes, eenadu=eenadu)
            for picture in pictures_by_page[page]:
                # Compare to the text area, so a tiny icon cannot veto a whole column.
                x0, y0, x1, y1 = region["bbox"]
                a0, b0, a1, b1 = picture["bbox"]
                covered = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
                if covered >= 0.80 * (x1 - x0) * (y1 - y0):
                    for candidate_id in claims[region["id"]]:
                        fragments[candidate_id]["conflicts"][region["id"]].add(f"text_picture_overlap:{region['id']}:{picture['id']}")
                    break


def check_intervening_headline(region, page_text, claims, fragments, notes, *, eenadu=False):
    left, top, right, bottom = region["bbox"]
    normalized = region["bbox_normalized"]
    for owner in claims[region["id"]]:
        headline = fragments[owner]["headline"]
        if not headline:
            continue
        _, _, _, headline_bottom = headline["bbox"]
        for rival in page_text:
            if rival["kind"] not in HEADINGS or notes(rival):
                continue
            rival_left, rival_top, rival_right, rival_bottom = rival["bbox"]
            covered = max(0, min(right, rival_right) - max(left, rival_left))
            if owner in claims.get(rival["id"], ()):
                continue
            if not any(fragments[cid]["headline"] is rival for cid in claims.get(rival["id"], ())):
                continue
            intervenes = headline_bottom <= rival_top <= rival_bottom <= top and covered >= 0.65 * (right - left)
            if eenadu:
                rival_box = rival["bbox_normalized"]
                own_box = headline["bbox_normalized"]
                crosses = (headline_bottom <= rival_top < bottom and top < rival_bottom
                           and covered >= 0.55 * min(right - left, rival_right - rival_left))
                alongside = (normalized[1] - own_box[3] >= 0.04
                             and abs(rival_box[1] - normalized[1]) <= 0.006
                             and 0 <= normalized[0] - rival_box[2] <= 0.035)
                intervenes |= crosses or alongside
            if intervenes:
                fragments[owner]["conflicts"][region["id"]].add(f"intervening_headline:{region['id']}:{rival['id']}")


def flag_photo_wrap(fragment, verified):
    """Hold a possible row-wise text wrap until the reading order is verified."""
    blocks = [r for r in fragment["blocks"] if r["kind"] in BODY
              and r["id"] not in verified and not r.get("verified_layout")]
    for left, right in combinations(sorted(blocks, key=lambda r: r["bbox"][0]), 2):
        lx, ly, lr, lb = left["bbox"]
        rx, ry, rr, rb = right["bbox"]
        lines = len(left["text"].splitlines())
        if lines < 3 or abs(lines - len(right["text"].splitlines())) > 1:
            continue
        line_height = (lb - ly) / lines
        if (not -0.15 * line_height <= rx - lr <= line_height
                or abs(ly - ry) > 0.6 * line_height or abs(lb - rb) > 0.6 * line_height
                or lr - lx >= 0.60 * (rr - rx)):
            continue
        for photo in fragment["assets"]:
            px, py, pr, pb = photo["bbox"]
            right_coverage = min(pr, rr) - max(px, rx)
            if (py < ry and -0.4 * line_height <= ry - pb <= 1.5 * line_height
                    and right_coverage >= 0.80 * (rr - rx)
                    and any(abs(block["bbox"][0] - lx) <= line_height
                            and py <= block["bbox"][1] < ly
                            and abs(block["bbox"][3] - ly) <= line_height for block in blocks)):
                fragment["errors"].add(f"ambiguous_photo_wrap:{left['id']}:{right['id']}:{photo['id']}")
                break


def hold_conflicting_blocks(fragment, queue, *, require_complete=False):
    """Queue story conflicts, with partial recovery for the legacy policy."""
    conflicts = fragment["conflicts"]
    if not conflicts:
        return
    headline = fragment["headline"]
    # Headline, subheading and continuation conflicts can change the story
    # boundaries. Leave those with the article reviewer.
    if (require_complete or headline and headline["id"] in conflicts
            or any(r["id"] in conflicts and (r["kind"] not in BODY or MARKER.search(r["text"]))
                   for r in fragment["blocks"])):
        fragment["errors"].update(reason for reasons in conflicts.values() for reason in reasons)
        return
    body = [r for r in fragment["blocks"] if r["kind"] in BODY]
    body_chars = sum(len(r["text"].strip()) for r in body)
    remaining = sum(len(r["text"].strip()) for r in body if r["id"] not in conflicts)
    if remaining < max(100, 0.90 * body_chars):
        fragment["errors"].update(reason for reasons in conflicts.values() for reason in reasons)
        return
    for r in body:
        if r["id"] in conflicts:
            queue.append({"type": "region", "reason": "ambiguous_story_block",
                          "article_id": fragment["id"], "region": ref(r),
                          "issues": sorted(conflicts[r["id"]]), "text": r["text"]})
    fragment["blocks"] = [r for r in fragment["blocks"] if r["id"] not in conflicts]


def build_fragments(pages, review, *, eenadu=False, structure=False):
    regions, candidates = index_mapping(pages)
    discarded = set(review.get("discard_articles", []))
    excluded = set(review.get("exclude_regions", []))
    verified = set(review.get("verified_regions", []))
    corrected = review.get("text_corrections", {})
    overrides = review.get("article_overrides", {})
    if (discarded | overrides.keys()) - candidates.keys():
        raise ValueError("Review references unknown candidate IDs.")
    if (excluded | verified | corrected.keys()) - regions.keys():
        raise ValueError("Review references unknown region IDs.")
    if excluded & (verified | corrected.keys()) or discarded & overrides.keys():
        raise ValueError("Review contains conflicting decisions.")
    verified.update(corrected)
    for rid, text in corrected.items():
        if not isinstance(text, str) or not text.strip() or regions[rid]["kind"] == "picture":
            raise ValueError(f"Invalid text correction for {rid}.")
        regions[rid].update(text=clean(text), text_source="reviewed")

    def notes(region):
        reason = region.get("review_reason")
        if region["id"] in excluded or reason in EXCLUDED_LABELS:
            return "excluded"
        if region["id"] in verified:
            return None
        if not structure and publisher_metadata(region):
            return "excluded"
        if eenadu and region["bbox_normalized"][1] >= 0.95 and EENADU_FOOTER.fullmatch(region["text"]):
            return "excluded"
        if reason:
            return reason
        if region.get("text_source") == "tesseract" and (region.get("ocr_confidence") or 0) < 55:
            return "low_ocr_confidence"
        return None

    claims = defaultdict(list)
    fragments = {}
    for cid, candidate in candidates.items():
        if cid in discarded:
            continue
        override = overrides.get(cid, {})
        if not isinstance(override, dict) or override.keys() - {"block_ids", "photo_ids"}:
            raise ValueError(f"Invalid article override for {cid}.")
        for field, ids in override.items():
            if not isinstance(ids, list) or any(not isinstance(value, str) for value in ids):
                raise ValueError(f"{cid} {field} must be a list of IDs.")
        fragment = {"id": cid, "page": candidate["page"], "errors": set(), "blocks": [],
                    "conflicts": defaultdict(set),
                    "assets": [], "markers": set(), "headline": None,
                    "verified_continuation": candidate.get("verified_continuation")}
        fragments[cid] = fragment
        selections = [
            ("headline", [candidate["headline_region_id"]], HEADINGS, False),
            ("blocks", override.get("block_ids", candidate["block_ids"]), TEXT, "block_ids" in override),
            ("assets", override.get("photo_ids", candidate.get("photo_ids", [])), {"picture"}, "photo_ids" in override),
        ]
        seen = set()
        for field, ids, kinds, manual in selections:
            for rid in ids:
                region = regions.get(rid)
                if (not region or region["page"] != candidate["page"] or region["kind"] not in kinds
                        or rid in seen):
                    fragment["errors"].add(f"invalid_{field}:{rid}")
                    continue
                seen.add(rid)
                if notes(region) == "excluded":
                    if field == "headline":
                        fragment["errors"].add(f"excluded_headline:{rid}")
                    continue
                claims[rid].append(cid)
                if region.get("article_id") != cid and not manual:
                    fragment["errors"].add(f"ownership_mismatch:{rid}")
                if field == "headline":
                    fragment[field] = region
                else:
                    fragment[field].append(region)

    # Keep a headline or the most complete, credible box for the same text.
    # Conflicting claims across articles still go through the ownership checks.
    duplicates = set()
    for fragment in fragments.values():
        kept = [fragment["headline"]] if fragment["headline"] else []
        ranked = sorted(fragment["blocks"], key=lambda r: (
            r["id"] in verified, r["kind"] in HEADINGS, not notes(r), len(r["text"]),
            r.get("ocr_confidence") or 0), reverse=True)
        removed = set()
        for region in ranked:
            rid = region["id"]
            if (len(claims[rid]) == 1 and not notes(region) and region["text"]
                    and rid not in verified and any(duplicate_text(region, other)
                            and not notes(other) and len(claims[other["id"]]) == 1 for other in kept)):
                duplicates.add(rid)
                removed.add(rid)
                del claims[rid]
            else:
                kept.append(region)
        fragment["blocks"] = [r for r in fragment["blocks"] if r["id"] not in removed]

    check_overlaps(claims, regions, fragments, verified, notes, eenadu=eenadu)
    queue = []
    linked_captions = set()
    for fragment in fragments.values():
        flag_photo_wrap(fragment, verified)
        hold_conflicting_blocks(fragment, queue, require_complete=eenadu)
        headline = fragment["headline"]
        if eenadu and headline and headline["id"] not in verified and not headline.get("verified_layout"):
            first = headline["text"].split("\n", 1)[0]
            if len(first) <= 85 and EENADU_DATELINE.search(first):
                fragment["errors"].add(f"dateline_as_headline:{headline['id']}")
        for region in ([headline] if headline else []) + fragment["blocks"]:
            reason = "ocr_table_in_text" if contains_ocr_table(region["text"]) else notes(region)
            if reason or not region["text"]:
                fragment["errors"].add(f"{reason or 'empty_text'}:{region['id']}")
        for block in fragment["blocks"]:
            if eenadu and headline and (boundary := headline.get("story_bottom")):
                _, top, _, bottom = block["bbox"]
                if bottom - boundary > max(4, 0.10 * (bottom - top)) and block["id"] not in verified:
                    fragment["errors"].add(f"crosses_story_boundary:{block['id']}")
            fragment["markers"].update(int(first or second) for first, second in MARKER.findall(block["text"]))
        if continuation := fragment["verified_continuation"]:
            fragment["markers"].add(continuation["page"])
        fragment["blocks"] = [block for block in fragment["blocks"] if not MARKER_ONLY.fullmatch(block["text"])]
        if not headline or not any(block["kind"] in BODY and block["text"] for block in fragment["blocks"]):
            fragment["errors"].add("missing_headline_or_body")
        fragment["assets"] = photo_assets(fragment, regions, notes, linked_captions, queue)

    for rid, region in regions.items():
        if region["kind"] not in REVIEW_KINDS or rid in claims or rid in linked_captions or rid in duplicates:
            continue
        reason = notes(region)
        if reason != "excluded" and region.get("article_id") not in discarded:
            queue.append({"type": "region", "reason": reason or "unassigned_region",
                          "region": ref(region), "text": region["text"]})
    return fragments, queue


def photo_assets(fragment, regions, notes, linked_captions, queue):
    assets = []
    for picture in fragment["assets"]:
        rid = picture["id"]
        reason = notes(picture)
        path = picture.get("file")
        if not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts:
            reason = "invalid_photo_path"
        if reason:
            queue.append({"type": "photo", "reason": reason, "region": ref(picture)})
            continue
        caption = regions.get(picture.get("caption_id"))
        accepted = None
        if caption:
            linked_captions.add(caption["id"])
            if (caption.get("photo_id") == rid and caption["page"] == picture["page"]
                    and caption["kind"] == "caption" and caption.get("article_id") == fragment["id"]
                    and caption["text"] and not notes(caption)):
                accepted = {**ref(caption), "text": caption["text"]}
            elif notes(caption) != "excluded":
                queue.append({"type": "caption", "reason": notes(caption) or "caption_ownership",
                              "region": ref(caption)})
        assets.append({**ref(picture), "file": path, "caption": accepted})
    return assets


def link_fragments(fragments, review, printed_pages_match_pdf):
    links = {}
    manual = {cid: fragment["verified_continuation"]["candidate_id"]
              for cid, fragment in fragments.items() if fragment["verified_continuation"]}
    manual.update(review.get("continuations", {}))
    for source, target in manual.items():
        if (not isinstance(target, str) or source not in fragments or target not in fragments
                or fragments[target]["page"] <= fragments[source]["page"]
                or not fragments[source]["markers"]):
            raise ValueError(f"Invalid reviewed continuation: {source} -> {target}")
    if len(set(manual.values())) != len(manual):
        raise ValueError("Two reviewed continuations claim the same target.")
    by_page_title = defaultdict(list)
    for cid, fragment in fragments.items():
        if fragment["headline"]:
            key = headline_key(fragment["headline"]["text"])
            by_page_title[fragment["page"], key].append(cid)
    for cid, fragment in fragments.items():
        marks = fragment["markers"]
        if cid in manual:
            links[cid] = manual[cid]
        elif printed_pages_match_pdf and len(marks) == 1 and fragment["headline"] and not fragment["errors"]:
            destination = next(iter(marks))
            key = headline_key(fragment["headline"]["text"])
            options = by_page_title[destination, key]
            if (destination > fragment["page"] and len(key.split()) >= 4 and len(options) == 1
                    and not fragments[options[0]]["errors"]):
                links[cid] = options[0]

    counts = Counter(links.values())
    for source, target in list(links.items()):
        if counts[target] > 1 and source not in manual:
            del links[source]
            fragments[source]["errors"].add("continuation_target_conflict")
    for cid, fragment in fragments.items():
        if fragment["markers"] and cid not in links:
            fragment["errors"].add("unresolved_continuation:" + ",".join(map(str, sorted(fragment["markers"]))))
            if fragment["headline"]:
                key = headline_key(fragment["headline"]["text"])
                if len(key.split()) >= 4:
                    for (page, title), options in by_page_title.items():
                        if page > fragment["page"] and title == key:
                            for option in options:
                                fragments[option]["errors"].add(f"possible_continuation_target:{cid}")
    return links


@_telemetry_instrument("extraction.assemble")
def assemble(path, review_path=None, chunk_chars=1200, printed_pages_match_pdf=False):
    if chunk_chars < 1:
        raise ValueError("Chunk size must be positive.")
    path = path.resolve()
    raw = path.read_bytes()
    mapping_sha = sha256(raw).hexdigest()
    mapping = json.loads(raw)
    issue, pages = prepare_mapping(mapping, path)
    structure = mapping["settings"].get("parameters", {}).get("layout_mode") == "structure"
    issue["mapping_sha256"] = mapping_sha
    review = read_review(review_path, mapping_sha)
    fragments, queue = build_fragments(pages, review, structure=structure,
                                       eenadu=not structure and issue["publisher"].casefold() == "eenadu")
    links = link_fragments(fragments, review, printed_pages_match_pdf)
    incoming = set(links.values())
    articles = []
    for root in fragments:
        if root in incoming:
            continue
        chain = []
        current = root
        while current:
            chain.append(fragments[current])
            current = links.get(current)
        errors = sorted({error for fragment in chain for error in fragment["errors"]})
        if errors:
            queue.append({
                "type": "article", "reason": "article_requires_review", "article_id": root,
                "issues": errors, "fragments": [{
                    "candidate_id": fragment["id"], "page": fragment["page"],
                    "headline_region_id": fragment["headline"]["id"] if fragment["headline"] else None,
                    "headline": fragment["headline"]["text"] if fragment["headline"] else None,
                    "block_ids": [region["id"] for region in fragment["blocks"]],
                } for fragment in chain],
            })
            continue
        article_id = stable_id(issue["id"], root)
        headline = chain[0]["headline"]
        assets = []
        for fragment in chain:
            for asset in fragment["assets"]:
                asset_path = (path.parent / asset["file"]).resolve()
                if not asset_path.is_relative_to(path.parent) or not asset_path.is_file():
                    queue.append({"type": "photo", "reason": "photo_crop_missing",
                                  "region_id": asset["region_id"], "article_id": root})
                else:
                    assets.append({**asset, "file": str(asset_path)})
        articles.append({
            "id": article_id, "candidate_id": root, "headline": headline["text"],
            "headline_source": ref(headline), "pages": [fragment["page"] for fragment in chain],
            "chunks": chunk_article(article_id, chain, chunk_chars), "assets": assets,
        })
    return {"issue": issue, "articles": articles, "review": queue}
