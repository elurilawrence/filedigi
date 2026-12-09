"""Reconcile native and visual newspaper text with traceable OCR alternatives."""

from collections import defaultdict
from copy import deepcopy
import csv
from io import BytesIO, StringIO
from math import ceil, floor
from pathlib import Path
import os
import re
import subprocess
from typing import Any
from unicodedata import normalize

from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein
import pymupdf

JSON = dict[str, Any]
NUMBERS = re.compile(r"[0-9]+(?:[.,/-][0-9]+)*")
TEXT_ROLES = {"title", "section_header", "text", "list_item"}
SOURCE_NUMBER_FONT = "Mudrika-5"


def key(text: str) -> str:
    text = normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"[^\w\u0c00-\u0c7f]", "", text).lower()


def similarity(a: str, b: str) -> float:
    x, y = key(a), key(b)
    return Levenshtein.normalized_similarity(x, y) if x and y else 0.0


def intersection(a: list, b: list) -> tuple | None:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def area(box: list | tuple) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def union_area(rectangles: list) -> float:
    if not rectangles:
        return 0.0
    edges = sorted({r[i] for r in rectangles for i in (0, 2)})
    total = 0.0
    for x0, x1 in zip(edges, edges[1:]):
        spans = sorted((r[1], r[3]) for r in rectangles if r[0] < x1 and r[2] > x0)
        if spans:
            a, b = spans[0]
            height = 0.0
            for c, d in spans[1:]:
                if c <= b:
                    b = max(b, d)
                else:
                    height += b - a
                    a, b = c, d
            total += (x1 - x0) * (height + b - a)
    return total


def coverage(a: list, b: list) -> float:
    denominator = union_area(a)
    if not denominator:
        return 0.0
    return union_area([i for x in a for y in b if (i := intersection(x, y))]) / denominator


def same_heading_box(a: list, b: list) -> float:
    return max(coverage([a], [b]), coverage([b], [a]))


def index_regions(page: JSON) -> dict[str, JSON]:
    return {r["id"]: r for r in page["regions"]}


def body_boxes(article: JSON, regions: dict[str, JSON]) -> list:
    return [regions[rid]["bbox_normalized"] for rid in article["block_ids"] if regions[rid].get("text")]


def words_text(words: list[JSON]) -> str:
    lines: dict[tuple, list[str]] = defaultdict(list)
    for word in words:
        lines[tuple(word["line"])].append(word["text"])
    return "\n".join(" ".join(line) for line in lines.values())


def confidence(words: list[JSON]) -> float | None:
    return round(sum(w["confidence"] for w in words) / len(words), 1) if words else None


def prepared_crop(image: Image.Image, box: list[int]) -> Image.Image:
    return ImageOps.expand(ImageOps.autocontrast(image.crop(box).convert("L"), cutoff=1), border=12, fill=255)


def tesseract(crop: Image.Image, data_dir: Path, lang: str, psm: int, *, output: str = "words") -> str:
    encoded = BytesIO()
    crop.save(encoded, format="PNG")
    args = ["tesseract", "stdin", "stdout", "--tessdata-dir", str(data_dir), "-l", lang, "--psm", str(psm)]
    if output == "words":
        args.extend(["-c", "tessedit_create_tsv=1"])
    elif output == "number":
        args.extend(["-c", "tessedit_char_whitelist=0123456789.,/-"])
    proc = subprocess.run(args, input=encoded.getvalue(), capture_output=True, check=True,
                          timeout=int(os.environ.get("ARTICLE_OCR_TIMEOUT", "240")),
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return proc.stdout.decode("utf-8")


def recognize_words(crop: Image.Image, data_dir: Path, lang: str, psm: int = 6) -> list[JSON]:
    rows = csv.DictReader(StringIO(tesseract(crop, data_dir, lang, psm)), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not {"level", "text", "conf"} <= set(rows.fieldnames or ()):
        raise RuntimeError("Tesseract did not provide TSV word geometry.")
    result = []
    for row in rows:
        if row["level"] != "5" or not row.get("text", "").strip():
            continue
        x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        result.append({"text": row["text"], "confidence": float(row["conf"]), "box": [x, y, x + w, y + h],
                       "line": [int(row[k]) for k in ("block_num", "par_num", "line_num")]})
    return result


def fuse_words(primary: list[JSON], alternative: list[JSON]) -> tuple[list[JSON], list[JSON]]:
    """Use one-to-one word geometry and a confidence margin; numbers use a separate source check."""
    words = deepcopy(primary)
    changes = []
    for word in words:
        fits = []
        for other in alternative:
            inter = intersection(word["box"], other["box"])
            if inter:
                iou = area(inter) / (area(word["box"]) + area(other["box"]) - area(inter))
                if iou >= 0.66:
                    fits.append(other)
        if len(fits) != 1:
            continue
        other = fits[0]
        if (key(word["text"]) == key(other["text"]) or word["confidence"] >= 75
                or other["confidence"] < 75 or other["confidence"] - word["confidence"] < 12
                or similarity(word["text"], other["text"]) < 0.65
                or re.findall(r"\d+", word["text"]) != re.findall(r"\d+", other["text"])):
            continue
        if any(w is not word and (i := intersection(w["box"], other["box"])) and area(i) > 0.3 * area(w["box"])
               for w in words):
            continue
        changes.append({"reason": "same_pixel_word_alternative", "before": word["text"], "after": other["text"],
                        "box": list(word["box"]), "before_confidence": word["confidence"],
                        "alternative_confidence": other["confidence"]})
        word["text"] = other["text"]
        word["confidence"] = other["confidence"]
    return words, changes


def source_numbers(page: pymupdf.Page) -> list[JSON]:
    data = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    result = []
    for block_index, block in enumerate(data["blocks"]):
        for line_index, line in enumerate(block.get("lines", [])):
            for span_index, span in enumerate(line["spans"]):
                if span["font"] != SOURCE_NUMBER_FONT or abs(line["dir"][0]) < 0.98:
                    continue
                chars = span["chars"]
                text = "".join(c["c"] for c in chars)
                for match in NUMBERS.finditer(text):
                    # Raw source character boxes supply the location; a second
                    # independent raster OCR below must confirm the number.
                    boxes = [c["bbox"] for c in chars[match.start():match.end()]]
                    result.append({"text": match.group(), "font": span["font"],
                                   "box": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                           max(b[2] for b in boxes), max(b[3] for b in boxes)],
                                   "source": [block_index, line_index, span_index, match.start(), match.end()]})
    return result


def pixel_box(box: list, size: tuple, image_size: tuple, *, padding: int = 0) -> list[int]:
    w, h = image_size
    pw, ph = size
    return [max(0, floor(box[0] * w / pw) - padding), max(0, floor(box[1] * h / ph) - padding),
            min(w, ceil(box[2] * w / pw) + padding), min(h, ceil(box[3] * h / ph) + padding)]


def number_in_word(word: list, number: list) -> bool:
    inter = intersection(word, number)
    if not inter:
        return False
    wh, nh = word[3] - word[1], number[3] - number[1]
    return (inter[2] - inter[0] >= 0.88 * (number[2] - number[0])
            and inter[3] - inter[1] >= 0.34 * min(wh, nh)
            and abs((word[1] + word[3] - number[1] - number[3]) / 2) <= 0.52 * max(wh, nh))


def verify_number(image: Image.Image, source: JSON, page_size: tuple, primary_dir: Path) -> str:
    crop = image.crop(pixel_box(source["box"], page_size, image.size)).convert("L")
    crop = ImageOps.expand(crop.resize((crop.width * 3, crop.height * 3)), border=16, fill=255)
    return tesseract(crop, primary_dir, "eng", 7, output="number").strip()


def repair_numbers(words: list[JSON], region: JSON, native: list[JSON], image: Image.Image,
                   page_size: tuple, primary_dir: Path) -> list[JSON]:
    x0, y0, x1, y1 = region["bbox"]
    w, h = image.size
    pw, ph = page_size
    positions = []
    for source in native:
        b = source["box"]
        box = [b[0] * w / pw - x0 + 12, b[1] * h / ph - y0 + 12,
               b[2] * w / pw - x0 + 12, b[3] * h / ph - y0 + 12]
        if box[0] >= 8 and box[1] >= 8 and box[2] <= x1 - x0 + 16 and box[3] <= y1 - y0 + 16:
            positions.append((source, box))
    changes = []
    for word in words:
        matches = [(source, box) for source, box in positions if number_in_word(word["box"], box)]
        if len(matches) != 1:
            continue
        source, box = matches[0]
        # One native number may not revise multiple overlapping OCR tokens.
        if sum(number_in_word(other["box"], box) for other in words) != 1:
            continue
        text, value = word["text"], source["text"]
        existing = list(NUMBERS.finditer(text))
        if len(existing) == 1:
            old = existing[0]
            if old.group() == value or len(re.sub(r"\D", "", old.group())) != len(re.sub(r"\D", "", value)):
                continue
            updated = text[:old.start()] + value + text[old.end():]
        elif not existing and (i := intersection(word["box"], box)) and i[2] - i[0] >= 0.8 * (word["box"][2] - word["box"][0]) and len(text) <= 6:
            updated = value
        else:
            continue
        confirmation = verify_number(image, source, page_size, primary_dir)
        row = {"reason": "native_number_and_raster", "before": text, "proposed": updated,
               "source": source, "crop_confirmation": confirmation, "accepted": confirmation == value,
               "ocr_word_box": list(word["box"])}
        changes.append(row)
        if row["accepted"]:
            word["text"] = updated
    return changes


def title_lines(region: JSON, article: JSON, by_id: dict[str, JSON], image: Image.Image,
                page_size: tuple, primary_dir: Path) -> list[JSON]:
    lines = sorted(region["source_native_lines"], key=lambda item: item["bbox_pdf_points"][1])
    boxes = [list(line["bbox_pdf_points"]) for line in lines]
    for i in range(len(boxes) - 1):
        if boxes[i][3] > boxes[i + 1][1]:
            boundary = (boxes[i][3] + boxes[i + 1][1]) / 2
            boxes[i][3] = boxes[i + 1][1] = boundary
    for box in boxes:
        for rid in article["block_ids"]:
            body = by_id[rid]["bbox_pdf_points"]
            if (max(box[0], body[0]) < min(box[2], body[2]) and box[1] < body[1] < box[3]
                    and box[3] - body[1] < 0.3 * (box[3] - box[1])):
                box[3] = body[1]
    result = []
    for line, box in zip(lines, boxes):
        px = pixel_box(box, page_size, image.size, padding=1)
        words = recognize_words(prepared_crop(image, px), primary_dir, "tel", 7)
        result.append({"text": words_text(words), "confidence": confidence(words),
                       "font_size": line["font_size"], "bbox_pdf_points": box, "bbox": px})
    return result


def repair_title(article: JSON, region: JSON, prior: JSON, retries: list[JSON], image_size: tuple) -> None:
    original = article["headline"]
    text = [line["text"] for line in retries]
    if not text or not all(len(key(t)) >= 3 for t in text):
        return
    selected = list(range(len(text)))
    reason = None
    old_lines = original.splitlines()
    if len(old_lines) > len(text):
        retry = "\n".join(text)
        if max(similarity(retry, "\n".join(old_lines[i:i + len(text)]))
               for i in range(len(old_lines) - len(text) + 1)) >= 0.65:
            reason = "extra_ocr_line_removed"
    largest = max(line["font_size"] for line in retries)
    major = [i for i, row in enumerate(retries) if row["font_size"] >= 0.78 * largest]
    if (len(major) < len(retries)
            and any(line["font_size"] <= 0.72 * largest for i, line in enumerate(retries) if i not in major)):
        title = "\n".join(text[i] for i in major)
        by_id = index_regions(prior)
        if any(similarity(title, old["headline"]) >= 0.85
               and same_heading_box(region["bbox_normalized"], by_id[old["headline_region_id"]]["bbox_normalized"]) > 0.75
               for old in prior["articles"]):
            selected, reason = major, "smaller_font_deck_with_visual_title"
    region["v11_title_retries"] = retries
    if not reason:
        return
    boxes = [retries[i]["bbox"] for i in selected]
    new_box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    retained = [retries[i] for i in selected]
    region["v11_title_change"] = {"reason": reason, "original_text": original, "original_bbox": region["bbox"],
                                  "retained_lines": selected}
    region["bbox"] = new_box
    width, height = image_size
    region["bbox_normalized"] = [new_box[0] / width, new_box[1] / height, new_box[2] / width, new_box[3] / height]
    title_confidence = [r["confidence"] for r in retained if r["confidence"] is not None]
    region["ocr_confidence"] = round(sum(title_confidence) / len(title_confidence), 1) if title_confidence else None
    article["headline"] = region["text"] = "\n".join(text[i] for i in selected)


def refine_native(prior: JSON, native: JSON, pdf_page: pymupdf.Page, image: Image.Image,
                  primary_dir: Path, best_dir: Path) -> JSON:
    page = deepcopy(native)
    by_id = index_regions(page)
    numbers = source_numbers(pdf_page)
    size = (pdf_page.rect.width, pdf_page.rect.height)
    for region in page["regions"]:
        if not region.get("article_id") or not region.get("text"):
            continue
        source = region["text"]
        crop = prepared_crop(image, region["bbox"])
        lang = "tel" if region["kind"] == "title" else "tel+eng"
        primary = recognize_words(crop, primary_dir, lang)
        secondary = recognize_words(crop, best_dir, lang)
        if not primary:
            raise RuntimeError(f"No OCR words for previously recognized region {region['id']}")
        words, changes = fuse_words(primary, secondary)
        numeric_changes = repair_numbers(words, region, numbers, image, size, primary_dir) if region["kind"] == "text" else []
        region["v11_ocr"] = {"v10_text": source, "primary_text": words_text(primary),
                             "alternative_text": words_text(secondary), "word_changes": changes,
                             "number_trials": numeric_changes, "primary_confidence": confidence(primary)}
        region["text"] = words_text(words)
        region["ocr_confidence"] = confidence(words)
    for article in page["articles"]:
        region = by_id[article["headline_region_id"]]
        article["headline"] = region["text"]
        lines = region["source_native_lines"]
        if len(article["headline"].splitlines()) > len(lines) or (len(lines) > 1 and max(x["font_size"] for x in lines) > 1.3 * min(x["font_size"] for x in lines)):
            repair_title(article, region, prior, title_lines(region, article, by_id, image, size, primary_dir), image.size)
        article["text"] = "\n".join(by_id[r]["text"] for r in article["block_ids"])
        article["sections"] = [{"subheading_region_id": None, "subheading": None, "body_region_ids": list(article["block_ids"])}]
    return page


def related(old: JSON, new: JSON, old_regions: dict, new_regions: dict) -> tuple[float, float]:
    old_head = old_regions[old["headline_region_id"]]["bbox_normalized"]
    new_head = new_regions[new["headline_region_id"]]["bbox_normalized"]
    return (coverage(body_boxes(old, old_regions), body_boxes(new, new_regions)),
            same_heading_box(old_head, new_head))


def select_articles(prior: JSON, native: JSON, accepted_ids: set[str]) -> tuple[list[JSON], list[JSON], dict]:
    old_regions, new_regions = index_regions(prior), index_regions(native)
    visual = [a for a in prior["articles"] if a["id"] in accepted_ids]
    selected, held = [], []
    for article in native["articles"]:
        fallback = False
        for old in visual:
            body_coverage, head_overlap = related(old, article, old_regions, new_regions)
            if (body_coverage < 0.65 and head_overlap > 0.75
                    and similarity(old["headline"], article["headline"]) >= 0.85
                    and len(key(old["text"])) > 1.25 * len(key(article["text"]))):
                fallback = True
                break
        if fallback:
            held.append(article["id"])
        else:
            selected.append(article)
    owners: dict[str, list[str]] = {}
    for old in prior["articles"]:
        matches = []
        for new in selected:
            body, head = related(old, new, old_regions, new_regions)
            if body >= 0.55 or head >= 0.7:
                matches.append(new["id"])
        owners[old["id"]] = matches
    retained = [old for old in visual if not owners[old["id"]]]
    return selected, retained, {"native_held": held, "visual_replacements": owners}


def article_region_ids(article: JSON) -> set[str]:
    return {article["headline_region_id"], *article["block_ids"]}


def asset_fits(asset: JSON, article: JSON, regions: dict[str, JSON]) -> bool:
    boxes = [regions[rid]["bbox_normalized"] for rid in article_region_ids(article)]
    envelope = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    x0, y0, x1, y1 = asset["bbox_normalized"]
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    return (envelope[0] - 0.015 <= x <= envelope[2] + 0.015
            and envelope[1] - 0.015 <= y <= envelope[3] + 0.015
            and coverage([asset["bbox_normalized"]], boxes) < 0.20)


def merge_page(prior: JSON, native: JSON, accepted_ids: set[str]) -> JSON:
    """Build a compatible mapping with unique active text owners and preserved visual assets."""
    if prior["number"] != native["number"] or prior["size"] != native["size"]:
        raise ValueError("Native and visual page coordinates differ.")
    if not native["articles"] or prior.get("story_v9", {}).get("jumps"):
        return deepcopy(prior)
    page = deepcopy(prior)
    selected, retained, decisions = select_articles(page, deepcopy(native), accepted_ids)
    old_regions, new_regions = index_regions(page), index_regions(native)
    # Selected candidate regions must use the refined native copy. The
    # selection function does not mutate its region records.
    selected_ids = {a["id"] for a in selected}
    retained_ids = {a["id"] for a in retained}
    active_native = {rid for a in selected for rid in article_region_ids(a)}
    active_visual = {rid for a in retained for rid in article_region_ids(a)}
    native_text_boxes = [new_regions[rid]["bbox_normalized"] for rid in active_native]
    # An accepted visual fallback cannot share substantial body geometry
    # with a native proposal. Keep the original page if ownership is unclear.
    if coverage([old_regions[rid]["bbox_normalized"] for rid in active_visual], native_text_boxes) > 0.10:
        page["hybrid_v11"] = {"status": "visual_fallback_conflicting_owners"}
        return page

    visual_archive = []
    kept_regions = []
    for r in page["regions"]:
        rid = r["id"]
        if r["kind"] in TEXT_ROLES and rid not in active_visual:
            # Overlapping old boxes are superseded by the new precise native
            # crop. Preserve the original text, owner and geometry in the ledger.
            if coverage([r["bbox_normalized"]], native_text_boxes) >= 0.35:
                visual_archive.append(r)
                continue
        if r.get("article_id") not in retained_ids:
            if r.get("article_id"):
                r["v11_previous_owner"] = r.pop("article_id")
            if r["kind"] in TEXT_ROLES | {"caption", "picture", "table"}:
                r.setdefault("review_reason", "hybrid_unresolved_owner")
        kept_regions.append(r)

    articles = {a["id"]: a for a in [*retained, *selected]}
    for a in selected:
        a["photo_ids"] = []
        a["status"] = "candidate"
    new_active = []
    for rid in sorted(active_native):
        r = deepcopy(new_regions[rid])
        r["layout_source"] = "native_pdf_typography"
        overlap = [old for old in prior["regions"] if old["kind"] in TEXT_ROLES
                   and same_heading_box(r["bbox_normalized"], old["bbox_normalized"]) >= 0.45]
        r["visual_overlap_region_ids"] = [old["id"] for old in overlap]
        r["layout_score"] = max((old.get("layout_score") or 0.0 for old in overlap), default=0.0)
        r["layout_score_source"] = "overlapping_visual_detection_max"
        new_active.append(r)

    assets = {r["id"]: r for r in kept_regions if r["kind"] in {"picture", "caption"}}
    owners = decisions["visual_replacements"]
    assigned = []
    for photo in assets.values():
        if photo["kind"] != "picture" or photo.get("article_id"):
            continue
        prior_owner = photo.get("v11_previous_owner")
        links = owners.get(prior_owner, [])
        # The previous owner must have a unique native successor and the
        # actual image must fit the article's physical span.
        if len(links) != 1 or links[0] not in selected_ids:
            continue
        article = articles[links[0]]
        if not asset_fits(photo, article, new_regions):
            continue
        if any(coverage([photo["bbox_normalized"]], [new_regions[rid]["bbox_normalized"]]) >= 0.2
               for rid in active_native if new_regions[rid].get("article_id") != article["id"]):
            continue
        caption = assets.get(photo.get("caption_id"))
        if caption is not None and caption.get("article_id") not in (None, article["id"]):
            continue
        photo["article_id"] = article["id"]
        if photo.get("review_reason") == "hybrid_unresolved_owner":
            photo.pop("review_reason")
        article["photo_ids"].append(photo["id"])
        if caption is not None:
            caption["article_id"] = article["id"]
            if caption.get("review_reason") == "hybrid_unresolved_owner":
                caption.pop("review_reason")
        assigned.append({"photo_id": photo["id"], "caption_id": photo.get("caption_id"),
                         "previous_owner": prior_owner, "owner": article["id"]})

    page["regions"] = kept_regions + new_active
    by_id = index_regions(page)
    page["articles"] = sorted(articles.values(), key=lambda a: (
        by_id[a["headline_region_id"]]["bbox"][1],
        by_id[a["headline_region_id"]]["bbox"][0], a["id"]))
    # Retain the original canonical provenance only for still-active visual
    # boxes. The full original graph survives in the ledger.
    old_provenance = prior.get("region_provenance", {})
    aliases = [deepcopy(r) for r in old_provenance.get("aliases", [])
               if r.get("canonical_region_id") in by_id]
    known = set(by_id) | {r["id"] for r in aliases}
    page["region_provenance"] = {
        **deepcopy(old_provenance), "aliases": aliases,
        "relations": [deepcopy(r) for r in old_provenance.get("relations", [])
                      if r.get("source_region_id") in known and r.get("target_region_id") in known
                      and r.get("relation") != "overlay_candidate"],
    }
    # Historical ownership events may target retired article IDs.
    previous_v9 = prior.get("story_v9", {})
    if "story_v9" in page:
        page["story_v9"]["ownership"] = [deepcopy(event) for event in previous_v9.get("ownership", [])
                                          if event.get("region_id") in by_id
                                          and event.get("article_id") in retained_ids]
    page["review_region_ids"] = [r["id"] for r in page["regions"] if r.get("review_reason")
                                  or (r["kind"] in TEXT_ROLES | {"caption", "picture", "table"} and not r.get("article_id"))
                                  or (r.get("text_source") == "tesseract" and (r.get("ocr_confidence") or 0) < 55)]
    page["hybrid_v11"] = {
        "status": "hybrid_candidate",
        "selected_native_articles": sorted(selected_ids),
        "retained_visual_articles": sorted(retained_ids),
        "decisions": decisions,
        "transferred_assets": assigned,
        "retired_visual_articles": [deepcopy(a) for a in prior["articles"] if a["id"] not in retained_ids],
        "superseded_visual_regions": visual_archive,
        "native_review_regions": [deepcopy(r) for r in native["regions"] if r["id"] not in active_native],
        "previous_provenance": deepcopy(old_provenance),
        "previous_story_v9": deepcopy(previous_v9),
        "native_metadata": deepcopy(native.get("native_v10", {})),
    }
    check_page(page, prior)
    return page


def check_page(page: JSON, prior: JSON) -> None:
    regions = index_regions(page)
    if len(regions) != len(page["regions"]):
        raise ValueError("Duplicate active region ID")
    articles = {a["id"] for a in page["articles"]}
    owners: dict[str, str] = {}
    for article in page["articles"]:
        for rid in article_region_ids(article) | set(article["photo_ids"]):
            if rid not in regions or regions[rid].get("article_id") != article["id"]:
                raise ValueError(f"Article/source ownership mismatch: {article['id']} {rid}")
            if rid in owners and owners[rid] != article["id"]:
                raise ValueError(f"Shared active article region: {rid}")
            owners[rid] = article["id"]
    for region in regions.values():
        if region.get("article_id") and region["article_id"] not in articles:
            raise ValueError(f"Orphan active owner: {region['id']}")
    native_lines: set[tuple[int, int]] = set()
    for region in regions.values():
        if region.get("layout_source") != "native_pdf_typography" or not region.get("article_id"):
            continue
        for line in region["source_native_lines"]:
            source = line["block"], line["line"]
            if source in native_lines:
                raise ValueError(f"Native source line is assigned more than once: {source}")
            native_lines.add(source)
    old_assets = {r["id"] for r in prior["regions"] if r["kind"] in {"picture", "caption"}}
    if old_assets - regions.keys():
        raise ValueError("Visual asset was lost during reconciliation")


def gate_native_ownership(mapping: JSON, extracted: JSON) -> JSON:
    """Retain validator decisions and check that native source order also survived."""
    report = deepcopy(extracted)
    candidates = {a["id"]: a for p in mapping["pages"] for a in p["articles"]
                  if a["id"] in p.get("hybrid_v11", {}).get("selected_native_articles", [])}
    held = []
    accepted = []
    for article in report["articles"]:
        native = candidates.get(article["candidate_id"])
        if native is None:
            accepted.append(article)
            continue
        actual = list(dict.fromkeys(r["region_id"] for chunk in article["chunks"] for r in chunk["source_regions"]))
        expected = native["block_ids"]
        if actual != expected:
            held.append({"type": "article", "reason": "hybrid_native_source_order_mismatch",
                         "article_id": article["candidate_id"], "issues": ["hybrid_native_source_order_mismatch"],
                         "expected_region_ids": expected, "actual_region_ids": actual, "validated_fragment": article})
        else:
            accepted.append(article)
    report["articles"] = accepted
    report["review"].extend(held)
    report["summary"].update(articles_ready=len(accepted), chunks=sum(len(a["chunks"]) for a in accepted),
                             photos=sum(len(a["assets"]) for a in accepted), review_items=len(report["review"]))
    report["diagnostics"]["hybrid_v11"] = {"held_source_order_mismatches": len(held)}
    return report
