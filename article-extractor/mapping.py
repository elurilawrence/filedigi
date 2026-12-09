"""Detect newspaper regions, transcribe them, and map them to candidate articles."""

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[1])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import csv
from contextlib import closing, contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from unicodedata import category, normalize

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageOps

from adaptive_layout import tile_grid, retry_reasons, duplicate_candidate
from structure_ocr import reconcile_body_crops
from structure_layout import (prepare_regions, intro_subheadings, nested_title_candidates,
                              associate_photos)
from andhra_continuity import continuation_candidates, infer_upper_panel
from andhra_story_v9 import VERSION as ANDHRA_STORY_V9_VERSION, apply_page, plan_links
from andhra_regions import after_ocr, before_ocr, photo_overlays

VERSION = "1.1.1"
EENADU_LAYOUT_VERSION = 6
ANDHRA_PRABHA_LAYOUT_VERSION = 8
ANDHRA_CONTINUITY_VERSION = 1
MODEL_SHA256 = "59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a"
LABELS = (
    "caption", "footnote", "formula", "list_item", "page_footer", "page_header", "picture",
    "section_header", "table", "text", "title", "document_index", "code", "checkbox_selected",
    "checkbox_unselected", "form", "key_value_region",
)
HEADINGS = {"title", "section_header"}
STORY_BLOCKS = HEADINGS | {"text", "list_item", "caption", "picture", "table"}
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
ANDHRA_BYLINE = re.compile(r"^([^\d()\n]{3,70}?)\s*(?:\d{1,2}\s*)?\(\s*[ఆఅ]ం[ధద]్రప్రభ\s*\)?")
EENADU_BODY_DATELINE = re.compile(
    r"^([\u0c00-\u0c7f][\u0c00-\u0c7f\u200c ()-]{1,38}),\s*"
    r"న్యూస్[\s\u200c]*ట[ుూ][డద][ేె]\s*:"
)
CONTINUATION = re.compile(r"(?:మిగతా|తరువాయి|తరువాతి|కొనసాగింపు|వివరాలు)\s*(?:(\d+)\s*(?:వ\s*)?(?:పే|లో)|(?:పేజీ|పేజిలో)\s*(\d+))")
_DETECTOR = None


def file_hash(path):
    with path.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


@_telemetry_instrument("mapping.detector_initialize")
def initialize(model, threads):
    global _DETECTOR
    import onnxruntime

    onnxruntime.disable_telemetry_events()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    _DETECTOR = onnxruntime.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def horizontal_overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(a[2] - a[0], b[2] - b[0])


@_telemetry_instrument("mapping.detect")
def detect(image, threshold, *, retain_suppressed=False):
    scaled = image.resize((640, 640), Image.Resampling.BILINEAR)
    batch = np.ascontiguousarray(np.array(scaled, dtype=np.uint8).transpose(2, 0, 1)[None])
    # This pinned ONNX export takes target sizes in width, height order.
    labels, boxes, scores = _DETECTOR.run(
        ["labels", "boxes", "scores"],
        {"images": batch, "orig_target_sizes": np.array([[image.width, image.height]], dtype=np.int64)},
    )
    regions = []
    for index in np.argsort(-scores[0]):
        score = float(scores[0][index])
        if score < threshold:
            break
        name = LABELS[int(labels[0][index])]
        x0, y0, x1, y1 = (float(value) for value in boxes[0][index])
        box = [max(0, math.floor(x0)), max(0, math.floor(y0)),
               min(image.width, math.ceil(x1)), min(image.height, math.ceil(y1))]
        if box[2] - box[0] < 5 or box[3] - box[1] < 5:
            continue
        item = {"kind": name, "bbox": box, "layout_score": round(score, 3)}
        accepted = next((region for region in regions
                         if (name == region["kind"] or {name, region["kind"]} <= {"text", "list_item"}
                             or {name, region["kind"]} <= HEADINGS)
                         and intersection(box, region["bbox"]) / (area(box) + area(region["bbox"])
                                                                  - intersection(box, region["bbox"])) > 0.68), None)
        if accepted is not None:
            if retain_suppressed:
                accepted.setdefault("detector_suppressed", []).append({**item, "reason": "detector_nms"})
            continue
        regions.append(item)
    return sorted(regions, key=lambda region: (region["bbox"][1], region["bbox"][0]))


def clean(text):
    return normalize("NFC", "\n".join(line.strip() for line in text.splitlines() if line.strip()))


@_telemetry_instrument("mapping.native_text")
def region_text(textpage, coordinates, region):
    if textpage is None:
        return ""
    x0, y0, x1, y1 = region["bbox"]
    corners = [coordinates.to_page(x, y) for x in (x0, x1) for y in (y0, y1)]
    x_values, y_values = zip(*corners)
    raw = clean(textpage.get_text_bounded(min(x_values), min(y_values), max(x_values), max(y_values)))
    if not raw:
        return ""
    letters = sum(category(char).startswith(("L", "M")) for char in raw)
    telugu = len(TELUGU.findall(raw))
    # Prefer verified Telugu in these issues. Legacy fonts may emit Latin glyph codes.
    if telugu < max(2, letters * 0.60) or any(category(char) == "Co" or char == "\ufffd" for char in raw):
        return ""
    return raw


@_telemetry_instrument("mapping.ocr")
def ocr(crop, languages, psm=6, *, line_boxes=None):
    timeout = int(os.environ.get("ARTICLE_OCR_TIMEOUT", "240"))
    if timeout <= 0:
        raise ValueError("ARTICLE_OCR_TIMEOUT must be a positive number of seconds.")
    encoded = BytesIO()
    crop.save(encoded, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", languages, "--psm", str(psm), "-c", "tessedit_create_tsv=1"],
        input=encoded.getvalue(), capture_output=True, timeout=timeout, check=False,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Tesseract failed: {detail}")
    lines = {}
    words_by_line = {}
    total_confidence = 0.0
    words = 0
    rows = csv.DictReader(StringIO(result.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not {"level", "text", "conf"} <= set(rows.fieldnames or ()):
        raise RuntimeError("Tesseract did not return the expected TSV columns.")
    for row in rows:
        word = (row.get("text") or "").strip()
        if row.get("level") != "5" or not word or not row.get("conf"):
            continue
        key = (row["block_num"], row["par_num"], row["line_num"])
        lines.setdefault(key, []).append(word)
        confidence = float(row["conf"])
        if line_boxes is not None:
            x, y, w, h = (int(row[name]) for name in ("left", "top", "width", "height"))
            words_by_line.setdefault(key, []).append((x, y, x + w, y + h, confidence))
        total_confidence += confidence
        words += 1
    if line_boxes is not None:
        for key, line in lines.items():
            words_in_line = words_by_line[key]
            x0, y0, x1, y1, confidences = zip(*words_in_line)
            line_boxes.append({"text": clean(" ".join(line)), "bbox": [min(x0), min(y0), max(x1), max(y1)],
                               "confidence": round(sum(confidences) / len(confidences), 1)})
    text = clean("\n".join(" ".join(line) for line in lines.values()))
    return text, round(total_confidence / words, 1) if words else None


@_telemetry_instrument("mapping.recognize")
def recognize(image, region, languages, *, line_boxes=None):
    crop = image.crop(region["bbox"])

    def recognize_crop(source, psm=6):
        if line_boxes is None:
            return ocr(source, languages, psm)
        detected = []
        text, confidence = ocr(source, languages, psm, line_boxes=detected)
        left, top, right, bottom = region["bbox"]
        x_scale, y_scale = (right - left) / source.width, (bottom - top) / source.height
        line_boxes[:] = [{**line, "bbox": [round(origin + value * scale)
                         for origin, value, scale in zip((left, top, left, top), line["bbox"],
                                                         (x_scale, y_scale, x_scale, y_scale))]}
                         for line in detected]
        return text, confidence
    try:
        text, confidence = recognize_crop(crop)
    except subprocess.TimeoutExpired:
        # Keep the region's page coordinates and reduce only the OCR input.
        longest_side = min(1600, max(1, int(max(crop.size) * 0.75)))
        if longest_side >= max(crop.size):
            raise
        crop.thumbnail((longest_side, longest_side), Image.Resampling.LANCZOS)
        try:
            text, confidence = recognize_crop(crop)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"OCR timed out twice for {region['kind']} at {region['bbox']}.") from error
        if not text:
            raise RuntimeError(f"OCR retry returned no text for {region['kind']} at {region['bbox']}.")
        return text, confidence, True
    label = region["kind"]
    if label in HEADINGS | {"text", "list_item"} and (confidence or 0) < 57:
        gray = ImageOps.autocontrast(crop.convert("L"), cutoff=1)
        if max(gray.size) < 1100:
            gray = gray.resize((gray.width * 2, gray.height * 2), Image.Resampling.LANCZOS)
        psm = 7 if label in HEADINGS and len(text.splitlines()) <= 1 and crop.width > 4 * crop.height else 6
        original_lines = list(line_boxes) if line_boxes is not None else None
        try:
            retried, retry_confidence = recognize_crop(gray, psm)
        except subprocess.TimeoutExpired:
            return text, confidence, False
        telugu = len(TELUGU.findall(text))
        if (len(TELUGU.findall(retried)) >= max(4, 0.85 * telugu)
                and len(retried) >= 0.75 * len(text)
                and (retry_confidence or 0) >= (confidence or 0) + 5):
            return retried, retry_confidence, True
        if line_boxes is not None:
            line_boxes[:] = original_lines
    return text, confidence, False


@_telemetry_instrument("mapping.tiled_detection")
def recover_regions(image, regions, threshold, *, retain_suppressed=False):
    """Detect novel text boxes on overlapping crops without repeating known boxes."""
    width, height = image.size
    for left, right in ((0, 0.57), (0.43, 1)):
        for top, bottom in ((0, 0.58), (0.42, 1)):
            x0, y0, x1, y1 = [round(value * scale) for value, scale in
                              ((left, width), (top, height), (right, width), (bottom, height))]
            tile = image.crop((x0, y0, x1, y1))
            for item in detect(tile, max(threshold, 0.42), retain_suppressed=retain_suppressed):
                if item["kind"] not in HEADINGS | {"text", "list_item"}:
                    continue
                a, b, c, d = item["bbox"]
                if (x0 and a < 10 or y0 and b < 10
                        or x1 < width and c > tile.width - 10 or y1 < height and d > tile.height - 10):
                    continue  # A tile-edge partial box does not replace a page box.
                box = [x0 + a, y0 + b, x0 + c, y0 + d]
                if retain_suppressed:
                    for raw in item.get("detector_suppressed", ()):
                        raw["bbox"] = [value + offset for value, offset in zip(raw["bbox"], (x0, y0, x0, y0))]
                        raw["layout_pass"] = "tile"
                accepted = next((other for other in regions
                                 if other["kind"] in HEADINGS | {"text", "list_item"}
                                 and area(box) <= 1.35 * area(other["bbox"])
                                 and intersection(box, other["bbox"]) >= 0.75 * area(box)), None)
                if accepted is not None:
                    if retain_suppressed:
                        accepted.setdefault("detector_suppressed", []).extend([
                            {"kind": item["kind"], "bbox": box, "layout_score": item["layout_score"],
                             "layout_pass": "tile", "reason": "tile_already_covered"},
                            *item.get("detector_suppressed", ()),
                        ])
                    continue
                regions.append({**item, "bbox": box, "layout_pass": "tile"})
    return sorted(regions, key=lambda region: (region["bbox"][1], region["bbox"][0]))


@_telemetry_instrument("mapping.adaptive_detection")
def recover_adaptive_regions(image, regions, threshold, *, tile_size=1280,
                             tile_overlap=0.20, max_tiles=36, retain_suppressed=False):
    """Recover novel regions from original-pixel overlapping tiles.

    Preserve full-resolution crops for later OCR and never replace the global
    detection merely because the tile model has a higher confidence.
    """
    tiles, effective_size = tile_grid(
        image.width, image.height, tile_size=tile_size,
        overlap=tile_overlap, max_tiles=max_tiles)
    added = 0
    discarded_edge = 0
    discarded_duplicate = 0
    for x0, y0, x1, y1 in tiles:
        tile = image.crop((x0, y0, x1, y1))
        for item in detect(tile, max(threshold, 0.42), retain_suppressed=retain_suppressed):
            if item["kind"] not in HEADINGS | {"text", "list_item", "caption"}:
                continue
            a, b, c, d = item["bbox"]
            # Edge-clipped regions are not complete unless they touch a page edge.
            edge_margin = max(8, round(min(tile.size) * 0.01))
            if ((x0 > 0 and a <= edge_margin)
                    or (y0 > 0 and b <= edge_margin)
                    or (x1 < image.width and c >= tile.width - edge_margin)
                    or (y1 < image.height and d >= tile.height - edge_margin)):
                discarded_edge += 1
                continue
            box = [x0 + a, y0 + b, x0 + c, y0 + d]
            matches = [other for other in regions if duplicate_candidate(box, item["kind"], other)]
            if matches:
                discarded_duplicate += 1
                if retain_suppressed:
                    match = max(matches, key=lambda other: other.get("layout_score") or 0)
                    match.setdefault("detector_suppressed", []).append({
                        "kind": item["kind"], "bbox": box,
                        "layout_score": item["layout_score"],
                        "layout_pass": "adaptive_tile",
                        "reason": "adaptive_duplicate",
                    })
                continue
            if retain_suppressed:
                for raw in item.get("detector_suppressed", ()):
                    raw["bbox"] = [v + offset for v, offset in
                                   zip(raw["bbox"], (x0, y0, x0, y0))]
                    raw["layout_pass"] = "adaptive_tile"
            regions.append({**item, "bbox": box, "layout_pass": "adaptive_tile"})
            added += 1
    return (sorted(regions, key=lambda r: (r["bbox"][1], r["bbox"][0])),
            {"tiles": len(tiles), "effective_tile_size": effective_size,
             "added_regions": added, "discarded_edge": discarded_edge,
             "discarded_duplicate": discarded_duplicate})


def source_box(width, height, box):
    return [round(value / scale, 6) for value, scale in zip(box, (width, height, width, height))]


def crosses_article_columns(box, headings):
    """A single detected body spans two independent, side-by-side title columns."""
    width = box[2] - box[0]
    supported = []
    for heading in headings:
        left, top, right, bottom = heading["bbox"]
        covered = max(0, min(right, box[2]) - max(left, box[0]))
        if bottom > box[1] or covered < 0.25 * width or covered < 0.50 * (right - left):
            continue
        for x0, y0, x1, y1 in supported:
            across = max(0, min(x1, right) - max(x0, left))
            shared_row = min(y1, bottom) - max(y0, top)
            if (across <= 0.1 * min(x1 - x0, right - left)
                    and shared_row >= 0.4 * min(y1 - y0, bottom - top)):
                return True
        supported.append((left, top, right, bottom))
    return False


def link_unique_captions(regions, height):
    """Require mutual uniqueness so detector order cannot select a photo."""
    pictures = [r for r in regions if r["kind"] == "picture"
                and not r.get("review_reason") and not r.get("caption_id")]
    captions = [r for r in regions if r["kind"] == "caption" and r.get("text")
                and not r.get("review_reason") and not r.get("photo_id")]
    edges = {p["id"]: [] for p in pictures}
    owners = {c["id"]: [] for c in captions}
    for photo in pictures:
        for caption in captions:
            gap = caption["bbox"][1] - photo["bbox"][3]
            if ((not caption.get("article_id") or caption["article_id"] == photo.get("article_id"))
                    and -0.006 * height <= gap <= 0.034 * height
                    and horizontal_overlap(caption["bbox"], photo["bbox"]) >= 0.50):
                edges[photo["id"]].append(caption)
                owners[caption["id"]].append(photo)
    for caption in captions:
        possible = owners[caption["id"]]
        if not possible:
            continue
        if len(possible) != 1 or len(edges[possible[0]["id"]]) != 1:
            caption["review_reason"] = "ambiguous_photo_caption"
            continue
        photo = possible[0]
        photo["caption_id"] = caption["id"]
        caption["photo_id"] = photo["id"]
        if photo.get("article_id"):
            caption["article_id"] = photo["article_id"]


def proposed_parent(region, headlines, width, height, *, diagnostics=None):
    box = region["bbox"]
    candidates = []
    for headline in headlines:
        title = headline["bbox"]
        overlap = horizontal_overlap(box, title)
        gap = (box[1] - title[3]) / height
        horizontal_gap = max(0, max(box[0], title[0]) - min(box[2], title[2])) / width
        if box[1] >= headline.get("story_bottom", height):
            continue
        if region["kind"] in {"picture", "caption"} and abs(gap) < 0.14 and horizontal_gap < 0.022:
            pass
        elif overlap < 0.32 or gap < -0.012 or gap > 0.42:
            continue
        if region["kind"] in {"text", "list_item"} and any(
                title[3] <= other["bbox"][1] <= other["bbox"][3] <= box[1]
                and max(0, min(box[2], other["bbox"][2]) - max(box[0], other["bbox"][0]))
                >= 0.65 * (box[2] - box[0]) for other in headlines if other is not headline):
            continue
        score = 0.56 * overlap + 0.44 - 1.6 * abs(gap) - 5.5 * horizontal_gap
        if score >= 0.42:
            candidates.append((score, headline["id"]))
    candidates.sort(reverse=True)
    if diagnostics is not None:
        diagnostics["candidate_scores"] = [{"headline_id": key, "score": round(score, 4)}
                                            for score, key in candidates]
    if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.11):
        if diagnostics is not None:
            diagnostics["parent_decision"] = "ambiguous_parent_candidates" if candidates else "no_eligible_parent"
            diagnostics["eligible_headlines"] = [candidate[1] for candidate in candidates]
        return None
    if diagnostics is not None:
        diagnostics["parent_decision"] = "parent_selected"
        diagnostics["selected_headline_id"] = candidates[0][1]
    return candidates[0][1]


def flag_non_editorial(regions, width, height, *, structure=False):
    # An oversized picture can be an editorial photo or a full-page ad.
    # Keep it in the page map and hold the overlaid text for inspection.
    pending = [
        block for block in regions if block["kind"] == "picture"
        and area(block["bbox"]) > width * height * 0.38
        and block["bbox"][2] - block["bbox"][0] > width * 0.75
    ]
    for block in regions:
        first_line = block.get("text", "").split("\n", 1)[0].strip().casefold()
        y0, y1 = block["bbox"][1], block["bbox"][3]
        boundary = y1 <= 0.15 * height or y0 >= 0.89 * height
        if first_line in {"advertisement", "advertorial", "ప్రకటన", "ప్రకటనలు", "paid advertisement"}:
            block["review_reason"] = "advertisement_label"
        elif structure and boundary and block["kind"] in {"page_header", "page_footer"}:
            block["review_reason"] = "publisher_metadata"
        elif not structure and boundary and (re.search(r"\b(?:published from|prabhanews\.com|circulation|volume\s*[:)])", first_line)
                or re.fullmatch(r"\d{1,2}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{4}(?:\s+\S+)?", first_line)
                or re.fullmatch(r"పత్రిక\s*కోసం(?:\s*[:.]*)", first_line)
                or "పత్రిక అందకపోతే" in first_line):
            block["review_reason"] = "publisher_metadata"
        elif not structure and block["bbox"][1] < height * 0.15 and re.sub(r"\s+", "", first_line) in {
            "ఆంధ్రప్రభ", "ఈనాడు", "సాక్షి", "ప్రజాశక్తి", "ఆంధ్రజ్యోతి", "andhraprabha"
        }:
            block["review_reason"] = "publisher_masthead"
        elif any(intersection(block["bbox"], picture["bbox"]) >= 0.75 * area(block["bbox"])
                 for picture in pending):
            block["review_reason"] = "large_graphic_may_be_promotional"


def eenadu_content_regions(regions, width, height):
    """Drop viewer chrome and detections that wrap a multi-column page."""
    toolbar = [
        region["bbox"] for region in regions
        if region["bbox"][1] >= 0.04 * height and region["bbox"][3] <= 0.085 * height
        and re.search(r"sunday\s+magazine|^\d{1,2}\s*:\s*[a-z]+(?:\s+[a-z]+){0,3}$",
                      region.get("text", ""), re.IGNORECASE)
    ]
    if toolbar:
        bottom = max(box[3] for box in toolbar) + 0.005 * height
        regions = [region for region in regions if region["bbox"][3] > bottom]

    for region in regions:
        left, top, right, _ = region["bbox"]
        if (region["kind"] in HEADINGS and top >= 0.55 * height and right - left <= 0.23 * width
                and re.fullmatch(r"marketing\s*/\s*sales|security\s+guards",
                                 region.get("text", ""), re.IGNORECASE)):
            region["review_reason"] = "advertisement_label"

    headings = [region["bbox"] for region in regions if region["kind"] in HEADINGS
                and re.search(r"[\u0c05-\u0c39].*[\u0c05-\u0c39]", region.get("text", ""))]
    regions = [region for region in regions if not (
        region["kind"] == "picture"
        and region["bbox"][2] - region["bbox"][0] >= 0.90 * width
        and region["bbox"][3] - region["bbox"][1] >= 0.80 * height
        and spans_editorial_layout(region["bbox"], headings, width, height))]
    pictures = [region["bbox"] for region in regions if region["kind"] == "picture"]
    paragraphs = [
        region["bbox"] for region in regions
        if region["kind"] == "text" and not region.get("review_reason")
        and len(TELUGU.findall(region.get("text", ""))) >= 35
        and (region.get("text_source") == "pdf" or (region.get("ocr_confidence") or 0) >= 65)
    ]
    return [region for region in regions if region["kind"] != "picture"
            or not is_illustrated_text_panel(region["bbox"], pictures, paragraphs, width, height)]


def is_illustrated_text_panel(box, pictures, paragraphs, width, height):
    """Detect a text panel mistakenly proposed as one picture."""
    span_x, span_y = box[2] - box[0], box[3] - box[1]
    if span_x < 0.12 * width or span_y < 0.18 * height:
        return False
    illustrations = [
        other for other in pictures
        if 0.016 * area(box) <= area(other) <= 0.30 * area(box)
        and intersection(box, other) >= 0.95 * area(other)
    ]
    if not any(intersection(first, second) <= 0.10 * min(area(first), area(second))
               for index, first in enumerate(illustrations) for second in illustrations[index + 1:]):
        return False
    distinct = []
    for text in paragraphs:
        if (intersection(box, text) < 0.90 * area(text)
                or any(intersection(text, photo) >= 0.35 * area(text) for photo in illustrations)):
            continue
        if not any(intersection(other, text) >= 0.50 * min(area(text), area(other)) for other in distinct):
            distinct.append(text)
    if len(distinct) < (6 if span_x >= 0.35 * width else 3):
        return False
    y_centers = [(text[1] + text[3]) / 2 for text in distinct]
    return max(y_centers) - min(y_centers) >= 0.35 * span_y


def spans_editorial_layout(box, headings, width, height):
    enclosed = [heading for heading in headings if intersection(box, heading) >= 0.90 * area(heading)]
    if len(enclosed) < 4:
        return False
    centers = [((left + right) / 2, (top + bottom) / 2) for left, top, right, bottom in enclosed]
    xs, ys = zip(*centers)
    return max(xs) - min(xs) >= 0.40 * width and max(ys) - min(ys) >= 0.23 * height


def headline_letters(text):
    return "".join(char for char in normalize("NFC", text).casefold()
                   if category(char)[0] in {"L", "M", "N"})


def stacked_headline_parts(banner, headings):
    """Match two separately detected lines to the same two-line headline."""
    lines = [headline_letters(line) for line in banner["text"].splitlines() if line.strip()]
    if len(lines) != 2 or any(len(line) < 6 for line in lines):
        return ()
    box = banner["bbox"]
    height = box[3] - box[1]
    width = box[2] - box[0]
    matches = [[], []]
    for item in headings:
        if item is banner or item.get("review_reason") or len(item["text"].splitlines()) != 1:
            continue
        part = item["bbox"]
        if (not 0.25 * height <= part[3] - part[1] <= 0.72 * height
                or part[2] - part[0] < 0.30 * width
                or intersection(box, part) < 0.80 * area(part)):
            continue
        midpoint = (part[1] + part[3]) / 2
        index = int(midpoint >= (box[1] + box[3]) / 2)
        text = headline_letters(item["text"])
        if len(TELUGU.findall(text)) >= 4 and SequenceMatcher(
                None, lines[index], text, autojunk=False).ratio() >= 0.82:
            matches[index].append(item)
    if any(len(options) != 1 for options in matches):
        return ()
    first, second = (options[0] for options in matches)
    if first["bbox"][3] - second["bbox"][1] > 0.15 * height:
        return ()
    return first, second


def prefer_banner(banner, pieces):
    # Keep the complete headline's geometry and the cleaner text from the line crops.
    banner["text"] = " ".join(" ".join(piece["text"].split()) for piece in pieces)
    banner["headline_part_ids"] = [piece["id"] for piece in pieces]
    ocr = [piece for piece in pieces if piece.get("text_source") != "pdf"]
    banner["text_source"] = "tesseract" if ocr else "pdf"
    banner["ocr_confidence"] = min((piece.get("ocr_confidence") or 0 for piece in ocr), default=None)
    for piece in pieces:
        piece["review_reason"] = "duplicate_detection"


def prepare_eenadu_story_regions(regions, width, height):
    """Group separately detected headline pieces before assigning article bodies."""
    headings = [r for r in regions if r["kind"] in HEADINGS and r.get("text")
                and not r.get("review_reason")]
    for heading in headings:
        first = heading["text"].splitlines()[0]
        if len(first) <= 85 and re.search(r"న్యూస్[\s\u200c]*ట[ుూ][డద][ేె]|^ఈనాడు\s*[-–]", first):
            heading["kind"] = "text"
    headings = [r for r in headings if r["kind"] in HEADINGS]
    for banner in sorted(headings, key=lambda r: area(r["bbox"]), reverse=True):
        if not banner.get("review_reason") and (pieces := stacked_headline_parts(banner, headings)):
            prefer_banner(banner, pieces)
    for banner in sorted(headings, key=lambda r: r["bbox"][2] - r["bbox"][0], reverse=True):
        if banner.get("review_reason") or banner.get("headline_part_ids"):
            continue
        x0, y0, x1, y1 = banner["bbox"]
        span = x1 - x0
        if span < 0.30 * width or y1 - y0 < 0.012 * height:
            continue
        pieces = [
            item for item in headings if item is not banner and not item.get("review_reason")
            and len(TELUGU.findall(item["text"])) >= 4
            and intersection(banner["bbox"], item["bbox"]) >= 0.80 * area(item["bbox"])
            and item["bbox"][2] - item["bbox"][0] <= 0.72 * span
        ]
        pieces.sort(key=lambda r: r["bbox"][0])
        if len(pieces) != 2:
            continue
        left, right = (piece["bbox"] for piece in pieces)
        if (left[2] > right[0] + 0.015 * width
                or right[2] - left[0] < 0.80 * span
                or right[0] - left[2] > 0.12 * span):
            continue
        prefer_banner(banner, pieces)

    captions = [r for r in regions if r["kind"] == "caption"]
    for region in regions:
        if region["kind"] in {"text", "list_item"} and any(
                intersection(region["bbox"], cap["bbox"]) >= 0.90 * max(area(region["bbox"]), area(cap["bbox"]))
                for cap in captions):
            region["review_reason"] = "duplicate_detection"


def find_banner_bottom(banner, body, grayscale):
    """Use a blank gutter below multiple columns or a visibly ruled single column."""
    height, width = grayscale.shape
    x0, _, x1, bottom = banner["bbox"]
    gutter_rows = math.ceil(height * 0.0025)
    wide = x1 - x0 >= 0.30 * width
    if wide:
        start = bottom + round(height * 0.085)
        stop = min(height, bottom + round(height * 0.36))
    else:
        first = next((r["bbox"] for r in body
                      if 0 <= r["bbox"][1] - bottom <= 0.018 * height
                      and r["bbox"][3] - r["bbox"][1] >= 0.035 * height
                      and r["bbox"][0] <= x0 < x1 <= r["bbox"][2]), None)
        if first is None:
            return None
        x0, _, x1, end = first
        start = end - round(height * 0.002)
        stop = min(height, end + round(height * 0.016))
    if stop - start < gutter_rows:
        return None
    inset = round((x1 - x0) * 0.02)
    white_rows = ((grayscale[start:stop, x0 + inset:x1 - inset] >= 244).mean(axis=1) >= 0.975)
    borders = np.flatnonzero(np.diff(np.r_[False, white_rows, False]))
    for first, last in zip(borders[::2], borders[1::2]):
        if last - first < gutter_rows:
            continue
        cut = int(start + (first + last) // 2)
        if not wide:
            edge = start + first
            preceding = grayscale[edge - math.ceil(height * 0.006):edge, x0 + inset:x1 - inset]
            if np.count_nonzero((preceding.mean(axis=1) <= 225) & (preceding.std(axis=1) <= 28)) >= 2:
                return cut
            continue
        lanes = []
        for block in body:
            left, top, right, end = block["bbox"]
            if (bottom <= top < cut and cut - 0.032 * height <= end <= cut + 0.003 * height
                    and max(0, min(x1, right) - max(x0, left)) >= 0.75 * (right - left)):
                lanes.append((left, right))
        if lanes and min(right for _, right in lanes) < max(left for left, _ in lanes):
            return cut
    return None


def starts_new_column_story(candidate, previous, body, height):
    """Use a fresh dateline after a closed paragraph to confirm a new story."""
    left, top, right, bottom = candidate["bbox"]
    previous_box = previous["bbox"]
    # A full-width banner can own several columns. This rule is for a single column.
    if previous.get("story_bottom") is not None:
        return False

    opening = []
    preceding = []
    for block in body:
        if block["kind"] != "text" or not (dateline := EENADU_BODY_DATELINE.match(block["text"])):
            continue
        x0, y0, x1, y1 = block["bbox"]
        if min(x1, right) - max(x0, left) < 0.90 * (right - left):
            continue
        if 0 <= y0 - bottom <= 0.012 * height:
            opening.append((block["bbox"], dateline[1]))
        if (0 <= y0 - previous_box[3] <= 0.020 * height
                and 0 <= top - y1 <= 0.012 * height
                and min(x1, previous_box[2]) - max(x0, previous_box[0])
                    >= 0.90 * (previous_box[2] - previous_box[0])
                and block["text"].rstrip().endswith((".", "।", "!", "?"))):
            preceding.append((block["bbox"], dateline[1]))

    for new_box, new_place in opening:
        for old_box, old_place in preceding:
            # The two body boxes should span essentially the same column.
            shared = min(new_box[2], old_box[2]) - max(new_box[0], old_box[0])
            if (shared >= 0.90 * max(new_box[2] - new_box[0], old_box[2] - old_box[0])
                    and " ".join(new_place.split()) != " ".join(old_place.split())):
                return True
    return False


def prepare_andhra_headings(regions):
    """Distinguish datelines and duplicated summary boxes from article titles."""
    readable = [r for r in regions if r.get("text", "").strip() and not r.get("review_reason")]
    text_boxes = {(tuple(r["bbox"]), r["text"]): r for r in readable if r["kind"] == "text"}
    summaries = set()
    for heading in readable:
        if heading["kind"] not in HEADINGS or heading.get("review_reason"):
            continue
        text = heading["text"].strip()
        match = ANDHRA_BYLINE.match(text)
        twin = text_boxes.get((tuple(heading["bbox"]), heading["text"]))
        if match and not text[match.end():].strip(" :.,-"):
            if twin:
                heading["review_reason"] = "duplicate_detection"
            else:
                heading["kind"] = "text"
        elif twin and 3 <= len(text.splitlines()) <= 7:
            if remove_nested_andhra_poll_summary(heading, twin, readable):
                summaries.add(twin["id"])
    return summaries


def remove_nested_andhra_poll_summary(heading, twin, regions):
    box = heading["bbox"]
    raw_lines = twin["text"].splitlines()
    if (len(twin["text"]) > 280 or not any(ch.isdigit() for ch in twin["text"])
            or sum(bool(re.search(r"పోలింగ్|సర్పంచ|ఎన్నిక", line)) for line in raw_lines) < 2):
        return False
    lines = [(headline_letters(line), "".join(ch for ch in line if ch.isdigit()))
             for line in raw_lines]
    nested = []
    for part in regions:
        if (part is heading or part is twin or part.get("review_reason")
                or part["kind"] not in HEADINGS | {"text", "list_item"}):
            continue
        b = part["bbox"]
        if area(b) >= 0.75 * area(box) or intersection(box, b) < 0.92 * area(b):
            continue
        pieces = [(headline_letters(line), "".join(ch for ch in line if ch.isdigit()))
                  for line in part["text"].splitlines()
                  if len(TELUGU.findall(line)) >= 3 or any(ch.isdigit() for ch in line)]
        matches = [max((SequenceMatcher(None, piece, line, autojunk=False).ratio()
                        for line, numbers in lines if digits == numbers), default=0)
                   for piece, digits in pieces]
        if pieces and (min(matches) >= 0.7 or len(pieces) == 1 and max(matches) >= 0.55):
            nested.append(part)
    if len({r["bbox"][1] for r in nested}) < 2:
        return False
    heading["review_reason"] = "duplicate_detection"
    for part in nested:
        part["review_reason"] = "duplicate_detection"
    return True


def andhra_body_after_photo(heading, body, pictures, headlines, height):
    """Find a local story opening across its own intervening photo."""
    left, top, right, bottom = heading["bbox"]
    opening = []
    for region in body:
        first = region["text"].splitlines()[0]
        dateline = ANDHRA_BYLINE.match(first)
        if not dateline:
            continue
        place = dateline[1].strip(" ,.-").split(maxsplit=1)
        if not place:
            continue
        locality = headline_letters(place[0])
        x0, y0, x1, _ = region["bbox"]
        shared = min(x1, right) - max(x0, left)
        title_key = headline_letters(heading["text"])
        lines = region["text"].splitlines()
        opening_key = headline_letters(" ".join(lines[:3]))
        # Require a substantial body when matching by topic instead of locality.
        terms = {headline_letters(word) for word in heading["text"].split()}
        topic_match = len(lines) >= 8 and sum(
            len(term) >= 7 and term in opening_key for term in terms
        ) >= 2
        if (not ((len(locality) >= 4 and title_key.startswith(locality)) or topic_match)
                or not 0.14 * height < y0 - bottom <= 0.23 * height
                or shared < 0.78 * max(x1 - x0, right - left)):
            continue
        if not any(0 <= photo["bbox"][1] - bottom <= 0.018 * height
                   and 0 <= y0 - photo["bbox"][3] <= 0.025 * height
                   and horizontal_overlap(photo["bbox"], (left, top, right, bottom)) >= 0.90
                   and photo["bbox"][2] - photo["bbox"][0] >= 0.85 * (x1 - x0)
                   for photo in pictures):
            continue
        if any(other is not heading and bottom <= other["bbox"][1] < y0
               and other["bbox"][3] <= y0
               and intersection(other["bbox"], (x0, bottom, x1, y0)) >= 0.85 * area(other["bbox"])
               for other in headlines):
            continue
        opening.append(region)
    return len(opening) == 1


def drop_andhra_dateline_duplicates(regions):
    """Keep the dateline inside its paragraph when OCR also boxes it separately."""
    text = [r for r in regions if r["kind"] == "text"
            and r.get("text", "").strip() and not r.get("review_reason")]
    for paragraph in text:
        lines = paragraph["text"].splitlines()
        if len(lines) < 3 or "ఆంధ్రప్రభ" not in " ".join(lines[:2]):
            continue
        opening = lines[0].translate({0x200C: None, 0x200D: None}).strip()
        day = re.search(r"\b\d{1,2}$", opening)
        if not day:
            continue
        box = paragraph["bbox"]
        for region in text:
            line = region["text"].translate({0x200C: None, 0x200D: None}).strip()
            line_box = region["bbox"]
            if ("\n" in line or len(line) < 12 or re.findall(r"\d+", line) != [day[0]]
                    or abs(line_box[1] - box[1]) > 0.25 * (line_box[3] - line_box[1])
                    or area(line_box) > 0.25 * area(box)
                    or intersection(line_box, box) < 0.90 * area(line_box)):
                continue
            if SequenceMatcher(None, line, opening, autojunk=False).ratio() >= 0.82:
                region["review_reason"] = "duplicate_detection"


def attach_andhra_summary_column(headlines, body, width, height):
    """Follow an adjacent summary list into its aligned body column."""
    titles = {h["article_id"]: h for h in headlines}
    owned = {}
    for block in body:
        owned.setdefault(block.get("article_id"), []).append(block)

    summary_ids = set()
    reassigned = set()
    for title in headlines:
        article_id = title["article_id"]
        left, top, right, bottom = title["bbox"]
        paragraphs = [r for r in owned.get(article_id, ()) if r["kind"] == "text"]
        if len(paragraphs) < 2 or not any(
                0 <= r["bbox"][1] - bottom <= 0.016 * height
                and "ఆంధ్రప్రభ" in " ".join(r["text"].splitlines()[:2]) for r in paragraphs):
            continue
        body_bottom = max(r["bbox"][3] for r in paragraphs)
        nearby_lists = [r for r in body if r["kind"] == "list_item" and r["id"] not in reassigned
                        and 0 <= r["bbox"][0] - right <= 0.035 * width
                        and top - 0.004 * height <= r["bbox"][1]
                        and r["bbox"][3] <= bottom + 0.025 * height]
        if len(nearby_lists) < 2:
            continue
        nearby_lists.sort(key=lambda r: r["bbox"][1])
        owners = {r.get("article_id") for r in nearby_lists}
        if len(owners) != 1:
            continue
        older_id = next(iter(owners))
        older = titles.get(older_id)
        if (not older or older["bbox"][3] >= top or older["bbox"][0] > left + 0.02 * width
                or older["bbox"][2] <= right
                or abs(nearby_lists[0]["bbox"][1] - top) > 0.012 * height
                or any(not 0 <= b["bbox"][1] - a["bbox"][3] <= 0.009 * height
                       for a, b in zip(nearby_lists, nearby_lists[1:]))):
            continue

        last = nearby_lists[-1]["bbox"]
        older_text = [r for r in owned[older_id] if r["kind"] == "text"]
        continuation = [
            r for r in older_text
            if r["id"] not in reassigned
            and 0 <= r["bbox"][1] - last[3] <= 0.012 * height
            and abs(r["bbox"][3] - body_bottom) <= 0.012 * height
            and all(horizontal_overlap(r["bbox"], item["bbox"]) >= 0.80 for item in nearby_lists)
            and "ఆంధ్రప్రభ" not in " ".join(r["text"].splitlines()[:2])
        ]
        if len(continuation) != 1:
            continue
        column = continuation[0]["bbox"]
        if not any(0 <= top - r["bbox"][3] <= 0.018 * height
                   and horizontal_overlap(r["bbox"], column) >= 0.85 for r in older_text):
            continue
        if not any(0 <= column[0] - r["bbox"][2] <= 0.035 * width
                   and abs(column[3] - r["bbox"][3]) <= 0.012 * height
                   and not r["text"].rstrip().endswith((".", "।", "!", "?"))
                   for r in paragraphs):
            continue
        if any(h is not title and top <= h["bbox"][1] < column[3]
               and horizontal_overlap(h["bbox"], column) >= 0.55 for h in headlines):
            continue
        for block in (*nearby_lists, continuation[0]):
            block["article_id"] = article_id
            reassigned.add(block["id"])
        summary_ids.update(r["id"] for r in nearby_lists)
    return summary_ids


def andhra_duplicate_byline_boxes(regions):
    """Suppress a short byline repeated at the start of a larger paragraph."""
    paragraphs = [r for r in regions if not r.get("review_reason") and r["kind"] == "text"
                  and len(r.get("text", "").splitlines()) >= 3]
    for short in regions:
        line = short.get("text", "").strip()
        if (short["kind"] not in HEADINGS | {"text"} or short.get("review_reason")
                or "\n" in line or not ANDHRA_BYLINE.match(line)):
            continue
        box = short["bbox"]
        digits = re.findall(r"\d+", line)
        if not digits:
            continue
        for full in paragraphs:
            larger = full["bbox"]
            first = full["text"].splitlines()[0]
            if (abs(box[1] - larger[1]) <= 0.25 * (box[3] - box[1])
                    and area(box) <= 0.25 * area(larger)
                    and intersection(box, larger) >= 0.85 * area(box)
                    and re.findall(r"\d+", first) == digits
                    and ANDHRA_BYLINE.match(first)
                    and SequenceMatcher(None, headline_letters(line), headline_letters(first),
                                        autojunk=False).ratio() >= 0.84):
                short["review_reason"] = "duplicate_detection"
                break


def recover_andhra_continuations(headlines, body, pictures, width, height):
    """Reconnect text whose column aligns with a neighboring story block."""
    paragraphs = [r for r in body if r["kind"] == "text" and len(r["text"].splitlines()) >= 3]
    titles = {r["article_id"]: r for r in headlines}
    proposals = []
    for block in paragraphs:
        if ANDHRA_BYLINE.match(block["text"]):
            continue
        left, top, right, bottom = block["bbox"]
        current = block.get("article_id")
        peers = [r for r in paragraphs if r is not block and r.get("article_id") in titles
                 and r["article_id"] != current
                 and 0 <= left - r["bbox"][2] <= 0.022 * width
                 and abs(bottom - r["bbox"][3]) <= 0.009 * height
                 and not r["text"].rstrip().endswith((".", "!", "?"))]
        owners = set()
        for peer in peers:
            owner = peer["article_id"]
            title = titles[owner]["bbox"]
            if current is None:
                bridge = any(
                    photo.get("article_id") in {None, owner}
                    and 0 <= photo["bbox"][0] - title[2] <= 0.035 * width
                    and abs(photo["bbox"][1] - title[1]) <= 0.016 * height
                    and 0 <= top - photo["bbox"][3] <= 0.025 * height
                    and horizontal_overlap(photo["bbox"], block["bbox"]) >= 0.90
                    and abs(photo["bbox"][0] - left) <= 0.02 * width
                    for photo in pictures
                )
            else:
                prior = titles[current]["bbox"]
                bridge = (
                    0 <= title[1] - top <= 0.007 * height
                    and right <= prior[2] + 0.035 * width
                    and abs(title[0] - prior[0]) <= 0.04 * width
                    and any(r.get("article_id") == current
                            and 0 < top - r["bbox"][3] <= 0.012 * height
                            and horizontal_overlap(r["bbox"], block["bbox"]) >= 0.90
                            and r["text"].rstrip().endswith(".") for r in paragraphs)
                )
            if bridge and not any(
                    h["article_id"] not in {owner, current}
                    and title[1] <= h["bbox"][1] < bottom
                    and horizontal_overlap(h["bbox"], block["bbox"]) >= 0.65
                    for h in headlines):
                owners.add(owner)
        if len(owners) == 1:
            proposals.append((block, owners.pop()))
    repaired = set()
    for block, owner in proposals:
        if block.get("article_id"):
            repaired.add(owner)
        block["article_id"] = owner
    return repaired


def merge_andhra_bullet_column(headlines, body, regions, width, height):
    """Keep a right-hand stack of election bullets with the adjoining story."""
    summaries = set()
    for title in headlines:
        left, top, right, bottom = title["bbox"]
        owner = title.get("article_id")
        if not owner or title["kind"] not in HEADINGS or not re.search(r"ఎన్నిక|పోలింగ్", title["text"]):
            continue
        opening = [r for r in body if r.get("article_id") == owner and r["kind"] == "text"
                   and ANDHRA_BYLINE.match(r["text"])
                   and 0 <= r["bbox"][1] - bottom <= 0.014 * height]
        if not opening:
            continue
        for bullet in headlines:
            bl, bt, br, bb = bullet["bbox"]
            if (not bullet.get("article_id") or bullet["kind"] not in HEADINGS
                    or not 0 <= bl - right <= 0.022 * width or abs(bt - top) > 0.008 * height
                    or not re.search(r"ఎన్నిక|పోలింగ్|కౌంటింగ్", bullet["text"])):
                continue
            twin = next((r for r in regions if r["kind"] == "list_item"
                         and r["bbox"] == bullet["bbox"] and r.get("text") == bullet["text"]
                         and not r.get("review_reason")), None)
            if twin is None:
                continue
            follow = [h for h in headlines if h is not bullet and h.get("article_id")
                      and h["kind"] in HEADINGS and abs(h["bbox"][0] - bl) <= 0.01 * width
                      and 0 <= h["bbox"][1] - bb <= 0.014 * height
                      and h["text"].lstrip().startswith(("©", "•", "●"))]
            if len(follow) != 1:
                continue
            second = follow[0]
            column = [r for r in body if r.get("article_id") == second["article_id"] and r["kind"] == "text"
                      and 0 <= r["bbox"][1] - second["bbox"][3] <= 0.014 * height
                      and abs(r["bbox"][0] - bl) <= 0.01 * width and not ANDHRA_BYLINE.match(r["text"])]
            if len(column) != 1 or not any(
                    r.get("article_id") == owner and r["kind"] == "text"
                    and 0 <= bl - r["bbox"][2] <= 0.022 * width
                    and abs(r["bbox"][3] - column[0]["bbox"][3]) <= 0.008 * height
                    and not r["text"].rstrip().endswith((".", "!", "?")) for r in body):
                continue
            source_owners = {bullet["article_id"], second["article_id"]}
            blocks = [r for r in regions if r.get("article_id") in source_owners]
            if any(r["kind"] in {"picture", "caption", "table"} for r in blocks):
                continue
            for r in blocks:
                r["article_id"] = owner
            bullet["review_reason"] = "duplicate_detection"
            bullet.pop("article_id")
            twin["article_id"] = second["article_id"] = owner
            second["kind"] = "list_item"
            summaries.update((twin["id"], second["id"]))
            break
    return summaries


def order_andhra_photo_opening(blocks, photos, heading, height):
    """Put a bylined opening beside a photo before its full-width continuation."""
    start = []
    start_overlap = -0.002 * height if heading.get("headline_part_ids") else 0
    for block in blocks:
        text = block["text"]
        left, top, right, bottom = block["bbox"]
        if block["kind"] != "text" or not (
                heading.get("headline_part_ids") or ANDHRA_BYLINE.match(" ".join(text.splitlines()[:2]))):
            continue
        if not -0.004 * height <= top - heading["bbox"][3] <= 0.018 * height:
            continue
        for photo in photos:
            px, py, pr, pb = photo["bbox"]
            if (abs(py - top) > 0.015 * height or not 0 <= left - pr <= 0.012 * height
                    or pb < top + 0.6 * (bottom - top)):
                continue
            if any(other["kind"] == "text" and other is not block
                   and start_overlap <= other["bbox"][1] - bottom <= 0.008 * height
                   and other["bbox"][0] <= px + 0.005 * height
                   and other["bbox"][2] >= right - 0.005 * height
                   and not ANDHRA_BYLINE.match(other["text"]) for other in blocks):
                start.append(block)
                break
    if len(start) == 1:
        blocks.remove(start[0])
        first_body = next((i for i, block in enumerate(blocks) if block["kind"] == "text"), len(blocks))
        blocks.insert(first_body, start[0])


def andhra_photo_summary_stories(regions, height):
    """Recover a headline separated from its bylined body by a photo and bullets."""
    readable = [r for r in regions if not r.get("review_reason")]
    headings = [r for r in readable if r["kind"] in HEADINGS and r.get("text")]
    photos = [r for r in readable if r["kind"] == "picture"]
    bullets = [r for r in readable if r["kind"] == "list_item" and r.get("text")]
    captions = [r for r in readable if r["kind"] == "caption" and r.get("text")]
    paragraphs = [r for r in readable if r["kind"] == "text"
                  and len(r.get("text", "").splitlines()) >= 5
                  and "ఆంధ్రప్రభ" in r["text"].splitlines()[0]]

    def same_column(a, b):
        left, _, right, _ = a["bbox"]
        x0, _, x1, _ = b["bbox"]
        return min(right, x1) - max(left, x0) >= 0.86 * max(right - left, x1 - x0)

    matches = {}
    for heading in headings:
        _, _, _, bottom = heading["bbox"]
        terms = {headline_letters(word) for word in heading["text"].split()}
        terms = {term for term in terms if len(term) >= 6}
        if not terms:
            continue
        for photo in photos:
            _, photo_top, _, photo_bottom = photo["bbox"]
            if (not 0 <= photo_top - bottom <= 0.012 * height
                    or photo_bottom - photo_top < 0.06 * height
                    or not same_column(heading, photo)):
                continue
            caption = [r for r in captions if 0 <= r["bbox"][1] - photo_bottom <= 0.009 * height
                       and horizontal_overlap(r["bbox"], photo["bbox"]) >= 0.95]
            if len(caption) != 1:
                continue
            for body in paragraphs:
                body_top = body["bbox"][1]
                opening = headline_letters(" ".join(body["text"].splitlines()[:3]))
                if (not 0.14 * height < body_top - bottom <= 0.26 * height
                        or not 0 < body_top - photo_bottom <= 0.11 * height
                        or not same_column(heading, body)
                        or not any(term in opening for term in terms)):
                    continue
                summary = [r for r in bullets if caption[0]["bbox"][3] <= r["bbox"][1]
                           and r["bbox"][3] <= body_top
                           and horizontal_overlap(r["bbox"], body["bbox"]) >= 0.95]
                if len(summary) < 2:
                    continue
                copies = [r for r in headings if r["bbox"] in [item["bbox"] for item in summary]
                          and any(r["text"] == item["text"] for item in summary)]
                if not copies or any(
                        other not in copies and bottom <= other["bbox"][1] < body_top
                        and horizontal_overlap(other["bbox"], body["bbox"]) >= 0.80
                        for other in headings):
                    continue
                matches.setdefault(heading["id"], []).append((photo, caption[0], summary, body, copies))

    stories = {}
    for heading_id, candidates in matches.items():
        if len(candidates) != 1:
            continue
        photo, caption, summary, body, copies = candidates[0]
        if sum(candidate[3] is body for group in matches.values() for candidate in group) != 1:
            continue
        heading = next(region for region in headings if region["id"] == heading_id)
        for region in readable:
            if ((region["kind"] in {"picture", "text"} and region["bbox"] == heading["bbox"]
                 and (region["kind"] == "picture" or region.get("text") == heading["text"]))
                    or (region["kind"] == "text" and region["bbox"] == caption["bbox"]
                        and region.get("text") == caption["text"])
                    or region in copies):
                region["review_reason"] = "duplicate_detection"
        stories[heading_id] = (photo, caption, summary, body)
    return stories


def flag_andhra_public_notice(regions, width, height):
    """Find a bordered public-awareness notice using its issuer and call to action."""
    available = [r for r in regions if not r.get("review_reason")]
    sponsors = [r for r in available if r["bbox"][3] >= 0.90 * height
                and "reserve bank of india" in " ".join(r.get("text", "").casefold().split())
                and "rbi.org.in" in r["text"].casefold()]
    for photo in available:
        if photo["kind"] != "picture" or area(photo["bbox"]) < 0.07 * width * height:
            continue
        x0, y0, x1, y1 = photo["bbox"]
        if not any(y1 <= issuer["bbox"][1] <= y1 + 0.19 * height
                   and x0 <= issuer["bbox"][0] and issuer["bbox"][2] <= x1
                   for issuer in sponsors):
            continue
        panel = [x0, y0, x1, height]
        members = [r for r in available if intersection(r["bbox"], panel) >= 0.95 * area(r["bbox"])]
        text = " ".join(r.get("text", "").casefold() for r in members)
        if not ("sachet.rbi.org.in" in text and ("loan-waiver" in text or "రుణ మాఫీ" in text)):
            continue
        # A newspaper article about the issuer can quote the same link. A bylined
        # paragraph inside the proposed panel is evidence against suppression.
        if any(re.match(r"^[^\n:]{3,45},\s*ఆంధ్రప్రభ\s*:", r.get("text", ""))
               or ANDHRA_BYLINE.match(r.get("text", "")) for r in members):
            continue
        for region in members:
            region["review_reason"] = "advertisement_label"


def andhra_stacked_parts(banner, headings):
    """Allow one OCR-damaged line when a second line and geometry agree."""
    lines = banner["text"].splitlines()
    if len(lines) != 2:
        return ()
    box = banner["bbox"]
    parts = []
    verified_line = False
    for index, line in enumerate(lines):
        key = headline_letters(line)
        candidates = []
        for item in headings:
            b = item["bbox"]
            if (item is banner or item.get("review_reason") or len(item["text"].splitlines()) != 1
                    or not 0.23 * (box[3] - box[1]) <= b[3] - b[1] <= 0.72 * (box[3] - box[1])
                    or b[2] - b[0] < 0.30 * (box[2] - box[0])
                    or intersection(box, b) < 0.88 * area(b)
                    or int((b[1] + b[3]) >= (box[1] + box[3])) != index):
                continue
            other = headline_letters(item["text"])
            similarity = SequenceMatcher(None, key, other, autojunk=False).ratio()
            numbers = re.findall(r"\d+", key)
            if similarity >= 0.82 or (numbers and numbers == re.findall(r"\d+", other)
                                       and len(os.path.commonprefix((key, other))) >= 6
                                       and similarity >= 0.50):
                candidates.append((item, similarity >= 0.90))
        if len(candidates) != 1:
            return ()
        item, exact = candidates[0]
        parts.append(item)
        verified_line |= exact
    return tuple(parts) if verified_line else ()


def andhra_sports_subsections(headlines, body, width, height):
    """Fold a narrow cricket subsection into a nearby wider match report."""
    parents = []
    for section in headlines:
        left, top, right, bottom = section["bbox"]
        opening = [r for r in body if r.get("article_id") == section["article_id"] and r["kind"] == "text"
                   and 0 <= r["bbox"][1] - bottom <= 0.012 * height
                   and "టాస్" in headline_letters(r["text"].splitlines()[0])
                   and "ఆంధ్రప్రభ" not in " ".join(r["text"].splitlines()[:2])]
        if len(opening) != 1:
            continue
        opening_terms = {headline_letters(w)[:9] for w in opening[0]["text"].split()
                         if len(headline_letters(w)) >= 9}
        candidates = []
        for older in headlines:
            x0, _, x1, y1 = older["bbox"]
            if (older is section or not x0 <= left <= right <= x1
                    or right - left > 0.33 * (x1 - x0) or not 0 < top - y1 <= 0.28 * height):
                continue
            for previous in body:
                p = previous["bbox"]
                text = previous["text"]
                if (previous.get("article_id") == older["article_id"] and previous["kind"] == "text"
                        and 0 <= top - p[3] <= 0.012 * height
                        and min(right, p[2]) - max(left, p[0]) >= 0.90 * (right - left)
                        and any(t in headline_letters(text) for t in opening_terms)
                        and re.search(r"బౌలింగ్|బ్యాటింగ్|వికెట్", text)
                        and re.search(r"బౌలింగ్|బ్యాటింగ్|వికెట్", opening[0]["text"])):
                    candidates.append(older)
                    break
        if len(candidates) == 1:
            parents.append((section["article_id"], candidates[0]["article_id"], section))
    return parents


def clean_andhra_region_overlaps(regions, width, height, page_number):
    """Resolve competing detector boxes while retaining their source provenance."""
    active = [r for r in regions if not r.get("review_reason")]
    readable = [r for r in active if r.get("text")]
    paragraphs = [r for r in readable if r["kind"] == "text" and len(r["text"].splitlines()) >= 4]
    pictures = [r for r in active if r["kind"] == "picture"]
    for region in readable:
        text = region["text"]
        box = region["bbox"]
        if (region["kind"] in HEADINGS and len(text.splitlines()) <= 2
                and re.match(r"^(మాట్లాడుతున్న|సత్కరిస్తున్న|పరిశీలిస్తున్న|నివాళులర్పిస్తున్న)\s", text)
                and any(0 <= box[1] - photo["bbox"][3] <= 0.009 * height
                        and photo["bbox"][2] - photo["bbox"][0] >= 1.15 * (box[2] - box[0])
                        and horizontal_overlap(box, photo["bbox"]) >= 0.95 for photo in pictures)):
            region["detected_kind"] = region["kind"]
            region["kind"] = "caption"
    headings = [r for r in readable if r["kind"] in HEADINGS]
    by_signature = {}
    for region in readable:
        key = tuple(region["bbox"]), headline_letters(region["text"])
        by_signature.setdefault(key, []).append(region)

    for group in by_signature.values():
        title = next((r for r in group if r["kind"] in HEADINGS), None)
        caption = next((r for r in group if r["kind"] == "caption"), None)
        if not (title or caption):
            continue
        if title and caption:
            # The same region can be labeled as a photo caption and a true title.
            # Prefer the title only when a nearby bylined story confirms its topic.
            terms = {headline_letters(w) for w in title["text"].split()}
            terms = {t for t in terms if len(t) >= 5}
            for body in paragraphs:
                box = body["bbox"]
                opening = " ".join(body["text"].splitlines()[:3])
                if (0 <= box[1] - title["bbox"][3] <= 0.025 * height
                        and horizontal_overlap(box, title["bbox"]) >= 0.82
                        and "ఆంధ్రప్రభ" in opening
                        and sum(t in headline_letters(opening) for t in terms) >= 2):
                    caption["review_reason"] = "duplicate_detection"
                    caption = None
                    break
        paragraph = next((r for r in group if r in paragraphs), None)
        if caption and not title and paragraph:
            cap = caption["bbox"]
            if not any(abs(cap[1] - photo["bbox"][3]) <= 0.030 * height
                       and photo["bbox"][2] - photo["bbox"][0] >= 0.75 * (cap[2] - cap[0])
                       and horizontal_overlap(cap, photo["bbox"]) >= 0.85 for photo in pictures):
                caption["review_reason"] = "duplicate_detection"
                continue
        for region in group:
            if region["kind"] == "text":
                region["review_reason"] = "duplicate_detection"

    for banner in sorted(headings, key=lambda r: area(r["bbox"]), reverse=True):
        if banner.get("review_reason"):
            continue
        if pieces := stacked_headline_parts(banner, headings) or andhra_stacked_parts(banner, headings):
            prefer_banner(banner, pieces)

    for short in readable:
        if short["kind"] != "text" or short.get("review_reason"):
            continue
        key = headline_letters(short["text"])
        if len(key) < 14:
            continue
        for long in paragraphs:
            if (short is long or long.get("review_reason")
                    or area(short["bbox"]) >= 0.72 * area(long["bbox"])
                    or intersection(short["bbox"], long["bbox"]) < 0.84 * area(short["bbox"])):
                continue
            full = headline_letters(long["text"])
            same_opening = (abs(short["bbox"][1] - long["bbox"][1]) <= 0.006 * height
                            and "ఆంధ్రప్రభ" in short["text"]
                            and "ఆంధ్రప్రభ" in long["text"].splitlines()[0])
            containment = intersection(short["bbox"], long["bbox"]) / area(short["bbox"])
            near_text = SequenceMatcher(None, key, full[:len(key)], autojunk=False).ratio()
            if (containment >= 0.94 and (key in full or near_text >= 0.93)
                    or same_opening and near_text >= 0.80):
                short["review_reason"] = "duplicate_detection"
                break

    for photo in pictures:
        if photo.get("review_reason"):
            continue
        box = photo["bbox"]
        if any(intersection(box, h["bbox"]) >= 0.94 * max(area(box), area(h["bbox"]))
               and len(TELUGU.findall(h["text"])) >= 6 for h in headings):
            photo["detected_kind"] = "picture"
            photo["kind"] = "layout_container"
            photo["review_reason"] = "headline_picture_duplicate"
            continue
        if page_number != 1 or area(box) < 0.045 * width * height:
            continue
        children = [r for r in pictures if r is not photo and r["kind"] == "picture"
                    and not r.get("review_reason") and 0.18 * area(box) <= area(r["bbox"]) <= 0.80 * area(box)
                    and intersection(box, r["bbox"]) >= 0.90 * area(r["bbox"])]
        titles = [r for r in headings if not r.get("review_reason")
                  and intersection(box, r["bbox"]) >= 0.85 * area(r["bbox"])]
        if children and titles and any(
                all(intersection(h["bbox"], r["bbox"]) <= 0.15 * area(h["bbox"]) for r in children)
                for h in titles):
            photo["detected_kind"] = "picture"
            photo["kind"] = "layout_container"
            photo["review_reason"] = "composite_editorial_panel"


def join_andhra_side_continuations(headlines, body, pictures, width, height):
    """Join a photo-led right-column fragment to a uniquely supported left opening."""
    titles = {r["article_id"]: r for r in headlines}
    proposals = []
    for right in body:
        current = right.get("article_id")
        side = titles.get(current)
        if (not side or right["kind"] != "text" or right.get("review_reason")
                or len(right["text"].splitlines()) < 5
                or not re.search(r"ఆరోపించారు|పేర్కొన్నారు|తెలిపారు", right["text"].splitlines()[0])
                or "ఆంధ్రప్రభ" in " ".join(right["text"].splitlines()[:2])):
            continue
        x0, y0, x1, y1 = right["bbox"]
        if not any(0 <= y0 - p["bbox"][3] <= 0.032 * height
                   and 0 <= p["bbox"][1] - side["bbox"][3] <= 0.035 * height
                   and horizontal_overlap(p["bbox"], right["bbox"]) >= 0.90
                   and p["bbox"][2] - p["bbox"][0] >= 0.85 * (x1 - x0) for p in pictures):
            continue
        matches = []
        for left in body:
            owner = left.get("article_id")
            parent = titles.get(owner)
            if not parent or owner == current or left["kind"] != "text" or left.get("review_reason"):
                continue
            a, top, b, bottom = left["bbox"]
            head = parent["bbox"]
            sh = side["bbox"]
            if (0 <= x0 - b <= 0.020 * width and 0 <= sh[0] - head[2] <= 0.020 * width
                    and abs(sh[1] - head[1]) <= 0.016 * height and sh[2] - sh[0] <= 0.55 * (head[2] - head[0])
                    and min(b, head[2]) - max(a, head[0]) >= 0.85 * (b - a)
                    and head[3] <= top < y0 and abs(y1 - bottom) <= 0.012 * height
                    and "ఆంధ్రప్రభ" in " ".join(left["text"].splitlines()[:2])
                    and not left["text"].rstrip().endswith((".", "!", "?", "।"))):
                matches.append(parent)
        if len(matches) == 1:
            proposals.append((current, matches[0]["article_id"], side))
    return proposals


def write_article_content(article, text_blocks):
    article["block_ids"] = [region["id"] for region in text_blocks]
    article["sections"] = []
    section = {"subheading_region_id": None, "subheading": None, "body_region_ids": []}
    for region in text_blocks:
        if region["kind"] in HEADINGS:
            if section["subheading_region_id"] or section["body_region_ids"]:
                article["sections"].append(section)
            section = {"subheading_region_id": region["id"], "subheading": region["text"],
                       "body_region_ids": []}
        else:
            section["body_region_ids"].append(region["id"])
    if section["subheading_region_id"] or section["body_region_ids"]:
        article["sections"].append(section)
    article["text"] = "\n\n".join(region["text"] for region in text_blocks)
    article["continuation_pages"] = sorted({
        int(first or second) for first, second in CONTINUATION.findall(article["text"])
    })
    if article["continuation_pages"]:
        article["status"] = "continuation_unresolved"
    elif not any(region["kind"] in {"text", "list_item"} for region in text_blocks):
        article["status"] = "needs_review"


@_telemetry_instrument("mapping.article_candidates")
def article_candidates(regions, width, height, page_number, *, eenadu=False,
                       andhra_prabha=False, grayscale=None, trace=None,
                       continuity_image=None, panel_result=None, structure=False):
    source_regions = regions
    panel = None
    original_headings = {r["id"] for r in regions if r["kind"] in HEADINGS} if trace is not None else set()
    headline_decisions, ownership_attempts = {}, {}
    if andhra_prabha:
        flag_andhra_public_notice(regions, width, height)
        clean_andhra_region_overlaps(regions, width, height, page_number)
    # The detector can emit a caption and a headline for the same text box.
    # Keep the caption available for its photo and suppress the headline copy.
    captions = {
        (tuple(block["bbox"]), tuple(block["text"].split()))
        for block in regions
        if block["kind"] == "caption" and block.get("text", "").strip()
        and not block.get("review_reason")
    }
    for block in regions:
        if (block["kind"] in HEADINGS and not block.get("review_reason")
                and (tuple(block["bbox"]), tuple(block.get("text", "").split())) in captions):
            block["review_reason"] = "duplicate_detection"
    if eenadu:
        prepare_eenadu_story_regions(regions, width, height)
    summary_ids = set()
    photo_stories = {}
    if andhra_prabha:
        andhra_duplicate_byline_boxes(regions)
        summary_ids = prepare_andhra_headings(regions)
        drop_andhra_dateline_duplicates(regions)
        if continuity_image is not None:
            panel = infer_upper_panel(regions, continuity_image)
            if panel is not None:
                excluded = panel.region_ids
                regions = [r for r in regions if r["id"] not in excluded]
                result = panel.apply()
                if panel_result is not None:
                    panel_result.update(result)
        photo_stories = andhra_photo_summary_stories(regions, height)
    if structure:
        scale = prepare_regions(regions, width, height)
        nested_title_candidates([r for r in regions if r["kind"] in HEADINGS and not r.get("review_reason")])
    headline_candidates = [
        block for block in regions
        if block["kind"] in HEADINGS and not block.get("review_reason") and len(block.get("text", "")) >= 5
    ]
    body = [block for block in regions if block["kind"] in {"text", "list_item"}
            and block.get("text") and not block.get("review_reason")]
    pictures = [r for r in regions if r["kind"] == "picture" and not r.get("review_reason")]
    intro_parents = intro_subheadings(headline_candidates, body, scale) if structure else {}
    if trace is not None:
        eligible_ids = {r["id"] for r in headline_candidates}
        for region in regions:
            region_id = region["id"]
            if region_id not in original_headings or region_id in eligible_ids:
                continue
            if region.get("review_reason"):
                headline_decisions[region_id] = ("filtered_by_region_rule", region["review_reason"])
            elif region["kind"] not in HEADINGS:
                headline_decisions[region_id] = ("reclassified", region["kind"])
            else:
                headline_decisions[region_id] = ("headline_text_too_short", None)
    headlines = []
    seen_headings = []
    for candidate in headline_candidates:
        if candidate["id"] in intro_parents:
            if trace is not None:
                headline_decisions[candidate["id"]] = ("deferred_as_subheading", intro_parents[candidate["id"]])
            continue
        box = candidate["bbox"]
        # Tiled detection and whole-page detection can return the same headline.
        if any(intersection(box, previous["bbox"]) >= 0.80 * min(area(box), area(previous["bbox"]))
               and candidate["text"].split() == previous["text"].split() for previous in seen_headings):
            candidate["review_reason"] = "duplicate_detection"
            if trace is not None:
                headline_decisions[candidate["id"]] = ("duplicate_headline", "duplicate_detection")
            continue
        seen_headings.append(candidate)
        parent_id = proposed_parent(candidate, headlines, width, height)
        starts_new_story = False
        if candidate["kind"] == "section_header" and parent_id:
            previous = next(title for title in headlines if title["id"] == parent_id)
            close_subheading = (
                box[1] - previous["bbox"][3] < height * 0.105
                and box[3] - box[1] < (previous["bbox"][3] - previous["bbox"][1]) * 0.80
            )
            if close_subheading and candidate["id"] not in photo_stories:
                starts_new_story = eenadu and starts_new_column_story(candidate, previous, body, height)
                if not starts_new_story:
                    if trace is not None:
                        headline_decisions[candidate["id"]] = ("deferred_as_subheading", parent_id)
                    continue
        if eenadu and any(
                parent["bbox"][3] <= box[1] < parent["story_bottom"]
                and box[3] <= parent["story_bottom"]
                and intersection(box, (parent["bbox"][0], box[1], parent["bbox"][2], box[3])) >= 0.90 * area(box)
                and box[3] - box[1] <= 0.70 * (parent["bbox"][3] - parent["bbox"][1])
                and box[2] - box[0] <= 0.45 * (parent["bbox"][2] - parent["bbox"][0])
                for parent in headlines if parent.get("story_bottom") is not None):
            if trace is not None:
                headline_decisions[candidate["id"]] = ("inside_existing_story_boundary", None)
            continue
        has_nearby_body = any(
            horizontal_overlap(box, item["bbox"]) >= 0.32
            and -0.01 * height <= item["bbox"][1] - box[3] <= 0.14 * height
            for item in body
        )
        if candidate["id"] in photo_stories or has_nearby_body or (andhra_prabha and andhra_body_after_photo(
                candidate, body, pictures, headline_candidates, height)):
            if starts_new_story:
                previous["story_bottom"] = box[1]
            if eenadu and grayscale is not None:
                boundary = find_banner_bottom(candidate, body, grayscale)
                if boundary is not None:
                    candidate["story_bottom"] = boundary
            headlines.append(candidate)
            if trace is not None:
                reason = "photo_summary_story" if candidate["id"] in photo_stories else (
                    "nearby_body" if has_nearby_body else "body_after_photo"
                )
                headline_decisions[candidate["id"]] = ("selected", reason)
        elif trace is not None:
            headline_decisions[candidate["id"]] = ("no_supported_body", None)

    articles = []
    for headline in headlines:
        article = {"id": f"a-{headline['id']}", "page": page_number, "headline": headline["text"],
                   "headline_region_id": headline["id"], "block_ids": [], "photo_ids": [],
                   "continuation_pages": [], "status": "candidate"}
        articles.append(article)
        headline["article_id"] = article["id"]

    by_region = {headline["id"]: headline for headline in headlines} if structure else {}
    by_headline = {article["headline_region_id"]: article for article in articles}
    for heading_id, (photo, caption, summary, opening) in photo_stories.items():
        if heading_id in by_headline:
            article = by_headline[heading_id]
            for region in (photo, caption, opening, *summary):
                region["article_id"] = article["id"]
            article["photo_ids"].append(photo["id"])
            summary_ids.update(region["id"] for region in summary)
    for region in regions:
        if region["kind"] not in HEADINGS | {"text", "list_item", "picture"} or region.get("article_id") or region.get("review_reason"):
            continue
        if structure and region["kind"] == "picture":
            continue
        if structure and region["id"] in intro_parents:
            parent = intro_parents[region["id"]]
            if parent in by_headline:
                region["article_id"] = by_headline[parent]["id"]
                region["structure_evidence"] = {"headline_region_id": parent, "relationship": "intro_subheading"}
                summary_ids.add(region["id"])
            continue
        check_columns = structure and region["kind"] in {"text", "list_item"}
        diagnostics = {} if check_columns or trace is not None else None
        if trace is not None:
            ownership_attempts[region["id"]] = diagnostics
        parent = proposed_parent(region, headlines, width, height, diagnostics=diagnostics)
        if check_columns:
            eligible = (by_region[row["headline_id"]] for row in diagnostics["candidate_scores"])
            if crosses_article_columns(region["bbox"], eligible):
                region["review_reason"] = "body_spans_competing_headlines"
                diagnostics.pop("selected_headline_id", None)
                diagnostics["parent_decision"] = "body_spans_competing_headlines"
                continue
        if parent is None:
            continue
        article = by_headline[parent]
        region["article_id"] = article["id"]
        if region["kind"] == "picture":
            article["photo_ids"].append(region["id"])

    repaired = set()
    if andhra_prabha:
        summary_ids.update(attach_andhra_summary_column(headlines, body, width, height))
        repaired = recover_andhra_continuations(headlines, body, pictures, width, height)
        summary_ids.update(merge_andhra_bullet_column(headlines, body, regions, width, height))
        transfers = join_andhra_side_continuations(headlines, body, pictures, width, height)
        transfers.extend(andhra_sports_subsections(headlines, body, width, height))
        # Accept only unambiguous transfers and leave chains for review.
        prior_ids = {source for source, _, _ in transfers}
        for prior, owner, side in transfers:
            if owner in prior_ids or side.get("article_id") != prior:
                continue
            old_article = next(a for a in articles if a["id"] == prior)
            parent = next(a for a in articles if a["id"] == owner)
            parent["photo_ids"].extend(item for item in old_article["photo_ids"] if item not in parent["photo_ids"])
            for region in regions:
                if region.get("article_id") == prior:
                    region["article_id"] = owner
            side["kind"] = "section_header"
        articles = [a for a in articles if any(h.get("article_id") == a["id"]
                    and h["id"] == a["headline_region_id"] for h in headlines)]

    if structure:
        reconcile_body_crops(regions)
        associate_photos(regions, articles, headlines, scale)
    for photo in (region for region in regions if not structure and region["kind"] == "picture" and not region.get("review_reason")):
        if photo.get("article_id"):
            continue
        box = photo["bbox"]
        adjacent_articles = {
            region["article_id"] for region in body if region.get("article_id")
            and min(box[3], region["bbox"][3]) - max(box[1], region["bbox"][1])
                >= 0.45 * min(box[3] - box[1], region["bbox"][3] - region["bbox"][1])
            and max(0, max(box[0], region["bbox"][0]) - min(box[2], region["bbox"][2])) <= width * 0.020
        }
        if len(adjacent_articles) == 1:
            photo["article_id"] = adjacent_articles.pop()
            next(article for article in articles if article["id"] == photo["article_id"])["photo_ids"].append(photo["id"])

    for article in articles:
        text_blocks = [region for region in regions if region.get("article_id") == article["id"]
                       and region["id"] != article["headline_region_id"] and region.get("text")
                       and region["kind"] != "caption"]
        # Full-width subheadings divide the story into sections. Within each
        # section, group boxes into columns before sorting downward.
        main = next(item for item in headlines if item["id"] == article["headline_region_id"])
        left, _, right, _ = main["bbox"]
        span = right - left
        breaks = sorted(item["bbox"][1] for item in text_blocks
                        if item["kind"] in HEADINGS and item["bbox"][2] - item["bbox"][0] >= 0.75 * span)
        def section_key(item):
            top = item["bbox"][1]
            boundary = top in breaks
            return sum(line <= top for line in breaks), 0 if boundary else 1

        # Align blocks with the nearest overlapping column. A small left-edge
        # offset from OCR padding should not put lower paragraphs first.
        columns = []
        order = {}
        for item in sorted(text_blocks, key=lambda item: (section_key(item), item["bbox"][0], item["bbox"][1])):
            key = section_key(item)
            left_edge, _, right_edge, _ = item["bbox"]
            column = next((start for section, start, end in columns if section == key
                           and min(end, right_edge) - max(start, left_edge) > 0
                           and (abs(start - left_edge) <= width * 0.035
                                or (eenadu or article["id"] in repaired)
                                and min(end, right_edge) - max(start, left_edge)
                                >= 0.75 * min(end - start, right_edge - left_edge))), left_edge)
            if column == left_edge:
                columns.append((key, left_edge, right_edge))
            order[item["id"]] = (*key, column, item["bbox"][1])
        text_blocks.sort(key=lambda item: (0, item["bbox"][1]) if item["id"] in summary_ids
                         else (1, *order[item["id"]]))
        if andhra_prabha:
            photos = [r for r in pictures if r.get("article_id") == article["id"]]
            order_andhra_photo_opening(text_blocks, photos, main, height)
        write_article_content(article, text_blocks)

    if panel is not None:
        heading = panel.headline
        if heading["kind"] not in HEADINGS:
            heading["detected_kind"] = heading["kind"]
            heading["kind"] = "title"
        editorial = {"id": heading["article_id"], "page": page_number, "headline": heading["text"],
                     "headline_region_id": heading["id"], "photo_ids": [r["id"] for r in panel.pictures],
                     "status": "candidate"}
        write_article_content(editorial, panel.ordered)
        articles.append(editorial)
        articles.sort(key=lambda article: article["headline_region_id"])
        regions = [r for r in source_regions if "canonical_region_id" not in r]
        if trace is not None:
            headline_decisions[heading["id"]] = ("selected", "verified_upper_editorial_panel")
            for region in panel.ordered:
                if region["id"] in original_headings:
                    headline_decisions[region["id"]] = ("attached_to_panel", heading["id"])

    if continuity_image is not None:
        for article in articles:
            article["ordered_region_ids"] = list(article["block_ids"])

    if structure:
        link_unique_captions(regions, height)
    else:
        for photo in (region for region in regions if region["kind"] == "picture"):
            matching = [
                region for region in regions
                if region["kind"] == "caption" and region.get("text") and not region.get("photo_id")
                and not region.get("review_reason")
                and horizontal_overlap(region["bbox"], photo["bbox"]) >= 0.50
                and -0.006 * height <= region["bbox"][1] - photo["bbox"][3] <= 0.034 * height
                and (not region.get("article_id") or region.get("article_id") == photo.get("article_id"))
            ]
            if len(matching) == 1:
                caption = matching[0]
                photo["caption_id"] = caption["id"]
                caption["photo_id"] = photo["id"]
                if photo.get("article_id"):
                    caption["article_id"] = photo["article_id"]
    if trace is not None:
        headline_ids = {article["headline_region_id"] for article in articles}
        final_owners = {region["id"]: region.get("article_id") for region in regions}
        trace["ownership_decisions"] = [
            {"region_id": region_id, "final_article_id": final_owners.get(region_id), **attempt}
            for region_id, attempt in ownership_attempts.items()
        ]
        for region in regions:
            region_id = region["id"]
            if region_id in headline_decisions:
                decision, detail = headline_decisions[region_id]
                final_role = "standalone_candidate" if region_id in headline_ids else (
                    "attached_to_article" if region.get("article_id") else "unassigned"
                )
                trace["headline_decisions"].append({
                    "region_id": region_id, "page": page_number, "kind": region["kind"],
                    "bbox": list(region["bbox"]), "text": region.get("text", ""),
                    "decision": decision, "detail": detail, "final_role": final_role,
                    "article_id": region.get("article_id"),
                })
            if region.get("article_id") or region["kind"] not in STORY_BLOCKS:
                continue
            attempt = ownership_attempts.get(region_id, {})
            if region.get("review_reason"):
                reason = "region_review_rule"
            elif region_id in headline_decisions and headline_decisions[region_id][0] == "no_supported_body":
                reason = "headline_without_supported_body"
            elif "parent_decision" in attempt:
                reason = attempt["parent_decision"]
            elif region["kind"] == "caption":
                reason = "no_final_caption_owner"
            else:
                reason = "no_recorded_assignment_attempt"
            trace["unassigned_regions"].append({
                "region_id": region_id, "page": page_number, "kind": region["kind"],
                "reason": reason, "review_reason": region.get("review_reason"), **attempt,
            })
    return articles


@_telemetry_instrument("mapping.overlay")
def draw_overlay(image, regions, path):
    preview = image.copy()
    preview.thumbnail((1500, 1700))
    scale = preview.width / image.width
    drawing = ImageDraw.Draw(preview)
    for region in regions:
        box = [round(value * scale) for value in region["bbox"]]
        color = "#d02446" if region["kind"] in HEADINGS else "#117a49" if region["kind"] == "picture" else "#176ccc"
        drawing.rectangle(box, outline=color, width=2)
        drawing.text((box[0] + 2, box[1] + 2), region["id"], fill=color, stroke_width=1, stroke_fill="white")
    with atomic_file(path) as stream:
        preview.save(stream, format="PNG")


# The panel bounds and reading order were checked against the 27 November PDF.
# Coordinates use a 1026 x 1600 preview of PDF page 8.
ANANTHAPURAM_PAGE_8_SHA256 = "07a594c81ddcb38427a5f3379c493b462fb11ea5b291125f16874944150e1641"
ANANTHAPURAM_PAGE_8_STORIES = (
    (
        (270, 46, 1012, 400),
        (
            ("title", (275, 47, 688, 154), "ఎన్నికల నిర్వహణలో సరికొత్త సాంకేతికత"),
            ("picture", (698, 49, 1010, 232), None),
            ("section_header", (277, 172, 682, 192), "విజయవంతమైన కోనసీమ పోలీసుల ప్రయోగం"),
            ("list_item", (276, 196, 682, 234), None),
            ("text", (272, 239, 432, 363), None),
            ("section_header", (276, 364, 431, 383), "ప్రతి పది సెకన్లకు లైవ్ ట్రాకింగ్"),
            ("text", (271, 385, 433, 399), None),
            ("text", (446, 240, 606, 329), None),
            ("section_header", (447, 330, 604, 349), "అత్యవసర పరిస్థితుల్లో ఎస్‌ఓఎస్ అలర్ట్"),
            ("text", (444, 350, 606, 399), None),
            ("text", (624, 240, 792, 292), None),
            ("section_header", (635, 294, 786, 311), "పోలింగ్ కేంద్రాలపై సమగ్ర నిఘా"),
            ("text", (625, 313, 793, 397), None),
            ("section_header", (809, 233, 1008, 251), "ఎస్పీ చొరవతో వినూత్న ప్రయోగం"),
            ("text", (801, 252, 1009, 397), None),
        ),
    ),
    (
        (270, 409, 764, 727),
        (
            ("title", (380, 412, 758, 493), "స్వల్ప ఘటనలు మినహా.. తొలివిడత ప్రశాంతం"),
            ("list_item", (380, 494, 595, 549), None),
            ("picture", (270, 422, 375, 549), None),
            ("text", (270, 554, 429, 725), None),
            ("text", (434, 554, 594, 600), None),
            ("section_header", (448, 604, 581, 623), "18 జిల్లాల్లో 44 ఘటనలు"),
            ("text", (433, 627, 595, 724), None),
            ("text", (599, 495, 762, 615), None),
            ("section_header", (602, 617, 761, 647), "విజయోత్సవ ర్యాలీలు, ఊరేగింపులపై నిషేధం"),
            ("text", (599, 650, 762, 724), None),
        ),
    ),
    (
        (394, 740, 766, 967),
        (
            ("title", (398, 741, 765, 777), "రెండో విడతలోనూ ఏకగ్రీవాల జోరు!"),
            ("list_item", (396, 779, 765, 812), None),
            ("text", (395, 817, 575, 963), None),
            ("section_header", (581, 817, 762, 838), "తిరుపతి టాప్‌.. అల్లూరిలో నిల్‌"),
            ("text", (580, 840, 763, 963), None),
        ),
    ),
    (
        (13, 801, 249, 977),
        (
            ("title", (15, 802, 248, 822), "శ్రీకాకుళంలో జనరల్‌ ఏజెంట్ల గృహనిర్బంధం"),
            ("section_header", (18, 823, 246, 841), "మండిపడ్డ మాజీ మంత్రి ధర్మాన ప్రసాదరావు"),
            ("text", (14, 842, 248, 976), None),
        ),
    ),
    (
        (13, 977, 249, 1158),
        (
            ("title", (14, 978, 248, 1000), "శ్రీకాకుళం కార్పొరేషన్‌, ఆమదాలవలసలో.."),
            ("text", (14, 1000, 248, 1157), None),
        ),
    ),
    (
        (13, 1306, 515, 1583),
        (
            ("title", (15, 1308, 511, 1359), "నంది వేడుకలకు వేళాయే!"),
            ("text", (16, 1360, 180, 1581), None),
            ("list_item", (183, 1361, 339, 1443), None),
            ("list_item", (183, 1444, 313, 1504), None),
            ("text", (183, 1505, 339, 1581), None),
            ("text", (345, 1360, 512, 1423), None),
            ("section_header", (345, 1425, 512, 1442), "60 ఏళ్లు పూర్తి చేసుకున్న సందర్భంగా.."),
            ("picture", (314, 1444, 397, 1504), None),
            ("text", (398, 1444, 512, 1504), None),
            ("text", (345, 1505, 512, 1581), None),
        ),
    ),
    (
        (522, 1306, 1014, 1583),
        (
            ("title", (524, 1309, 1011, 1357), "తెలుగుదేశం పార్టీ ఆస్తులు రూ.526 కోట్లు"),
            ("list_item", (526, 1359, 1011, 1382), None),
            ("text", (524, 1384, 683, 1581), None),
            ("text", (687, 1384, 795, 1489), None),
            ("text", (687, 1491, 855, 1581), None),
            ("picture", (798, 1385, 899, 1487), None),
            ("text", (901, 1384, 1012, 1489), None),
            ("text", (857, 1491, 1012, 1581), None),
        ),
    ),
)


def reviewed_andhra_page(number, publisher, pdf_sha256):
    if (publisher == "andhra-prabha" and number == 8
            and pdf_sha256 == ANANTHAPURAM_PAGE_8_SHA256):
        return ANANTHAPURAM_PAGE_8_STORIES
    return ()


def reviewed_andhra_regions(stories, regions, width, height, number):
    def scale_box(box):
        return [round(value * size / reference)
                for value, size, reference in zip(box, (width, height, width, height), (1026, 1600, 1026, 1600))]

    panels = [scale_box(panel) for panel, _ in stories]
    # The reviewed panels supply fresh, disjoint text crops. Remove the raw
    # detections they replace so the extractor never reads the same text twice.
    remaining = [r for r in regions if sum(intersection(r["bbox"], panel) for panel in panels)
                 < 0.45 * area(r["bbox"])]
    reviewed = []
    next_id = max(800, len(regions) + 1)
    for _, crops in stories:
        article_regions = []
        for kind, crop, verified_text in crops:
            region = {"id": f"p{number:03d}-r{next_id:03d}", "kind": kind,
                      "page": number, "bbox": scale_box(crop), "layout_score": 1.0}
            next_id += 1
            if verified_text is not None:
                region.update(text=verified_text, text_source="manual", ocr_confidence=None)
            article_regions.append(region)
        reviewed.append(article_regions)
    return remaining, reviewed


def reviewed_andhra_article(regions):
    headline, *content = regions
    article_id = f"a-{headline['id']}"
    blocks = [r for r in content if r["kind"] != "picture" and r.get("text")]
    photos = [r for r in content if r["kind"] == "picture"]
    for region in [headline, *blocks, *photos]:
        region["article_id"] = article_id

    sections = []
    section = {"subheading_region_id": None, "subheading": None, "body_region_ids": []}
    for region in blocks:
        if region["kind"] == "section_header":
            if section["subheading_region_id"] or section["body_region_ids"]:
                sections.append(section)
            section = {"subheading_region_id": region["id"], "subheading": region["text"], "body_region_ids": []}
        else:
            section["body_region_ids"].append(region["id"])
    if section["subheading_region_id"] or section["body_region_ids"]:
        sections.append(section)

    article_text = "\n\n".join(region["text"] for region in blocks)
    continuation_pages = sorted({int(first or second) for first, second in CONTINUATION.findall(article_text)})
    status = "candidate"
    if any(not r.get("text") for r in content if r["kind"] != "picture"):
        status = "needs_review"
    elif continuation_pages:
        status = "continuation_unresolved"
    return {"id": article_id, "page": headline["page"], "headline": headline["text"],
            "headline_region_id": headline["id"], "block_ids": [r["id"] for r in blocks],
            "photo_ids": [r["id"] for r in photos], "continuation_pages": continuation_pages,
            "status": status, "sections": sections, "text": article_text}


def retry_andhra_title(image, region):
    gray = ImageOps.autocontrast(image.crop(region["bbox"]).convert("L"), cutoff=1)
    gray = ImageOps.expand(gray, border=16, fill=255)
    enlarged = gray.resize((2 * gray.width, 2 * gray.height), Image.Resampling.LANCZOS)
    variants = [(gray, 7), (enlarged, 7), (gray, 13)] if gray.width > 4 * gray.height else [(gray, 6)]
    choices = []
    for crop, mode in variants:
        try:
            choices.append(ocr(crop, "tel", mode))
        except subprocess.TimeoutExpired:
            continue
    return max(choices, key=lambda choice: choice[1] or 0, default=("", None))


@_telemetry_instrument("mapping.page")
def map_page(document, number, destination, params, issue=None, *, pdf_sha256=None):
    structure = params.get("layout_mode") == "structure"
    publisher = None if structure else (issue or {}).get("publisher")
    andhra_prabha = publisher == "andhra-prabha"
    stories = [] if structure else reviewed_andhra_page(number, publisher, pdf_sha256)
    reviewed = []
    with closing(document[number - 1]) as page:
        # Keep the source pixels for cells. The layout model uses its own 640px view.
        scale = min(params["dpi"] / 72, 4400 / max(page.get_size()))
        with closing(_telemetry_measure("mapping.render", page.render, scale=scale)) as bitmap:
            image = bitmap.to_pil().convert("RGB")
            coordinates = bitmap.get_posconv(page)
            with closing(page.get_textpage()) as textpage:
                regions = detect(image, params["threshold"], retain_suppressed=andhra_prabha)
                layout_diagnostics = None
                tiling_mode = params.get("layout_tiling", "legacy")
                forced = number in params.get("retry_pages", ())
                if tiling_mode == "adaptive":
                    reasons = retry_reasons(regions, *image.size, threshold=params["threshold"])
                    if forced:
                        reasons.insert(0, "manual_retry")
                    if reasons:
                        regions, metrics = recover_adaptive_regions(
                            image, regions, params["threshold"],
                            tile_size=params.get("tile_size", 1280),
                            tile_overlap=params.get("tile_overlap", 0.20),
                            max_tiles=params.get("max_tiles", 36),
                            retain_suppressed=andhra_prabha)
                        layout_diagnostics = {"mode": "adaptive", "reasons": reasons, **metrics}
                    else:
                        layout_diagnostics = {"mode": "adaptive", "reasons": [],
                                              "tiles": 0, "added_regions": 0}
                elif tiling_mode == "legacy" and (forced or sum(
                        item["kind"] in HEADINGS for item in regions) < 2):
                    regions = recover_regions(image, regions, params["threshold"], retain_suppressed=andhra_prabha)
                elif tiling_mode == "off" and forced:
                    # Explicit manual retry always wins over disabling automatic tiling.
                    regions = recover_regions(image, regions, params["threshold"], retain_suppressed=andhra_prabha)
                for index, region in enumerate(regions, start=1):
                    region["id"] = f"p{number:03d}-r{index:03d}"
                    region["page"] = number
                if stories:
                    regions, reviewed = reviewed_andhra_regions(stories, regions, *image.size, number)
                if andhra_prabha:
                    before_ocr(regions)
                for region in regions + [r for story in reviewed for r in story]:
                    region["bbox_normalized"] = source_box(*image.size, region["bbox"])
                    if region["kind"] == "picture":
                        relative = Path("images") / f"{region['id']}.jpg"
                        with atomic_file(destination / relative) as stream:
                            image.crop(region["bbox"]).save(stream, format="JPEG", quality=94, subsampling=0)
                        region["file"] = relative.as_posix()
                        continue
                    if region.get("text_source") == "manual" or "canonical_region_id" in region:
                        continue
                    text = region_text(textpage, coordinates, region)
                    if text:
                        region.update(text=text, text_source="pdf", ocr_confidence=None)
                    else:
                        lines = [] if andhra_prabha and (region["kind"] in HEADINGS or (params.get("andhra_v15_line_capture") == 1 and region["kind"] in {"text", "list_item", "caption"})) else None
                        if structure and region["kind"] in HEADINGS | {"text", "list_item", "caption"}:
                            lines = []
                        text, confidence, retried = recognize(image, region, params["languages"], line_boxes=lines)
                        if lines:
                            region["ocr_lines"] = lines
                        region.update(text=text, text_source="tesseract", ocr_confidence=confidence)
                        if retried:
                            region["ocr_retry"] = True
    eenadu = publisher == "eenadu"
    if eenadu:
        regions = eenadu_content_regions(regions, *image.size)
    flag_non_editorial(regions, *image.size, structure=structure)
    provenance = {}
    if andhra_prabha:
        provenance = after_ocr(regions)
        regions = [region for region in regions if "canonical_region_id" not in region
                   and region.get("review_reason") != "page_navigation"]
    grayscale = np.asarray(image.convert("L")) if eenadu else None
    trace = {"headline_decisions": [], "unassigned_regions": []} if params.get("headline_trace") else None
    continuity_image = image if andhra_prabha and params.get("andhra_continuity") else None
    panel = {}
    articles = article_candidates(regions, *image.size, number, eenadu=eenadu,
                                  andhra_prabha=andhra_prabha, grayscale=grayscale, trace=trace,
                                  continuity_image=continuity_image, panel_result=panel, structure=structure)
    if panel:
        provenance["relations"].extend(panel.pop("relations"))
        aliases = [r for r in regions if "canonical_region_id" in r]
        # V8 aliases can point at a box retired by the panel pass.
        targets = {r["id"]: r["canonical_region_id"] for r in aliases}
        for prior in [*provenance["aliases"], *provenance["relations"]]:
            key = "canonical_region_id" if "canonical_region_id" in prior else "target_region_id"
            if prior.get(key) in targets:
                prior[key] = targets[prior[key]]
        roots = {r["id"]: r for r in regions}
        for r in aliases:
            retained = roots[r["canonical_region_id"]]
            previous_ids = r.get("source_region_ids", [])
            retained["source_region_ids"] = list(dict.fromkeys([*retained["source_region_ids"], *previous_ids]))
        provenance["aliases"].extend(aliases)
        regions = [r for r in regions if "canonical_region_id" not in r]
    if andhra_prabha:
        provenance["relations"].extend(photo_overlays(regions))
    reviewed_articles = [reviewed_andhra_article(story) for story in reviewed]
    articles.extend(reviewed_articles)
    if continuity_image is not None:
        for article in reviewed_articles:
            article["ordered_region_ids"] = list(article["block_ids"])
    if trace is not None:
        if panel:
            trace["editorial_panel"] = panel
        trace["manual_panel_article_ids"] = [article["id"] for article in reviewed_articles]
    regions.extend(r for story in reviewed for r in story)
    result = {"number": number, "size": list(image.size), "regions": regions, "articles": articles,
            **({"adaptive_layout": layout_diagnostics} if layout_diagnostics is not None else {}),
            **({"region_provenance": provenance} if andhra_prabha else {}),
            **({"decision_trace": trace} if trace is not None else {}),
            **({"editorial_panel": panel} if panel else {}),
            "review_region_ids": [region["id"] for region in regions if
                                  (not region.get("article_id") and region["kind"] in STORY_BLOCKS)
                                  or (region.get("text_source") == "tesseract" and
                                      (region.get("ocr_confidence") or 0) < 55)]}

    if andhra_prabha and params.get("andhra_story_v9") == ANDHRA_STORY_V9_VERSION:
        apply_page(result, image, retry=lambda region: retry_andhra_title(image, region))
    if params["overlays"]:
        draw_overlay(image, result["regions"], destination / "overlays" / f"page-{number:03d}.png")
    return result


@dataclass(frozen=True)
class IssuePlan:
    path: Path
    destination: Path
    settings: dict
    source_pages: int
    numbers: range

    @property
    def target(self):
        return self.destination / "mapping.json"

    def checkpoint(self, number):
        return self.destination / ".pages" / f"page-{number:03d}.json"


@contextmanager
def atomic_file(path, **options):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, **options) as stream:
            temporary = Path(stream.name)
            yield stream
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path, mode="w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@_telemetry_instrument("mapping.prepare")
def prepare_issue(path, metadata, output, params):
    if os.environ.get("ARTICLE_HEADLINE_TRACE") == "1":
        params = {**params, "headline_trace": True}
    structure = params.get("layout_mode") == "structure"
    legacy_publisher = None if structure else metadata.get("publisher")
    if legacy_publisher == "andhra-prabha" and os.environ.get("ARTICLE_CONTINUITY") == "1":
        params = {**params, "andhra_continuity": ANDHRA_CONTINUITY_VERSION}
    v9 = legacy_publisher == "andhra-prabha" and os.environ.get("ARTICLE_ANDHRA_STORY_V9") == "1"
    if v9:
        params = {**params, "andhra_continuity": ANDHRA_CONTINUITY_VERSION,
                  "andhra_story_v9": ANDHRA_STORY_V9_VERSION}
    if v9 and os.environ.get("ARTICLE_ANDHRA_V15_LINE_CAPTURE") == "1":
        params = {**params, "andhra_v15_line_capture": 1}
    settings = {"pdf_sha256": file_hash(path), "pipeline_version": VERSION, "parameters": params, "issue": metadata}
    if structure:
        settings["structure_layout_version"] = 3
    elif legacy_publisher == "eenadu":
        settings["eenadu_layout_version"] = EENADU_LAYOUT_VERSION
    elif legacy_publisher == "andhra-prabha":
        settings["andhra_prabha_layout_version"] = 9 if v9 else ANDHRA_PRABHA_LAYOUT_VERSION
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", path.stem).strip("-") or "issue"
    settings_id = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    destination = output / f"{safe}-{settings_id}"
    with pdfium.PdfDocument(path) as document:
        total = len(document)
    first = params["start_page"]
    if first > total:
        raise ValueError(f"Start page {first} exceeds the PDF's {total} pages.")
    last = min(total, first + params["max_pages"] - 1) if params["max_pages"] else total
    for folder in ("images", ".pages") + (("overlays",) if params["overlays"] else ()):
        (destination / folder).mkdir(parents=True, exist_ok=True)
    return IssuePlan(path, destination, settings, total, range(first, last + 1))


def page_is_complete(plan, page, number):
    if not isinstance(page, dict) or page.get("number") != number:
        return False
    if not all(isinstance(page.get(key), list) for key in ("regions", "articles", "review_region_ids")):
        return False
    if plan.settings["parameters"].get("headline_trace") and not isinstance(page.get("decision_trace"), dict):
        return False
    story_version = plan.settings["parameters"].get("andhra_story_v9")
    if story_version and page.get("story_v9", {}).get("version") != story_version:
        return False
    for region in page["regions"]:
        if not isinstance(region, dict):
            return False
        if "file" in region and (not isinstance(region["file"], str)
                                 or not (plan.destination / region["file"]).is_file()):
            return False
    return (not plan.settings["parameters"]["overlays"] or
            (plan.destination / "overlays" / f"page-{number:03d}.png").is_file())


def cached_issue(plan):
    previous = read_json(plan.target)
    if previous.get("settings") != plan.settings or not isinstance(previous.get("summary"), dict):
        return None
    pages = previous.get("pages")
    if (not isinstance(pages, list) or len(pages) != len(plan.numbers)
            or not all(page_is_complete(plan, page, number) for page, number in zip(pages, plan.numbers))):
        return None
    if plan.settings["parameters"].get("andhra_story_v9") and not isinstance(previous.get("v9_story_links"), list):
        return None
    return previous["summary"]


@_telemetry_instrument("mapping.page_job")
def run_page(plan, number):
    with pdfium.PdfDocument(plan.path) as document:
        page = map_page(document, number, plan.destination, plan.settings["parameters"],
                        plan.settings["issue"], pdf_sha256=plan.settings["pdf_sha256"])
    # The checkpoint is published only after the page and its assets complete.
    write_json(plan.checkpoint(number), page)
    _telemetry_event("mapping.page_result", "result", page=number, result="completed")
    return number


@_telemetry_instrument("mapping.finish_issue")
def finish_issue(plan, pages_by_number):
    pages = [pages_by_number[number] for number in plan.numbers]
    summary = {
        "pages_mapped": len(pages), "source_pages": plan.source_pages,
        "regions": sum(len(page["regions"]) for page in pages),
        "candidate_articles": sum(len(page["articles"]) for page in pages),
        "photo_crops": sum(region["kind"] == "picture" for page in pages for region in page["regions"]),
        "regions_to_review": sum(len(page["review_region_ids"]) for page in pages),
        "empty_layout_pages": sum(not page["regions"] for page in pages),
    }
    data = {"settings": plan.settings, "source_pdf": str(plan.path), "summary": summary, "pages": pages}
    if plan.settings["parameters"].get("andhra_continuity"):
        data["continuation_candidates"] = continuation_candidates(pages)
    if plan.settings["parameters"].get("andhra_story_v9") == ANDHRA_STORY_V9_VERSION:
        data["v9_story_links"] = plan_links(pages)
    write_json(plan.target, data)
    return summary
