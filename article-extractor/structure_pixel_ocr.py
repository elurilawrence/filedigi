"""Conservative re-reading of selected original PDF regions with two OCR passes."""
from copy import deepcopy
from difflib import SequenceMatcher
from hashlib import sha256
import math
from unicodedata import category, normalize

from PIL import Image, ImageOps, ImageFilter

from structure_ocr import number_signature, text_key
from structure_layout import BODY, area, contains, height, shared_y, width


def canonical(text):
    return " ".join(normalize("NFC", text).split())


def confidence(value):
    return float(value) if isinstance(value, (float, int)) and math.isfinite(value) else 0.0


def real_text(text):
    chars = [c for c in text if not c.isspace()]
    letters = sum(category(c).startswith(("L", "M")) for c in chars)
    return len(chars) >= 5 and letters >= max(3, 0.45 * len(chars))


def aligned_lines(first, second):
    if len(first) != len(second) or not first:
        return False
    for a, b in zip(first, second):
        if (area(a["bbox"]) <= 0 or area(b["bbox"]) <= 0
                or contains(a["bbox"], b["bbox"]) < 0.72
                or contains(b["bbox"], a["bbox"]) < 0.72
                or shared_y(a["bbox"], b["bbox"]) < 0.8 * min(height(a["bbox"]), height(b["bbox"]))
                or canonical(a["text"]) != canonical(b["text"])):
            return False
    return True


def recognize_pass(image, region, languages, variant, ocr):
    """Map the actual OCR word-derived line boxes to page pixels."""
    box = region["bbox"]
    crop = image.crop(box).convert("L")
    scale = 1.0
    if variant == "contrast":
        crop = ImageOps.autocontrast(crop, cutoff=1)
    elif variant == "enlarged":
        crop = ImageOps.autocontrast(crop)
        scale = min(2.0, 2600 / max(crop.size))
        scale = max(1.0, scale)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
        crop = crop.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))
    else:
        raise ValueError("Unknown OCR variant")
    old = region.get("ocr_lines", [])
    single_line = len(old) == 1 and (box[2] - box[0]) >= 2.5 * (box[3] - box[1])
    lines = []
    text, average = ocr(crop, languages, 7 if single_line else 6, line_boxes=lines)
    x_scale = (box[2] - box[0]) / crop.width
    y_scale = (box[3] - box[1]) / crop.height
    for line in lines:
        line["bbox"] = [round(origin + value * factor) for origin, value, factor in
                        zip((box[0], box[1], box[0], box[1]), line["bbox"],
                            (x_scale, y_scale, x_scale, y_scale))]
    return {"variant": variant, "text": text, "confidence": average, "ocr_lines": lines}


def compare_readings(region, first, second):
    """Return a reason for refusal, or None for corroborated source text.

    Confidence is an OCR score, not an accuracy percentage. Both fresh
    readings must agree and remain consistent with the recorded source.
    """
    for reading in (first, second):
        if (not real_text(reading["text"]) or confidence(reading["confidence"]) < 75
                or any(confidence(line.get("confidence")) < 60 for line in reading["ocr_lines"])):
            return "fresh_reading_low_confidence"
        if not reading["ocr_lines"] or any(area(line["bbox"]) <= 0 or
                contains(region["bbox"], line["bbox"]) < 0.95 for line in reading["ocr_lines"]):
            return "fresh_reading_geometry_invalid"
        if canonical(reading["text"]) != canonical("\n".join(x["text"] for x in reading["ocr_lines"])):
            return "fresh_line_text_mismatch"
    if canonical(first["text"]) != canonical(second["text"]) or not aligned_lines(
            first["ocr_lines"], second["ocr_lines"]):
        return "fresh_readings_disagree"
    original = region.get("text", "")
    if number_signature(original) != number_signature(first["text"]):
        return "original_numeric_disagreement"
    old_lines = region.get("ocr_lines") or []
    if old_lines:
        fresh = first["ocr_lines"]
        # Retain the extent and number of previously seen printed lines;
        # repair does not erase an original line or silently shrink a story.
        if len(fresh) < len(old_lines):
            return "possible_line_loss"
        for old in old_lines:
            if area(old["bbox"]) <= 0:
                return "original_geometry_invalid"
            if not any(contains(new["bbox"], old["bbox"]) >= 0.68 and
                       shared_y(new["bbox"], old["bbox"]) >= 0.75 * height(old["bbox"])
                       for new in fresh):
                return "original_line_not_covered"
    a, b = text_key(original), text_key(first["text"])
    if not a or not b or len(b) < 0.7 * len(a) or len(b) > 1.8 * len(a):
        return "original_text_extent_disagrees"
    similarity = SequenceMatcher(None, a, b, autojunk=False).ratio()
    minimum = 0.50 if confidence(region.get("ocr_confidence")) < 55 else 0.78
    if similarity < minimum:
        return "original_text_disagrees"
    return None


def reread_region(image, region, languages, ocr):
    """Return an audit record and a proposed source-backed replacement."""
    if not eligible(region):
        return {"status": "held", "reason": "region_not_eligible"}, None
    readings = [recognize_pass(image, region, languages, variant, ocr)
                for variant in ("contrast", "enlarged")]
    return evaluate_readings(region, readings)


def eligible(region):
    return (region.get("text_source") == "tesseract"
            and not region.get("verified_layout") and not region.get("review_reason")
            and bool(region.get("text", "").strip()))


def valid_box(box):
    return (isinstance(box, list) and len(box) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            and width(box) > 0 and height(box) > 0)


def valid_reading(region, reading):
    """Check structural and coordinate integrity independently of OCR confidence."""
    if (not isinstance(reading, dict) or not isinstance(reading.get("text"), str)
            or not isinstance(reading.get("ocr_lines"), list)
            or not reading["ocr_lines"] or not valid_box(region["bbox"])):
        return False
    if not all(isinstance(line, dict) and isinstance(line.get("text"), str)
               and valid_box(line.get("bbox"))
               and contains(region["bbox"], line["bbox"]) >= 0.95
               for line in reading["ocr_lines"]):
        return False
    return canonical(reading["text"]) == canonical("\n".join(
        line["text"] for line in reading["ocr_lines"]))


def valid_confidence(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 100


def evaluate_readings(region, readings):
    """Re-evaluate stored verbatim readings; never trust an audit's status flag."""
    if not eligible(region):
        return {"status": "held", "reason": "region_not_eligible"}, None
    if (not isinstance(readings, list) or len(readings) != 2
            or not all(isinstance(r, dict) for r in readings)
            or [r.get("variant") for r in readings] != ["contrast", "enlarged"]
            or not all(valid_reading(region, r) and valid_confidence(r.get("confidence"))
                       and all(valid_confidence(line.get("confidence")) for line in r["ocr_lines"])
                       for r in readings)):
        reason = "fresh_reading_geometry_or_text_invalid"
    else:
        reason = compare_readings(region, *readings)
    audit = {"status": "held" if reason else "corroborated", "reason": reason,
             "original_text": region["text"], "original_confidence": region.get("ocr_confidence"),
             "region_id": region["id"], "page": region["page"], "bbox": region["bbox"],
             "readings": readings}
    if reason:
        return audit, None
    chosen = max(readings, key=lambda r: confidence(r["confidence"]))
    changed = deepcopy(region)
    changed["pixel_ocr_original"] = {
        "text": region["text"], "ocr_lines": deepcopy(region.get("ocr_lines", [])),
        "ocr_confidence": region.get("ocr_confidence"),
    }
    changed["pixel_ocr_recovery"] = {
        "method": "two_preprocessing_passes", "selected_variant": chosen["variant"],
        "original_text_sha256": sha256(region["text"].encode("utf-8")).hexdigest(),
        "pass_confidences": {r["variant"]: r["confidence"] for r in readings},
    }
    changed.update(text=chosen["text"], ocr_lines=deepcopy(chosen["ocr_lines"]),
                   ocr_confidence=chosen["confidence"])
    return audit, changed


def line_positions(lines, reference):
    """Require unique, whole-line, consecutive coverage, independent of text."""
    matched = []
    for line in lines:
        box = line["bbox"]
        choices = [i for i, other in enumerate(reference)
                   if contains(other["bbox"], box) >= 0.80
                   and contains(box, other["bbox"]) >= 0.80
                   and shared_y(box, other["bbox"]) >= 0.80 * max(
                       height(box), height(other["bbox"]))]
        if len(choices) != 1:
            return None
        matched.append(choices[0])
    if not matched or matched != list(range(matched[0], matched[0] + len(matched))):
        return None
    return matched


def similar(a, b):
    a, b = text_key(a), text_key(b)
    return min(len(a), len(b)) >= 12 and SequenceMatcher(
        None, a, b, autojunk=False).ratio() >= 0.92


def corroborated_complete_crop(short, full, short_audit, full_audit):
    """Prove a noisy nested body crop is redundant, not replacement text.

    The larger crop must independently pass the existing OCR acceptance
    gate. Both of its source readings must cover every original short
    line; an alternate reading of the small crop must nearly match.
    All readings of corresponding lines must preserve numeric tokens.
    No text from the smaller crop is published or synthesized.
    """
    if (not eligible(short) or not eligible(full)
            or short.get("kind") not in BODY or full.get("kind") not in BODY
            or not short.get("article_id") or short["article_id"] != full.get("article_id")
            or short.get("page") != full.get("page")
            or short.get("photo_id") or full.get("photo_id")
            or short.get("duplicate_of") or full.get("duplicate_of")
            or not valid_box(short.get("bbox")) or not valid_box(full.get("bbox"))
            or contains(full["bbox"], short["bbox"]) < 0.85
            or confidence(full.get("layout_score")) < confidence(short.get("layout_score"))):
        return None
    old_short = short.get("ocr_lines", [])
    old_full = full.get("ocr_lines", [])
    if (not valid_reading(short, {"text": short["text"], "ocr_lines": old_short})
            or not valid_reading(full, {"text": full["text"], "ocr_lines": old_full})):
        return None
    if len(old_short) >= len(old_full):
        return None
    complete_reads = full_audit.get("readings", [])
    noisy_reads = short_audit.get("readings", [])
    _, proposal = evaluate_readings(full, complete_reads)
    diagnostic, short_proposal = evaluate_readings(short, noisy_reads)
    if (proposal is None or short_proposal is not None
            or diagnostic["reason"] not in {"fresh_reading_low_confidence", "fresh_readings_disagree"}
            or not all(confidence(r.get("confidence")) >= 85 for r in complete_reads)):
        return None
    reference = proposal["ocr_lines"]
    positions = line_positions(old_short, reference)
    if positions is None or len(reference) <= len(old_short):
        return None
    old_positions = line_positions(old_full, reference)
    if old_positions != list(range(len(reference))):
        return None
    # Every original and fresh short line must independently refer to the
    # same printed line. Missing, additional or straddling lines stop repair.
    if any(line_positions(r["ocr_lines"], reference) != positions for r in noisy_reads):
        return None
    for short_index, full_index in enumerate(positions):
        target = reference[full_index]["text"]
        if not similar(old_full[full_index]["text"], target):
            return None
        if any(confidence(r["ocr_lines"][full_index].get("confidence")) < 85
               for r in complete_reads):
            return None
        variants = [old_short[short_index], old_full[full_index],
                    *(r["ocr_lines"][short_index] for r in noisy_reads)]
        if any(number_signature(r["text"]) != number_signature(target) for r in variants):
            return None
    for reading in noisy_reads:
        if (confidence(reading.get("confidence")) >= 50
                and all(confidence(line.get("confidence")) >= 50
                        and similar(line["text"], reference[i]["text"])
                        for line, i in zip(reading["ocr_lines"], positions))):
            return [{"line_index": i, "alternate_line_index": j,
                     "method": "corroborated_complete_crop",
                     "alternate_variant": reading["variant"]}
                    for j, i in enumerate(positions)]
    return None
