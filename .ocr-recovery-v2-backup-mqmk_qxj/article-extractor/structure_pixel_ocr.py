"""Conservative re-reading of selected original PDF regions with two OCR passes."""
from copy import deepcopy
from difflib import SequenceMatcher
from hashlib import sha256
import math
from unicodedata import category, normalize

from PIL import Image, ImageOps, ImageFilter

from structure_ocr import number_signature, text_key
from structure_layout import area, contains, height, shared_y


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
    if (region.get("text_source") != "tesseract" or region.get("verified_layout")
            or region.get("review_reason") or not region.get("text", "").strip()):
        return {"status": "held", "reason": "region_not_eligible"}, None
    readings = [recognize_pass(image, region, languages, variant, ocr)
                for variant in ("contrast", "enlarged")]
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
