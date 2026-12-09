"""Reconcile redundant OCR crops using their original page coordinates."""
from copy import deepcopy
from difflib import SequenceMatcher
import re
from unicodedata import category, normalize

from structure_layout import area, contains, shared_x, shared_y, height, width

BODY = {"text", "list_item"}


def text_key(text):
    return "".join(c for c in normalize("NFC", text).casefold()
                   if c.isalnum() or category(c).startswith("M"))


def number_signature(text):
    # Preserve signs, decimal/grouping separators and percent marks. Any
    # disagreement stays eligible for manual review.
    tokens = re.findall(r"[+−-]?\s*\d+(?:[.,:/]\d+)*(?:\s*%)?", text)
    return ["".join(token.split()) for token in tokens]


def line_confidence(line):
    value = line.get("confidence")
    return value if isinstance(value, (int, float)) else 0


def eligible(region):
    lines = region.get("ocr_lines")
    return (region["kind"] in BODY and region.get("article_id")
            and not region.get("review_reason") and not region.get("verified_layout")
            and region.get("text_source") == "tesseract" and isinstance(lines, list) and bool(lines)
            and all(isinstance(line.get("text"), str) and area(line["bbox"]) > 0 for line in lines)
            and "\n".join(line["text"] for line in lines) == region.get("text"))


def same_line(short, full):
    a, b = short["bbox"], full["bbox"]
    if contains(b, a) < 0.78:
        return False
    # Reject matches where a tall OCR box straddles multiple printed lines.
    return (shared_y(a, b) >= 0.75 * height(a)
            and abs((a[1] + a[3]) - (b[1] + b[3])) <= 0.72 * max(height(a), height(b)))


def line_match(short, full):
    """Return the spatial and textual evidence for a candidate line pair."""
    a, b = short["bbox"], full["bbox"]
    s, f = text_key(short["text"]), text_key(full["text"])
    if not s or not f:
        return None
    if s == f and number_signature(short["text"]) == number_signature(full["text"]):
        return "exact"
    # A short prefix crop aligned to the start of the full printed line is
    # redundant only if all its normalized characters occur there in order.
    if (width(a) <= 0.55 * width(b) and abs(a[0] - b[0]) <= 0.15 * width(a)
            and len(s) >= 6 and f.startswith(s) and not number_signature(short["text"])):
        return "clipped_prefix"
    if number_signature(short["text"]) != number_signature(full["text"]):
        return None
    ratio = SequenceMatcher(None, s, f, autojunk=False).ratio()
    short_conf, full_conf = line_confidence(short), line_confidence(full)
    if ratio >= 0.85 and min(len(s), len(f)) >= 8:
        # Both crops cover essentially the same printed line. Retain the
        # stronger reading only when the geometry covers both candidates.
        if contains(b, a) >= 0.88 and contains(a, b) >= 0.85:
            if short_conf >= 85 and short_conf - full_conf >= 12:
                return "prefer_alternate_line"
            if full_conf >= 85 and full_conf - short_conf >= 12:
                return "prefer_complete_line"
    if (ratio >= 0.72 and min(len(s), len(f)) >= 5 and full_conf >= short_conf
            and full_conf >= 75):
        return "anchored_variant"
    # A severely degraded clipped OCR line may be redundant in a longer
    # paragraph only when another line anchors the same crop and there is
    # no number disagreement. It never supplies replacement text.
    if (short_conf < 45 and full_conf >= 85 and contains(b, a) >= 0.92
            and height(a) <= 0.75 * height(b) and shared_x(a, b) >= 0.9 * width(a)):
        return "clipped_low_confidence"
    return None


def compare_crops(short, complete):
    short_lines, full_lines = short["ocr_lines"], complete["ocr_lines"]
    if len(short_lines) >= len(full_lines) or contains(complete["bbox"], short["bbox"]) < 0.75:
        return None
    if (complete.get("layout_score") or 0) < (short.get("layout_score") or 0):
        return None
    matches = []
    used = set()
    for index, line in enumerate(short_lines):
        candidates = [(j, other) for j, other in enumerate(full_lines) if same_line(line, other)]
        if len(candidates) != 1:
            return None
        j, other = candidates[0]
        if j in used or (matches and j <= matches[-1]["line_index"]):
            return None
        method = line_match(line, other)
        if method is None:
            return None
        matches.append({"alternate_line_index": index, "line_index": j, "method": method})
        used.add(j)
    methods = [row["method"] for row in matches]
    # A near match alone is insufficient for suppressing a competing crop.
    # Anchor variations with multiple exact lines, or with a strong match
    # and a clearly clipped, poor OCR line from the same detector crop.
    if "anchored_variant" in methods and methods.count("exact") < 2:
        return None
    if "clipped_low_confidence" in methods and not any(
            m in ("exact", "prefer_alternate_line", "prefer_complete_line") for m in methods):
        return None
    return matches


def reconcile_body_crops(regions):
    """Resolve contained, same-owner crops without synthesizing any text."""
    candidates = [r for r in regions if eligible(r)]
    # Prefer the largest complete paragraph with the strongest layout evidence.
    candidates.sort(key=lambda r: (len(r["ocr_lines"]), area(r["bbox"]), r.get("layout_score") or 0),
                    reverse=True)
    for i, complete in enumerate(candidates):
        if complete.get("review_reason"):
            continue
        for short in candidates[i + 1:]:
            if short.get("review_reason") or short["article_id"] != complete["article_id"]:
                continue
            matches = compare_crops(short, complete)
            if not matches:
                continue
            # Keep both original OCR spans in the mapping. A replacement is
            # copied verbatim from a geometrically equivalent source line.
            replacements = [row for row in matches if row["method"] == "prefer_alternate_line"]
            if replacements:
                complete.setdefault("ocr_original_text", complete["text"])
                complete.setdefault("ocr_original_lines", deepcopy(complete["ocr_lines"]))
                for match in replacements:
                    j = match["line_index"]
                    selected = deepcopy(short["ocr_lines"][match["alternate_line_index"]])
                    complete["ocr_lines"][j] = selected
                complete["text"] = "\n".join(line["text"] for line in complete["ocr_lines"])
                # Retain the original OCR confidence instead of presenting
                # an uncalibrated aggregate as measured OCR accuracy.
            complete.setdefault("ocr_recovery", []).append({
                "alternate_region_id": short["id"], "line_matches": matches,
            })
            short["ocr_original_owner"] = short.pop("article_id")
            short["review_reason"] = "duplicate_detection"
            short["duplicate_of"] = complete["id"]
