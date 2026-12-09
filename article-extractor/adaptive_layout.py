"""Bounded, deterministic multi-scale tile planning for newspaper pages.

No model or OCR dependencies: this module can be unit-tested independently.
All coordinates are in original rendered-page pixels.
"""
from math import ceil
from statistics import median

HEADINGS = {"title", "section_header"}
BODY = {"text", "list_item"}
EDITORIAL = HEADINGS | BODY | {"caption"}


def _axis_starts(length, size, overlap):
    if length <= size:
        return [0]
    step = max(1, round(size * (1.0 - overlap)))
    count = max(2, ceil((length - size) / step) + 1)
    # Anchor the final crop at the far edge; no uncovered right/bottom strip.
    return [round(i * (length - size) / (count - 1)) for i in range(count)]


def tile_grid(width, height, *, tile_size=1280, overlap=0.20, max_tiles=36):
    """Return (page-space crop boxes, effective tile size).

    Increase tile size when necessary to respect an inference budget. Every
    pixel remains covered; an overlapping crop can observe seam-spanning text.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Page dimensions must be positive.")
    if not 640 <= tile_size <= 3200 or not 0 <= overlap <= 0.40:
        raise ValueError("Invalid tile size or overlap.")
    if not 1 <= max_tiles <= 128:
        raise ValueError("max_tiles must be between 1 and 128.")
    size = min(max(width, height), tile_size)
    while True:
        xs = _axis_starts(width, size, overlap)
        ys = _axis_starts(height, size, overlap)
        if len(xs) * len(ys) <= max_tiles:
            break
        new_size = min(max(width, height), max(size + 1, ceil(size * 1.15)))
        if new_size == size:
            break
        size = new_size
    return ([(x, y, min(x + size, width), min(y + size, height))
             for y in ys for x in xs], size)


def retry_reasons(regions, width, height, *, threshold=0.35):
    """Conservative geometry-only triggers; never require OCR before retry."""
    if width <= 0 or height <= 0:
        return ["invalid_page_geometry"]
    editorial = [r for r in regions if r.get("kind") in EDITORIAL]
    headings = [r for r in editorial if r["kind"] in HEADINGS]
    bodies = [r for r in editorial if r["kind"] in BODY]
    reasons = []
    if len(headings) < 2:
        reasons.append("few_headlines")
    if len(editorial) < 6 and width * height >= 1_000_000:
        reasons.append("sparse_editorial_layout")
    scores = [r.get("layout_score") for r in editorial
              if isinstance(r.get("layout_score"), (int, float))]
    if len(scores) >= 4 and median(scores) < max(0.53, threshold + 0.12):
        reasons.append("weak_layout_confidence")
    if len(headings) >= 2 and any(
            len(r["bbox"]) == 4 and (r["bbox"][2] - r["bbox"][0]) >= 0.68 * width
            for r in bodies):
        reasons.append("wide_body_across_headlines")
    small = sum(
        len(r.get("bbox", ())) == 4 and
        max(0, r["bbox"][2] - r["bbox"][0]) *
        max(0, r["bbox"][3] - r["bbox"][1]) <= 0.0009 * width * height
        for r in editorial)
    if len(editorial) >= 12 and small >= 0.6 * len(editorial):
        reasons.append("dense_small_regions")
    return reasons


def duplicate_candidate(box, kind, existing):
    """Only suppress near-coincident detections of compatible region types."""
    old_kind = existing.get("kind")
    if not (kind == old_kind or {kind, old_kind} <= HEADINGS
            or {kind, old_kind} <= BODY):
        return False
    old = existing["bbox"]
    overlap = max(0, min(box[2], old[2]) - max(box[0], old[0])) * max(
        0, min(box[3], old[3]) - max(box[1], old[1]))
    if not overlap:
        return False
    a = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    b = max(1, (old[2] - old[0]) * (old[3] - old[1]))
    iou = overlap / (a + b - overlap)
    return iou >= 0.68 or (min(a, b) / max(a, b) >= 0.76
                           and overlap / min(a, b) >= 0.86)
