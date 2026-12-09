"""Apply visually verified story crops to a completed mapping and rerun OCR on those crops."""
import argparse
from contextlib import closing
from copy import deepcopy
from collections import defaultdict
import json
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from mapping import HEADINGS, VERSION, area, file_hash, intersection, recognize, source_box, write_json

TEXT = HEADINGS | {"text", "list_item"}


def repair(mapping, guide, pdf, languages):
    if mapping["settings"]["pdf_sha256"] != guide["pdf_sha256"] or file_hash(pdf) != guide["pdf_sha256"]:
        raise ValueError("Recovery coordinates belong to a different PDF.")
    recovered = deepcopy(mapping)
    pages = {page["number"]: page for page in recovered["pages"]}
    planned = {}
    grouped = defaultdict(list)
    for item in guide["stories"]:
        key = item["id"]
        page = item["page"]
        if key in planned or page not in pages or not key.replace("-", "").isascii() or not key.replace("-", "").isalnum():
            raise ValueError(f"Invalid, repeated, or unmapped guide story: {key}")
        planned[key] = item
        grouped[page].append(item)
    targets = [item["continues_to"] for item in planned.values() if item.get("continues_to")]
    if len(set(targets)) != len(targets):
        raise ValueError("Multiple recovered stories claim the same continuation.")
    with pdfium.PdfDocument(pdf) as document:
        for number, items in grouped.items():
            entry = pages[number]
            width, height = entry["size"]
            with closing(document[number - 1]) as page:
                with closing(page.render(scale=min(4400 / max(page.get_size()), width / page.get_width()))) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
            if image.size != (width, height):
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            repair_page(entry, image, items, planned, languages)
    recovered["settings"]["recovery_version"] = VERSION
    recovered["settings"]["recovery_guides"] = sorted(planned)
    recovered["summary"]["regions"] = sum(len(page["regions"]) for page in pages.values())
    recovered["summary"]["candidate_articles"] = sum(len(page["articles"]) for page in pages.values())
    recovered["summary"]["regions_to_review"] = sum(len(page["review_region_ids"]) for page in pages.values())
    return recovered


def repair_page(entry, image, items, planned, languages):
    width, height = image.size
    new_regions, new_candidates = [], []
    photo_requests = []
    for item in items:
        cid = "verified-" + item["id"]
        refs = []
        for position, crop in enumerate(item["regions"]):
            kind = crop["kind"]
            if (position == 0 and kind != "title" or position > 0 and kind not in {"text", "section_header"}):
                raise ValueError(f"Invalid reading order or role for {cid}.")
            a, b, c, d = crop["bbox"]
            if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
                raise ValueError(f"Invalid normalized box for {cid}.")
            box = [round(v * s) for v, s in zip((a, b, c, d), (width, height, width, height))]
            if area(box) <= 0:
                raise ValueError(f"Empty crop for {cid}.")
            rid = f"{cid}-{position}"
            region = {"id": rid, "page": entry["number"], "bbox": box, "bbox_normalized": source_box(width, height, box),
                      "kind": kind, "article_id": cid, "verified_layout": True}
            if "transcription" in crop:
                region.update(text=crop["transcription"], text_source="reviewed", ocr_confidence=None)
            else:
                text, confidence, retried = recognize(image, region, languages)
                region.update(text=text, ocr_confidence=confidence, text_source="tesseract", ocr_retry=retried)
            new_regions.append(region)
            refs.append(rid)
        if len(refs) < 2 or not any(r["kind"] == "text" for r in item["regions"]):
            raise ValueError(f"Provide a title and one or more body crops for {cid}.")
        article = {"id": cid, "page": entry["number"], "headline_region_id": refs[0],
                   "block_ids": refs[1:], "photo_ids": [], "status": "candidate"}
        photo_requests.extend((article, box) for box in item.get("photo_boxes", []))
        if target := item.get("continues_to"):
            if target not in planned or planned[target]["page"] <= entry["number"]:
                raise ValueError(f"Continuation must refer to a reviewed later page: {cid}")
            article["verified_continuation"] = {"candidate_id": f"verified-{target}", "page": planned[target]["page"]}
        new_candidates.append(article)

    # Replace automatically detected text where the verified crops take
    # precedence. Existing photos and unrelated story candidates remain.
    suppressed = {region["id"] for region in entry["regions"] if region["kind"] in TEXT
                  and any(intersection(region["bbox"], new["bbox"]) >= 0.55 * area(region["bbox"])
                          for new in new_regions)}
    displaced = {article["id"] for article in entry["articles"] if article["headline_region_id"] in suppressed}
    # Reassign existing photo crops only where a reviewed box identifies a
    # photo formerly owned by one of the replaced candidates.
    for article, normalized_box in photo_requests:
        box = [round(value * scale) for value, scale in zip(normalized_box, (width, height) * 2)]
        matches = [region for region in entry["regions"]
                   if region["kind"] == "picture" and region.get("article_id") in displaced
                   and intersection(region["bbox"], box) >= 0.80 * max(area(region["bbox"]), area(box))]
        if len(matches) == 1:
            photo = matches[0]
            photo["article_id"] = article["id"]
            article["photo_ids"].append(photo["id"])
            for caption in entry["regions"]:
                if (caption["kind"] == "caption" and caption["id"] == photo.get("caption_id")
                        and caption.get("photo_id") == photo["id"] and caption.get("article_id") in displaced):
                    caption["article_id"] = article["id"]
    entry["regions"] = [region for region in entry["regions"] if region["id"] not in suppressed] + new_regions
    for region in entry["regions"]:
        if region.get("article_id") in displaced:
            region.pop("article_id")
    entry["articles"] = [
        {**article, "block_ids": [rid for rid in article["block_ids"] if rid not in suppressed]}
        for article in entry["articles"] if article["id"] not in displaced
    ] + new_candidates
    entry["review_region_ids"] = [r for r in entry["review_region_ids"] if r not in suppressed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("guide", type=Path)
    parser.add_argument("--pdf", type=Path, help="Path to the original PDF if relocated")
    parser.add_argument("--languages", default="tel+eng")
    args = parser.parse_args()
    try:
        mapping, guide = (json.loads(path.read_text(encoding="utf-8")) for path in (args.mapping, args.guide))
        target = args.mapping.with_name("mapping-repaired.json")
        write_json(target, repair(mapping, guide, args.pdf or Path(mapping["source_pdf"]), args.languages))
        print(target.resolve())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Recovery failed: {error}\n")


if __name__ == "__main__":
    main()
