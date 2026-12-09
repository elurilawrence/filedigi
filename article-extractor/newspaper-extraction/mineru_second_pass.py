#!/usr/bin/env python3
"""Prepare review suggestions from MinerU for existing Heron article records."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
import math
from pathlib import Path

from assemble import BODY, EXCLUDED_LABELS, HEADINGS, headline_key

ISSUE_FIELDS = ("publisher", "kind", "edition", "issue_date", "pdf_sha256")


def read(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8-sig")), sha256(raw).hexdigest()


def box_of(region):
    box = region.get("bbox_normalized")
    if not isinstance(box, list) or len(box) != 4 or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        return None
    left, top, right, bottom = box
    if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
        return box
    return None


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def headline_match(heron, mineru):
    a, b = box_of(heron["headline_source"]), box_of(mineru["headline_source"])
    if not a or not b or intersection(a, b) < 0.60 * max(area(a), area(b)):
        return False
    left, right = (headline_key(article["headline"]) for article in (heron, mineru))
    return min(len(left), len(right)) >= 10 and SequenceMatcher(
        None, left, right, autojunk=False).ratio() >= 0.72


def candidate_body(article, mineru, page_regions):
    page = article["headline_source"]["page"]
    used = {region["region_id"] for chunk in article["chunks"] for region in chunk["source_regions"]}
    headline = box_of(article["headline_source"])
    owned_boxes = [box for region in page_regions if region["id"] in used and (box := box_of(region))]
    if not owned_boxes:
        return
    footprint = [min(b[0] for b in [headline, *owned_boxes]), max(0, headline[1] - 0.12),
                 max(b[2] for b in [headline, *owned_boxes]), max(b[3] for b in [headline, *owned_boxes])]
    rivals = [region for region in page_regions if region["kind"] in HEADINGS | BODY
              and region.get("article_id") not in {None, article["candidate_id"]}
              and not region.get("review_reason")]
    for chunk in mineru["chunks"]:
        sources = chunk["source_regions"]
        if len(sources) != 1 or sources[0]["page"] != page or not chunk["text"].strip():
            continue
        source = sources[0]
        box = box_of(source)
        if not box or intersection(box, footprint) < 0.85 * area(box):
            continue
        if intersection(box, headline) > 0.10 * area(box):
            continue
        matching_body = []
        for region in page_regions:
            other = box_of(region)
            if (region["kind"] in BODY and region.get("text") and other
                    and region.get("review_reason") not in EXCLUDED_LABELS
                    and intersection(box, other) >= 0.75 * max(area(box), area(other))):
                matching_body.append(region)
        used_matches = [region for region in matching_body if region["id"] in used]
        if used_matches:
            if (len(used_matches) != 1 or used_matches[0].get("text_source") != "tesseract"
                    or (used_matches[0].get("ocr_confidence") or 0) >= 80):
                continue
            kind = "weak_ocr"
        elif any(intersection(box, other) >= 0.35 * min(area(box), area(other)) for other in owned_boxes):
            continue
        else:
            kind = "possible_missing_text"

        conflicts = sorted(region["id"] for region in rivals if (other := box_of(region))
                           and intersection(box, other) >= 0.30 * min(area(box), area(other)))
        yield {"kind": kind, "page": page, "mineru_region_id": source["region_id"],
               "bbox_normalized": box, "mineru_text": chunk["text"],
               "heron_region_matches": [
                   {"region_id": r["id"], "article_id": r.get("article_id"),
                    "text": r["text"], "ocr_confidence": r.get("ocr_confidence")}
                   for r in matching_body],
               "conflicting_region_ids": conflicts,
               "review_reason": ("heron_ownership_conflict" if conflicts else "verify_against_source")}


def compare(mapping, mapping_sha, heron, mineru, selected=None):
    issue = heron["issue"]
    expected = {**mapping["settings"]["issue"], "pdf_sha256": mapping["settings"]["pdf_sha256"]}
    pages = mapping["pages"]
    page_count = issue["source_pages"]
    if (issue["mapping_sha256"] != mapping_sha
            or any(issue[field] != expected[field] or issue[field] != mineru["issue"][field]
                   for field in ISSUE_FIELDS)
            or any(not data["complete"] or data["mapped_pages"] != page_count
                   or data["source_pages"] != page_count for data in (issue, mineru["issue"]))
            or sorted(page["number"] for page in pages) != list(range(1, page_count + 1))):
        raise ValueError("Supply matching full-issue Heron mapping, Heron extraction and MinerU extraction.")
    regions = {page["number"]: page["regions"] for page in pages}
    mineru_by_page = defaultdict(list)
    for article in mineru["articles"]:
        mineru_by_page[article["headline_source"]["page"]].append(article)
    heron_by_page = defaultdict(list)
    for article in heron["articles"]:
        heron_by_page[article["headline_source"]["page"]].append(article)
    heron_articles = [article for article in heron["articles"] if not selected or article["candidate_id"] == selected]
    if selected and not heron_articles:
        raise ValueError(f"Heron accepted article not found: {selected}")
    matches, counts = [], Counter()
    for article in heron_articles:
        page = article["headline_source"]["page"]
        candidates = [other for other in mineru_by_page[page] if headline_match(article, other)]
        if len(candidates) != 1 or sum(headline_match(other, candidates[0])
                                       for other in heron_by_page[page]) != 1:
            counts["no_unique_mineru_headline"] += 1
            continue
        counterpart = candidates[0]
        blocks = list(candidate_body(article, counterpart, regions[page]))
        counts["matched_headlines"] += 1
        counts.update(block["review_reason"] for block in blocks)
        matches.append({"heron_candidate_id": article["candidate_id"], "headline": article["headline"],
                        "mineru_candidate_id": counterpart["candidate_id"], "page": page, "suggestions": blocks})
    return {"issue": issue, "status": "review_only", "articles_checked": len(heron_articles),
            "summary": dict(counts), "matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mapping", "heron", "mineru", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--candidate", help="Check one accepted Heron candidate ID.")
    args = parser.parse_args()
    try:
        mapping, mapping_sha = read(args.mapping)
        heron, heron_sha = read(args.heron)
        mineru, mineru_sha = read(args.mineru)
        result = compare(mapping, mapping_sha, heron, mineru, args.candidate)
        result["input_sha256"] = {"mapping": mapping_sha, "heron": heron_sha, "mineru": mineru_sha}
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        print(json.dumps(result["summary"], ensure_ascii=False))
        print(f"Review suggestions: {args.output.resolve()}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Second pass failed: {error}\n")


if __name__ == "__main__":
    main()
