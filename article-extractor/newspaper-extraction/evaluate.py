#!/usr/bin/env python3
"""Score a human-reviewed story inventory against a single extraction report."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def ratio(numerator, denominator):
    return round(100 * numerator / denominator, 2) if denominator else None


def score(report, inventory, decisions, *, strict=False):
    source = report["issue"]
    for field in ("edition", "issue_date", "pdf_sha256"):
        if source[field] != inventory[field]:
            raise ValueError(f"Inventory {field} does not match the mapped PDF.")
    if decisions["mapping_sha256"] != source["mapping_sha256"]:
        raise ValueError("Decisions were made against a different mapping.")
    pages = inventory["pages"]
    if len(set(pages)) != len(pages) or any(type(p) is not int or not 1 <= p <= source["source_pages"] for p in pages):
        raise ValueError("Inventory contains invalid or repeated audited page numbers.")
    stories = {story["id"]: story for story in inventory["stories"]}
    if len(stories) != len(inventory["stories"]):
        raise ValueError("Duplicate reference story IDs.")
    expected = defaultdict(set)
    leads = defaultdict(set)
    for sid, story in stories.items():
        if not story["pages"] or len(set(story["pages"])) != len(story["pages"]) or set(story["pages"]) - set(pages):
            raise ValueError(f"Invalid story pages for {sid}.")
        if set(story.get("lead_pages", [])) - set(story["pages"]):
            raise ValueError(f"Lead pages must also be story pages for {sid}.")
        for p in story["pages"]:
            expected[p].add(sid)
        for p in story.get("lead_pages", []):
            leads[p].add(sid)

    # For a sample, review predictions anchored on an audited page, plus
    # continuation records that contain text on those pages.
    extracted = {
        art["candidate_id"]: art for art in report["articles"]
        if set(art["pages"]) & set(pages)
    }
    judgments = decisions["articles"]
    if judgments.keys() - extracted.keys():
        raise ValueError("Decisions reference an article outside the audited extraction.")
    proposed = defaultdict(list)
    for cid, judgment in judgments.items():
        sid = judgment["story_id"]
        if sid is None:
            continue  # Reviewed as non-editorial, unrelated, or otherwise invalid.
        if sid not in stories:
            raise ValueError(f"Unknown reference story {sid}.")
        observed = {p for c in extracted[cid]["chunks"] for p in c["pages"]}
        sections = judgment["section_coverage"]
        if set(sections) != {str(p) for p in stories[sid]["pages"]}:
            raise ValueError(f"Supply verified body coverage for every reference page of {sid}.")
        for page, value in sections.items():
            if (type(value) not in (int, float) or not 0 <= value <= 1
                    or value and int(page) not in observed):
                raise ValueError(f"Invalid coverage value for {cid} on page {page}.")
        if type(judgment["mixed_text"]) is not bool:
            raise ValueError(f"mixed_text must be true or false for {cid}.")
        structure_correct = True
        if strict:
            for field in ("headline_correct", "reading_order_correct"):
                if type(judgment.get(field)) is not bool:
                    raise ValueError(f"Supply {field} for {cid}.")
            structure_correct = judgment["headline_correct"] and judgment["reading_order_correct"]
        if not judgment["mixed_text"] and structure_correct:
            proposed[sid].append((min(sections.values()), sum(sections.values()), cid, sections))

    # The strongest single match claims the story. Split and duplicate rows
    # do not increase recall or precision.
    matched = {}
    for sid, options in proposed.items():
        matched[sid] = max(options, key=lambda option: option[:3])
    recovered = {sid for sid, (minimum, _, _, _) in matched.items() if minimum >= 0.90}
    successful_pages = []
    page_results = {}
    for page, ids in sorted(expected.items()):
        found = {sid for sid in ids if sid in matched and matched[sid][3][str(page)] >= 0.90}
        passed = 10 * len(found) >= 9 * len(ids) and leads[page] <= found
        if passed:
            successful_pages.append(page)
        page_results[page] = {"expected_story_sections": len(ids), "complete_story_sections": len(found),
                              "missing_leads": sorted(leads[page] - found), "passed": passed}
    complete_review = set(judgments) == set(extracted)
    full_issue = len(pages) == source["source_pages"] and source["complete"]
    passed = (full_issue and complete_review and bool(stories) and bool(extracted)
              and 100 * len(successful_pages) >= 95 * len(expected)
              and 100 * len(recovered) >= 90 * len(stories)
              and 100 * len(recovered) >= 95 * len(extracted))
    return {
        "edition": source["edition"], "issue_date": source["issue_date"],
        "audited_pages": len(pages), "source_pages": source["source_pages"],
        "editorial_pages_passing": len(successful_pages), "editorial_pages_audited": len(expected),
        "editorial_page_coverage_pct": ratio(len(successful_pages), len(expected)),
        "articles_recovered": len(recovered), "reference_stories": len(stories),
        "article_recall_pct": ratio(len(recovered), len(stories)),
        "article_records_reviewed": len(judgments), "article_records_in_scope": len(extracted),
        "complete_article_precision_pct": ratio(len(recovered), len(extracted)),
        "recovered_candidates": {sid: matched[sid][2] for sid in sorted(recovered)},
        "missing_stories": sorted(stories.keys() - recovered),
        "unreviewed_candidates": sorted(extracted.keys() - judgments.keys()),
        "page_results": page_results,
        "gate": "pass" if passed else "fail" if full_issue and complete_review else "incomplete_audit",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extraction", "inventory", "decisions"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        result = score(*(json.loads(path.read_text(encoding="utf-8")) for path in
                         (args.extraction, args.inventory, args.decisions)))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Cannot evaluate: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["gate"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
