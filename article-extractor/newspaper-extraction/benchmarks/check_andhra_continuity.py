"""Check article ownership and order on reviewed mapping and extraction fixtures."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

# Region IDs refer to the pinned detector output for this exact regression PDF.
GUNTUR_REFERENCE = {
    "pdf_sha256": "c1e7a8544c13db773ffe91e348d7d63850570da88e1cd25fd7c3d48aedf1c83c",
    "stories": [{
        "page": 11,
        "headline_region_id": "p011-r006",
        "ordered_body_ids": ["p011-r011", "p011-r021", "p011-r027", "p011-r016", "p011-r020",
                             "p011-r026", "p011-r032", "p011-r013", "p011-r017", "p011-r022"],
        "retired_headline_ids": ["p011-r008", "p011-r010", "p011-r015",
                                 "p011-r023", "p011-r024", "p011-r029"],
        "foreign_body_ids": ["p011-r036", "p011-r040", "p011-r044", "p011-r049", "p011-r050"],
    }],
}


def mapping_story_records(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"page": page["number"], "headline": a["headline_region_id"],
             "regions": a.get("ordered_region_ids", a["block_ids"])}
            for page in mapping["pages"] for a in page["articles"]]


def extraction_story_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"page": a["headline_source"]["page"], "headline": a["headline_source"]["region_id"],
             "regions": list(dict.fromkeys(r["region_id"] for chunk in a["chunks"]
                                            for r in chunk["source_regions"]))}
            for a in report["articles"]]


def checks(records: list[dict[str, Any]], reference: dict[str, Any]) -> dict[str, Any]:
    stories = []
    for story in reference["stories"]:
        page = story["page"]
        headline = story["headline_region_id"]
        page_records = [r for r in records if r["page"] == page]
        targets = [r for r in page_records if r["headline"] == headline]
        regions = targets[0]["regions"] if len(targets) == 1 else []
        expected = story["ordered_body_ids"]
        missing = [region_id for region_id in expected if region_id not in regions]
        left = set(expected)
        in_order = [r for r in regions if r in left] == expected
        foreign = sorted(set(story.get("foreign_body_ids", [])) & set(regions))
        retired = sorted(set(story.get("retired_headline_ids", [])) & {r["headline"] for r in page_records})
        competed = sorted(left & {r for row in page_records if row["headline"] != headline for r in row["regions"]})
        stories.append({
            "page": page, "headline_region_id": headline, "matching_records": len(targets),
            "missing": missing, "ordered": in_order, "wrong_article_regions": foreign,
            "subheadlines_still_standalone": retired, "body_regions_shared_with_other_articles": competed,
            "passed": len(targets) == 1 and not (missing or foreign or retired or competed) and in_order,
        })
    return {"passed": bool(stories) and all(row["passed"] for row in stories), "stories": stories}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--extraction", type=Path)
    parser.add_argument("--baseline", type=Path, help="Optional baseline mapping from the same PDF")
    parser.add_argument("--reference", type=Path, help="Use a separately reviewed region reference")
    args = parser.parse_args()
    try:
        raw = args.mapping.read_bytes()
        mapping = json.loads(raw)
        ref = json.loads(args.reference.read_bytes()) if args.reference else GUNTUR_REFERENCE
        pdf = ref["pdf_sha256"]
        if mapping["settings"]["pdf_sha256"] != pdf:
            raise ValueError("The reference and mapping must use the same PDF SHA-256.")
        result = {"mapping": checks(mapping_story_records(mapping), ref)}
        if args.baseline:
            baseline = json.loads(args.baseline.read_bytes())
            if baseline["settings"]["pdf_sha256"] != pdf:
                raise ValueError("The baseline must use the same PDF SHA-256.")
            result["baseline"] = checks(mapping_story_records(baseline), ref)
        if args.extraction:
            extraction = json.loads(args.extraction.read_bytes())
            if (extraction["issue"]["pdf_sha256"] != pdf
                    or extraction["issue"]["mapping_sha256"] != sha256(raw).hexdigest()):
                raise ValueError("The extraction report must come from this exact mapping.")
            result["extraction"] = checks(extraction_story_records(extraction), ref)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if all(value["passed"] for key, value in result.items() if key != "baseline") else 1
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"continuity: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
