"""Check the V7 fixtures and V8 source-region changes on the November 28 PDFs."""

import argparse
from pathlib import Path

from benchmark_layout import read_json, write_json
from v7_regression import FIXTURES, check, records


def check_v8(edition, data, stage):
    initial = check(edition, data, stage)
    articles = records(data, stage, FIXTURES[edition])
    excluded = {"p001-r074", "p001-r083"} if edition == "main" else {"p001-r026"}
    body = {region_id for ids in articles.values() for region_id in ids}
    checks = initial["checks"]
    for item in sorted(excluded):
        checks[f"no_standalone_or_body_{item}"] = item not in articles and item not in body

    if stage == "mapping":
        first_page = next(page for page in data["pages"] if page["number"] == 1)
        evidence = first_page["region_provenance"]
        active = {region["id"] for region in first_page["regions"]}
        if edition == "main":
            aliases = {r["source_region_id"]: r["target_region_id"] for r in evidence["relations"]
                       if r["relation"] in {"contained", "duplicate"}}
            checks["mission360_aliases_in_provenance"] = all(aliases.get(item) == "p001-r071"
                                                            for item in excluded)
        else:
            checks["page_pointer_in_navigation_provenance"] = any(
                r["id"] == "p001-r026" and r["target_page"] == 4 for r in evidence["navigation"])
        checks["source_fragments_outside_active_regions"] = not bool(excluded & active)
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mapping", "extraction"))
    parser.add_argument("--main", required=True, type=Path)
    parser.add_argument("--district", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    editions = {name: check_v8(name, read_json(getattr(args, name)), args.stage) for name in FIXTURES}
    passed = all(row["passed"] == row["total"] for row in editions.values())
    write_json(args.output, {"stage": args.stage, "passed": passed, "editions": editions})
    for name, result in editions.items():
        print(f"{name} {args.stage}: {result['passed']}/{result['total']}")
        for fixture, ok in result["checks"].items():
            if not ok:
                print(f"  FAIL {fixture}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
