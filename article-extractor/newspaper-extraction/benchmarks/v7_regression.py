"""Check source-region ownership on the exact November 28 issues."""
import argparse
from pathlib import Path

from benchmark_layout import read_json, write_json


FIXTURES = {
    "main": {
        "sha": "461b33f05fd9e19278805f63eb91ccf456b04f09031524f40c556444e063134d",
        "absent": ("p001-r130", "p010-r060", "p010-r105", "p010-r107"),
        "excluded": ("p001-r130", "p001-r131", "p001-r133", "p001-r145"),
        "stories": {
            "mission360_body": ("p001-r071", ["p001-r092"]),
            "gandikota_body": ("p005-r019", ["p005-r026"]),
            "cricket_subsection": ("p010-r023", ["p010-r064"]),
            "festival_reading_order": ("p010-r104", ["p010-r112", "p010-r118"]),
        },
    },
    "district": {
        "sha": "c1e7a8544c13db773ffe91e348d7d63850570da88e1cd25fd7c3d48aedf1c83c",
        "absent": ("p021-r005",),
        "excluded": ("p021-r059", "p021-r060"),
        "stories": {
            "second_phase_election_body": ("p001-r045", ["p001-r057"]),
            "cpi_both_columns": ("p021-r008", ["p021-r015", "p021-r021"]),
            "transport_body": ("p021-r048", ["p021-r061"]),
        },
    },
}


def records(data, stage, fixture):
    metadata = data["settings" if stage == "mapping" else "issue"]
    if metadata["pdf_sha256"] != fixture["sha"]:
        raise ValueError("The input PDF hash differs from the regression fixture.")
    if stage == "mapping":
        return {a["headline_region_id"]: a["block_ids"]
                for page in data["pages"] for a in page["articles"]}
    return {a["candidate_id"].removeprefix("a-"): [
                source["region_id"] for chunk in a["chunks"] for source in chunk.get("source_regions", ())
            ] for a in data["articles"]}


def check(edition, data, stage):
    fixture = FIXTURES[edition]
    articles = records(data, stage, fixture)
    checks = {}
    for region_id in fixture["absent"]:
        checks[f"no_standalone_{region_id}"] = region_id not in articles
    all_body = {item for blocks in articles.values() for item in blocks}
    for region_id in fixture["excluded"]:
        checks[f"no_editorial_content_{region_id}"] = region_id not in all_body and region_id not in articles
    for name, (heading, expected) in fixture["stories"].items():
        body = articles.get(heading, [])
        positions = [body.index(part) for part in expected if part in body]
        checks[name] = len(positions) == len(expected) and positions == sorted(positions)
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mapping", "extraction"))
    parser.add_argument("--main", required=True, type=Path)
    parser.add_argument("--district", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    editions = {name: check(name, read_json(getattr(args, name)), args.stage) for name in FIXTURES}
    passed = all(row["passed"] == row["total"] for row in editions.values())
    write_json(args.output, {"stage": args.stage, "passed": passed, "editions": editions})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
