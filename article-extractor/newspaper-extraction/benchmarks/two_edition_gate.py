"""Prepare review references and score the accepted output of two editions."""
import argparse
from pathlib import Path

from benchmark_layout import compact, fingerprint, ordered, read_json, scores, source_records, write_json


EDITIONS = ("main", "district")
TARGET = 0.65
METRICS = ("complete_story_precision", "complete_story_recall")


def report_path(output, name):
    return output / name / "extraction.json"


def reference_path(output, name):
    return output / "references" / f"{name}.json"


def edition_inputs(output, name):
    extraction = read_json(report_path(output, name))
    issue = extraction["issue"]
    if issue.get("publisher") != "andhra-prabha" or issue.get("kind") != name:
        raise ValueError(f"Unexpected publisher or edition kind for {name}.")
    if issue.get("complete") is not True or issue["mapped_pages"] != issue["source_pages"]:
        raise ValueError(f"{name} extraction does not cover the full source PDF.")
    pdf = Path(issue["source_pdf"])
    return extraction, fingerprint(pdf)


def prepare(output):
    for name in EDITIONS:
        extraction, digest = edition_inputs(output, name)
        issue = extraction["issue"]
        if digest != issue["pdf_sha256"]:
            raise ValueError(f"{name} extraction and source PDF hashes differ.")
        count = issue["source_pages"]
        pages = sorted({1, (count + 1) // 2, count})
        path = reference_path(output, name)
        if path.exists():
            if read_json(path)["pdf_sha256"] != digest:
                raise ValueError(f"{path} belongs to a different PDF.")
        else:
            write_json(path, {"edition": issue.get("edition", name), "pdf_sha256": digest,
                              "pages": [{"page": page, "reviewed": False, "articles": []}
                                        for page in pages]})
        print(f"{name}: {path}; sample pages {pages}")


def validated_reference(path, issue):
    ref = read_json(path)
    pages = ref["pages"]
    required = sorted({1, (issue["source_pages"] + 1) // 2, issue["source_pages"]})
    if sorted(page["page"] for page in pages) != required:
        raise ValueError(f"{path} must cover the preselected pages {required}.")
    if any(not page.get("reviewed") or page.get("scope_boxes") for page in pages):
        raise ValueError(f"{path} needs reviewed full-page annotations.")
    articles = [article for page in pages for article in page["articles"]]
    if not articles or len({article["id"] for article in articles}) != len(articles):
        raise ValueError(f"{path} needs articles with unique IDs.")
    for article in articles:
        anchors = article["ordered_anchors"]
        if not compact(article["headline"]) or not compact(article["body"]) or len(anchors) < 3:
            raise ValueError(f"{path}: each article needs a headline, body, and three ordered anchors.")
        if len({compact(anchor) for anchor in anchors if compact(anchor)}) < 3:
            raise ValueError(f"{path}: each article needs three distinct non-empty anchors.")
        if not ordered(anchors, compact(article["body"])):
            raise ValueError(f"{path}: {article['id']} has anchors out of order in its reference body.")
    return ref


def assess(output):
    results = {}
    dates = set()
    complete = 0
    for name in EDITIONS:
        try:
            extraction, digest = edition_inputs(output, name)
            dates.add(extraction["issue"]["issue_date"])
            reference = validated_reference(reference_path(output, name), extraction["issue"])
            if reference["pdf_sha256"] != digest:
                raise ValueError("Reference PDF hash does not match extraction PDF.")
            records = source_records("extraction", extraction, digest)
            result = scores(reference, records, max_cer=0.15)
            passed = all(result[field] is not None and result[field] >= TARGET for field in METRICS)
            results[name] = {"status": "pass" if passed else "below_target",
                             "pdf_sha256": digest, "sample_pages": [p["page"] for p in reference["pages"]], **result}
            complete += 1
        except (KeyError, TypeError, ValueError, OSError) as exc:
            results[name] = {"status": "pending_reference", "reason": str(exc)}

    status = "pending_reference"
    if len(dates) > 1:
        raise ValueError("Main and district extraction reports belong to different dates.")
    if complete == len(EDITIONS):
        status = "pass" if all(row["status"] == "pass" for row in results.values()) else "below_target"
    output_file = output / "two-edition-score.json"
    write_json(output_file, {"status": status, "threshold": TARGET, "scope": "preselected full pages",
                            "editions": results})
    print(f"{status}: {output_file}")
    return {"pass": 0, "below_target": 1, "pending_reference": 2}[status]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.output)
        else:
            raise SystemExit(assess(args.output))
    except (KeyError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
