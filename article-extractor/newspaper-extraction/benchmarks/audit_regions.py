"""Read mapping and extraction JSON and report observed region decisions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


UNKNOWN = "unknown_without_matching_trace"
UNTYPED = "unknown_kind"


def load(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return result, hashlib.sha256(raw).hexdigest()


def nested_sources(value):
    if isinstance(value, dict):
        if isinstance(value.get("text_source"), str):
            yield value["text_source"]
        for child in value.values():
            yield from nested_sources(child)
    elif isinstance(value, list):
        for child in value:
            yield from nested_sources(child)


def region_ids(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"region_id", "headline_region_id", "subheading_region_id"} and isinstance(child, str):
                yield child
            else:
                yield from region_ids(child)
    elif isinstance(value, list):
        for child in value:
            yield from region_ids(child)


def mapping_index(mapping):
    pages, regions, traces, manual_panels = [], {}, {}, set()
    manual_candidates = set()
    for page in mapping["pages"]:
        number = page["number"]
        trace = page.get("decision_trace", {})
        for r in page["regions"]:
            regions[number, r["id"]] = r
            if r.get("text_source") == "manual" and r.get("article_id"):
                manual_candidates.add(r["article_id"])
        for row in trace.get("unassigned_regions", []):
            traces[number, row["region_id"]] = row
        manual_panels.update(trace.get("manual_panel_article_ids", []))
        provenance = page.get("region_provenance", {})
        sources = Counter(r.get("text_source") or "unrecorded" for r in page["regions"])
        metadata_sources = {
            group: dict(Counter(r.get("text_source") or "unrecorded" for r in provenance.get(group, [])))
            for group in ("aliases", "navigation")
        }
        orphans = [r for r in page["regions"] if not r.get("article_id")]
        decisions = trace.get("headline_decisions", [])
        dropped = [row for row in decisions if row["final_role"] != "standalone_candidate"]
        pages.append({"page": number, "trace_available": "decision_trace" in page,
                      "text_sources": dict(sources), "provenance_text_sources": metadata_sources,
                      "unassigned_by_kind": dict(Counter(r.get("kind") or UNTYPED for r in orphans)),
                      "story_region_unassigned_by_cause": dict(Counter(row["reason"] for row in trace.get("unassigned_regions", []))),
                      "headlines_not_selected_by_decision": dict(Counter(row["decision"] for row in dropped)),
                      "headlines_not_selected_by_final_role": dict(Counter(row["final_role"] for row in dropped)),
                      "headlines_not_selected": dropped})
    return pages, regions, traces, manual_panels, manual_candidates


def audit(
    mapping: dict[str, Any] | None = None, extraction: dict[str, Any] | None = None
) -> dict[str, Any]:
    if mapping is None and extraction is None:
        raise ValueError("Supply a mapping report or an extraction report.")
    result = {}
    regions, traces, manual_panels = {}, {}, set()
    trace_complete = False
    if mapping is not None:
        pages, regions, traces, manual_panels, manual_candidates = mapping_index(mapping)
        total = Counter()
        for page in pages:
            total.update(page["text_sources"])
        trace_complete = bool(pages) and all(page["trace_available"] for page in pages)
        result["mapping"] = {
            "text_sources": dict(total),
            "candidates_with_recorded_manual_text": len(manual_candidates),
            "manual_panel_candidates": len(manual_panels) if trace_complete else None,
            "trace_available_on_all_pages": trace_complete,
            "pages": pages,
        }
    if extraction is None:
        return result

    review_counts = Counter()
    for entry in extraction.get("review", []):
        if entry.get("reason") != "unassigned_region":
            continue
        region = entry.get("region", {})
        identifier = (region.get("page"), region.get("region_id"))
        source = regions.get(identifier, {})
        trace = traces.get(identifier, {})
        rule = trace.get("review_reason") or source.get("review_reason")
        cause = trace.get("reason") or ("region_review_rule" if rule else UNKNOWN)
        kind = source.get("kind") or trace.get("kind") or region.get("kind") or UNTYPED
        review_counts[identifier[0], kind, cause, rule or ""] += 1

    articles = extraction["articles"]
    manual_regions = {r["id"] for r in regions.values() if r.get("text_source") == "manual"}
    manual_panel_regions = {r["id"] for r in regions.values() if r.get("article_id") in manual_panels}
    manual_text = manual_panel_count = manual_either = 0
    for article in articles:
        sources = set(region_ids(article))
        has_manual_text = "manual" in nested_sources(article) or not manual_regions.isdisjoint(sources)
        has_manual_panel = (article.get("candidate_id") in manual_panels
                            or not manual_panel_regions.isdisjoint(sources))
        manual_text += has_manual_text
        manual_panel_count += has_manual_panel
        manual_either += has_manual_text or has_manual_panel
    result["extraction"] = {
        "issue": extraction["issue"],
        "accepted_articles": len(articles),
        "accepted_articles_with_recorded_manual_text": manual_text,
        "accepted_articles_without_recorded_manual_text": len(articles) - manual_text,
        "accepted_manual_panel_articles": manual_panel_count if trace_complete else None,
        "accepted_articles_without_manual_input": len(articles) - manual_either if trace_complete else None,
        "text_provenance_scope": "matching_mapping_and_extraction" if mapping is not None else "extraction_only",
        "unassigned_total": sum(review_counts.values()),
        "unassigned_table": [
            {"page": page, "kind": kind, "cause": cause, "count": count,
             **({"review_rule": rule} if rule else {})}
            for (page, kind, cause, rule), count in sorted(
                review_counts.items(), key=lambda pair: (pair[0][0] or 0, *pair[0][1:]))
        ],
    }
    return result


def compare_mapping(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    if before["settings"]["pdf_sha256"] != after["settings"]["pdf_sha256"]:
        raise ValueError("Comparison requires the same PDF hash.")
    left = {p["number"]: {k: v for k, v in p.items() if k != "decision_trace"} for p in before["pages"]}
    right = {p["number"]: {k: v for k, v in p.items() if k != "decision_trace"} for p in after["pages"]}
    changed = sorted(n for n in left.keys() | right.keys() if left.get(n) != right.get(n))
    return {"same_mapper_output": not changed, "changed_pages": changed}


def compare_extraction(before: dict[str, Any], after: dict[str, Any]) -> dict[str, bool]:
    if before["issue"]["pdf_sha256"] != after["issue"]["pdf_sha256"]:
        raise ValueError("Comparison requires the same PDF hash.")
    def relative_file_paths(value, root):
        if isinstance(value, list):
            return [relative_file_paths(item, root) for item in value]
        if isinstance(value, dict):
            return {key: child.removeprefix(root + "/")
                    if key == "file" and isinstance(child, str) and root else relative_file_paths(child, root)
                    for key, child in value.items()}
        return value

    def accepted(report):
        path = report["issue"].get("mapping_path")
        root = str(Path(path).parent) if path else ""
        rows = []
        for article in report["articles"]:
            row = {k: v for k, v in article.items() if k != "id"}
            if "chunks" in row:
                row["chunks"] = [{k: v for k, v in chunk.items() if k != "id"} for chunk in row["chunks"]]
            rows.append(relative_file_paths(row, root))
        return rows

    def review(report):
        path = report["issue"].get("mapping_path")
        return relative_file_paths(report.get("review"), str(Path(path).parent) if path else "")

    return {"same_accepted_articles": accepted(before) == accepted(after),
            "same_review_entries": review(before) == review(after)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--extraction", type=Path)
    parser.add_argument("--mapping-from-report", action="store_true")
    parser.add_argument("--compare-mapping", nargs=2, type=Path, metavar=("OFF", "ON"))
    parser.add_argument("--compare-extraction", nargs=2, type=Path, metavar=("OFF", "ON"))
    args = parser.parse_args()
    try:
        checks = {}
        if args.compare_mapping:
            checks.update(compare_mapping(*(load(path)[0] for path in args.compare_mapping)))
        if args.compare_extraction:
            checks.update(compare_extraction(*(load(path)[0] for path in args.compare_extraction)))
        extraction = load(args.extraction)[0] if args.extraction else None
        path = args.mapping
        if args.mapping_from_report:
            if extraction is None or path:
                raise ValueError("--mapping-from-report requires --extraction and no --mapping.")
            path = Path(extraction["issue"]["mapping_path"])
        mapping = None
        if path:
            mapping, digest = load(path)
            if extraction and (extraction["issue"].get("mapping_sha256") != digest or
                               extraction["issue"].get("pdf_sha256") != mapping["settings"]["pdf_sha256"]):
                raise ValueError("Mapping file does not match the extraction report's mapping and PDF hashes.")
        report = audit(mapping, extraction) if mapping is not None or extraction is not None or not checks else {}
        if checks:
            report["comparison"] = checks
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if any(value is False for value in checks.values()) else 0
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"audit_regions: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
