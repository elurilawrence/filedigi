"""Publish Andhra V9 extraction records after conservative continuation assembly."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from andhra_story_v9 import VERSION, headline_score
from andhra_regions import text_key

JSON = dict[str, Any]


def chunk_keys(article: JSON) -> set[tuple[int, str]]:
    return {(r["page"], r["region_id"]) for c in article["chunks"] for r in c["source_regions"]}


def eligible_pair(source: JSON, target: JSON) -> bool:
    source_pages = source["pages"]
    target_pages = target["pages"]
    if len(source_pages) != 1 or len(target_pages) != 1 or source_pages == target_pages:
        return False
    if not source["chunks"] or not target["chunks"] or chunk_keys(source) & chunk_keys(target):
        return False
    for article in (source, target):
        page = article["pages"][0]
        if any(c["pages"] != [page] or not c["source_regions"] or not c["text"].strip()
               or any(r["page"] != page for r in c["source_regions"]) for c in article["chunks"]):
            return False
    left = [text_key(c["text"]) for c in source["chunks"]]
    right = [text_key(c["text"]) for c in target["chunks"]]
    # Recurring cover summaries can repeat the opening prose. Preserve both
    # originals for review where this cannot be distinguished safely.
    return not any(min(len(a), len(b)) >= 85
                   and (a in b or b in a or headline_score(a[:360], b[:360]) > .90)
                   for a in left for b in right)


def merge_fragments(source: JSON, target: JSON, evidence: JSON) -> None:
    first_ids = {r["region_id"] for r in source["assets"]}
    source["assets"].extend(r for r in target["assets"] if r["region_id"] not in first_ids)
    for chunk in target["chunks"]:
        chunk["id"] = sha256(f"{source['id']}:{chunk['id']}".encode()).hexdigest()
        chunk["position"] = len(source["chunks"]) + 1
        source["chunks"].append(chunk)
    source["pages"] = sorted(set(source["pages"]) | set(target["pages"]))
    source["continuation_sources"] = [{
        "article_id": target["id"], "candidate_id": target["candidate_id"],
        "headline_source": target["headline_source"], "jump_region_id": evidence["region_id"],
        "source_page": evidence["source_page"], "target_page": evidence["target_page"],
    }]


def verify_repaired_ownership(mapping: JSON, accepted: dict[str, JSON], review: list[JSON]) -> set[str]:
    """Check that changed ownership survived validation, using source IDs rather than text guesses."""
    held: set[str] = set()
    for page in mapping["pages"]:
        repairs = page.get("story_v9", {}).get("ownership", [])
        if not repairs:
            continue
        regions = {r["id"]: r for r in page["regions"]}
        candidates = {a["id"]: a for a in page["articles"]}
        touched = {event.get(key) for event in repairs for key in ("article_id", "prior_article_id")}
        for article_id in touched & accepted.keys() & candidates.keys():
            record = accepted[article_id]
            ordered = list(dict.fromkeys(r["region_id"] for c in record["chunks"] for r in c["source_regions"]
                                         if r["page"] == page["number"]))
            actual = {(page["number"], rid) for rid in ordered}
            actual.update((asset["page"], asset["region_id"]) for asset in record["assets"])
            missing, wrong = set(), set()
            for event in repairs:
                rid = event["region_id"]
                region = regions.get(rid)
                if region is None or region["kind"] not in {"text", "list_item", "picture"}:
                    continue
                key = page["number"], rid
                owner = region.get("article_id")
                if owner == article_id and key not in actual:
                    missing.add(rid)
                if owner != article_id and key in actual:
                    wrong.add(rid)
            candidate = candidates[article_id]
            body = [rid for rid in candidate["block_ids"] if rid in ordered and regions[rid]["kind"] in {"text", "list_item"}]
            out_of_order = body != [rid for rid in ordered if rid in body]
            if missing or wrong or out_of_order:
                held.add(article_id)
                review.append({"type": "article", "reason": "v9_ownership_mismatch", "article_id": article_id,
                               "missing_region_ids": sorted(missing), "wrong_region_ids": sorted(wrong),
                               "wrong_reading_order": out_of_order,
                               "validated_fragment": record})
    return held


def assemble(mapping: JSON, validated: JSON) -> JSON:
    report = deepcopy(validated)
    accepted = {a["candidate_id"]: a for a in report["articles"]}
    candidates = {a["id"]: a for p in mapping["pages"] for a in p["articles"]}
    links = defaultdict(list)
    for row in mapping["v9_story_links"]:
        if row.get("article_id") in candidates:
            links[row["article_id"]].append(row)
    diagnostics = []
    ownership_held = verify_repaired_ownership(mapping, accepted, report["review"])
    held = set(ownership_held)
    merged: set[str] = set()
    target_claims = Counter(row["target_article_id"] for rows in links.values() for row in rows
                            if row["status"] == "confirmed")
    destination_pages = {p["number"] for p in mapping["pages"]}
    for source_id, evidence in links.items():
        source = accepted.get(source_id) if source_id not in held else None
        confirmations = [row for row in evidence if row["status"] == "confirmed"]
        eligible = len(confirmations) == 1
        chosen = confirmations[0] if eligible else None
        target_id = chosen["target_article_id"] if chosen is not None else None
        target = accepted.get(target_id) if target_id not in held else None
        # An in-range competing pointer still prevents automatic assembly.
        competing = {row["target_page"] for row in evidence if row["target_page"] in destination_pages}
        row = {"source_candidate_id": source_id, "target_candidate_id": target_id}
        if (source and target and chosen and target_claims[target_id] == 1
                and target_id not in links and competing == {chosen["target_page"]}
                and source["headline_source"]["page"] == chosen["source_page"]
                and target["headline_source"]["page"] == chosen["target_page"]
                and eligible_pair(source, target)):
            merge_fragments(source, target, chosen)
            merged.add(target_id)
            row.update(status="merged", reason="validated_unique_continuation")
        else:
            row.update(status="needs_review", reason=(
                "source_requires_validation" if source is None else "continuation_unresolved"))
            if source is not None:
                held.add(source_id)
                candidate = candidates[source_id]
                report["review"].append({
                    "type": "article", "reason": "continuation_unresolved", "article_id": source_id,
                    "issues": ["continuation_unresolved"],
                    "fragments": [{"candidate_id": source_id, "page": candidate["page"],
                                   "headline_region_id": candidate["headline_region_id"],
                                   "headline": source["headline"], "block_ids": candidate["block_ids"]}],
                    "validated_fragment": source,
                    "continuation_evidence": evidence,
                })
        diagnostics.append(row)
    report["articles"] = [a for a in accepted.values() if a["candidate_id"] not in held | merged]
    report["summary"].update(articles_ready=len(report["articles"]),
                             chunks=sum(len(a["chunks"]) for a in report["articles"]),
                             photos=sum(len(a["assets"]) for a in report["articles"]),
                             review_items=len(report["review"]))
    report["diagnostics"]["review_by_reason"] = dict(Counter(r["reason"] for r in report["review"]))
    report["diagnostics"]["story_v9"] = {
        "version": VERSION, "assembly": diagnostics, "merged_links": len(merged),
        "held_fragments": len(held), "held_ownership_mismatches": len(ownership_held),
        "orphan_jumps": [row for row in mapping["v9_story_links"] if row.get("article_id") is None],
    }
    return report


def write_report(path: Path, data: JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            json.dump(data, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
            temp.flush()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validated", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, help="Defaults to the validated report's mapping path.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.validated.read_text(encoding="utf-8"))
    issue = report["issue"]
    mapping_path = args.mapping or Path(issue["mapping_path"])
    if args.output.resolve() in (args.validated.resolve(), mapping_path.resolve()):
        parser.error("Use a separate output file for V9 extraction.")
    raw = mapping_path.read_bytes()
    mapping = json.loads(raw)
    settings = mapping["settings"]
    if (settings.get("andhra_prabha_layout_version") != 9 or "v9_story_links" not in mapping
            or settings["parameters"].get("andhra_story_v9") != VERSION):
        parser.error("A mapping produced with ARTICLE_ANDHRA_STORY_V9=1 is required.")
    if issue.get("publisher") != "andhra-prabha" or not issue.get("complete"):
        parser.error("Supply a validated, complete Andhra Prabha issue.")
    if (sha256(raw).hexdigest() != issue["mapping_sha256"]
            or settings["pdf_sha256"] != issue["pdf_sha256"]):
        parser.error("The validated extraction and mapping fingerprints differ.")
    if report.get("diagnostics", {}).get("story_v9") is not None:
        parser.error("Supply the original validated extraction report.")
    result = assemble(mapping, report)
    result["issue"]["mapping_path"] = str(mapping_path.resolve())
    write_report(args.output, result)
    print(json.dumps({"summary": result["summary"], "v9": {
        k: result["diagnostics"]["story_v9"][k] for k in ("merged_links", "held_fragments", "held_ownership_mismatches")
    }}, ensure_ascii=False))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
