#!/usr/bin/env python3
"""Recover held articles using targeted OCR of the verified original PDF."""
from argparse import ArgumentParser
from collections import Counter, OrderedDict
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

EXTRACTOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTRACTOR))
import mapping as mapper
import pypdfium2 as pdfium
from assemble import assemble, HEADINGS, BODY
from structure_layout import area, contains
from structure_ocr import compare_crops, number_signature
from structure_pixel_ocr import aligned_lines, canonical, reread_region


def regions_of(data):
    return {r["id"]: r for page in data["pages"] for r in page["regions"]}


def articles_of(data):
    return {a["id"]: a for page in data["pages"] for a in page["articles"]}


def accepted_content(result):
    """Ignore only the new validation directory prefix in photo paths."""
    result_by_id = {}
    for article in result["articles"]:
        row = deepcopy(article)
        for asset in row["assets"]:
            asset["file"] = Path(asset["file"]).name
        result_by_id[row["candidate_id"]] = row
    return result_by_id


def protected_regions(data, accepted):
    regions = regions_of(data)
    owners = set(accepted)
    for item in accepted.values():
        refs = [item["headline_source"], *item["assets"]]
        for chunk in item["chunks"]:
            refs.extend(chunk["source_regions"])
        for asset in item["assets"]:
            if asset.get("caption"):
                refs.append(asset["caption"])
        owners.update(regions[ref["region_id"]].get("article_id") for ref in refs if ref["region_id"] in regions)
    return {r["id"] for r in regions.values() if r.get("article_id") in owners and r.get("article_id")}


def held_cases(data, report):
    regions = regions_of(data)
    protected = protected_regions(data, accepted_content(report))
    rows = []
    for review in report["review"]:
        if review["reason"] != "article_requires_review":
            continue
        case = {"article_id": review["article_id"], "issues": review["issues"],
                "targets": [], "pairs": [], "low_confidence": []}
        reason = None
        for issue in review["issues"]:
            name, *ids = issue.split(":")
            if name not in {"low_ocr_confidence", "overlapping_text"}:
                reason = "requires_layout_or_other_review"
                continue
            if any(rid not in regions for rid in ids) or len(ids) != (2 if name == "overlapping_text" else 1):
                reason = "invalid_review_reference"
                continue
            case["targets"].extend(ids)
            if name == "low_ocr_confidence":
                case["low_confidence"].append(ids[0])
            else:
                case["pairs"].append(sorted(ids))
                a, b = (regions[rid] for rid in ids)
                if not a.get("article_id") or a.get("article_id") != b.get("article_id"):
                    reason = "competing_article_owners"
                elif conflicting_numbers(a, b):
                    reason = "overlapping_numeric_disagreement"
        case["targets"] = sorted(set(case["targets"]))
        case["pairs"] = [list(pair) for pair in sorted({tuple(pair) for pair in case["pairs"]})]
        case["low_confidence"] = sorted(set(case["low_confidence"]))
        if any(rid in protected for rid in case["targets"]):
            reason = "previously_accepted_source_protected"
        elif any(not regions[rid].get("article_id") for rid in case["targets"]):
            reason = "missing_article_owner"
        elif any(regions[rid].get("ocr_recovery") or regions[rid].get("pixel_ocr_recovery")
                 or regions[rid].get("verified_layout") or regions[rid].get("review_reason")
                 or regions[rid].get("text_source") != "tesseract"
                 for rid in case["targets"]):
            reason = "prior_recovery_or_non_ocr_source"
        case["skip_reason"] = reason
        rows.append(case)
    return rows


def conflicting_numbers(a, b):
    for x in a.get("ocr_lines", []):
        for y in b.get("ocr_lines", []):
            if (area(x["bbox"]) > 0 and area(y["bbox"]) > 0
                    and contains(x["bbox"], y["bbox"]) >= 0.80
                    and contains(y["bbox"], x["bbox"]) >= 0.80
                    and number_signature(x["text"]) != number_signature(y["text"])):
                return True
    return False


def resolve_pair(data, pair):
    """Retire redundant same-owner crops only after fresh line agreement."""
    regions = regions_of(data)
    articles = articles_of(data)
    a, b = (regions[rid] for rid in pair)
    if a.get("duplicate_of") == b["id"] or b.get("duplicate_of") == a["id"]:
        return True
    if not a.get("article_id") or a.get("article_id") != b.get("article_id"):
        return False
    article = articles[a["article_id"]]
    main_id = article["headline_region_id"]
    if main_id in pair:
        full = a if a["id"] == main_id else b
        short = b if full is a else a
    else:
        full, short = sorted((a, b), key=lambda r: (len(r.get("ocr_lines", [])),
                               area(r["bbox"]), r.get("layout_score") or 0), reverse=True)
    if short["id"] not in article["block_ids"] or short["id"] == main_id:
        return False
    if full["kind"] not in HEADINGS | BODY or short["kind"] not in HEADINGS | BODY:
        return False
    # The short crop cannot be a separate source article or a photo caption.
    if any(x["headline_region_id"] == short["id"] for x in articles.values()):
        return False
    if (canonical(full["text"]) == canonical(short["text"])
            and contains(full["bbox"], short["bbox"]) >= 0.80
            and contains(short["bbox"], full["bbox"]) >= 0.80
            and aligned_lines(full["ocr_lines"], short["ocr_lines"])):
        matches = [{"line_index": i, "alternate_line_index": i, "method": "pixel_exact"}
                   for i in range(len(full["ocr_lines"]))]
    else:
        matches = compare_crops(short, full)
        if not matches or any(x["method"] not in {"exact", "clipped_prefix"} for x in matches):
            return False
    full.setdefault("ocr_recovery", []).append({
        "alternate_region_id": short["id"], "line_matches": matches,
        "method": "corroborated_pixel_ocr",
    })
    short["ocr_original_owner"] = short.pop("article_id")
    short["review_reason"] = "duplicate_detection"
    short["duplicate_of"] = full["id"]
    article["block_ids"] = [rid for rid in article["block_ids"] if rid != short["id"]]
    return True


def refresh_articles(data, owner_ids):
    regions = regions_of(data)
    articles = articles_of(data)
    for owner in owner_ids:
        a = articles[owner]
        a["headline"] = regions[a["headline_region_id"]]["text"]
        a["status"] = "candidate"
        mapper.write_article_content(a, [regions[rid] for rid in a["block_ids"]])
        if "ordered_region_ids" in a:
            a["ordered_region_ids"] = list(a["block_ids"])


class PixelReader:
    def __init__(self, document, data, output, limit):
        self.document = document
        self.data = data
        self.output = output
        self.limit = limit
        self.cache = {}
        self.images = OrderedDict()
        self.sizes = {p["number"]: p["size"] for p in data["pages"]}
        self.params = data["settings"]["parameters"]

    def image(self, number):
        if number not in self.images:
            with closing(self.document[number - 1]) as page:
                scale = min(self.params["dpi"] / 72, 4400 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
            if list(image.size) != self.sizes[number]:
                raise ValueError(f"Rendered dimensions differ on page {number}.")
            self.images[number] = image
            while len(self.images) > 2:
                self.images.popitem(last=False)
        self.images.move_to_end(number)
        return self.images[number]

    def read(self, region):
        rid = region["id"]
        if rid in self.cache:
            return self.cache[rid]
        if len(self.cache) >= self.limit:
            return {"status": "held", "reason": "region_budget_reached"}, None
        if not rid or not all(c.isascii() and (c.isalnum() or c == "-") for c in rid):
            raise ValueError("Invalid region identifier.")
        image = self.image(region["page"])
        target = self.output / "ocr_targets" / f"{rid}.png"
        image.crop(region["bbox"]).save(target)
        try:
            record, candidate = reread_region(image, region, self.params["languages"], mapper.ocr)
        except (subprocess.TimeoutExpired, RuntimeError, ValueError, OSError) as exc:
            record = {"status": "held", "reason": "ocr_pass_error", "error": type(exc).__name__}
            candidate = None
        record["region_id"] = rid
        record["page"] = region["page"]
        record["bbox"] = region["bbox"]
        record["crop"] = str(target.relative_to(self.output))
        self.cache[rid] = record, candidate
        print(f"OCR region {rid}: {record['status']} ({record.get('reason') or 'two passes agree'})", flush=True)
        return self.cache[rid]


def recover_cases(data, report, output, reader):
    """Evaluate each proposed repair against actual assembly, and roll back failures."""
    current = deepcopy(data)
    accepted = accepted_content(report)
    cases = held_cases(data, report)
    scratch = output / ".proposal.json"
    try:
        for case in cases:
            root = case["article_id"]
            case["status"] = "held"
            if case.get("skip_reason"):
                case["reason"] = case["skip_reason"]
                continue
            if root in accepted:
                case.update(status="recovered", reason="recovered_by_prior_case")
                continue
            existing = regions_of(current)
            fresh = {}
            case["attempted"] = []
            for rid in case["targets"]:
                diagnostic, proposal = reader.read(existing[rid])
                case["attempted"].append({"region_id": rid, "status": diagnostic["status"],
                                          "reason": diagnostic.get("reason")})
                if proposal is not None:
                    fresh[rid] = proposal
            if len(fresh) != len(case["targets"]):
                case["reason"] = "fresh_ocr_not_corroborated"
                continue
            candidate = deepcopy(current)
            by_id = regions_of(candidate)
            owners = {by_id[rid]["article_id"] for rid in fresh}
            for rid, proposal in fresh.items():
                by_id[rid].update(deepcopy(proposal))
            if not all(resolve_pair(candidate, pair) for pair in case["pairs"]):
                case["reason"] = "fresh_overlaps_still_disagree"
                continue
            refresh_articles(candidate, owners)
            mapper.write_json(scratch, candidate)
            try:
                result = assemble(scratch)
            except (ValueError, KeyError, TypeError) as exc:
                case.update(reason="candidate_assembly_error", error=type(exc).__name__)
                continue
            new = accepted_content(result)
            if any(new.get(cid) != article for cid, article in accepted.items()):
                case["reason"] = "accepted_content_would_change"
                continue
            if root not in new:
                case["reason"] = "assembly_still_requires_review"
                continue
            current, accepted = candidate, new
            case.update(status="recovered", reason="assembly_accepted_with_previous_content_preserved")
        # Inspect skipped conflict pixels after eligible repair attempts. These
        # readings are diagnostics only, even if both passes agree.
        original_regions = regions_of(data)
        protected = protected_regions(data, accepted_content(report))
        for case in cases:
            if case.get("skip_reason") not in {"competing_article_owners",
                                               "overlapping_numeric_disagreement",
                                               "requires_layout_or_other_review"}:
                continue
            case["diagnostic_only"] = []
            for rid in case["targets"]:
                region = original_regions[rid]
                if rid in protected or region.get("ocr_recovery") or region.get("pixel_ocr_recovery"):
                    continue
                diagnostic, _ = reader.read(region)
                case["diagnostic_only"].append({"region_id": rid, "status": diagnostic["status"],
                                                "reason": diagnostic.get("reason")})
    finally:
        scratch.unlink(missing_ok=True)
    return current, cases


def summary(report):
    return {
        "articles_ready": len(report["articles"]),
        "chunks": sum(len(article["chunks"]) for article in report["articles"]),
        "photos": sum(len(article["assets"]) for article in report["articles"]),
        "review_items": len(report["review"]),
        "held_articles": sum(row["reason"] == "article_requires_review" for row in report["review"]),
        "review_by_reason": dict(Counter(row["reason"] for row in report["review"])),
    }


def copy_assets(data, source, output):
    for region in regions_of(data).values():
        if region["kind"] != "picture" or not region.get("file"):
            continue
        relative = Path(region["file"])
        old = (source.parent / relative).resolve()
        new = (output / relative).resolve()
        if relative.is_absolute() or not old.is_relative_to(source.parent) or not new.is_relative_to(output):
            raise ValueError("Unsafe relative photo path.")
        if old.is_file():
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, new)


def load_source(path, pdf):
    original_bytes = path.read_bytes()
    data = json.loads(original_bytes)
    settings = data["settings"]
    if settings.get("structure_layout_version") != 3 or settings.get("parameters", {}).get("layout_mode") != "structure":
        raise ValueError("Supply a structure revision 3 mapping.")
    if settings.get("pixel_recovery_version"):
        raise ValueError("Supply the original pre-recovery mapping.")
    pdf = (pdf or Path(data["source_pdf"])).resolve()
    if mapper.file_hash(pdf) != settings["pdf_sha256"]:
        raise ValueError("Original PDF SHA-256 differs from the mapped source.")
    report = json.loads(path.with_name("extraction.json").read_bytes())
    if report["issue"].get("mapping_sha256") != sha256(original_bytes).hexdigest():
        raise ValueError("Extraction report belongs to a different mapping.")
    actual = assemble(path)
    if (accepted_content(actual) != accepted_content(report) or actual["review"] != report["review"]):
        raise ValueError("Stored report differs from default assembly; use an unreviewed mapping and report.")
    return data, report, pdf, sha256(original_bytes).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path, help="Revision-3 mapping.json with a sibling extraction.json")
    parser.add_argument("--pdf", type=Path, help="Override original PDF location if moved")
    parser.add_argument("--max-regions", type=int, default=16, help="Maximum regions to re-read (two passes per region)")
    parser.add_argument("--plan-only", action="store_true", help="List targeted cases without OCR")
    args = parser.parse_args()
    if not 1 <= args.max_regions <= 100:
        parser.error("--max-regions must be 1..100")
    source = args.mapping.resolve()
    data, previous, pdf, mapping_digest = load_source(source, args.pdf)
    plan = held_cases(data, previous)
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    languages = data["settings"]["parameters"]["languages"]
    installed = set(subprocess.run(["tesseract", "--list-langs"], capture_output=True,
                                   text=True, check=True).stdout.splitlines()[1:])
    missing = set(languages.split("+")) - installed
    if missing:
        parser.error("Missing Tesseract language files: " + ", ".join(sorted(missing)))
    directory = EXTRACTOR / "validation"
    directory.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="pixel-recovery-", dir=directory))
    (output / "ocr_targets").mkdir()
    copy_assets(data, source, output)
    print(f"Recovery directory: {output}", flush=True)
    with pdfium.PdfDocument(pdf) as document:
        if len(document) != data["summary"]["source_pages"]:
            raise ValueError("PDF page count differs from mapping.")
        reader = PixelReader(document, data, output, args.max_regions)
        updated, cases = recover_cases(data, previous, output, reader)
        audit = {"cases": cases, "regions": [record for record, _ in reader.cache.values()]}
    updated["settings"]["pixel_recovery_version"] = 1
    updated["settings"]["parameters"].update(overlays=False, headline_trace=False)
    updated["source_pdf"] = str(pdf)
    # Keep review indicators consistent with the adjusted region ownership.
    for page in updated["pages"]:
        if "decision_trace" in page:
            page["decision_trace_before_pixel_recovery"] = page.pop("decision_trace")
        page["review_region_ids"] = [r["id"] for r in page["regions"]
            if (not r.get("article_id") and r["kind"] in mapper.STORY_BLOCKS)
            or (r.get("text_source") == "tesseract" and (r.get("ocr_confidence") or 0) < 55)]
    updated["summary"]["regions_to_review"] = sum(len(p["review_region_ids"]) for p in updated["pages"])
    target = output / "mapping.json"
    mapper.write_json(target, updated)
    mapper.write_json(output / "ocr_audit.json", audit)
    subprocess.run([sys.executable, str(EXTRACTOR / "newspaper-extraction/extract_articles.py"), str(target)],
                   cwd=EXTRACTOR, check=True)
    extraction = json.loads((output / "extraction.json").read_bytes())
    old, new = accepted_content(previous), accepted_content(extraction)
    if any(new.get(cid) != article for cid, article in old.items()):
        raise RuntimeError("Previously accepted article changed unexpectedly.")
    comparison = {
        "source_mapping": str(source), "source_mapping_sha256": mapping_digest,
        "pdf_sha256": data["settings"]["pdf_sha256"],
        "before": summary(previous), "after": summary(extraction),
        "previous_articles_preserved": len(old), "newly_accepted": len(new.keys() - old.keys()),
        "ocr_regions_attempted": len(audit["regions"]),
        "case_outcomes": dict(Counter(c["reason"] for c in cases)),
        "audit": str(output / "ocr_audit.json"),
        "note": "Acceptance counts and OCR confidence are not independently measured accuracy.",
    }
    mapper.write_json(output / "comparison.json", comparison)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    print(f"Comparison: {output / 'comparison.json'}")


if __name__ == "__main__":
    main()
