#!/usr/bin/env python3
"""Run one edition from download through a read-only quality report."""
import argparse
from collections import Counter
from datetime import date, datetime
from difflib import SequenceMatcher
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from unicodedata import normalize
from zoneinfo import ZoneInfo

from evaluate import score

SAVED = {"downloaded", "captured", "already_saved"}
IDENTITY = ("publisher", "kind", "edition", "issue_date", "pdf_sha256")
QUALITY_METRICS = ("article_recall_pct", "complete_article_precision_pct", "editorial_page_coverage_pct")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False, mode="w", encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            with stream:
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def source_from_report(report_path, root, args):
    report = read(report_path)
    if report["issue_date_ist"] != args.date:
        raise ValueError(f"Download report has the wrong date: {report_path}")
    matches = [row for row in report["editions"]
               if row.get("publisher") == args.publisher and row.get("kind") == args.kind
               and args.edition.casefold() in row.get("edition", "").casefold()]
    exact = [row for row in matches if row["edition"].casefold() == args.edition.casefold()]
    rows = exact or matches
    if len(rows) != 1 or rows[0].get("status") not in SAVED or not rows[0].get("file"):
        raise ValueError(f"Expected one successful edition in {report_path}. Statuses: "
                         f"{[row.get('status') for row in rows]}. Use the exact edition name.")
    entry = rows[0]
    recorded = Path(entry["file"].replace("\\", "/"))
    relocated = report_path.parent / args.publisher / recorded.name
    pdf = next((p.resolve() for p in (root / recorded, relocated) if p.is_file()), None)
    if pdf is None or pdf.suffix.casefold() != ".pdf":
        raise ValueError(f"PDF from the download report is unavailable: {recorded}")
    return {**entry, "file": str(pdf)}


def obtain_source(args, root, output):
    if args.pdf:
        if not args.pdf.is_file() or args.pdf.suffix.casefold() != ".pdf":
            raise ValueError(f"PDF is unavailable: {args.pdf}")
        return {"publisher": args.publisher, "kind": args.kind, "edition": args.edition,
                "status": "already_saved", "file": str(args.pdf.resolve())}
    if args.report:
        return source_from_report(args.report, root, args)
    downloads = output / "downloads"
    report_dir = downloads / args.date
    for report in sorted(report_dir.glob("report-*.json"), reverse=True):
        try:
            return source_from_report(report, root, args)
        except (ValueError, KeyError):
            continue
    downloader = Path(os.environ.get("NEWSPAPER_DOWNLOADER", root / "agent.py")).resolve()
    if not downloader.exists() and downloader == root / "agent.py":
        downloader = root / "ap-telugu-newspaper-agent" / "agent.py"
    default_python = root / ".venv/bin/python"
    python = os.environ.get("DOWNLOADER_PYTHON", str(default_python) if default_python.is_file() else sys.executable)
    previous = set(report_dir.glob("report-*.json"))
    subprocess.run([python, str(downloader), "--date", args.date, "--publisher", args.publisher,
                    "--kind", args.kind, "--edition", args.edition, "--output", str(downloads)],
                   cwd=root, check=True)
    reports = set(report_dir.glob("report-*.json")) - previous
    if len(reports) != 1:
        raise ValueError("Downloader did not produce exactly one new report.")
    return source_from_report(reports.pop(), root, args)


def run_pipeline(args, extractor, output):
    entry = obtain_source(args, extractor.parent, output)
    pdf_sha = digest(Path(entry["file"]))
    input_path = output / "input.json"
    write(input_path, {"issue_date_ist": args.date, "editions": [entry]})
    mapper = extractor / "extract.py"
    mapping_code = sha256((digest(mapper) + digest(extractor / "mapping.py")).encode()).hexdigest()
    mapping_key = sha256(json.dumps([args.date, entry, pdf_sha, mapping_code, args.overlays],
                                    sort_keys=True).encode()).hexdigest()
    mapping_dir = output / "mapped" / mapping_key
    model = args.model.resolve() if args.model else extractor / "models/heron.onnx"
    subprocess.run([sys.executable, str(mapper), "--report", str(input_path), "--output", str(mapping_dir),
                    "--model", str(model), "--workers", str(args.workers),
                    *(["--overlays"] if args.overlays else [])], cwd=extractor, check=True)
    mappings = list(mapping_dir.glob("*/mapping.json"))
    if len(mappings) != 1:
        raise ValueError(f"Expected one completed mapping under {mapping_dir}.")
    extraction = output / "extraction.json"
    subprocess.run([sys.executable, str(Path(__file__).with_name("extract_articles.py")),
                    str(mappings[0]), "--output", str(extraction)], cwd=extractor, check=True)
    if read(extraction)["issue"]["pdf_sha256"] != pdf_sha:
        raise ValueError("Source PDF changed during processing. Rerun with stable input.")
    return extraction


def diagnostics(report):
    articles = report["articles"]
    reviewed = report["review"]
    source = report["issue"]
    observed = {page for article in articles for chunk in article["chunks"]
                if chunk["text"].strip() for page in chunk["pages"]}
    return {
        "source_pages": source["source_pages"],
        "mapped_pages": source["mapped_pages"],
        "mapping_complete": source["complete"],
        "pages_without_accepted_text": sorted(set(range(1, source["source_pages"] + 1)) - observed),
        "accepted_articles": len(articles),
        "chunks": sum(len(article["chunks"]) for article in articles),
        "review_items": len(reviewed),
        "review_reasons": dict(Counter(item["reason"] for item in reviewed)),
        "review_issues": dict(Counter(issue.split(":", 1)[0]
                                      for item in reviewed for issue in item.get("issues", []))),
    }


def text_similarity(report, inventory, recovered):
    articles = {article["candidate_id"]: article for article in report["articles"]}
    reference_count = 0
    samples = {}
    for story in inventory["stories"]:
        expected = normalize("NFC", " ".join(story.get("text", "").split()))
        if not expected:
            continue
        reference_count += 1
        if story["id"] in recovered:
            article = articles[recovered[story["id"]]]
            actual = normalize("NFC", " ".join(" ".join(c["text"] for c in article["chunks"]).split()))
            samples[story["id"]] = round(100 * SequenceMatcher(None, expected, actual, autojunk=False).ratio(), 2)
    return {"reference_stories_with_text": reference_count, "recovered_stories_scored": len(samples),
            "mean_character_similarity_pct": round(sum(samples.values()) / len(samples), 2) if samples else None,
            "story_similarity_pct": samples}


def audit(report, inventory, decisions_path, extraction_sha):
    decisions = read(decisions_path)
    if decisions.get("extraction_sha256") != extraction_sha:
        raise ValueError(f"Decisions do not match the exact extraction JSON: {decisions_path}")
    result = score(report, inventory, decisions, strict=True)
    result["status"] = "measured" if not result["unreviewed_candidates"] else "partial_review"
    result["text_matching"] = text_similarity(report, inventory, result["recovered_candidates"])
    return result


def quality_report(args, extraction, output):
    raw = extraction.read_bytes()
    report = json.loads(raw.decode("utf-8-sig"))
    extraction_sha = sha256(raw).hexdigest()
    inventory = read(args.reference) if args.reference else None
    quality = {"issue": report["issue"], "extraction": str(extraction), "extraction_sha256": extraction_sha,
               "quality_checks": diagnostics(report),
               "accuracy": {"status": "pending_decisions" if inventory else "pending_reference"}}
    if inventory:
        issue = report["issue"]
        if any(issue[key] != inventory[key] for key in ("edition", "issue_date", "pdf_sha256")):
            raise ValueError("Reference inventory must describe the exact extracted PDF.")
        if args.decisions:
            quality["accuracy"] = audit(report, inventory, args.decisions, extraction_sha)
        template = output / "decisions.template.json"
        write(template, {"mapping_sha256": issue["mapping_sha256"], "extraction_sha256": extraction_sha, "articles": {}})
    if args.baseline:
        raw_baseline = args.baseline.read_bytes()
        baseline = json.loads(raw_baseline.decode("utf-8-sig"))
        if any(baseline["issue"][key] != report["issue"][key] for key in IDENTITY):
            raise ValueError("Baseline and candidate must use the same issue and PDF hash.")
        before = diagnostics(baseline)
        quality["comparison"] = {"baseline": str(args.baseline), "baseline_quality_checks": before,
                                 "count_delta": {key: quality["quality_checks"][key] - before[key]
                                                 for key in ("accepted_articles", "chunks", "review_items")}}
        if args.baseline_decisions:
            older_accuracy = audit(baseline, inventory, args.baseline_decisions, sha256(raw_baseline).hexdigest())
            quality["comparison"]["baseline_accuracy"] = older_accuracy
            newer_accuracy = quality["accuracy"]
            if older_accuracy["status"] == newer_accuracy["status"] == "measured":
                quality["comparison"]["accuracy_delta_percentage_points"] = {
                    key: round(newer_accuracy[key] - older_accuracy[key], 2)
                    for key in QUALITY_METRICS if None not in (newer_accuracy[key], older_accuracy[key])
                }
                old_text = older_accuracy["text_matching"]["story_similarity_pct"]
                new_text = newer_accuracy["text_matching"]["story_similarity_pct"]
                shared = sorted(old_text.keys() & new_text.keys())
                if shared:
                    quality["comparison"]["paired_text_similarity"] = {
                        "story_ids": shared,
                        "delta_percentage_points": round(sum(new_text[sid] - old_text[sid] for sid in shared)
                                                         / len(shared), 2),
                    }
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--pdf", type=Path, help="Validate an existing PDF with the supplied issue metadata.")
    sources.add_argument("--report", type=Path, help="Reuse a downloader JSON report.")
    sources.add_argument("--extraction", type=Path, help="Score an existing extraction without remapping.")
    parser.add_argument("--date", type=lambda value: date.fromisoformat(value).isoformat(),
                        default=datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat())
    parser.add_argument("--publisher", default="eenadu")
    parser.add_argument("--kind", choices=("main", "district"), default="district")
    parser.add_argument("--edition", default="VISAKHAPATNAM")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--overlays", action="store_true")
    for name in ("reference", "decisions", "baseline", "baseline-decisions"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if (args.decisions and not args.reference or args.baseline_decisions
            and not (args.reference and args.decisions and args.baseline)):
        parser.error("Decisions require --reference. Baseline decisions also require --baseline and --decisions.")
    extractor = Path(__file__).resolve().parent.parent
    if args.extraction:
        args.extraction = args.extraction.resolve()
        output = (args.output or args.extraction.parent / (args.extraction.stem + "-validation")).resolve()
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", f"{args.publisher}-{args.kind}-{args.edition}".casefold()).strip("-")
        output = (args.output or extractor / "validation" / args.date / slug).resolve()
    try:
        inputs = {path.resolve() for path in (args.extraction, args.pdf, args.report, args.reference,
                                             args.decisions, args.baseline, args.baseline_decisions) if path}
        generated = {"quality-report.json"}
        if args.reference:
            generated.add("decisions.template.json")
        if not args.extraction:
            generated.update({"input.json", "extraction.json"})
        if inputs & {(output / name).resolve() for name in generated}:
            raise ValueError("Choose a separate output directory to preserve the inputs.")
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".validation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            extraction = args.extraction or run_pipeline(args, extractor, output)
            result = quality_report(args, extraction, output)
            target = output / "quality-report.json"
            write(target, result)
        print(f"Extraction: {extraction}")
        print(f"Quality report: {target}")
        print(f"Accuracy status: {result['accuracy']['status']}")
    except BlockingIOError:
        parser.exit(1, f"Another validation is already running in {output}.\n")
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Validation failed: {error}\n")


if __name__ == "__main__":
    main()
