"""Run both extraction modes on the same saved Agent report and print paired counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run_mode(extractor, report, model, mode, out, pages, start):
    subprocess.run([
        sys.executable, str(extractor / "extract.py"),
        "--layout-mode", mode, "--model", str(model),
        "--input-root", str(extractor.parent), "--report", str(report),
        "--output", str(out), "--start-page", str(start), "--max-pages", str(pages), "--overlays",
    ], cwd=extractor, check=True)
    results = {}
    for mapping in sorted(out.glob("*/mapping.json")):
        subprocess.run([sys.executable, str(extractor / "newspaper-extraction/extract_articles.py"),
                        str(mapping)], cwd=extractor, check=True)
        extraction = json.loads(mapping.with_name("extraction.json").read_text(encoding="utf-8"))
        issue = extraction["issue"]
        source = (issue["publisher"], issue["edition"], issue["kind"], issue["issue_date"],
                  issue["pdf_sha256"], issue["source_pdf"])
        if source in results:
            raise ValueError(f"Duplicate mapping for {issue['source_pdf']}")
        results[source] = {
            **extraction["summary"],
            "held_reasons": dict(Counter(r["reason"] for r in extraction["review"])),
            "extraction": str(mapping.with_name("extraction.json"))
        }
    if not results:
        raise ValueError(f"No mappings produced in {out}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path, help="Installed Agent root")
    parser.add_argument("--report", required=True, type=Path, help="Existing Agent report referring to saved PDFs")
    parser.add_argument("--model", type=Path, help="Default: article-extractor/models/heron.onnx")
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--max-pages", type=int, default=2, help="Pages per issue")
    args = parser.parse_args()
    extractor = args.target.resolve() / "article-extractor"
    report = args.report.resolve()
    model = args.model.resolve() if args.model else extractor / "models/heron.onnx"
    if args.start_page < 1 or args.max_pages < 1:
        parser.error("page numbers must be positive")
    for path in (extractor / "extract.py", model, report):
        if not path.is_file():
            parser.error(f"File missing: {path}")
    output = extractor / "validation"
    output.mkdir(exist_ok=True)
    trial = Path(tempfile.mkdtemp(prefix="structure-check-", dir=output))
    print(f"Trial directory: {trial}", flush=True)
    runs = {mode: run_mode(extractor, report, model, mode, trial / mode, args.max_pages, args.start_page)
            for mode in ("legacy", "structure")}
    if runs["legacy"].keys() != runs["structure"].keys():
        raise ValueError("Modes returned different sets of issues or PDF hashes")
    rows = []
    for key, old in runs["legacy"].items():
        publisher, edition, kind, date, digest, source = key
        rows.append({"publisher": publisher, "edition": edition, "kind": kind, "issue_date": date,
                     "source_pdf": source, "pdf_sha256": digest, "legacy": old, "structure": runs["structure"][key]})
    comparison = trial / "comparison.json"
    comparison.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['publisher']} / {row['edition']} / {row['issue_date']}")
        for mode in ("legacy", "structure"):
            entry = row[mode]
            print(f"  {mode}: {entry['articles_ready']} ready, {entry['review_items']} review, {entry['photos']} photos")
    print(f"Comparison: {comparison}")


if __name__ == "__main__":
    main()
