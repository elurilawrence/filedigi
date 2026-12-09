"""Refine V11 using embedded glyph evidence, with independent production validation."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pymupdf
import pypdfium2 as pdfium

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from andhra_glyph_v12 import (collect_page, refine_all, refresh_article_text,
                              separate_display_headings, structured_mapping_records)
from andhra_hybrid_v11 import gate_native_ownership
from benchmark_layout import fingerprint, read_json, scores, source_records, write_json
from run_andhra_hybrid_v11 import MODEL_SHA256, copy_assets, pct, primary_data, render_page
from two_edition_gate import validated_reference


def load_edition(kind: str, args: argparse.Namespace) -> dict:
    folder = args.v11_root / kind
    mapping_path = folder / "mapping.json"
    mapping = read_json(mapping_path)
    final = read_json(folder / "extraction-v11.json")
    issue = final["issue"]
    if (issue["publisher"] != "andhra-prabha" or issue["kind"] != kind
            or issue["issue_date"] != args.date.isoformat() or not issue["complete"]
            or issue["mapped_pages"] != issue["source_pages"]):
        raise ValueError(f"{kind}: incomplete/mismatched V11 extraction")
    if mapping["settings"].get("hybrid_layout_version") != 11:
        raise ValueError(f"{kind}: V11 mapping required")
    if fingerprint(mapping_path) != issue["mapping_sha256"]:
        raise ValueError(f"{kind}: V11 extraction must correspond to the exact mapping")
    ref = validated_reference(args.reference_dir / f"{kind}.json", issue)
    pdf = (Path(issue["source_pdf"]) if args.pdf_dir is None
           else args.pdf_dir / Path(issue["source_pdf"]).name)
    digest = fingerprint(pdf)
    if not digest == ref["pdf_sha256"] == issue["pdf_sha256"] == mapping["settings"]["pdf_sha256"]:
        raise ValueError(f"{kind}: PDF fingerprint mismatch")
    pages = {p["page"] for p in ref["pages"] if p["page"] != 1}
    hybrid = {p["number"] for p in mapping["pages"] if p.get("hybrid_v11", {}).get("status") == "hybrid_candidate"}
    if pages != hybrid:
        raise ValueError(f"{kind}: expected the exact V11 non-front development pages; got {sorted(hybrid)}")
    if sorted(p["number"] for p in mapping["pages"]) != list(range(1, issue["source_pages"] + 1)):
        raise ValueError(f"{kind}: incomplete mapping pages")
    records = {"v11_final": source_records("extraction", final, digest),
               "v11_raw_mapping": source_records("heron", mapping, digest),
               "v11_structured_mapping": structured_mapping_records(mapping)}
    return {"kind": kind, "folder": folder, "path": mapping_path, "mapping": mapping,
            "issue": issue, "pdf": pdf, "digest": digest, "reference": ref,
            "sample_pages": pages, "records": records}


def gather(item: dict, primary: Path, best: Path) -> list:
    mapping, pdf, kind = item["mapping"], item["pdf"], item["kind"]
    evidence = []
    dpi = mapping["settings"]["parameters"].get("dpi", 220)
    with pymupdf.open(pdf) as document, pdfium.PdfDocument(pdf) as raster:
        if len(document) != item["issue"]["source_pages"] or len(raster) != len(document):
            raise ValueError("Source page count mismatch")
        for page in mapping["pages"]:
            number = page["number"]
            if number not in item["sample_pages"]:
                continue
            source = document[number - 1]
            image = render_page(raster, number, dpi)
            if list(image.size) != page["size"] or source.rotation:
                raise ValueError(f"{kind} page {number}: native/visual geometry mismatch")
            ev = collect_page(source, page, kind, image, primary, best)
            evidence.extend(ev)
            print(f"{kind} page {number}: {len(ev)} regions checked, "
                  f"{sum(len(e.links) for e in ev)} source-bound words", flush=True)
    return evidence


def finalize(item: dict, args: argparse.Namespace) -> tuple[dict, dict]:
    kind, mapping, pdf, digest = (item[k] for k in ("kind", "mapping", "pdf", "digest"))
    dest = args.output / kind
    dest.mkdir(parents=True, exist_ok=True)
    refresh_article_text(mapping)
    mapping["source_pdf"] = str(pdf.resolve())
    settings = mapping["settings"]
    settings["glyph_layout_version"] = 12
    settings["parameters"]["andhra_glyph_v12"] = 1
    settings["glyph_scope"] = "same_four_non_front_development_pages"
    settings["glyph_v11_mapping_sha256"] = fingerprint(item["path"])
    path = dest / "mapping.json"
    write_json(path, mapping)
    records = item["records"]
    records["v12_raw_mapping"] = source_records("heron", mapping, digest)
    records["v12_structured_mapping"] = structured_mapping_records(mapping)
    if args.validate:
        copy_assets(mapping, item["folder"], dest, pdf, settings["parameters"].get("dpi", 220))
        raw_path = dest / "extraction.json"
        subprocess.run([sys.executable, str(PROJECT / "newspaper-extraction/extract_articles.py"),
                        str(path), "--output", str(raw_path)], check=True)
        raw = read_json(raw_path)
        if (raw["issue"]["mapping_sha256"] != fingerprint(path) or raw["issue"]["pdf_sha256"] != digest
                or not raw["issue"]["complete"]):
            raise ValueError("Validator did not use the exact complete V12 mapping")
        checked_path = dest / "validated-v12-ownership.json"
        write_json(checked_path, gate_native_ownership(mapping, raw))
        assembled_path = dest / "extraction-before-display-cleanup.json"
        subprocess.run([sys.executable, str(PROJECT / "newspaper-extraction/extract_andhra_v9.py"),
                        "--validated", str(checked_path), "--mapping", str(path),
                        "--output", str(assembled_path)], check=True)
        final_path = dest / "extraction-v12.json"
        final = separate_display_headings(mapping, read_json(assembled_path), item["sample_pages"])
        write_json(final_path, final)
        records["v12_final"] = source_records("extraction", final, digest)
    ref = item["reference"]
    sample = {**ref, "pages": [p for p in ref["pages"] if p["page"] in item["sample_pages"]]}
    dev = {stage: scores(sample, value, 0.15) for stage, value in records.items()}
    # Include front pages in a separate score, not in the retrospective pilot headline number.
    all_reviewed = {stage: scores(ref, value, 0.15) for stage, value in records.items()
                    if stage.endswith("_final")}
    write_json(dest / "candidate-score.json", {"sample_pages": sorted(item["sample_pages"]),
                                               "metrics": dev, "all_reviewed_pages": all_reviewed})
    for stage, value in dev.items():
        print_score(f"{kind:8} {stage}", value)
    return dev, all_reviewed


def combine(editions: dict) -> dict:
    combined = {}
    for stage in editions["main"]:
        total = sum(e[stage]["reference_articles"] for e in editions.values())
        predicted = sum(e[stage]["predicted_articles"] for e in editions.values())
        complete = sum(e[stage]["complete_articles"] for e in editions.values())
        combined[stage] = {"reference_articles": total, "predicted_articles": predicted,
                           "complete_articles": complete,
                           "complete_story_precision": complete / predicted if predicted else None,
                           "complete_story_recall": complete / total if total else None}
    return combined


def print_score(label: str, value: dict) -> None:
    print(f"{label:36} {value['complete_articles']}/{value['reference_articles']} complete, "
          f"precision {pct(value['complete_story_precision'])}, "
          f"recall {pct(value['complete_story_recall'])}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--v11-root", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--primary-tessdata", type=Path)
    parser.add_argument("--best-tel", type=Path, default=PROJECT / "models/andhra-tessdata-best/tel.traineddata")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    base = PROJECT / "validation" / args.date.isoformat()
    args.v11_root = args.v11_root or base / "andhra-hybrid-v11"
    args.reference_dir = args.reference_dir or base / "andhra-holdout/references"
    args.output = args.output or base / "andhra-glyph-v12"
    output = args.output.resolve()
    for directory in (args.v11_root, args.reference_dir):
        source = directory.resolve()
        if output == source or source in output.parents or output in source.parents:
            parser.error("Use a separate V12 output directory outside the input folders")
    if args.validate and not all((PROJECT / "newspaper-extraction" / name).is_file()
                                 for name in ("extract_articles.py", "extract_andhra_v9.py")):
        parser.error("Existing production validator and V9 assembler required")
    if fingerprint(args.best_tel) != MODEL_SHA256:
        raise ValueError("Best Telugu model does not match the V11 tested model")
    primary = primary_data(args.primary_tessdata)
    items = [load_edition(kind, args) for kind in ("main", "district")]
    with TemporaryDirectory(prefix="andhra-v12-tessdata-") as directory:
        best = Path(directory)
        (best / "tel.traineddata").symlink_to(args.best_tel.resolve())
        (best / "eng.traineddata").symlink_to((primary / "eng.traineddata").resolve())
        evidence = [ev for item in items for ev in gather(item, primary, best)]
        diagnostics = refine_all(evidence)
    print("V12 correction diagnostics:", diagnostics, flush=True)
    dev, full = {}, {}
    for item in items:
        dev[item["kind"]], full[item["kind"]] = finalize(item, args)
    combined, all_reviewed = combine(dev), combine(full)
    write_json(args.output / "candidate-score.json", {
        "scope": "same_four_non_front_development_pages",
        "production_validation_run": args.validate, "stages": combined,
        "all_reviewed_pages": all_reviewed, "editions": dev,
        "all_reviewed_editions": full, "correction_diagnostics": diagnostics,
        "qualification": "Retrospective development results, not a fresh holdout or automatic DB publishing."
    })
    print("\nCombined development sample")
    for stage, value in combined.items():
        print_score(stage, value)
    print("\nAll six reviewed pages, including front pages")
    for stage, value in all_reviewed.items():
        print_score(stage, value)
    print(args.output / "candidate-score.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"andhra glyph v12: {error}") from error
