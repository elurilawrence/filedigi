"""Compare native PDF layout/OCR proposals with V9 on reviewed non-front pages."""

import argparse
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sys

import fitz
import pypdfium2 as pdfium

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from andhra_native_v10 import VERSION, page_mapping
from benchmark_layout import fingerprint, read_json, scores, source_records, write_json
from two_edition_gate import validated_reference


def find_mapping(report: dict, directory: Path) -> Path:
    expected = report["issue"]["mapping_sha256"]
    stored = Path(report["issue"]["mapping_path"])
    if stored.is_file() and fingerprint(stored) == expected:
        return stored
    matches = [p for p in directory.glob("mapped/**/mapping.json") if fingerprint(p) == expected]
    if len(matches) != 1:
        raise ValueError(f"Exactly one mapping with SHA-256 {expected} is required in {directory}")
    return matches[0]


def fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2%}"


def run_edition(kind: str, day: str, args: argparse.Namespace) -> dict:
    previous = args.v9_root / kind
    final = read_json(previous / "extraction-v9.json")
    raw = read_json(previous / "extraction.json")
    issue = final["issue"]
    if (issue["publisher"] != "andhra-prabha" or issue["kind"] != kind or issue["issue_date"] != day
            or not issue["complete"] or issue["mapped_pages"] != issue["source_pages"]):
        raise ValueError(f"{kind} V9 report does not identify the full requested issue.")
    map_path = find_mapping(final, previous)
    baseline = read_json(map_path)
    reference = validated_reference(args.reference_dir / f"{kind}.json", issue)
    pdf = Path(issue["source_pdf"]) if args.pdf_dir is None else args.pdf_dir / Path(issue["source_pdf"]).name
    digest = fingerprint(pdf)
    if digest != issue["pdf_sha256"] or digest != reference["pdf_sha256"]:
        raise ValueError(f"{kind} PDF and reviewed reference hashes must agree.")
    # Article labels are used exclusively for scoring. This development pilot
    # deliberately covers the preselected middle and final pages of each issue.
    reference = {**reference, "pages": [p for p in reference["pages"] if p["page"] != 1]}
    selected = [p["page"] for p in reference["pages"]]
    if not selected:
        raise ValueError(f"{kind} needs reviewed non-front pages.")
    dest = args.output / kind
    dest.mkdir(parents=True, exist_ok=True)
    pages = []
    dpi = baseline["settings"]["parameters"].get("dpi", 220)
    with fitz.open(pdf) as native, pdfium.PdfDocument(pdf) as rendered:
        if len(native) != issue["source_pages"] or len(rendered) != len(native):
            raise ValueError(f"{kind} page count mismatch.")
        for number in selected:
            p = native[number - 1]
            with closing(rendered[number - 1]) as raster:
                w, h = raster.get_size()
                if abs(w - p.rect.width) > 1 or abs(h - p.rect.height) > 1 or p.rotation:
                    raise ValueError(f"PDF geometry mismatch or rotation on {kind} page {number}.")
                with closing(raster.render(scale=min(dpi / 72, 4400 / max(w, h)))) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
            mapped = page_mapping(p, image, number)
            pages.append(mapped)
            print(f"{kind} page {number}: {len(mapped['articles'])} native text candidates", flush=True)

    candidate = {
        "settings": {"pdf_sha256": digest, "native_layout_version": VERSION,
                     "mode": "development_text_candidates_only", "parameters": {"dpi": dpi, "pages": selected},
                     "issue": {"publisher": "andhra-prabha", "kind": kind, "issue_date": day},
                     "v9_mapping_sha256": issue["mapping_sha256"]},
        "source_pdf": str(pdf.resolve()),
        "summary": {"source_pages": issue["source_pages"], "pages_mapped": len(pages),
                    "candidate_articles": sum(len(p["articles"]) for p in pages),
                    "regions_to_review": sum(len(p["review_region_ids"]) for p in pages),
                    "coverage": "sampled_pages_only"},
        "pages": pages,
    }
    write_json(dest / "native-mapping.json", candidate)
    stage_records = {
        "v9_mapping": source_records("heron", baseline, digest),
        "v9_validated": source_records("extraction", raw, digest),
        "v9_final": source_records("extraction", final, digest),
        "v10_native_candidates": source_records("heron", candidate, digest),
    }
    results = {stage: scores(reference, records, 0.15) for stage, records in stage_records.items()}
    result = {"edition": issue.get("edition"), "pdf_sha256": digest, "sample_pages": selected,
              "scope": "development_non_front_pages", "native_stage": "pre_validation_text_only",
              "metrics": results}
    write_json(dest / "candidate-score.json", result)
    for stage, values in results.items():
        print(f"{kind:8} {stage:24} complete {values['complete_articles']:2d}/{values['reference_articles']:<2d} "
              f"precision {fmt(values['complete_story_precision']):>7} recall {fmt(values['complete_story_recall']):>7}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--v9-root", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--pdf-dir", type=Path, help="Override the source PDF directory for archived inputs.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    day = args.date.isoformat()
    base = PROJECT / "validation" / day
    args.v9_root = args.v9_root or base / "andhra-story-v9"
    args.reference_dir = args.reference_dir or base / "andhra-holdout" / "references"
    args.output = args.output or base / "andhra-native-v10"
    if args.output.resolve() == args.v9_root.resolve() or args.output.resolve() == args.reference_dir.resolve():
        parser.error("Use a separate pilot results directory.")
    results = {kind: run_edition(kind, day, args) for kind in ("main", "district")}
    stages = {}
    for stage in results["main"]["metrics"]:
        rows = [result["metrics"][stage] for result in results.values()]
        expected = sum(row["reference_articles"] for row in rows)
        predicted = sum(row["predicted_articles"] for row in rows)
        complete = sum(row["complete_articles"] for row in rows)
        stages[stage] = {"reference_articles": expected, "predicted_articles": predicted, "complete_articles": complete,
                         "complete_story_precision": complete / predicted if predicted else None,
                         "complete_story_recall": complete / expected if expected else None}
    write_json(args.output / "candidate-score.json", {"date": day, "scope": "development_non_front_pages",
                                                       "stages": stages, "editions": results})
    print("\nCombined development sample")
    for stage, value in stages.items():
        print(f"{stage:24} {value['complete_articles']}/{value['reference_articles']} complete, "
              f"precision {fmt(value['complete_story_precision'])}, recall {fmt(value['complete_story_recall'])}")
    print(args.output / "candidate-score.json")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, OSError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
