"""Run the guarded native + visual hybrid on the completed V10 development sample."""

import argparse
from contextlib import closing
from datetime import date
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pymupdf
import pypdfium2 as pdfium

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from andhra_hybrid_v11 import refine_native, merge_page, gate_native_ownership
from benchmark_layout import fingerprint, read_json, scores, source_records, write_json
from two_edition_gate import validated_reference

MODEL_SHA256 = "81b0a1cfaf8bbf0f87da72b8c348264c6f24130766f5c4ade733fc20c05aaccc"


def primary_data(explicit: Path | None) -> Path:
    if explicit:
        directory = explicit
    else:
        message = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=True).stdout
        match = re.search(r'List of available languages in "([^"]+)"', message)
        directory = Path(match[1]) if match else Path(os.environ.get("TESSDATA_PREFIX", ""))
    if not all((directory / f"{lang}.traineddata").is_file() for lang in ("tel", "eng")):
        raise ValueError("Use --primary-tessdata for the directory containing your Telugu and English models.")
    return directory.resolve()


def locate_mapping(report: dict, folder: Path) -> Path:
    digest = report["issue"]["mapping_sha256"]
    original = Path(report["issue"]["mapping_path"])
    if original.is_file() and fingerprint(original) == digest:
        return original
    matches = [p for p in folder.glob("mapped/**/mapping.json") if fingerprint(p) == digest]
    if len(matches) != 1:
        raise ValueError(f"{folder} needs the exact V9 mapping used for that extraction.")
    return matches[0]


def render_page(document, number: int, dpi: int):
    with closing(document[number - 1]) as page:
        with closing(page.render(scale=min(dpi / 72, 4400 / max(page.get_size())))) as bitmap:
            return bitmap.to_pil().convert("RGB")


def copy_assets(mapping: dict, old_dir: Path, new_dir: Path, pdf: Path, dpi: int) -> None:
    with pdfium.PdfDocument(pdf) as document:
        for page in mapping["pages"]:
            missing = []
            for region in page["regions"]:
                if "file" not in region:
                    continue
                relative = Path(region["file"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe photo path {relative}")
                target = new_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                source = old_dir / relative
                if source.is_file():
                    shutil.copy2(source, target)
                elif region["kind"] in {"picture", "layout_container"}:
                    missing.append((region, target))
                else:
                    raise ValueError(f"Missing original asset {source}")
            if missing:
                image = render_page(document, page["number"], dpi)
                if list(image.size) != page["size"]:
                    raise ValueError("Cannot recreate assets from different raster geometry.")
                for region, target in missing:
                    image.crop(region["bbox"]).save(target, format="JPEG", quality=94, subsampling=0)


def pct(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def run_edition(kind, args, primary, best):
    original_dir = args.v9_root / kind
    final = read_json(original_dir / "extraction-v9.json")
    issue = final["issue"]
    if (issue["publisher"] != "andhra-prabha" or issue["kind"] != kind or issue["issue_date"] != args.date.isoformat()
            or not issue["complete"] or issue["mapped_pages"] != issue["source_pages"]):
        raise ValueError(f"{kind}: incomplete or mismatched V9 issue")
    old_path = locate_mapping(final, original_dir)
    mapped = read_json(old_path)
    native = read_json(args.v10_root / kind / "native-mapping.json")
    reference = validated_reference(args.reference_dir / f"{kind}.json", issue)
    pdf = Path(issue["source_pdf"]) if args.pdf_dir is None else args.pdf_dir / Path(issue["source_pdf"]).name
    digest = fingerprint(pdf)
    if not (digest == mapped["settings"]["pdf_sha256"] == reference["pdf_sha256"]
            == native["settings"]["pdf_sha256"] == issue["pdf_sha256"]):
        raise ValueError(f"{kind}: PDF fingerprint mismatch")
    if native["settings"]["v9_mapping_sha256"] != issue["mapping_sha256"]:
        raise ValueError(f"{kind}: V10 geometry does not come from this V9 run")
    sample = {**reference, "pages": [p for p in reference["pages"] if p["page"] != 1]}
    expected_pages = {p["page"] for p in sample["pages"]}
    native_pages = {p["number"]: p for p in native["pages"]}
    if set(native_pages) != expected_pages:
        raise ValueError(f"{kind}: expected the same non-front sample geometry as the V10 benchmark")
    accepted = {a["candidate_id"] for a in final["articles"]}
    protected_pages = {p for link in mapped.get("v9_story_links", []) if link["status"] == "confirmed"
                       for p in (link["source_page"], link["target_page"])}
    dpi = mapped["settings"]["parameters"].get("dpi", 220)
    with pymupdf.open(pdf) as document, pdfium.PdfDocument(pdf) as raster:
        if len(document) != issue["source_pages"] or len(raster) != len(document):
            raise ValueError("Source page count differs")
        for index, page in enumerate(mapped["pages"]):
            number = page["number"]
            if (number not in native_pages or number in protected_pages or page.get("story_v9", {}).get("jumps")
                    or not native_pages[number]["articles"]):
                continue
            image = render_page(raster, number, dpi)
            native_page = native_pages[number]
            if (list(image.size) != native_page["size"] or list(image.size) != page["size"]
                    or document[number - 1].rotation):
                raise ValueError(f"Page {number} native/visual geometry mismatch")
            refined = refine_native(page, native_page, document[number - 1], image, primary, best)
            mapped["pages"][index] = merge_page(page, refined, accepted)
            print(f"{kind} page {number}: {len(mapped['pages'][index]['articles'])} hybrid candidates", flush=True)
    mapped["settings"]["parameters"]["andhra_hybrid_v11"] = 1
    mapped["settings"]["hybrid_layout_version"] = 11
    mapped["settings"]["hybrid_scope"] = "development_non_front_pages"
    mapped["settings"]["hybrid_v9_mapping_sha256"] = issue["mapping_sha256"]
    mapped["settings"]["hybrid_v10_mapping_sha256"] = fingerprint(args.v10_root / kind / "native-mapping.json")
    mapped["source_pdf"] = str(pdf.resolve())
    pages = mapped["pages"]
    mapped["summary"].update(pages_mapped=len(pages), regions=sum(len(p["regions"]) for p in pages),
                             candidate_articles=sum(len(p["articles"]) for p in pages),
                             photo_crops=sum(r["kind"] == "picture" for p in pages for r in p["regions"]),
                             regions_to_review=sum(len(p["review_region_ids"]) for p in pages))
    dest = args.output / kind
    map_path = dest / "mapping.json"
    write_json(map_path, mapped)

    reports = {
        "v9_final": source_records("extraction", final, digest),
        "v10_native_candidates": source_records("heron", native, digest),
        "v11_hybrid_mapping": source_records("heron", mapped, digest),
    }
    raw_path = dest / "extraction.json"
    if args.validate:
        copy_assets(mapped, old_path.parent, dest, pdf, dpi)
        subprocess.run([sys.executable, str(PROJECT / "newspaper-extraction/extract_articles.py"),
                        str(map_path), "--output", str(raw_path)], check=True)
        raw = read_json(raw_path)
        if (raw["issue"]["mapping_sha256"] != fingerprint(map_path) or raw["issue"]["pdf_sha256"] != digest
                or not raw["issue"]["complete"]):
            raise ValueError("The production validator did not report the exact complete mapping")
        checked = gate_native_ownership(mapped, raw)
        checked_path = dest / "validated-v11-ownership.json"
        write_json(checked_path, checked)
        final_path = dest / "extraction-v11.json"
        subprocess.run([sys.executable, str(PROJECT / "newspaper-extraction/extract_andhra_v9.py"),
                        "--validated", str(checked_path), "--mapping", str(map_path), "--output", str(final_path)],
                       check=True)
        reports["v11_final"] = source_records("extraction", read_json(final_path), digest)
    results = {stage: scores(sample, records, 0.15) for stage, records in reports.items()}
    write_json(dest / "candidate-score.json", {"sample_pages": sorted(expected_pages), "metrics": results})
    for stage, value in results.items():
        print(f"{kind:8} {stage:24} {value['complete_articles']}/{value['reference_articles']} complete "
              f"precision {pct(value['complete_story_precision'])} recall {pct(value['complete_story_recall'])}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--primary-tessdata", type=Path)
    parser.add_argument("--best-tel", type=Path, default=PROJECT / "models/andhra-tessdata-best/tel.traineddata")
    parser.add_argument("--v9-root", type=Path)
    parser.add_argument("--v10-root", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate", action="store_true", help="Run the installed production validator and continuation assembler")
    args = parser.parse_args()
    base = PROJECT / "validation" / args.date.isoformat()
    args.v9_root = args.v9_root or base / "andhra-story-v9"
    args.v10_root = args.v10_root or base / "andhra-native-v10"
    args.reference_dir = args.reference_dir or base / "andhra-holdout/references"
    args.output = args.output or base / "andhra-hybrid-v11"
    if args.output.resolve() in {p.resolve() for p in (args.v9_root, args.v10_root, args.reference_dir)}:
        parser.error("V11 needs a separate output directory")
    if args.validate and not all((PROJECT / f"newspaper-extraction/{name}").is_file()
                                 for name in ("extract_articles.py", "extract_andhra_v9.py")):
        parser.error("The existing extractor and V9 assembler are required for --validate")
    if fingerprint(args.best_tel) != MODEL_SHA256:
        raise ValueError("The Telugu best model differs from the tested packaged file")
    primary = primary_data(args.primary_tessdata)
    with TemporaryDirectory(prefix="andhra-v11-tessdata-") as directory:
        best = Path(directory)
        (best / "tel.traineddata").symlink_to(args.best_tel.resolve())
        (best / "eng.traineddata").symlink_to((primary / "eng.traineddata").resolve())
        editions = {kind: run_edition(kind, args, primary, best) for kind in ("main", "district")}
    combined = {}
    for stage in editions["main"]:
        total = sum(e[stage]["reference_articles"] for e in editions.values())
        predicted = sum(e[stage]["predicted_articles"] for e in editions.values())
        complete = sum(e[stage]["complete_articles"] for e in editions.values())
        combined[stage] = {"reference_articles": total, "predicted_articles": predicted, "complete_articles": complete,
                           "complete_story_precision": complete / predicted if predicted else None,
                           "complete_story_recall": complete / total if total else None}
    write_json(args.output / "candidate-score.json", {"scope": "same_four_non_front_development_pages",
                                                       "production_validation_run": args.validate,
                                                       "stages": combined, "editions": editions})
    print("\nCombined development sample")
    for stage, value in combined.items():
        print(f"{stage:24} {value['complete_articles']}/{value['reference_articles']} complete, "
              f"precision {pct(value['complete_story_precision'])}, recall {pct(value['complete_story_recall'])}")
    print(args.output / "candidate-score.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
