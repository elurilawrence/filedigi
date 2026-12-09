"""Compare the updated structure mapper with a saved version-2 mapping, without OCR."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

RECOMPUTED_REASONS = {
    "advertisement_label", "publisher_metadata", "large_graphic_may_be_promotional",
    "duplicate_detection", "body_spans_competing_headlines", "ambiguous_photo_caption",
    "suspected_page_banner", "nested_picture_candidate", "caption_duplicates_body",
    "photo_ownership_unconfirmed", "ambiguous_photo_owner",
}
OWNERSHIP_FIELDS = ("article_id", "photo_id", "caption_id", "story_bottom", "duplicate_of", "structure_evidence")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path, help="Saved structure version 2 mapping.json")
    parser.add_argument("--pdf", type=Path, help="Override the original PDF path when moved")
    args = parser.parse_args()
    extractor = args.target.resolve() / "article-extractor"
    sys.path.insert(0, str(extractor))
    import mapping
    import pypdfium2 as pdfium

    source = args.mapping.resolve()
    raw_bytes = source.read_bytes()
    original = json.loads(raw_bytes)
    settings = original["settings"]
    if (settings.get("structure_layout_version") != 2
            or settings.get("parameters", {}).get("layout_mode") != "structure"):
        parser.error("Use an original structure version 2 mapping.")
    pdf = (args.pdf or Path(original["source_pdf"])).resolve()
    if not pdf.is_file() or mapping.file_hash(pdf) != settings["pdf_sha256"]:
        parser.error("The original PDF is missing or its SHA-256 differs. Use --pdf with the original file.")
    pages = original["pages"]
    numbers = [p["number"] for p in pages]
    if not numbers or numbers != list(range(numbers[0], numbers[-1] + 1)):
        parser.error("Expected a nonempty, contiguous saved mapping.")
    old_report_path = source.with_name("extraction.json")
    previous = None
    if old_report_path.is_file():
        previous = json.loads(old_report_path.read_bytes())
        if previous["issue"].get("mapping_sha256") != sha256(raw_bytes).hexdigest():
            parser.error("The saved extraction report belongs to a different mapping.")
    settings["structure_layout_version"] = 3
    params = settings["parameters"]
    params.update(overlays=True, headline_trace=True)
    val = extractor / "validation"
    val.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="structure-replay-v3-", dir=val))
    for folder in ("images", "overlays"):
        (output / folder).mkdir()
    print(f"Replay directory: {output}", flush=True)
    with pdfium.PdfDocument(pdf) as document:
        if len(document) != original["summary"]["source_pages"]:
            parser.error("PDF page count differs from the saved mapping.")
        for p in pages:
            n = p["number"]
            regions = p["regions"]
            for region in regions:
                if region.get("text_source") in {"manual", "reviewed"} or region.get("verified_layout"):
                    parser.error("Replay requires unreviewed detector/OCR regions.")
                for field in OWNERSHIP_FIELDS:
                    region.pop(field, None)
                if region.get("review_reason") in RECOMPUTED_REASONS:
                    region.pop("review_reason")
            with closing(document[n - 1]) as page:
                scale = min(params["dpi"] / 72, 4400 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
            if list(image.size) != p["size"]:
                parser.error(f"Page {n}: rendered size differs from original mapping.")
            mapping.flag_non_editorial(regions, *image.size, structure=True)
            trace = {"headline_decisions": [], "unassigned_regions": []}
            p["articles"] = mapping.article_candidates(regions, *image.size, n, structure=True, trace=trace)
            p["decision_trace"] = trace
            p["review_region_ids"] = [
                r["id"] for r in regions
                if (not r.get("article_id") and r["kind"] in mapping.STORY_BLOCKS)
                or (r.get("text_source") == "tesseract" and (r.get("ocr_confidence") or 0) < 55)
            ]
            for r in regions:
                if r["kind"] == "picture":
                    # Use mapper-issued IDs for local file names and regenerate the
                    # source crop directly from the verified, unchanged PDF.
                    name = r["id"]
                    if not name or not all(c.isascii() and (c.isalnum() or c == "-") for c in name):
                        parser.error("Invalid region ID.")
                    r["file"] = f"images/{name}.jpg"
                    with mapping.atomic_file(output / r["file"]) as stream:
                        image.crop(r["bbox"]).save(stream, format="JPEG", quality=94, subsampling=0)
            mapping.draw_overlay(image, regions, output / "overlays" / f"page-{n:03d}.png")
            print(f"Page {n}: {len(p['articles'])} candidates", flush=True)
        plan = mapping.IssuePlan(pdf, output, settings, len(document), range(numbers[0], numbers[-1] + 1))
        mapping.finish_issue(plan, {p["number"]: p for p in pages})
    subprocess.run([sys.executable, str(extractor / "newspaper-extraction/extract_articles.py"),
                    str(plan.target)], cwd=extractor, check=True)
    current = json.loads((output / "extraction.json").read_bytes())
    def summary(report):
        if report is None:
            return None
        return {
            **report["summary"],
            "review_by_reason": dict(Counter(row["reason"] for row in report["review"])),
            "held_articles": sum(row["reason"] == "article_requires_review" for row in report["review"]),
        }
    decisions = [decision for page in pages for region in page["regions"]
                 for decision in region.get("ocr_recovery", [])]
    comparison = {
        "source_mapping": str(source), "source_mapping_sha256": sha256(raw_bytes).hexdigest(),
        "pdf_sha256": settings["pdf_sha256"], "tested_pages": numbers,
        "structure_v2": summary(previous), "structure_v3": summary(current),
        "ocr_recovery": {
            "redundant_crops_resolved": len(decisions),
            "verbatim_line_replacements": sum(match["method"] == "prefer_alternate_line"
                for decision in decisions for match in decision["line_matches"]),
        },
        "extraction_v3": str(output / "extraction.json"),
        "note": "Counts are acceptance metrics, not measured extraction accuracy.",
    }
    mapping.write_json(output / "comparison.json", comparison)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    print(f"Comparison: {output / 'comparison.json'}")


if __name__ == "__main__":
    main()
