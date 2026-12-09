#!/usr/bin/env python3
"""Compare a local MinerU 2.7.6 run with a Heron extraction of the same PDF."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
from time import monotonic
from unicodedata import normalize

import pypdfium2 as pdfium

MINERU_VERSION = "2.7.6"
BODY_TYPES = {"text", "list"}
CHROME_TYPES = {"header", "footer", "page_number", "page_footnote"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_mineru(pdf, output, executable, device):
    version = subprocess.run([executable, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    if version.split()[-1:] != [MINERU_VERSION]:
        raise ValueError(f"Use MinerU {MINERU_VERSION}. Found: {version}")
    raw = output / "mineru-raw"
    start = monotonic()
    subprocess.run([executable, "-p", str(pdf), "-o", str(raw), "-b", "pipeline",
                    "-l", "te", "-f", "false", "-t", "false", "-d", device], check=True)
    elapsed = round(monotonic() - start, 2)
    matches = list(raw.rglob("*_content_list.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one MinerU content list, found {len(matches)} under {raw}.")
    content = matches[0]
    middle = content.with_name(content.name.removesuffix("_content_list.json") + "_middle.json")
    return content, middle, version, elapsed


def source(index, block):
    box = block.get("bbox")
    return {"region_id": f"mineru-block-{index:06d}", "page": block["page_idx"] + 1,
            "bbox": box, "bbox_normalized": [coord / 1000 for coord in box] if box else None,
            "text_source": "mineru", "ocr_confidence": None}


def adapt(blocks, issue):
    """Create reviewable article candidates using MinerU's detected titles and order."""
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("MinerU content list is empty or invalid.")
    records, review = [], []
    current = None
    previous_page = 0
    for index, block in enumerate(blocks):
        if type(block.get("page_idx")) is not int or not 0 <= block["page_idx"] < issue["source_pages"]:
            raise ValueError(f"Invalid PDF page index in MinerU block {index}.")
        ref = source(index, block)
        page = ref["page"]
        if page < previous_page:
            raise ValueError("MinerU content list is out of page order.")
        if page != previous_page:
            current = None
            previous_page = page
        kind = block.get("type", "unclassified")
        if kind == "list":
            text = "\n".join(block.get("list_items", []))
        else:
            text = block.get("text", "")
        text = normalize("NFC", text).strip()
        if (kind == "title" or kind == "text" and block.get("text_level", 0) > 0) and text:
            current = {"candidate_id": ref["region_id"], "id": ref["region_id"],
                       "headline": text, "headline_source": ref, "pages": [page], "chunks": [], "assets": []}
            records.append(current)
        elif kind in BODY_TYPES and text and current:
            position = len(current["chunks"]) + 1
            current["chunks"].append({"id": ref["region_id"], "position": position,
                                      "subheading": None, "text": text, "pages": [page],
                                      "source_regions": [ref]})
        elif kind not in CHROME_TYPES:
            review.append({"type": "region", "reason": "unassigned_text" if text else "non_body_block",
                           "region": ref, "text": text, "mineru_type": kind})
    for record in records:
        if not record["chunks"]:
            review.append({"type": "region", "reason": "headline_without_body",
                           "region": record["headline_source"], "text": record["headline"]})
    return [record for record in records if record["chunks"]], review


def diagnostics(report):
    articles = report["articles"]
    per_page = Counter(article["headline_source"]["page"] for article in articles)
    pages = {p for article in articles for chunk in article["chunks"] if chunk["text"].strip()
             for p in chunk["pages"]}
    return {"article_records": len(articles), "article_records_by_headline_page": dict(sorted(per_page.items())),
            "pages_with_text": sorted(pages), "pages_without_text": sorted(
                set(range(1, report["issue"]["source_pages"] + 1)) - pages),
            "chunks": sum(len(article["chunks"]) for article in articles),
            "review_reasons": dict(Counter(item["reason"] for item in report["review"]))}


def write_comparison(pdf, output, heron_path, heron, raw_path, middle_path, version, elapsed, device):
    issue = heron["issue"]
    page_count = issue["source_pages"]
    parsed_pages = [page["page_idx"] for page in read(middle_path)["pdf_info"]]
    if sorted(parsed_pages) != list(range(page_count)):
        raise ValueError("MinerU did not return a complete parse of the source PDF.")
    raw = raw_path.read_bytes()
    blocks = json.loads(raw.decode("utf-8-sig"))
    articles, review = adapt(blocks, issue)
    candidate_issue = {**issue, "source_pdf": str(pdf), "mapping_path": str(raw_path),
                       "mapping_sha256": sha256(raw).hexdigest()}
    mineru_report = {"issue": candidate_issue, "articles": articles, "review": review}
    candidate_path = output / "mineru-extraction.json"
    write(candidate_path, mineru_report)
    report = {
        "issue": {key: issue[key] for key in ("publisher", "edition", "issue_date", "pdf_sha256", "source_pages")},
        "accuracy": {"status": "pending_reference"},
        "heron": {"extraction": str(heron_path), **diagnostics(heron)},
        "mineru": {"extraction": str(candidate_path), "content_list": str(raw_path),
                   "version": version, "backend": "pipeline", "language": "te", "device": device,
                   "parsed_pages": len(parsed_pages),
                   "processing_seconds": elapsed, **diagnostics(mineru_report)},
    }
    write(output / "benchmark.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--heron-extraction", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New run directory.")
    parser.add_argument("--mineru", default="mineru", help="Path to the MinerU venv executable.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        pdf = args.pdf.resolve()
        with pdf.open("rb") as handle:
            pdf_hash = file_digest(handle, "sha256").hexdigest()
        heron_path = args.heron_extraction.resolve()
        heron = read(heron_path)
        issue = heron["issue"]
        with pdfium.PdfDocument(pdf) as document:
            page_count = len(document)
        if (issue["pdf_sha256"] != pdf_hash or not issue["complete"]
                or issue["source_pages"] != page_count or issue["mapped_pages"] != page_count):
            raise ValueError("Supply a full Heron extraction from this exact PDF.")
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        raw_path, middle_path, version, elapsed = run_mineru(pdf, output, args.mineru, args.device)
        write_comparison(pdf, output, heron_path, heron, raw_path, middle_path, version, elapsed, args.device)
        print(f"Benchmark report: {output / 'benchmark.json'}")
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, pdfium.PdfiumError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
