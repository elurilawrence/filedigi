#!/usr/bin/env python3
"""Run a read-only, non-commercial LayoutLMv3 article association pilot."""
import argparse
from contextlib import closing
from hashlib import file_digest, sha256
import json
from pathlib import Path

import pypdfium2
import torch
from transformers import LayoutLMv3Model, LayoutLMv3Processor

MODEL = "microsoft/layoutlmv3-base"
REVISION = "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4"
HEADINGS = {"title", "section_header"}
BODY = {"text", "list_item"}


def load_cases(path, mapping_hash, regions):
    reference = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(reference, dict) or reference.get("mapping_sha256") != mapping_hash:
        raise ValueError("The case labels must reference this exact mapping.")
    data = reference.get("cases")
    if not isinstance(data, dict) or not data:
        raise ValueError("Cases must map body region IDs to expected headline region IDs.")
    for body, heading in data.items():
        if (body not in regions or heading not in regions or regions[body]["kind"] not in BODY
                or regions[heading]["kind"] not in HEADINGS or regions[heading].get("review_reason")
                or regions[body]["page"] != regions[heading]["page"]):
            raise ValueError(f"Expected a body and an active headline on the same page: {body} → {heading}")
    return data


def distance(a, b):
    """Compute the gap between boxes in normalized page coordinates."""
    dx = max(0, a[0] - b[2], b[0] - a[2])
    dy = max(0, a[1] - b[3], b[1] - a[3])
    return dx * dx + dy * dy


def inputs_from(region, word_limit):
    words = region.get("text", "").split()[:word_limit]
    coords = [round(v * 1000) for v in region["bbox_normalized"]]
    if not words or not (0 <= coords[0] < coords[2] <= 1000 and 0 <= coords[1] < coords[3] <= 1000):
        raise ValueError(f"Empty text or invalid box in {region['id']}")
    return words, [coords] * len(words)


@torch.inference_mode()
def similarity(image, body, headline, processor, model, device):
    titles, title_boxes = inputs_from(headline, 20)
    words, body_boxes = inputs_from(body, 55)
    encoded = processor(image, text=titles + words, boxes=title_boxes + body_boxes,
                        truncation=True, max_length=512, return_tensors="pt")
    word_ids = encoded.word_ids(0)
    title_positions = [i for i, word in enumerate(word_ids) if word is not None and word < len(titles)]
    body_positions = [i for i, word in enumerate(word_ids) if word is not None and word >= len(titles)]
    if not title_positions or not body_positions:
        raise ValueError("Tokenizer did not return tokens for both headline and body.")
    states = model(**encoded.to(device)).last_hidden_state[0]
    score = torch.nn.functional.cosine_similarity(
        states[title_positions].mean(dim=0), states[body_positions].mean(dim=0), dim=0)
    return score.item()


def pilot(args):
    raw_mapping = args.mapping.read_bytes()
    mapping = json.loads(raw_mapping)
    mapping_hash = sha256(raw_mapping).hexdigest()
    with args.pdf.open("rb") as handle:
        pdf_hash = file_digest(handle, "sha256").hexdigest()
    if pdf_hash != mapping["settings"]["pdf_sha256"]:
        raise ValueError("The PDF does not match the mapping.")
    regions = {region["id"]: region for page in mapping["pages"] for region in page["regions"]}
    cases = load_cases(args.cases, mapping_hash, regions)
    article_headlines = {article["id"]: article["headline_region_id"]
                         for page in mapping["pages"] for article in page["articles"]}
    headline_ids = set(article_headlines.values())
    processor = LayoutLMv3Processor.from_pretrained(
        args.model, revision=REVISION, apply_ocr=False, local_files_only=args.offline)
    model = LayoutLMv3Model.from_pretrained(
        args.model, revision=REVISION, use_safetensors=True, local_files_only=args.offline).to(args.device).eval()
    results = []
    with closing(pypdfium2.PdfDocument(args.pdf)) as pdf:
        rendered_page = None
        for rid, expected in cases.items():
            body = regions[rid]
            page_no = body["page"]
            original = article_headlines.get(body.get("article_id"))
            candidates = [r for r in regions.values() if r["page"] == page_no and r["kind"] in HEADINGS
                          and not r.get("review_reason") and r.get("text", "").strip()
                          and r["id"] in headline_ids]
            candidates.sort(key=lambda r: (distance(body["bbox_normalized"], r["bbox_normalized"]), r["id"]))
            nearby = candidates[:args.nearby]
            if original and original in {r["id"] for r in candidates} and original not in {r["id"] for r in nearby}:
                nearby.append(regions[original])
            if rendered_page != page_no:
                with closing(pdf[page_no - 1]) as page, closing(page.render(scale=1)) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
                rendered_page = page_no
            ranked = [{"headline_region_id": item["id"], "headline": item["text"],
                       "cosine_similarity": round(similarity(image, body, item, processor, model, args.device), 6)}
                      for item in nearby]
            ranked.sort(key=lambda row: (-row["cosine_similarity"], row["headline_region_id"]))
            results.append({"body_region_id": rid, "page": page_no, "expected_headline": expected,
                            "heron_headline": original, "ranked": ranked,
                            "expected_rank": next((i for i, r in enumerate(ranked, 1)
                                                   if r["headline_region_id"] == expected), None)})
    return {"model": args.model, "checkpoint_revision": REVISION if args.model == MODEL else None,
            "pdf_sha256": pdf_hash, "mapping_sha256": mapping_hash, "method": "zero_shot_region_box_cosine",
            "case_count": len(results), "heron_correct": sum(r["heron_headline"] == r["expected_headline"] for r in results),
            "layoutlmv3_top1_correct": sum(r["expected_rank"] == 1 for r in results),
            "expected_in_candidates": sum(r["expected_rank"] is not None for r in results), "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pdf", "mapping", "cases", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--model", default=MODEL, help="Pinned public checkpoint or an existing local model directory.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nearby", type=int, choices=range(1, 25), default=12)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        result = pilot(args)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"Report: {args.output.resolve()}")
        print(f"Heron: {result['heron_correct']}/{result['case_count']} | "
              f"LayoutLMv3 top-1: {result['layoutlmv3_top1_correct']}/{result['case_count']}")
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, pypdfium2.PdfiumError) as exc:
        parser.exit(1, f"Pilot failed: {exc}\n")


if __name__ == "__main__":
    main()
