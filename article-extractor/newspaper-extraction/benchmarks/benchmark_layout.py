"""Run and score local newspaper extraction benchmarks."""
import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from hashlib import file_digest, sha256
from io import BytesIO
import json
from os import environ
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from unicodedata import normalize

from rapidfuzz.distance import Levenshtein


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, sha256).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_hash(reference, digest):
    if reference["pdf_sha256"] != digest:
        raise ValueError("The PDF SHA-256 does not match the reference.")


def normal(text):
    return " ".join(normalize("NFC", text).replace("\u200c", "").replace("\u200d", "").split())


def compact(text):
    return re.sub(r"[^\w\u0c00-\u0c7f]", "", normal(text)).lower()


def inside(box, scope):
    if box is None:
        return False
    x0, y0, x1, y1 = box
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    return scope[0] <= x <= scope[2] and scope[1] <= y <= scope[3]


def similarity(left, right):
    return Levenshtein.normalized_similarity(compact(left), compact(right))


def ordered(anchors, body):
    offset = 0
    for anchor in anchors:
        needle = compact(anchor)
        offset = body.find(needle, offset)
        if offset < 0:
            return False
        offset += len(needle)
    return True


def heron_records(data):
    records = []
    for page in data["pages"]:
        regions = {r["id"]: r for r in page["regions"]}
        for article in page["articles"]:
            headline = regions[article["headline_region_id"]]
            body = "\n".join(regions[r].get("text", "") for r in article["block_ids"])
            records.append({"id": article["id"], "page": page["number"],
                            "headline": article["headline"], "headline_box": headline["bbox_normalized"],
                            "body": body})
    return records


def final_records(data):
    return [
        {"id": a["candidate_id"], "page": a.get("headline_source", {}).get("page") or a["pages"][0],
         "headline": a["headline"], "headline_box": a.get("headline_source", {}).get("bbox_normalized"),
         "body": "\n".join(c["text"] for c in a["chunks"])}
        for a in data["articles"]
    ]


def source_records(engine, data, digest):
    if engine == "heron":
        require_hash(data["settings"], digest)
        return heron_records(data)
    if engine == "extraction":
        require_hash(data["issue"], digest)
        return final_records(data)
    if engine == "docling":
        return group_blocks(docling_blocks(data))
    if engine == "mineru":
        return group_blocks(mineru_blocks(data))
    raise ValueError(f"Unknown engine {engine}")


def docling_blocks(data):
    def walk(group):
        for ref in group.get("children", []):
            parts = ref["$ref"].split("/")
            if len(parts) == 3 and parts[1] in {"texts", "groups"}:
                item = data[parts[1]][int(parts[2])]
                if parts[1] == "groups":
                    yield from walk(item)
                else:
                    yield item

    for item in walk(data["body"]):
        label = item["label"]
        if label not in {"text", "paragraph", "list_item", "title", "section_header"}:
            continue
        # Multiple provenance entries can describe different slices of one text item.
        for prov in item.get("prov", []):
            page = prov["page_no"]
            size = data["pages"][str(page)]["size"]
            w, h = size["width"], size["height"]
            b = prov["bbox"]
            top, bottom = b["t"], b["b"]
            if b["coord_origin"] == "BOTTOMLEFT":
                top, bottom = h - top, h - bottom
            start, end = prov.get("charspan") or (0, len(item["text"]))
            yield page, label in {"title", "section_header"}, item["text"][start:end], [
                b["l"] / w, top / h, b["r"] / w, bottom / h]


def mineru_blocks(data):
    if isinstance(data, dict) and "pdf_info" in data:
        for page in data["pdf_info"]:
            w, h = page["page_size"]
            for block in page["para_blocks"]:
                if block["type"] not in {"title", "text", "list", "list_item"}:
                    continue
                body = "\n".join("".join(span.get("content", "") for span in line.get("spans", ())
                                            if span.get("type") == "text")
                                 for line in block.get("lines", ()))
                x0, y0, x1, y1 = block["bbox"]
                yield page["page_idx"] + 1, block["type"] == "title", body, [x0 / w, y0 / h, x1 / w, y1 / h]
        return
    if not isinstance(data, list) or any(not isinstance(row, dict) or "page_idx" not in row for row in data):
        raise ValueError("Provide MinerU 2.x middle JSON or flat content_list with source page_idx values.")
    for item in data:
        if item["type"] == "text":
            box = item.get("bbox")
            yield item["page_idx"] + 1, bool(item.get("text_level")), item["text"], [
                value / 1000 for value in box] if box is not None else None


def group_blocks(blocks):
    # These engines emit headings and text blocks. Apply the same grouping rule to both.
    # Text before any heading is emitted as an orphan so the score can expose it.
    current = {}
    start = 0
    records = []
    for page, headline, text, box in blocks:
        if not text.strip():
            continue
        if headline or page not in current:
            start += 1
            record = {"id": f"p{page}-block{start}", "page": page,
                      "headline": text if headline else "", "headline_box": box, "body": ""}
            records.append(record)
            current[page] = record
        if not headline:
            current[page]["body"] += ("\n" if current[page]["body"] else "") + text
    return records


def eligible(prediction, page):
    scopes = page.get("scope_boxes")
    if not scopes:
        return True
    if prediction["headline_box"] is not None:
        return any(inside(prediction["headline_box"], scope) for scope in scopes)
    # Without coordinates, this engine cannot support precision in a partial page.
    raise ValueError(f"Missing coordinates on source page {page['page']}; partial-page precision is undefined.")


def evaluate_pair(expected, actual, title_score, max_cer):
    truth, content = normal(expected["body"]), normal(actual["body"])
    if not compact(truth):
        raise ValueError(f"{expected['id']} needs a reference body.")
    errors = Levenshtein.distance(truth, content)
    cer = errors / len(truth)
    content_key = compact(content)
    ordered_ok = ordered(expected["ordered_anchors"], content_key)
    missing = [term for term in expected.get("critical_terms", []) if compact(term) not in content_key]
    length_ratio = len(content_key) / len(compact(truth))
    complete = (title_score >= 0.85 and cer <= max_cer and 0.95 <= length_ratio <= 1.05
                and ordered_ok and not missing)
    return {"prediction_id": actual["id"], "title_similarity": title_score, "body_cer": cer,
            "body_length_ratio": length_ratio, "ordered_anchors_pass": ordered_ok,
            "missing_critical_terms": missing, "complete": complete, "errors": errors, "chars": len(truth)}


def match_complete(reference_count, edges):
    choices = defaultdict(list)
    for i, j in sorted(edges, key=lambda pair: (
            -edges[pair]["title_similarity"], edges[pair]["body_cer"], *pair)):
        if edges[i, j]["complete"]:
            choices[i].append(j)
    owners = {}

    def assign(i, visited):
        for j in choices[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owners or assign(owners[j], visited):
                owners[j] = i
                return True
        return False

    for i in range(reference_count):
        assign(i, set())
    return {i: j for j, i in owners.items()}


def scores(reference, records, max_cer):
    totals = defaultdict(int)
    details = []
    for page in reference["pages"]:
        candidates = [a for a in records if a["page"] == page["page"] and eligible(a, page)]
        refs = page["articles"]
        totals["reference_articles"] += len(refs)
        totals["predicted_articles"] += len(candidates)
        edges = {}
        for i, expected in enumerate(refs):
            for j, actual in enumerate(candidates):
                title_score = similarity(expected["headline"], actual["headline"])
                if title_score >= 0.50:
                    edges[i, j] = evaluate_pair(expected, actual, title_score, max_cer)

        # Count the maximum number of complete matches before linking partial
        # predictions for diagnostics. A greedy title sort can lose valid matches.
        links = match_complete(len(refs), edges)
        used = set(links.values())
        for i, j in sorted(edges, key=lambda pair: (
                -edges[pair]["title_similarity"], edges[pair]["body_cer"], *pair)):
            if i not in links and j not in used:
                links[i] = j
                used.add(j)
        for i, expected in enumerate(refs):
            row = {"id": expected["id"], "page": page["page"], "complete": False}
            if i in links:
                pair = edges[i, links[i]]
                row.update({k: v for k, v in pair.items() if k not in {"errors", "chars"}})
                totals["matched_articles"] += 1
                totals["complete_articles"] += pair["complete"]
                totals["matched_body_errors"] += pair["errors"]
                totals["matched_body_chars"] += pair["chars"]
            details.append(row)
        details.extend({"page": page["page"], "prediction_id": a["id"], "complete": False, "unmatched": True}
                       for j, a in enumerate(candidates) if j not in used)
    return {"reference_articles": totals["reference_articles"], "predicted_articles": totals["predicted_articles"],
            "matched_articles": totals["matched_articles"], "complete_articles": totals["complete_articles"],
            "complete_story_precision": totals["complete_articles"] / totals["predicted_articles"]
            if totals["predicted_articles"] else None,
            "complete_story_recall": totals["complete_articles"] / totals["reference_articles"]
            if totals["reference_articles"] else None,
            "matched_body_cer": totals["matched_body_errors"] / totals["matched_body_chars"]
            if totals["matched_body_chars"] else None, "articles": details}


def check_regression(reference, records):
    page_rows = [a for a in records if a["page"] == reference["page"]]
    retired = set(reference["retired_candidate_ids"])
    outcomes = []
    for title, required, rejected in reference["stories"]:
        rows = [a for a in page_rows if compact(a["headline"]) == compact(title)]
        body = compact(rows[0]["body"]) if len(rows) == 1 else ""
        missing = [term for term in required if compact(term) not in body]
        wrong = [term for term in rejected if compact(term) in body]
        outcomes.append({"headline": title, "pass": len(rows) == 1 and bool(body) and not missing and not wrong,
                         "matches": len(rows), "missing": missing, "unexpected": wrong})
    wrong_ids = sorted(retired & {a["id"] for a in page_rows})
    return {"pass": all(row["pass"] for row in outcomes) and not wrong_ids,
            "retired_candidates_found": wrong_ids, "stories": outcomes}


def load_mapper():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import mapping
    return mapping


def run_heron(args, reference):
    mapper = load_mapper()
    model_hash = fingerprint(args.model)
    if model_hash != mapper.MODEL_SHA256:
        raise ValueError("Heron model SHA-256 does not match mapping.py.")
    mapper.initialize(args.model, args.threads)
    pages = [row["page"] for row in reference["pages"]] if "pages" in reference else [reference["page"]]
    params = {"start_page": 1, "max_pages": None, "benchmark_pages": sorted(pages),
              "dpi": args.dpi, "threshold": 0.35,
              "languages": "tel+eng", "overlays": True, "model_sha256": model_hash, "retry_pages": []}
    plan = mapper.prepare_issue(args.pdf.resolve(), {"publisher": reference["publisher"]}, args.output, params)
    if not pages or any(page not in plan.numbers for page in pages) or len(pages) != len(set(pages)):
        raise ValueError("Reference contains invalid or duplicate PDF page numbers.")
    collected = {}
    for page in sorted(pages):
        mapper.run_page(plan, page)
        collected[page] = read_json(plan.checkpoint(page))
    mapper.finish_issue(replace(plan, numbers=tuple(sorted(pages))), collected)
    print(plan.target)


def compare_ocr(args, reference):
    import pypdfium2 as pdfium
    results = []
    tessdata = (("baseline", args.baseline), ("best", args.best))
    for _, folder in tessdata:
        if any(not (folder / f"{lang}.traineddata").is_file() for lang in ("tel", "eng")):
            raise ValueError(f"Both tel.traineddata and eng.traineddata are required in {folder}")
    if fingerprint(args.baseline / "eng.traineddata") != fingerprint(args.best / "eng.traineddata"):
        raise ValueError("Use the same English traineddata in both directories.")
    with closing(pdfium.PdfDocument(args.pdf)) as document:
        for page in reference["pages"]:
            if not page.get("ocr_crops"):
                continue
            with closing(document[page["page"] - 1]) as source:
                scale = min(args.dpi / 72, 4400 / max(source.get_size()))
                with closing(source.render(scale=scale)) as bitmap:
                    image = bitmap.to_pil().convert("RGB")
            for crop in page["ocr_crops"]:
                dims = (*image.size, *image.size)
                buffer = BytesIO()
                image.crop([round(coord * dim) for coord, dim in zip(crop["bbox"], dims)]).save(buffer, format="PNG")
                expected = normal(crop["text"])
                row = {"page": page["page"], "id": crop["id"], "reference_chars": len(expected)}
                for label, directory in tessdata:
                    start = perf_counter()
                    output = subprocess.run(["tesseract", "stdin", "stdout", "--tessdata-dir", str(directory),
                                             "-l", "tel+eng", "--oem", "1", "--psm", "6"],
                                            input=buffer.getvalue(), capture_output=True, check=True, timeout=240,
                                            env={**environ, "OMP_THREAD_LIMIT": "1"})
                    text = normal(output.stdout.decode("utf-8"))
                    edits = Levenshtein.distance(expected, text)
                    row[label] = {"edits": edits, "cer": edits / len(expected), "seconds": perf_counter() - start,
                                  "text": text}
                results.append(row)
    chars = sum(row["reference_chars"] for row in results)
    if not chars:
        raise ValueError("Reference has no non-empty OCR crops.")
    return {"reference_chars": chars, "weighted_cer": {
        label: sum(row[label]["edits"] for row in results) / chars for label, _ in tessdata},
        "telugu_model_sha256": {label: fingerprint(folder / "tel.traineddata") for label, folder in tessdata},
        "crops": results}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("heron", "score", "regression", "ocr"):
        command = commands.add_parser(action)
        command.add_argument("--pdf", type=Path, required=True)
        command.add_argument("--reference", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if action in {"heron", "ocr"}:
            command.add_argument("--dpi", type=int, default=220)
        if action == "heron":
            command.add_argument("--model", type=Path, required=True)
            command.add_argument("--threads", type=int, default=2)
        if action == "score":
            command.add_argument("--result", required=True, action="append", metavar="ENGINE=PATH")
            command.add_argument("--max-cer", type=float, default=.15)
        if action == "regression":
            command.add_argument("--result", required=True, metavar="ENGINE=PATH")
        if action == "ocr":
            command.add_argument("--baseline", type=Path, required=True)
            command.add_argument("--best", type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments()
    reference = read_json(args.reference)
    digest = fingerprint(args.pdf)
    require_hash(reference, digest)
    if args.command == "heron":
        return run_heron(args, reference)

    def read_result(spec):
        engine, path = spec.split("=", 1)
        return engine, source_records(engine, read_json(path), digest)

    if args.command == "regression":
        engine, records = read_result(args.result)
        result = check_regression(reference, records)
        write_json(args.output, {"pdf_sha256": digest, "engine": engine, **result})
        return 0 if result["pass"] else 1
    if args.command == "ocr":
        result = compare_ocr(args, reference)
    else:
        if not 0 <= args.max_cer <= 1:
            raise ValueError("--max-cer must be between 0 and 1.")
        result = {"max_cer": args.max_cer, "scope": reference.get("edition"), "engines": {}}
        for spec in args.result:
            engine, records = read_result(spec)
            if engine in result["engines"]:
                raise ValueError(f"Repeated engine {engine}")
            result["engines"][engine] = scores(reference, records, args.max_cer)
    write_json(args.output, {"pdf_sha256": digest, **result})
    print(args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from exc
