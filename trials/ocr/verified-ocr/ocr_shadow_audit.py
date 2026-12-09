#!/usr/bin/env python3
"""Read-only second-OCR audit of every published article text line."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import html
import json
import math
from pathlib import Path
import sys
import time
from unicodedata import normalize

import ocr_challenger as o


def accepted_sources(mapping_path):
    """Bind accepted source references to the exact mapping/extraction/PDF."""
    raw = mapping_path.read_bytes()
    m = json.loads(raw)
    report_path = mapping_path.with_name("extraction.json")
    report = o.read(report_path)
    settings = m["settings"]
    issue = report["issue"]
    if (issue["mapping_sha256"] != sha256(raw).hexdigest()
            or issue["pdf_sha256"] != settings["pdf_sha256"]
            or any(issue[k] != settings["issue"][k] for k in ("publisher","edition","kind","issue_date"))):
        raise ValueError("extraction does not match the exact source mapping")
    pdf = Path(m["source_pdf"]).resolve()
    if o.digest(pdf) != settings["pdf_sha256"]:
        raise ValueError("original PDF SHA-256 differs from mapping")
    regions = {}
    for page in m["pages"]:
        for r in page["regions"]:
            if r["id"] in regions or r["page"] != page["number"]:
                raise ValueError("duplicate or misplaced mapping region")
            regions[r["id"]] = r
    owners = defaultdict(set)
    article_ids = set()
    for a in report["articles"]:
        cid = a["candidate_id"]
        if cid in article_ids:
            raise ValueError("duplicate accepted article")
        article_ids.add(cid)
        references = [a["headline_source"]] + [r for c in a["chunks"] for r in c["source_regions"]]
        references += [asset["caption"] for asset in a["assets"] if asset.get("caption")]
        # Check text as well as coordinates, so a manual/alternate assembled
        # report cannot silently be audited against different raw text.
        def region_text(ref):
            return normalize("NFC", regions[ref["region_id"]]["text"].strip())
        if a["headline"] != region_text(a["headline_source"]):
            raise ValueError("accepted headline differs from raw mapping; use its exact unreviewed mapping")
        for chunk in a["chunks"]:
            parts = []
            for ref in chunk["source_regions"]:
                text = region_text(ref)
                start,end = ref["start"],ref["end"]
                if not 0<=start<end<=len(text):
                    raise ValueError("accepted chunk source span invalid")
                parts.append(text[start:end])
            if chunk["text"] != "\n\n".join(parts):
                raise ValueError("accepted chunk differs from raw mapping")
        for asset in a["assets"]:
            cap = asset.get("caption")
            if cap and cap["text"] != region_text(cap):
                raise ValueError("accepted caption differs from raw mapping")
        for ref in references:
            rid = ref["region_id"]
            r = regions.get(rid)
            if not r or any(r[k] != ref[k] for k in ("bbox","page")):
                raise ValueError("accepted source reference does not match mapping")
            owners[rid].add(cid)
    return m, report, regions, owners


def accepted_pool(mapping, regions, owners):
    rows = []
    skipped = []
    available = defaultdict(list)
    for r in o.pool(mapping):
        if r["region_id"] in owners:
            available[r["region_id"]].append(r)
    for rid, ids in sorted(owners.items()):
        r = regions[rid]
        lines = r.get("ocr_lines") or []
        reason = None
        if len(ids) != 1:
            reason = "multiple_accepted_article_owners"
        elif r.get("text_source") != "tesseract":
            reason = "non_tesseract_source"
        elif r.get("duplicate_of") or r.get("review_reason"):
            reason = "excluded_or_review_region"
        elif not lines:
            reason = "no_ocr_line_geometry"
        elif r.get("text") != "\n".join(line["text"] for line in lines):
            reason = "region_line_text_mismatch"
        if reason:
            skipped.append({"region_id":rid,"article_ids":sorted(ids),"line_count":len(lines),"reason":reason})
            continue
        matched = available[rid]
        missing = set(range(len(lines))) - {row["line_index"] for row in matched}
        if missing:
            skipped.append({"region_id":rid,"article_ids":sorted(ids),"line_count":len(missing),
                            "missing_line_indices":sorted(missing),"reason":"invalid_or_duplicate_line_geometry"})
        rows.extend(matched)
    return rows, skipped


def choose_audit_lines(rows, limit):
    # Numeric evidence first if caller requests a bounded audit. Never claim
    # full audit coverage when some lines were omitted.
    ordered = sorted(rows,key=lambda r:(r["category"]!="numeric",r["page"],
                                        r["bbox"][1],r["bbox"][0],r["region_id"],r["line_index"]))
    return ordered[:limit] if limit else ordered


def safe_read(recognize, image):
    started = time.perf_counter()
    if recognize is None:
        return {"status":"unavailable","text":None,"seconds":0}
    try:
        result = recognize(image)
        if not isinstance(result.get("text"),str):
            raise ValueError("OCR result must contain text")
        score = result.get("engine_confidence")
        if score is not None and (not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1):
            raise ValueError("invalid recognition score")
        return {"status":"ok",**result,"seconds":round(time.perf_counter()-started,4)}
    except Exception as exc:
        return {"status":"failed","text":None,"error":f"{type(exc).__name__}: {exc}",
                "seconds":round(time.perf_counter()-started,4)}


def classify(sample, paddle, best):
    old = o.norm(sample["mapped_text"])
    p = o.norm(paddle["text"]) if paddle["status"]=="ok" else None
    b = o.norm(best["text"]) if best["status"]=="ok" else None
    # Different numeric tokens are important even when most characters match.
    numeric = any(o.numbers(t) != o.numbers(old) for t in (p,b) if t is not None)
    if p is None:
        status = "paddle_unavailable"
    elif p == old:
        status = "mapped_paddle_agree"
    elif b is None:
        status = "independent_check_unavailable"
    elif b == old:
        status = "best_supports_mapped"
    elif p and p == b and (paddle.get("engine_confidence") or 0)>=.85 and .65*len(old)<=len(p)<=1.5*len(old):
        status = "two_engines_propose_change"
    else:
        status = "unresolved_disagreement"
    return {"status":status,"numeric_disagreement":numeric,
            "proposal":paddle["text"] if status=="two_engines_propose_change" else None,
            "requires_review":status!="mapped_paddle_agree",
            "note":"Agreement is evidence, not verified accuracy. Proposals are not applied."}


def examine(sample, root, paddle, best):
    image = root / sample["image"]
    p = safe_read(paddle,image)
    b = (safe_read(best,image) if (p["status"]!="ok" or o.norm(p["text"])!=o.norm(sample["mapped_text"]))
         else {"status":"not_needed","text":None,"seconds":0})
    return {**sample,"paddle_v5":p,"tesseract_best":b,**classify(sample,p,b)}


def summarize(rows, references, pool_count, expected_count, skipped, total_articles):
    by_article = defaultdict(list)
    for row in rows:
        for owner in references[row["region_id"]]:
            by_article[owner].append(row)
    per_article = {}
    for cid, lines in sorted(by_article.items()):
        per_article[cid] = {
            "lines_examined":len(lines),
            "paddle_lines_read":sum(r["paddle_v5"]["status"]=="ok" for r in lines),
            "disagreements":sum(r["requires_review"] for r in lines),
            "numeric_disagreements":sum(r["numeric_disagreement"] for r in lines),
            "proposals":sum(r["proposal"] is not None for r in lines)}
    return {"accepted_articles":total_articles,"accepted_source_regions":len(references),
            "accepted_ocr_line_records":expected_count,
            "eligible_lines":pool_count,"lines_examined":len(rows),
            "lines_not_examined":expected_count-len(rows),
            "accepted_regions_with_coverage_gaps":len({r["region_id"] for r in skipped}),
            "articles_examined":len(by_article),
            "paddle_lines_read":sum(r["paddle_v5"]["status"]=="ok" for r in rows),
            "paddle_failed_lines":sum(r["paddle_v5"]["status"]!="ok" for r in rows),
            "best_failed_lines":sum(r["tesseract_best"]["status"] in {"failed","unavailable"} for r in rows),
            "independent_best_calls":sum(r["tesseract_best"]["status"]!="not_needed" for r in rows),
            "agreement":sum(r["status"]=="mapped_paddle_agree" for r in rows),
            "review_lines":sum(r["requires_review"] for r in rows),
            "numeric_disagreement_lines":sum(r["numeric_disagreement"] for r in rows),
            "two_engine_proposals":sum(r["proposal"] is not None for r in rows),
            "articles_with_review_lines":sum(r["disagreements"]>0 for r in per_article.values()),
            "articles_with_numeric_disagreements":sum(r["numeric_disagreements"]>0 for r in per_article.values()),
            "outcomes":dict(Counter(r["status"] for r in rows)),"by_article":per_article,
            "paddle_seconds":round(sum(r["paddle_v5"]["seconds"] for r in rows),3),
            "best_seconds":round(sum(r["tesseract_best"]["seconds"] for r in rows),3)}


def review_html(folder, rows, summary):
    def esc(text):
        return html.escape(str(text if text is not None else "—"),quote=True)
    parts=[]
    for r in sorted((x for x in rows if x["requires_review"]),
                    key=lambda x:(not x["numeric_disagreement"],x["page"],x["bbox"][1],x["bbox"][0])):
        rel="lines/"+r["image"]
        parts.append(
            f'<section data-numeric="{str(r["numeric_disagreement"]).lower()}">'
            f'<div class="meta">Page {r["page"]} · {esc(r["region_id"])}:{r["line_index"]} · {esc(r["status"])}'
            f'{" · NUMERIC DISAGREEMENT" if r["numeric_disagreement"] else ""}</div>'
            f'<img src="{esc(rel)}" alt="Original source line">'
            f'<div class="compare"><div><b>Stored OCR</b><p>{esc(r["mapped_text"])}</p></div>'
            f'<div><b>PaddleOCR V5</b><p>{esc(r["paddle_v5"]["text"])}</p></div>'
            f'<div><b>Tesseract Best</b><p>{esc(r["tesseract_best"]["text"])}</p></div></div>'
            f'<div class="proposal"><b>Proposed reading (not applied)</b><p>{esc(r["proposal"])}</p></div></section>')
    doc="""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Project SUPER OCR shadow audit</title>
<style>body{font:16px system-ui,sans-serif;background:#f4f6f8;color:#152333;margin:0}
main{max-width:1100px;margin:auto;padding:24px}section{background:white;border:1px solid #d7dfe8;border-radius:12px;padding:18px;margin:12px 0}section[data-numeric=true]{border-left:5px solid #d97706}
.meta{font-size:13px;color:#46576b;font-weight:600;margin-bottom:8px}img{display:block;max-width:100%;height:auto;border:1px solid #ccd7e2;margin-bottom:12px}.compare{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.compare div,.proposal{background:#f1f5f9;border-radius:8px;padding:12px;overflow-wrap:anywhere}.compare p,.proposal p{margin:8px 0;font-size:17px}.proposal{margin-top:12px}.toolbar{position:sticky;top:0;background:#f4f6f8;padding:12px 0}button{cursor:pointer;font:inherit;border:1px solid #64748b;background:white;border-radius:6px;padding:8px 12px}
@media(max-width:700px){.compare{grid-template-columns:1fr}main{padding:12px}}</style></head><body><main>
<h1>OCR shadow audit</h1><p>This is a source-image comparison; OCR agreement does not prove correctness. No correction has been written to the mapping or database.</p>"""
    doc+=f'<p>{summary["lines_examined"]} examined · {summary["review_lines"]} review lines · {summary["numeric_disagreement_lines"]} numeric disagreements · {summary["two_engine_proposals"]} candidate corrections</p>'
    doc+='<div class="toolbar"><button id="all">All disagreements</button> <button id="num">Numeric only</button></div>'
    doc+="".join(parts)
    if not parts:
        doc+='<p>No disagreements reported among the examined lines. Check coverage and inference failures before drawing conclusions.</p>'
    doc+='''<script>document.getElementById("all").onclick=()=>document.querySelectorAll("section").forEach(s=>s.hidden=false);document.getElementById("num").onclick=()=>document.querySelectorAll("section").forEach(s=>s.hidden=s.dataset.numeric!=="true");</script></main></body></html>'''
    (folder/"review.html").write_text(doc,encoding="utf-8")


def write_results(folder, rows, summary, skipped, metadata, mapping_path, owners):
    report={"schema":"super-ocr-shadow-audit-v1","source_mapping":str(mapping_path),
            "mapping_sha256":o.digest(mapping_path),"extraction_sha256":o.digest(mapping_path.with_name("extraction.json")),
            "scope":"Existing accepted text-line recognition; no measured accuracy or complete-page recall.",
            "model_metadata":metadata,"summary":summary,"coverage_gaps":skipped,
            "lines":[{**r,"article_ids":sorted(owners[r["region_id"]])} for r in rows]}
    o.write(folder/"ocr_shadow_audit.json",report)
    o.write(folder/"shadow_summary.json",{k:v for k,v in report.items() if k!="lines"})
    with (folder/"line_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["page","region","line","article_ids","mapped","paddle_v5","tesseract_best","numeric_disagreement","status","proposal","source_image"])
        for r in rows:
            vals=[r["page"],r["region_id"],r["line_index"],",".join(sorted(owners[r["region_id"]])),
                  r["mapped_text"],r["paddle_v5"]["text"],r["tesseract_best"]["text"],r["numeric_disagreement"],r["status"],r["proposal"],"lines/"+r["image"]]
            w.writerow(["'"+v if isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")) else v for v in vals])
    review_html(folder,rows,summary)


def audit_issue(mapping_path, folder, paddle, best, metadata, limit, factor, prepare_only=False):
    before_map = o.digest(mapping_path)
    before_extract = o.digest(mapping_path.with_name("extraction.json"))
    m, extraction, regions, owners = accepted_sources(mapping_path)
    eligible, skipped = accepted_pool(m,regions,owners)
    selected = choose_audit_lines(eligible,limit)
    expected = sum(len(regions[rid].get("ocr_lines") or []) for rid in owners)
    folder.mkdir()
    if not selected:
        summary = summarize([],owners,len(eligible),expected,skipped,len(extraction["articles"]))
        write_results(folder,[],summary,skipped,metadata,mapping_path,owners)
        return summary
    # Existing generic crop generator retains original PDF coordinates/hash.
    keys = [f"{r['region_id']}:{r['line_index']}" for r in selected]
    dataset = o.build_dataset([mapping_path],folder/"lines",max(1,len(keys)),"shadow-audit",keys,factor)
    validated, _ = o.load_dataset((folder/"lines").resolve())
    if len(validated["samples"]) != len(selected):
        raise ValueError("prepared crop count differs from audit plan")
    print(f"  {len(selected)} of {expected} accepted OCR line records prepared",flush=True)
    if before_map!=o.digest(mapping_path) or before_extract!=o.digest(mapping_path.with_name("extraction.json")):
        raise ValueError("source mapping/extraction changed during crop preparation")
    if prepare_only:
        summary=summarize([],owners,len(eligible),expected,skipped,len(extraction["articles"]))
        summary["prepared_lines"]=len(selected)
        o.write(folder/"shadow_summary.json",{"schema":"super-ocr-shadow-plan-v1","summary":summary,"coverage_gaps":skipped})
        return summary
    rows=[]
    for i,sample in enumerate(dataset["samples"],1):
        rows.append(examine(sample,folder/"lines",paddle,best))
        if i%25==0 or i==len(dataset["samples"]):
            print(f"  {i}/{len(dataset['samples'])} audited; {sum(r['numeric_disagreement'] for r in rows)} numeric disagreements",flush=True)
    if before_map!=o.digest(mapping_path) or before_extract!=o.digest(mapping_path.with_name("extraction.json")):
        raise ValueError("source mapping/extraction changed during audit")
    if o.digest(Path(m["source_pdf"]))!=m["settings"]["pdf_sha256"]:
        raise ValueError("source PDF changed during audit")
    summary=summarize(rows,owners,len(eligible),expected,skipped,len(extraction["articles"]))
    write_results(folder,rows,summary,skipped,metadata,mapping_path,owners)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mapping",action="append",type=Path,default=[])
    ap.add_argument("--benchmark-report",type=Path)
    ap.add_argument("--best-dir",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--languages",default="tel+eng")
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--max-lines",type=int,default=0,help="Per PDF, 0=all eligible accepted OCR lines")
    ap.add_argument("--render-factor",type=float,default=2)
    ap.add_argument("--prepare-only",action="store_true",help="Generate source crops/coverage without OCR")
    args=ap.parse_args()
    if not 1<=args.threads<=32 or args.max_lines<0 or not 1<=args.render_factor<=2:
        ap.error("invalid thread count or render/line budget")
    paths=args.mapping[:]
    if args.benchmark_report:
        report=o.read(args.benchmark_report)
        for row in report["issues"]:
            modes=row["modes"]
            entry=next((modes[m] for m in ("recovery","structure") if modes.get(m,{}).get("status")=="ok"),None)
            if entry:
                paths.append(Path(entry["mapping"]))
    paths=list(dict.fromkeys(p.resolve() for p in paths))
    if not paths:
        ap.error("Provide at least one saved mapping or benchmark report.")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    meta={}
    if args.prepare_only:
        paddle=best=None
    else:
        try:
            paddle, meta["paddle-v5"] = o.paddle_reader("paddle-v5",args.device,args.threads)
            best, meta["tesseract-best"] = o.tesseract_reader(args.languages,args.best_dir.resolve(),7)
        except Exception as exc:
            o.write(out/"initialization_error.json",{"error":f"{type(exc).__name__}: {exc}"})
            ap.exit(1,f"OCR initialization failed: {exc}\n")
    results={"schema":"super-ocr-shadow-batch-v1","accuracy_status":"not_measured","issues":[],"model_metadata":meta}
    for i,path in enumerate(paths,1):
        folder=out/f"issue-{i:03d}"
        print(f"[{i}/{len(paths)}] {path}",flush=True)
        try:
            summary=audit_issue(path,folder,paddle,best,meta,args.max_lines,args.render_factor,args.prepare_only)
            status="prepared" if args.prepare_only else "ok" if summary["paddle_lines_read"]==summary["lines_examined"] and summary["lines_examined"] and not summary["best_failed_lines"] else "partial"
            results["issues"].append({"mapping":str(path),"folder":str(folder),"summary":summary,"status":status})
        except (OSError,ValueError,RuntimeError,TypeError,KeyError) as exc:
            results["issues"].append({"mapping":str(path),"folder":str(folder),"status":"failed","error":f"{type(exc).__name__}: {exc}"})
            print("FAILED:",exc,flush=True)
        o.write(out/"batch_summary.json",results)
    print("Batch summary:",out/"batch_summary.json")
    if not args.prepare_only:
        print("Source images and line evidence: issue-*/review.html")
    return int(any(row["status"] not in {"ok","prepared"} for row in results["issues"]))

if __name__=="__main__":
    raise SystemExit(main())
