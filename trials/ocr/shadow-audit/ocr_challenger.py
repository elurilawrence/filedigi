#!/usr/bin/env python3
"""Compare local OCR engines on identical original-PDF text-line crops."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
from hashlib import sha256
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from unicodedata import normalize

MODELS = {"paddle-v3": "te_PP-OCRv3_mobile_rec",
          "paddle-v5": "te_PP-OCRv5_mobile_rec",
          "paddle-en": "en_PP-OCRv5_mobile_rec"}
ENGINES = ("mapped", "current", "best", *MODELS)
TEXT_KINDS = {"text", "title", "section_header", "list_item", "caption"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(text):
    # ZWJ/ZWNJ are nonprinting shaping controls. Leave all visible Unicode,
    # punctuation, letter marks and numeric characters unchanged.
    return " ".join(normalize("NFC", text).replace("\u200c", "").replace("\u200d", "").split())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ch in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1,
                               previous[j-1] + (ch != other)))
        previous = current
    return previous[-1]


def numbers(text):
    return re.findall(r"[+−-]?\d+(?:[.,:/]\d+)*(?:\s*%)?", norm(text))


def valid_box(box, size):
    return (isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box)
            and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1])


def category(region, line):
    if numbers(line["text"]):
        return "numeric"
    if region["kind"] in {"title", "section_header"}:
        return "headline"
    if (line.get("confidence") or 0) < 80:
        return "low-confidence"
    return "body"


def pool(mapping):
    rows = []
    seen = set()
    for page in mapping["pages"]:
        for r in page["regions"]:
            if r["kind"] not in TEXT_KINDS or r.get("text_source") != "tesseract" or r.get("duplicate_of"):
                continue
            for i, line in enumerate(r.get("ocr_lines") or []):
                bbox = line.get("bbox")
                if (not line.get("text", "").strip() or not valid_box(bbox, page["size"])
                        or bbox[3]-bbox[1] < 7 or bbox[2]-bbox[0] < 15):
                    continue
                key = (page["number"], *bbox)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"page": page["number"], "region_id": r["id"], "line_index": i,
                             "bbox": bbox, "page_size": page["size"], "region_bbox": r["bbox"],
                             "category": category(r, line), "mapped_text": line["text"],
                             "mapped_confidence": line.get("confidence")})
    return rows


def choose(rows, limit, seed, requested=()):
    if requested:
        keys = {f"{r['region_id']}:{r['line_index']}":r for r in rows}
        if len(set(requested)) != len(requested) or set(requested) - keys.keys():
            raise ValueError("duplicate or unknown --line identifier")
        return [keys[k] for k in requested]
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    for available in groups.values():
        available.sort(key=lambda r: sha256(json.dumps([seed, r["page"],r["bbox"]]).encode()).hexdigest())
    selected = []
    while len(selected) < limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop(0))
    return selected


def crop_box(row):
    x0,y0,x1,y1 = row["bbox"]
    pw,ph = row["page_size"]
    h = y1-y0
    # Tight vertical margins avoid neighbouring lines; a little horizontal
    # whitespace avoids clipping characters at the text detection boundary.
    return [max(0,x0-max(2,round(h*.15))),max(0,y0-1),
            min(pw,x1+max(2,round(h*.15))),min(ph,y1+1)]


def build_dataset(mappings, output, limit, seed, requested, render_factor):
    import pypdfium2 as pdfium
    output.mkdir(parents=True, exist_ok=False)
    (output/"images").mkdir()
    dataset = {"schema":"super-ocr-line-pilot-v1","samples":[],"sources":[]}
    seen = set()
    for path in mappings:
        mapping = read(path)
        settings = mapping["settings"]
        source = Path(mapping["source_pdf"])
        pdf_hash = digest(source)
        if pdf_hash != settings["pdf_sha256"]:
            raise ValueError(f"source PDF hash mismatch for {path}")
        if pdf_hash in seen:
            continue
        seen.add(pdf_hash)
        selected = choose(pool(mapping),limit,seed,requested)
        if not selected:
            continue
        info = settings["issue"]
        dataset["sources"].append({"pdf_sha256":pdf_hash,"mapping_sha256":digest(path),
            **{k:info.get(k,"") for k in ("publisher","edition","issue_date","kind")}})
        by_page = defaultdict(list)
        for row in selected:
            by_page[row["page"]].append(row)
        with pdfium.PdfDocument(source) as document:
            for number, rows in sorted(by_page.items()):
                w,h = rows[0]["page_size"]
                with closing(document[number-1]) as page:
                    base = min(settings["parameters"]["dpi"]/72,4400/max(page.get_size()))
                    with closing(page.render(scale=base)) as bitmap:
                        if tuple(bitmap.to_pil().size) != (w,h):
                            raise ValueError("PDF geometry changed; source line coordinates cannot be reused")
                    scale = min(base*render_factor, 8800/max(page.get_size()))
                    with closing(page.render(scale=scale)) as bitmap:
                        image = bitmap.to_pil().convert("RGB")
                    for row in rows:
                        box = crop_box(row)
                        actual = [round(v*(image.width/w if i%2==0 else image.height/h))
                                  for i,v in enumerate(box)]
                        sid = sha256(json.dumps([pdf_hash,number,row["bbox"]]).encode()).hexdigest()[:20]
                        dest = output/"images"/(sid+".png")
                        image.crop(actual).save(dest)
                        dataset["samples"].append({**row,"id":sid,"pdf_sha256":pdf_hash,
                            "publisher":info.get("publisher",""),"edition":info.get("edition",""),
                            "image":str(dest.relative_to(output)),"image_sha256":digest(dest),
                            "crop_bbox":box,"render_scale":scale})
    if not dataset["samples"]:
        raise ValueError("No usable text lines")
    write(output/"samples.json",dataset)
    refs = {"schema":"super-ocr-line-references-v1","dataset_sha256":digest(output/"samples.json"),
            "labels":{r["id"]:{"text":None,"exclude_reason":None} for r in dataset["samples"]}}
    write(output/"references.json",refs)
    write_review(output,dataset,refs)
    return dataset


def write_review(output,dataset,refs):
    rows=[]
    for r in dataset["samples"]:
        key=html.escape(r["id"],quote=True)
        label=refs["labels"][r["id"]]
        rows.append(f'<section><div class="meta">{html.escape(r["region_id"])}:{r["line_index"]} · {html.escape(r["category"])}</div>'
                    f'<img alt="Original printed line" src="{html.escape(r["image"],quote=True)}">'
                    f'<textarea data-label="{key}" placeholder="Type the exact printed text">{html.escape(label.get("text") or "")}</textarea>'
                    f'<label>Exclude reason (only if the crop is incomplete or unreadable)<input data-exclude="{key}" value="{html.escape(label.get("exclude_reason") or "",quote=True)}"></label></section>')
    initial=json.dumps({"schema":refs["schema"],"dataset_sha256":refs["dataset_sha256"]}).replace("<","\\u003c")
    doc='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{margin:0;font:16px system-ui;background:#f6f7fa;color:#172337}main{max-width:1020px;margin:auto;padding:24px}section{background:white;border:1px solid #dae0e8;border-radius:12px;padding:16px;margin:12px 0}.meta{font-size:13px;color:#53657a;margin-bottom:8px}img{display:block;max-width:100%;height:auto;border:1px solid #dee5ec}textarea,input{box-sizing:border-box;width:100%;margin-top:8px;font:inherit;padding:10px;border:1px solid #bdc9d5;border-radius:6px}label{font-size:13px;color:#53657a}button{font:inherit;background:#1765b0;color:white;padding:12px 22px;border:0;border-radius:8px;cursor:pointer;position:sticky;top:12px}textarea{min-height:66px}</style></head><body><main><h1>OCR line reference review</h1><p>Read the original line image. Type the exact Telugu/English text, including digits and punctuation. Leave uncertain text blank or supply an exclusion reason. OCR predictions are deliberately hidden.</p><button id="save">Export references.json</button>'''
    doc+="".join(rows)+'''<script>const base='''+initial+''';document.getElementById("save").addEventListener("click",()=>{const labels={};document.querySelectorAll("[data-label]").forEach(n=>{const id=n.dataset.label,ex=document.querySelector('[data-exclude="'+id+'"]').value.trim();labels[id]={text:ex?null:(n.value.trim()||null),exclude_reason:ex||null}});const blob=new Blob([JSON.stringify({...base,labels},null,2)],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="references.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)});</script></main></body></html>'''
    (output/"review.html").write_text(doc,encoding="utf-8")


def load_dataset(root):
    path=root/"samples.json"
    data=read(path)
    if data.get("schema")!="super-ocr-line-pilot-v1" or not data["samples"]:
        raise ValueError("invalid or empty dataset")
    seen=set()
    for row in data["samples"]:
        sid=row["id"]
        if sid in seen or not re.fullmatch("[a-f0-9]{20}", sid):
            raise ValueError("invalid or duplicate sample identifier")
        seen.add(sid)
        p=(root/row["image"]).resolve()
        if not p.is_relative_to(root) or digest(p)!=row["image_sha256"]:
            raise ValueError("sample image hash/path mismatch")
    return data,digest(path)


def load_references(root, data, data_sha, reference=None):
    refs=read(reference or root/"references.json")
    if refs.get("schema")!="super-ocr-line-references-v1" or refs.get("dataset_sha256")!=data_sha:
        raise ValueError("references belong to a different dataset")
    if set(refs["labels"])!={r["id"] for r in data["samples"]}:
        raise ValueError("reference labels do not match sample IDs")
    for label in refs["labels"].values():
        if (label.get("text") is not None and not isinstance(label["text"],str)
                or label.get("exclude_reason") and label.get("text")):
            raise ValueError("invalid reference label")
    return refs


def tesseract_reader(languages, data_dir, psm):
    cmd=["tesseract","--list-langs"]
    if data_dir:
        cmd.extend(["--tessdata-dir",str(data_dir)])
    check=subprocess.run(cmd,capture_output=True,text=True,check=True)
    if not set(languages.split("+")) <= set(check.stdout.splitlines()[1:]):
        raise RuntimeError("Tesseract language models unavailable: "+languages)
    match=re.search(r'in "([^"]+)"',check.stdout.splitlines()[0] if check.stdout else "")
    installed_dir=data_dir or (Path(match.group(1)) if match else None)
    def recognize(path):
        command=["tesseract",str(path),"stdout","-l",languages,"--oem","1","--psm",str(psm)]
        if data_dir:
            command.extend(["--tessdata-dir",str(data_dir)])
        env=os.environ.copy()
        env["OMP_THREAD_LIMIT"]="1"
        r=subprocess.run(command,env=env,capture_output=True,text=True,check=True,timeout=60)
        return {"text":r.stdout.strip()}
    return recognize, {"version":subprocess.run(["tesseract","--version"],capture_output=True,text=True,check=True).stdout.splitlines()[0],
                       "tessdata_dir":str(data_dir) if data_dir else "system_default","languages":languages,"psm":psm,
                       "model_sha256":{lang:digest(installed_dir/(lang+".traineddata")) for lang in languages.split("+")}
                       if installed_dir and all((installed_dir/(lang+".traineddata")).is_file() for lang in languages.split("+")) else None}


def paddle_reader(name, device, threads):
    import paddle
    import paddleocr
    from paddleocr import TextRecognition
    model=TextRecognition(model_name=MODELS[name],device=device,cpu_threads=threads,enable_mkldnn=False)
    def recognize(path):
        result=list(model.predict(input=str(path),batch_size=1))
        if len(result)!=1:
            raise RuntimeError("expected exactly one text recognition result")
        r=result[0]
        # PaddleX result is dict-like; its documented JSON representation can
        # also wrap the record in a 'res' object.
        if "rec_text" in r:
            record=r
        else:
            obj=r.json
            if isinstance(obj,str):
                obj=json.loads(obj)
            record=obj.get("res",obj)
        value=record["rec_text"]
        score=float(record["rec_score"])
        if not isinstance(value,str) or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError("invalid model response")
        return {"text":value,"engine_confidence":score}
    return recognize,{"model":MODELS[name],"paddle":paddle.__version__,"paddleocr":paddleocr.__version__,"device":device}


def run_dataset(root, engines, output, languages, best_dir, current_dir, device, threads, psm):
    dataset,data_sha=load_dataset(root)
    output.mkdir(parents=True,exist_ok=False)
    report={"schema":"super-ocr-challenger-results-v1","dataset_sha256":data_sha,"engines":{}}
    for engine in engines:
        print("Engine:",engine,flush=True)
        rows={}
        started=time.perf_counter()
        try:
            if engine=="mapped":
                recognize=None
                metadata={"description":"Original mapping OCR transcript (not rerun on line crops)"}
            elif engine in {"current","best"}:
                if engine=="best" and not best_dir:
                    raise ValueError("--best-dir is required for tessdata_best")
                recognize,metadata=tesseract_reader(languages,best_dir if engine=="best" else current_dir,psm)
            else:
                recognize,metadata=paddle_reader(engine,device,threads)
        except Exception as exc:
            report["engines"][engine]={"status":"initialization_failed","error":f"{type(exc).__name__}: {exc}","rows":{}}
            write(output/"readings.json",report)
            print("Initialization failed:",exc,flush=True)
            continue
        init_s=round(time.perf_counter()-started,3)
        for sample in dataset["samples"]:
            started=time.perf_counter()
            try:
                reading=({"text":sample["mapped_text"],"engine_confidence":sample.get("mapped_confidence")} if engine=="mapped"
                         else recognize(root/sample["image"]))
                if not isinstance(reading["text"],str):
                    raise ValueError("OCR did not return text")
                rows[sample["id"]]={"status":"ok",**reading,"seconds":round(time.perf_counter()-started,4)}
            except Exception as exc:
                rows[sample["id"]]={"status":"failed","error":f"{type(exc).__name__}: {exc}","seconds":round(time.perf_counter()-started,4)}
        report["engines"][engine]={"status":"complete" if all(r["status"]=="ok" for r in rows.values()) else "partial",
                                  "initialization_seconds":init_s,"metadata":metadata,"rows":rows}
        write(output/"readings.json",report)
        print(f"  {sum(r['status']=='ok' for r in rows.values())}/{len(rows)} lines recognized",flush=True)
        del recognize
    return report


def score_group(samples, labels, predictions):
    expected=errors=words=word_errors=exact=digits_cases=digits_correct=spurious_numbers=failed=0
    for sample in samples:
        label=labels[sample["id"]]
        ref=norm(label["text"])
        actual=predictions.get(sample["id"],{})
        failed+=actual.get("status")!="ok"
        text=norm(actual.get("text","")) if actual.get("status")=="ok" else ""
        expected+=len(ref);errors+=edit_distance(ref,text)
        words+=len(ref.split());word_errors+=edit_distance(ref.split(),text.split())
        exact+=text==ref
        # A fixed numeric-reference denominator allows paired comparison.
        # Also report inserted numbers on non-numeric reference lines.
        target,observed=numbers(ref),numbers(text)
        if target:
            digits_cases+=1;digits_correct+=target==observed
        elif observed:
            spurious_numbers+=1
    def pct(n,d):
        return round(100*n/d,2) if d else None
    return {"labeled_lines":len(samples),"failed_lines":failed,"reference_characters":expected,
            "character_errors":errors,"cer_pct":pct(errors,expected),"wer_pct":pct(word_errors,words),
            "exact_line_pct":pct(exact,len(samples)),"numeric_lines":digits_cases,
            "numeric_exact_pct":pct(digits_correct,digits_cases),
            "spurious_numeric_lines":spurious_numbers}


def score_dataset(root, readings, output, reference=None):
    dataset,data_sha=load_dataset(root)
    refs=load_references(root,dataset,data_sha,reference)
    if readings["dataset_sha256"]!=data_sha:
        raise ValueError("OCR readings belong to another dataset")
    labels=refs["labels"]
    included=[s for s in dataset["samples"] if isinstance(labels[s["id"]].get("text"),str)
              and norm(labels[s["id"]]["text"]) and not labels[s["id"]].get("exclude_reason")]
    result={"schema":"super-ocr-challenger-score-v1","dataset_sha256":data_sha,
            "reference_sha256":digest(reference or root/"references.json"),"total_samples":len(dataset["samples"]),
            "labeled_lines":len(included),"excluded_lines":sum(bool(l.get("exclude_reason")) for l in labels.values()),
            "status":"measured_on_labeled_lines" if included else "pending_reference",
            "reference_status":refs.get("reference_status","user_supplied_unverified"),
            "scope":"Fixed text-line recognition only; not full article extraction/layout accuracy.",
            "engines":{}}
    for name, engine in readings["engines"].items():
        stats=score_group(included,labels,engine["rows"])
        stats["status"]=engine["status"]
        stats["elapsed_recognition_seconds"]=round(sum(r.get("seconds",0) for r in engine["rows"].values()),3)
        stats["initialization_seconds"]=engine.get("initialization_seconds")
        stats["by_publisher"]={p:score_group([s for s in included if s["publisher"]==p],labels,engine["rows"])
                               for p in sorted({s["publisher"] for s in included})}
        result["engines"][name]=stats
    write(output/"score.json",result)
    with (output/"line_comparison.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        w=csv.writer(handle)
        w.writerow(["sample","publisher","region","line","category","reference",*readings["engines"]])
        for s in dataset["samples"]:
            vals=[s["id"],s["publisher"],s["region_id"],s["line_index"],s["category"],labels[s["id"]].get("text")]
            vals += [e["rows"].get(s["id"],{}).get("text") for e in readings["engines"].values()]
            w.writerow(["'"+v if isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")) else v for v in vals])
    for name,row in result["engines"].items():
        print(f"{name}: CER={row['cer_pct']}% WER={row['wer_pct']}% exact lines={row['exact_line_pct']}% numbers={row['numeric_exact_pct']}% failures={row['failed_lines']}",flush=True)
    print("Score:",output/"score.json")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    prep.add_argument("--mapping",action="append",type=Path,default=[])
    prep.add_argument("--benchmark-report",type=Path)
    prep.add_argument("--output",type=Path,required=True)
    prep.add_argument("--lines-per-pdf",type=int,default=32)
    prep.add_argument("--seed",default="super-ocr-line-v1")
    prep.add_argument("--line",action="append",default=[],help="Optional exact region_id:line_index; one mapping only")
    prep.add_argument("--render-factor",type=float,default=2)
    run=sub.add_parser("run")
    run.add_argument("--dataset",type=Path,required=True)
    run.add_argument("--output",type=Path,required=True)
    run.add_argument("--engines",nargs="+",choices=ENGINES,default=["mapped","current","best","paddle-v3","paddle-v5"])
    run.add_argument("--languages",default="tel+eng")
    run.add_argument("--best-dir",type=Path)
    run.add_argument("--current-dir",type=Path)
    run.add_argument("--device",default="cpu")
    run.add_argument("--threads",type=int,default=4)
    run.add_argument("--psm",type=int,choices=(7,13),default=7)
    score=sub.add_parser("score")
    score.add_argument("--dataset",type=Path,required=True)
    score.add_argument("--readings",type=Path,required=True)
    score.add_argument("--reference",type=Path)
    score.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        if a.command=="prepare":
            paths=a.mapping[:]
            if a.benchmark_report:
                report=read(a.benchmark_report)
                paths.extend(Path(r["modes"]["structure"]["mapping"]) for r in report["issues"]
                             if r["modes"].get("structure",{}).get("status")=="ok")
            if not paths or (a.line and len(paths)!=1) or not 1<=a.lines_per_pdf<=500 or not 1<=a.render_factor<=2:
                p.error("invalid mapping list, line selection or render budget")
            data=build_dataset(paths,a.output.resolve(),a.lines_per_pdf,a.seed,a.line,a.render_factor)
            print(f"Prepared {len(data['samples'])} lines. Open {a.output/'review.html'} to label.")
        elif a.command=="run":
            if not 1<=a.threads<=32 or len(a.engines)!=len(set(a.engines)):
                p.error("invalid thread count or duplicate engines")
            root=a.dataset.resolve()
            output=a.output.resolve()
            data=run_dataset(root,a.engines,output,a.languages,
                a.best_dir.resolve() if a.best_dir else None,a.current_dir.resolve() if a.current_dir else None,a.device,a.threads,a.psm)
            score_dataset(root,data,output)
            return int(any(x["status"]!="complete" for x in data["engines"].values()))
        else:
            output=a.output.resolve()
            output.mkdir(parents=True,exist_ok=False)
            score_dataset(a.dataset.resolve(),read(a.readings),output,a.reference)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        p.exit(1,f"Trial failed: {exc}\n")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
