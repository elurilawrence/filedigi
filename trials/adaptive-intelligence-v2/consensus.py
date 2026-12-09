"""Independent readers, crop provenance, bounded escalation and cache."""
from collections import Counter,defaultdict
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from reader_runtime import paddle_preflight
from hashlib import sha256
from pathlib import Path
import base64,json,math,os,re,subprocess,sys
import urllib.request
from intelligence import (TEXT_ROLES,bbox_valid,compare,corpus_signals,digest,key,numbers,
                          profile,read,write,split_for)
from triage import raw_region

def select_lines(mapping,limit,rate,corpus=None,gazetteer=None):
    candidates=[];unavailable=[]
    for p in mapping["pages"]:
        for r in p["regions"]:
            if r["kind"] not in TEXT_ROLES or r.get("duplicate_of"):continue
            lines=r.get("ocr_lines") or []
            # Native direct regions are not passed to a line-only recognizer
            # as a multiline crop. Retain them for the structural audit.
            if not lines:
                unavailable.append({"page":p["number"],"region_id":r["id"],"reason":"no_line_geometry"})
                continue
            for i,line in enumerate(lines):
                text=line.get("text","")
                if not text.strip() or not bbox_valid(line.get("bbox"),p["size"]):continue
                reasons=list(profile(text)["flags"]);rank=5*len(reasons)
                c=line.get("confidence")
                if isinstance(c,(float,int)) and c<75:reasons.append("low_raw_ocr_confidence");rank+=4
                if numbers(text):reasons.append("numeric_span");rank+=3
                if r.get("review_reason"):reasons.append("region_held");rank+=2
                if r["kind"] in {"title","section_header"}:rank+=1
                linguistic=corpus_signals(text,corpus)
                if linguistic and corpus.get("training_records",0)>=30 and linguistic["known_trigram_ratio"]<.5:
                    reasons.append("unfamiliar_character_sequences");rank+=1
                sid=sha256(json.dumps([mapping["settings"]["pdf_sha256"],p["number"],r["id"],i,line["bbox"]],sort_keys=True).encode()).hexdigest()[:24]
                matching=[]
                if gazetteer:
                    # Exact text occurrence is advisory, never used as a replacement.
                    s=key(text).casefold()
                    matching=[v for v in gazetteer if key(v).casefold() in s][:10]
                candidates.append({"id":sid,"page":p["number"],"region_id":r["id"],"line_index":i,
                    "bbox":line["bbox"],"page_size":p["size"],"primary":text,"confidence":c,"reasons":reasons,
                    "rank":rank,"linguistic":linguistic,"gazetteer_matches":matching,"source":r.get("text_source"),
                    "region_text_exact_lines":r.get("text")=="\n".join(x.get("text","") for x in lines)})
    ordered=sorted(candidates,key=lambda x:(-x["rank"],x["id"]))
    seen={};ranked=[]
    for row in ordered:
        location=(row["page"],*row["bbox"])
        if location not in seen:seen[location]=row;ranked.append(row)
        elif key(seen[location]["primary"])!=key(row["primary"]):
            original=seen[location]
            original.setdefault("geometry_alternatives",[]).append({k:row[k] for k in ("region_id","line_index","primary")})
            if "conflicting_same_box" not in original["reasons"]:
                original["reasons"].append("conflicting_same_box");original["rank"]+=8
    ranked.sort(key=lambda x:(-x["rank"],x["id"]))
    candidates=ranked
    target=min(limit,max(1,math.ceil(len(candidates)*rate))) if candidates and limit>0 and rate>0 else 0
    flagged=[x for x in ranked if x["reasons"]]
    # Preserve a deterministic sample of apparently easy lines to estimate
    # missed error risks; do not call this an unbiased accuracy estimate.
    easy=[x for x in ranked if not x["reasons"]]
    audit=min(len(easy),max(1,target//10)) if target>=2 else 0
    # Spread risk-ranked examples over regions/pages instead of allowing a
    # long noisy article to consume the entire audit budget. Prioritize
    # high-risk evidence within each bounded round.
    def spread(items,n):
        buckets=defaultdict(list)
        for r in items:buckets[(r["page"],r["region_id"])].append(r)
        result=[]
        while buckets and len(result)<n:
            heads=sorted(buckets,key=lambda k:(-buckets[k][0]["rank"],buckets[k][0]["id"]))
            # Interleave pages, still prioritize top risk within each page.
            pages=defaultdict(list)
            for k in heads:pages[k[0]].append(k)
            while pages and len(result)<n:
                for page in sorted(list(pages),key=lambda p:(-buckets[pages[p][0]][0]["rank"],p)):
                    k=pages[page].pop(0);result.append(buckets[k].pop(0))
                    if not buckets[k]:del buckets[k]
                    if not pages[page]:del pages[page]
                    if len(result)>=n:break
        return result
    selected=spread(flagged,target-audit)+spread(easy,audit)
    if len(selected)<target:
        used={r["id"] for r in selected}
        selected += [r for r in ranked if r["id"] not in used][:target-len(selected)]
    for x in selected:
        if not x["reasons"]:x["reasons"]=["agreement_spot_check"]
    selected_ids={r["id"] for r in selected}
    return selected,{"eligible_lines":len(candidates),"flagged_lines":len(flagged),
                     "selected_lines":len(selected),"deferred_flagged_lines":sum(x["id"] not in selected_ids for x in flagged),
                     "regions_without_line_geometry":unavailable,
                     "eligible_by_page":dict(Counter(str(r["page"]) for r in candidates)),
                     "selected_by_page":dict(Counter(str(r["page"]) for r in selected)),
                     "flagged_by_reason":dict(Counter(x for r in flagged for x in r["reasons"])),
                     "selected_by_reason":dict(Counter(x for r in selected for x in r["reasons"])),
                     "selection_policy":"risk_ranked_page_region_spread_not_random_accuracy_sample"}

def prepare_crops(pdf,mapping,rows,folder,preprocess=False):
    import pypdfium2 as pdfium
    groups=defaultdict(list)
    for r in rows:groups[r["page"]].append(r)
    folder.mkdir(parents=True,exist_ok=True)
    with pdfium.PdfDocument(pdf) as doc:
        for num,items in groups.items():
            with closing(doc[num-1]) as page:
                # Reproduce mapper geometry exactly. Reject different render
                # dimensions instead of silently cropping the wrong text.
                dpi=mapping["settings"]["parameters"].get("dpi",220)
                scale=min(dpi/72,4400/max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    img=bitmap.to_pil().convert("RGB");coords=bitmap.get_posconv(page)
                    with closing(page.get_textpage()) as textpage:
                        for item in items:
                            if list(img.size)!=list(item["page_size"]):raise ValueError("Mapping/render dimension mismatch")
                            x0,y0=map(math.floor,item["bbox"][:2]);x1,y1=map(math.ceil,item["bbox"][2:]);margin=max(1,round((y1-y0)*.12))
                            # The very same original extent with minimal horizontal
                            # space. Store both logical box and actual crop box.
                            cropbox=[max(0,x0-margin),max(0,y0-1),min(img.width,x1+margin),min(img.height,y1+1)]
                            path=folder/(item["id"]+".png");img.crop(cropbox).save(path)
                            item.update(crop=str(path.resolve()),crop_sha256=digest(path),crop_bbox=cropbox,
                                        native_raw=raw_region(textpage,coords,item),pdf_sha256=mapping["settings"]["pdf_sha256"])
                            if preprocess:
                                from preprocessing import variant
                                cleaned,info=variant(img.crop(cropbox))
                                item["preprocessing"]=info
                                if info["steps"]:
                                    dest=folder.parent/"variants";dest.mkdir(exist_ok=True)
                                    processed=dest/(item["id"]+".png");cleaned.save(processed)
                                    item["variant_crop"]=str(processed.resolve())
                                    item["variant_sha256"]=digest(processed)
    return rows

def prepare_variants(rows,folder):
    """Only preprocess lines actually escalated to the best reader."""
    from PIL import Image
    from preprocessing import variant
    folder.mkdir(parents=True,exist_ok=True)
    for item in rows:
        with Image.open(item["crop"]) as im:cleaned,info=variant(im)
        item["preprocessing"]=info
        if info["steps"]:
            dest=folder/(item["id"]+".png");cleaned.save(dest)
            item["variant_crop"]=str(dest.absolute());item["variant_sha256"]=digest(dest)
    return rows

def paddle_rows(args,rows,output,cache):
    if not rows:return {},{}
    preflight=getattr(args,"paddle_runtime",None) or paddle_preflight(args)
    interpreter=Path(preflight["launch_path"]);model=Path(preflight["model_dir"])
    worker=Path(__file__).with_name("reader_worker.py")
    identity={"engine":"paddle","model":args.paddle_model_name,"model_sha256":preflight["model_sha256"],
              "runtime":preflight["runtime"],"worker_sha256":digest(worker),"threads":args.secondary_threads,
              "batch_size":getattr(args,"paddle_batch",8),"device":"cpu"}
    scope=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    cached={};missing=[]
    for row in rows:
        if digest(row["crop"])!=row["crop_sha256"]:raise ValueError("Paddle crop hash mismatch")
        file=cache/scope/(row["crop_sha256"]+".json")
        if file.is_file():
            try:data=read(file)
            except (OSError,ValueError):data={}
            if data.get("identity")==identity and data.get("crop_sha256")==row["crop_sha256"] and data.get("result",{}).get("status")=="ok":
                cached[row["id"]]=data["result"];continue
        missing.append(row)
    if missing:
        request=output/"paddle_request.json";result=output/"paddle_results.json"
        write(request,{"items":[{k:x[k] for k in ("id","crop","crop_sha256")} for x in missing]})
        with (output/"paddle.log").open("w") as log:
            result_proc=subprocess.run([str(interpreter),str(worker),"--request",str(request),"--output",str(result),
                            "--model-dir",str(model),"--model-name",args.paddle_model_name,"--threads",str(args.secondary_threads),
                            "--batch-size",str(getattr(args,"paddle_batch",8))],
                           stdout=log,stderr=subprocess.STDOUT,timeout=args.secondary_timeout)
        if result_proc.returncode:
            raise RuntimeError(f"Paddle inference worker failed ({result_proc.returncode}); inspect {output/'paddle.log'}")
        new=read(result)["rows"]
        for row in missing:
            r=new.get(row["id"],{"status":"error","error":"missing_result"})
            cached[row["id"]]=r
            if r.get("status")=="ok":write(cache/scope/(row["crop_sha256"]+".json"),{"identity":identity,"crop_sha256":row["crop_sha256"],"result":r})
    return cached,{**identity,"cache_hits":len(rows)-len(missing),
                   "inference_attempted":len(missing),
                   "nonempty_successes":sum(r.get("status")=="ok" and bool(r.get("text","").strip()) for r in cached.values()),
                   "line_errors":sum(r.get("status")!="ok" or not r.get("text","").strip() for r in cached.values())}

def best_rows(args,rows,output,cache,languages):
    if not rows:return {},{}
    if not args.best_dir or not Path(args.best_dir).is_dir():raise ValueError("Existing tessdata_best directory required")
    best=Path(args.best_dir).resolve();langs=languages.split("+")
    files={x:digest(best/(x+".traineddata")) for x in langs}
    version=subprocess.run(["tesseract","--version"],capture_output=True,text=True,check=True,timeout=20).stdout.splitlines()[0]
    identity={"engine":"tesseract_best","version":version,"models":files,"languages":languages,"psm":7}
    scope=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    def recognize(row):
        source=Path(row.get("variant_crop") or row["crop"])
        source_hash=row.get("variant_sha256") or row["crop_sha256"]
        if digest(source)!=source_hash:raise ValueError("Secondary OCR input hash mismatch")
        path=cache/scope/(source_hash+".json")
        if path.is_file():
            try:item=read(path)
            except (OSError,ValueError):item={}
            if item.get("identity")==identity and item.get("crop_sha256")==source_hash and item.get("result",{}).get("status")=="ok":
                return row["id"],item["result"],True
        try:
            v=subprocess.run(["tesseract",str(source),"stdout","-l",languages,"--psm","7","--tessdata-dir",str(best)],
                             capture_output=True,text=True,check=True,timeout=60,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
            result={"text":v.stdout.strip(),"status":"ok","input_sha256":source_hash}
            if result["text"]:write(path,{"identity":identity,"crop_sha256":source_hash,"result":result})
        except (subprocess.SubprocessError,OSError) as e:result={"status":"error","error":type(e).__name__}
        return row["id"],result,False
    workers=min(len(rows),getattr(args,"best_workers",4))
    with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(recognize,rows))
    return {sid:res for sid,res,_ in results},{**identity,"cache_hits":sum(hit for _,_,hit in results),
        "workers":workers,"line_errors":sum(res.get("status")!="ok" or not res.get("text","").strip() for _,res,_ in results)}

def decide(row,paddle=None,best=None):
    """No automatic replacement of accepted text; only exact candidate consensus."""
    primary=row["primary"];readings={"primary":primary}
    if paddle and paddle.get("status")=="ok" and paddle.get("text","").strip():readings["paddle"]=paddle["text"]
    if best and best.get("status")=="ok" and best.get("text","").strip():readings["tesseract_best"]=best["text"]
    native=row.get("native_raw","")
    if profile(native)["native_plausible"]:readings["native"]=native
    agreements={k:compare(primary,v) for k,v in readings.items() if k!="primary"}
    alternatives=[a["primary"] for a in row.get("geometry_alternatives",[])]
    numeric_conflict=any(numbers(v)!=numbers(primary) for v in [*readings.values(),*alternatives])
    # Paddle and Tesseract are different families; two Tesseract variants are not.
    # Native text is a separate source and must not override the actual pixels.
    proposal=None;status="review_without_independent_reader"
    if "paddle" in readings:
        if key(readings["paddle"])==key(primary) and not numeric_conflict and not profile(primary)["flags"] and not alternatives:
            status="independent_agreement"
        elif ("tesseract_best" in readings and key(readings["paddle"])==key(readings["tesseract_best"])
              and not numeric_conflict and not alternatives and not profile(readings["paddle"])["flags"]):
            proposal=readings["paddle"];status="corroborated_review_proposal"
        else:status="engine_disagreement"
    elif "tesseract_best" in readings:status="same_family_comparison_only"
    if numeric_conflict:status="numeric_disagreement";proposal=None
    return {**row,"readings":readings,"reader_evidence":{"paddle":paddle,"tesseract_best":best},"comparison":agreements,"status":status,
            "proposed_text":proposal,"production_action":"preserve_original","human_review_required":status!="independent_agreement"}

def supervise_local(model,row,timeout):
    # Local-only optional constrained selector. The VLM cannot introduce an
    # alternative string; only select an already-observed exact candidate.
    candidates=list(dict.fromkeys(row["readings"].values()))
    if len(candidates)<2:return {"status":"not_needed"}
    image=Path(row["crop"])
    if digest(image)!=row["crop_sha256"]:raise ValueError("Crop hash changed")
    prompt=("Inspect the exact image. Choose the candidate that reproduces the printed text verbatim. "
            "Never correct names or numbers by context. If uncertain choose -1. Return ONLY JSON "
            '{"choice": integer}. Candidates: '+json.dumps(candidates,ensure_ascii=False))
    payload={"model":model,"messages":[{"role":"user","content":prompt,"images":[base64.b64encode(image.read_bytes()).decode()]}],
             "stream":False,"format":{"type":"object","properties":{"choice":{"type":"integer"}},"required":["choice"],"additionalProperties":False},
             "options":{"temperature":0,"num_predict":40}}
    request=urllib.request.Request("http://127.0.0.1:11434/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    try:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args,**kwargs):raise ValueError("External vision redirect refused")
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        with opener.open(request,timeout=timeout) as f:reply=json.loads(f.read(200000))
        choice=json.loads(reply["message"]["content"])["choice"]
        if type(choice) is int and 0<=choice<len(candidates):
            return {"status":"advisory_choice","text":candidates[choice],"model":model}
        return {"status":"abstained","model":model}
    except Exception as exc:return {"status":"error","error":type(exc).__name__,"model":model}
