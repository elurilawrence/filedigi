#!/usr/bin/env python3
"""Project SUPER: isolated adaptive document intelligence trial. Never writes production DB."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date,datetime,timezone,timedelta
from hashlib import sha256
import html,json,os,shutil,sqlite3,subprocess,sys,tempfile,time
from pathlib import Path
# Optional trial-only dependencies, installed without altering production venv.
for dep in (Path(__file__).resolve().parent.parent/"adaptive-intelligence"/"deps",
            Path(__file__).resolve().parents[3]/"adaptive-intelligence"/"deps" if len(Path(__file__).resolve().parents)>3 else Path(__file__).resolve().parent/"deps",
            Path(__file__).resolve().parents[3]/"adaptive-intelligence-v2"/"deps" if len(Path(__file__).resolve().parents)>3 else Path(__file__).resolve().parent/"deps",
            Path(__file__).resolve().parent/"deps"):
    if dep.is_dir():sys.path.insert(0,str(dep))
from intelligence import (VERSION,digest,read,write,profile,key,numbers,compare,layout_audit,
                          graph,split_for,train_feedback)
from triage import inspect
from consensus import select_lines,prepare_crops,prepare_variants,paddle_rows,best_rows,decide,supervise_local
from reader_runtime import paddle_preflight
from quality_guard import protection
HERE=Path(__file__).resolve().parent

def load_project(target):
    root=Path(target).resolve();ext=root/"article-extractor"
    if not (ext/"mapping.py").is_file() or not (ext/"newspaper-extraction/assemble.py").is_file():
        raise ValueError("Supply the installed Agent root")
    for p in (root,ext,ext/"newspaper-extraction"):
        sys.path.insert(0,str(p))
    import mapping,assemble
    return root,ext,mapping,assemble.assemble

def installed_fingerprint(ext):
    # Include all current mapper/assembly dependency source files so code
    # changes cannot reuse an old trial mapping cache unnoticed.
    files=list(ext.glob("*.py"))+list((ext/"newspaper-extraction").glob("*.py"))
    records={str(p.relative_to(ext)):digest(p) for p in sorted(files)}
    try:
        result=subprocess.run(["tesseract","--version"],capture_output=True,text=True,check=True,timeout=10)
        records["tesseract_version"]=result.stdout.splitlines()[0]
        info=subprocess.run(["tesseract","--list-langs"],capture_output=True,text=True,check=True,timeout=10)
        import re
        match=re.search(r'in "([^"]+)"',info.stdout.splitlines()[0])
        if match:
            folder=Path(match.group(1))
            records["tessdata_sha256"]={p.name:digest(p) for p in sorted(folder.glob("*.traineddata"))}
    except (OSError,subprocess.SubprocessError,IndexError):records["tesseract_version"]="unavailable"
    import importlib.metadata as im
    for module in ("pypdfium2","PyMuPDF","numpy","Pillow","onnxruntime","regex"):
        try:records["package_"+module]=im.version(module)
        except im.PackageNotFoundError:records["package_"+module]="not_installed"
    return records

def validate_source(path,pdf):
    data=read(path)
    if data["settings"].get("parameters",{}).get("layout_mode")!="structure" or data["settings"].get("structure_layout_version")!=3:
        raise ValueError("Use publisher-independent Structure V3 mapping, not legacy mapping")
    if not data.get("pages"):raise ValueError("No mapped pages")
    original=Path(pdf or data["source_pdf"]).resolve(strict=True)
    if digest(original)!=data["settings"]["pdf_sha256"]:raise ValueError("Source PDF SHA-256 mismatch")
    return data,original

def sample_report(path,root,cap,per_kind):
    report=read(path);seen=set();groups=defaultdict(list);skipped=[]
    for row in report["editions"]:
        if row.get("status") not in {"already_saved","downloaded","captured"} or not row.get("file"):continue
        p=Path(row["file"])
        if not p.is_absolute():p=root/p
        # Resolve only recorded actual files; no invented publisher routes.
        if not p.is_file():
            skipped.append({"publisher":row.get("publisher"),"edition":row.get("edition"),"reason":"missing_saved_file"});continue
        p=p.resolve();h=digest(p)
        expected=row.get("pdf_sha256") or row.get("sha256")
        if expected and expected!=h:
            skipped.append({"publisher":row.get("publisher"),"edition":row.get("edition"),"reason":"pdf_hash_mismatch"});continue
        if h in seen:
            skipped.append({"publisher":row.get("publisher"),"edition":row.get("edition"),"sha256":h,"reason":"exact_pdf_duplicate_representative_only; provenance retained in input report"});continue
        seen.add(h)
        groups[(row.get("publisher",""),row.get("kind",""))].append({**row,"file":str(p),"trial_sha256":h})
    # Avoid spending a small budget on the alphabetically first publishers.
    # Main/district groups receive round-robin coverage across publishers.
    by_publisher=defaultdict(list)
    for group,items in sorted(groups.items()):
        items.sort(key=lambda r:r["trial_sha256"])
        by_publisher[group[0]].append(items[:per_kind])
    queues={}
    for publisher,lists in by_publisher.items():
        queues[publisher]=[rows[n] for n in range(per_kind) for rows in lists if n<len(rows)]
    selected=[]
    while queues and (not cap or len(selected)<cap):
        for publisher in sorted(list(queues),key=lambda p:sha256((str(report.get("issue_date_ist",""))+p).encode()).hexdigest()):
            selected.append(queues[publisher].pop(0))
            if not queues[publisher]:del queues[publisher]
            if cap and len(selected)>=cap:break
    if not selected:raise ValueError("No verified-status saved PDFs in report")
    return {**report,"editions":selected},skipped

def baseline_mappings(args,root,ext,cache,run):
    if args.mapping:return [(p.resolve(),args.pdf) for p in args.mapping]
    report,skipped=sample_report(args.report.resolve(),root,args.max_issues,args.per_kind)
    from collection_audit import summarize
    write(run/"collection_audit.json",summarize(read(args.report)))
    write(run/"selected_report.json",report);write(run/"selection_skipped.json",skipped)
    # Triage before initiating model inference. All input hashes are checked.
    for row in report["editions"]:
        doc=inspect(Path(row["file"]))
        if doc["pdf_sha256"]!=row["trial_sha256"]:raise ValueError("Source changed during triage")
        if isinstance(row.get("pages"),int) and row["pages"]!=doc["source_pages"]:raise ValueError("PDF page count differs from acquisition report")
        write(run/"input-triage"/(doc["pdf_sha256"]+".json"),doc)
    model=Path(args.model or ext/"models/heron.onnx").resolve()
    out=cache/"baseline";out.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,str(ext/"extract.py"),"--report",str(run/"selected_report.json"),"--input-root",str(root),
         "--layout-mode","structure","--output",str(out),"--model",str(model),"--dpi",str(args.dpi),
         "--workers",str(args.workers),"--model-threads",str(args.model_threads),"--languages",args.languages,
         "--overlays"]
    if args.max_pages:cmd+=["--max-pages",str(args.max_pages)]
    with (run/"baseline.log").open("w") as log:
        result=subprocess.run(cmd,cwd=ext,stdout=log,stderr=subprocess.STDOUT)
    wanted={r["trial_sha256"] for r in report["editions"]};mappings=[]
    for path in out.glob("*/mapping.json"):
        d=read(path);s=d.get("settings",{});par=s.get("parameters",{})
        if (s.get("pdf_sha256") in wanted and par.get("dpi")==args.dpi and par.get("languages")==args.languages
                and par.get("max_pages")==args.max_pages and par.get("layout_mode")=="structure" and par.get("start_page")==1):
            mappings.append((path,None))
    mapped={read(p)["settings"]["pdf_sha256"] for p,_ in mappings}
    write(run/"mapping_stage.json",{"returncode":result.returncode,"requested":len(wanted),"mapped":len(mapped),
                                    "missing_pdf_sha256":sorted(wanted-mapped)})
    if len({read(p)["settings"]["pdf_sha256"] for p,_ in mappings})!=len(mappings):
        raise ValueError("Ambiguous cached mappings. Use --mapping for exact files")
    if not mappings:raise RuntimeError("Baseline mapping failed; inspect baseline.log")
    return sorted(mappings)

def copy_mapping(source,dest,pdf):
    d=read(source);dest.mkdir(parents=True,exist_ok=True)
    for page in d["pages"]:
        for r in page["regions"]:
            if r.get("kind")=="picture" and r.get("file"):
                rel=Path(r["file"])
                src=(source.parent/rel).resolve();dst=(dest/rel).resolve()
                if rel.is_absolute() or not src.is_relative_to(source.parent.resolve()) or not dst.is_relative_to(dest.resolve()):
                    raise ValueError("Unsafe photo path")
                if src.is_file():
                    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    d["source_pdf"]=str(pdf)
    target=dest/"mapping.json";write(target,d);return target

def optional_recovery(ext,candidate,assemble,root,folder,limit):
    data=read(candidate)
    if data["settings"].get("pixel_recovery_version"):
        return candidate,{"status":"already_recovered"}
    work=copy_mapping(candidate,folder/"recovery-input",Path(data["source_pdf"]))
    write(work.with_name("extraction.json"),assemble(work))
    result=subprocess.run([sys.executable,str(ext/"newspaper-extraction/recover_structure.py"),str(work),
                           "--max-regions",str(limit)],cwd=ext,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (folder/"recovery.log").write_text(result.stdout,encoding="utf-8")
    if result.returncode:return candidate,{"status":"recovery_failed_preserved_previous","returncode":result.returncode}
    lines=[x.removeprefix("Recovery directory: ").strip() for x in result.stdout.splitlines() if x.startswith("Recovery directory: ")]
    if len(lines)!=1:return candidate,{"status":"recovery_path_unconfirmed"}
    out=Path(lines[0]).resolve()
    if not out.is_relative_to(ext/"validation") or not (out/"mapping.json").is_file():raise ValueError("Unexpected recovery output path")
    return out/"mapping.json",{"status":"completed","comparison":str(out/"comparison.json")}

def signature(article):
    a=deepcopy(article)
    for asset in a["assets"]:asset["file"]=Path(asset["file"]).name
    return a

def preservation(baseline,candidate):
    b={x["candidate_id"]:signature(x) for x in baseline["articles"]}
    c={x["candidate_id"]:signature(x) for x in candidate["articles"]}
    unchanged=sum(c.get(k)==v for k,v in b.items())
    return {"baseline_accepted":len(b),"candidate_accepted":len(c),"exact_preserved":unchanged,
            "missing_or_changed":sorted(k for k,v in b.items() if c.get(k)!=v),
            "new_candidate_ids":sorted(c.keys()-b.keys()),"note":"Acceptance counts are not ground-truth accuracy."}

def article_templates(folder,original,candidate,baseline,new):
    audit=folder/"article-validation";audit.mkdir()
    issue=baseline["issue"]
    pages=[p["number"] for p in original["pages"]]
    if pages!=[p["number"] for p in candidate["pages"]]:raise ValueError("Baseline/candidate page sample differs")
    write(audit/"inventory.template.json",{k:issue[k] for k in ("publisher","edition","issue_date","pdf_sha256")}|
          {"pages":pages,"stories":[],"_instructions":"Enumerate all editorial stories on original sampled pages, including missed stories."})
    for mode,doc,filename in (("baseline",baseline,"baseline_extraction.json"),("candidate",new,"candidate_extraction.json")):
        write(audit/(mode+".decisions.template.json"),{"mapping_sha256":doc["issue"]["mapping_sha256"],
              "extraction_sha256":digest(folder/filename),"articles":{},
              "_instructions":"Judge every accepted candidate using the independent inventory."})

def validate_articles(args):
    root,ext,mapper,assemble=load_project(args.target)
    if args.output.exists():raise ValueError("Choose a new validation directory")
    if not args.inventory.is_file() or not args.baseline_decisions.is_file() or not args.candidate_decisions.is_file():
        raise ValueError("Complete independent inventory and both decision forms first")
    cmd=[sys.executable,str(ext/"newspaper-extraction/validate_edition.py"),
         "--extraction",str((args.issue/"candidate_extraction.json").resolve()),
         "--baseline",str((args.issue/"baseline_extraction.json").resolve()),
         "--reference",str(args.inventory.resolve()),"--decisions",str(args.candidate_decisions.resolve()),
         "--baseline-decisions",str(args.baseline_decisions.resolve()),"--output",str(args.output.resolve())]
    subprocess.run(cmd,cwd=ext,check=True)
    report=read(args.output/"quality-report.json")
    print("Independent issue comparison:",args.output/"quality-report.json")
    # One issue/sample cannot authorize a global replacement. Keep measured
    # deltas explicit, and leave promotion to the cross-publisher gate.
    write(args.output/"promotion_gate.json",{"status":"not_promoted","single_issue_only":True,
         "accuracy":report.get("accuracy"),"comparison":report.get("comparison"),
         "rule":"Compare on matched human-reviewed data; optimize above 75%, replacement only with material need, superiority and no known regressions."})
    return 0

def write_db(folder,baseline_mapping,candidate_mapping,baseline,candidate,rows,summary):
    target=folder/"audit.sqlite"
    with sqlite3.connect(target) as db:
        db.executescript("""
          CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE regions(stage TEXT NOT NULL, region_id TEXT NOT NULL,page INTEGER NOT NULL,record_json TEXT NOT NULL,PRIMARY KEY(stage,region_id));
          CREATE TABLE articles(stage TEXT NOT NULL, article_id TEXT NOT NULL,record_json TEXT NOT NULL,PRIMARY KEY(stage,article_id));
          CREATE TABLE readings(sample_id TEXT PRIMARY KEY,page INTEGER,region_id TEXT,crop_sha256 TEXT,status TEXT,record_json TEXT NOT NULL);
          CREATE TABLE review_items(stage TEXT,ordinal INTEGER,record_json TEXT NOT NULL,PRIMARY KEY(stage,ordinal));
        """)
        def dump(row):return json.dumps(row,ensure_ascii=False,allow_nan=False)
        db.executemany("INSERT INTO metadata VALUES(?,?)",[(k,dump(v)) for k,v in summary.items()])
        for stage,data,ex in [("baseline",baseline_mapping,baseline),("candidate",candidate_mapping,candidate)]:
            db.executemany("INSERT INTO regions VALUES(?,?,?,?)",[(stage,r["id"],page["number"],dump(r)) for page in data["pages"] for r in page["regions"]])
            db.executemany("INSERT INTO articles VALUES(?,?,?)",[(stage,a["id"],dump(a)) for a in ex["articles"]])
            db.executemany("INSERT INTO review_items VALUES(?,?,?)",[(stage,i,dump(r)) for i,r in enumerate(ex["review"])])
        db.executemany("INSERT INTO readings VALUES(?,?,?,?,?,?)",[(r["id"],r["page"],r["region_id"],r["crop_sha256"],r["status"],dump(r)) for r in rows])
    return target

def write_review(folder,rows,source):
    audit=folder/"ocr_audit.json"
    write(audit,{"schema":"adaptive-ocr-audit-v1","source":source,"samples":rows})
    template={"schema":"adaptive-human-reference-v1","audit_sha256":digest(audit),"reviewer":"",
              "references":[{"id":r["id"],"crop_sha256":r["crop_sha256"],"verified":False,"text":""} for r in rows]}
    write(folder/"review_template.json",template)
    # A local, read-only evidence browser. No external assets or accounts.
    esc=html.escape
    parts=["<!doctype html><html lang='en'><meta charset='utf-8'><title>Adaptive document review</title>",
           "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:12px;background:#f8fafc;color:#162033}article{background:white;border:1px solid #cbd5e1;padding:18px;margin:12px 0;border-radius:10px}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:1rem}small{color:#526174}</style>",
           "<h1>Source-grounded OCR review</h1><p>Inspect the original crop. Fill review_template.json with independent exact transcription; leave uncertain cases unverified. No production data written.</p>"]
    for r in rows:
        parts.append(f"<article><h3>{esc(r['status'])} · page {r['page']} · {esc(r['region_id'])}</h3><small>{esc(r['id'])}</small><p><img src='crops/{esc(Path(r['crop']).name)}' alt='Original page line crop'></p>")
        for engine,text in r["readings"].items():parts.append(f"<b>{esc(engine)}</b><pre>{esc(text)}</pre>")
        if r.get("vlm"):parts.append("<small>Optional VLM advisory only</small><pre>"+esc(str(r["vlm"]))+"</pre>")
        parts.append("</article>")
    parts.append("</html>");(folder/"review.html").write_text("\n".join(parts),encoding="utf-8")

def issue_run(args,root,ext,mapper,assemble,run,cache,source,pdf_override,code):
    started=time.perf_counter();last=started;timings={}
    def tick(label):
        nonlocal last
        now=time.perf_counter();timings[label]=round(now-last,3);last=now
    original,pdf=validate_source(source,pdf_override)
    identity=original["settings"]["issue"];pdf_hash=digest(pdf);source_hash=digest(source)
    tag=pdf_hash[:12]+"-"+source_hash[:8]
    folder=run/tag;folder.mkdir()
    triaged=inspect(pdf);write(folder/"triage.json",triaged);tick("source_validation_and_triage")
    printed=bool(getattr(args,"printed_pages_match_pdf",False))
    baseline=assemble(source,printed_pages_match_pdf=printed);write(folder/"baseline_extraction.json",baseline);tick("baseline_assembly")
    candidate_path=source
    challenge=getattr(args,"challenge_layout",False)
    page_policy={"requested":bool(args.fresh_native or challenge),"challenged_pages":[],"reused_pages":[p["number"] for p in original["pages"]]}
    if args.fresh_native or challenge:
        from adaptive_mapper import map_pdf
        numbers=sorted(p["number"] for p in original["pages"])
        if numbers!=list(range(numbers[0],numbers[-1]+1)):raise ValueError("Fresh trial requires contiguous sampled pages")
        params=original["settings"]["parameters"]
        chosen={"dpi":params.get("dpi",args.dpi),"languages":params.get("languages",args.languages),
                "threshold":params.get("threshold",.35),"start_page":numbers[0],"max_pages":len(numbers),
                "overlays":False,"adaptive_fast_native":args.fast_native_trial}
        selected=[n for n in numbers if challenge or triaged["pages"][n-1]["route"] in {"native_candidate","mixed_candidate"}]
        page_policy.update(challenged_pages=selected,reused_pages=[n for n in numbers if n not in selected])
        if selected:
            candidate_path=map_pdf(mapper,pdf,identity,cache/"adaptive-mapping",chosen,triaged,
                Path(args.model or ext/"models/heron.onnx"),args.model_threads,baseline_path=source,challenge=challenge)
        else:print("  Raster/untrusted text pages: reusing existing Structure V3 layout and OCR",flush=True)
    tick("candidate_mapping")
    recovery={"status":"not_requested"}
    if args.recover_held:
        candidate_path=copy_mapping(candidate_path,folder/"pre-recovery",pdf)
        candidate_path,recovery=optional_recovery(ext,candidate_path,assemble,root,folder,args.max_regions)
    tick("held_region_recovery")
    candidate_data=read(candidate_path)
    candidate=baseline if candidate_path==source else assemble(candidate_path,printed_pages_match_pdf=printed)
    tick("candidate_assembly")
    # Every mapping and extraction artifact remains isolated. Keep original
    # source hash and original raw region records in the staging DB.
    write(folder/"candidate_extraction.json",candidate)
    article_templates(folder,original,candidate_data,baseline,candidate)
    write(folder/"layout_audit.json",{"pages":[{"page":p["number"],"findings":layout_audit(p),
                 "pre_ocr":p.get("adaptive_layout",{})} for p in candidate_data["pages"]]})
    write(folder/"article_graph.json",graph(candidate_data,candidate))
    corpus=read(args.corpus) if args.corpus else None
    gazetteer=read(args.gazetteer) if args.gazetteer else []
    if not isinstance(gazetteer,list) or any(not isinstance(x,str) for x in gazetteer):raise ValueError("Gazetteer must be a JSON list of strings")
    selected,coverage=select_lines(candidate_data,args.max_lines,args.escalation_rate,corpus,gazetteer)
    tick("structure_audit_and_line_selection")
    rows=prepare_crops(pdf,candidate_data,selected,folder/"crops",preprocess=False)
    tick("raw_crop_render")
    paddle={};best={};engines={};errors=[]
    if args.secondary=="paddle":
        try:paddle,engines["paddle"]=paddle_rows(args,rows,folder,cache/"readings")
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:errors.append({"engine":"paddle","error":type(exc).__name__,"detail":str(exc)[:400]})
    tick("paddle_reading")
    if args.secondary=="paddle" and rows and not any(r.get("status")=="ok" and r.get("text","").strip() for r in paddle.values()) and not errors:
        errors.append({"engine":"paddle","error":"no_successful_readings","detail":"Inspect paddle.log and paddle_results.json"})
    subset=[r for r in rows if decide(r,paddle.get(r["id"]))["status"]!="independent_agreement"] if args.best_dir else []
    if args.best_dir and args.preprocess_lines:prepare_variants(subset,folder/"variants")
    tick("selective_preprocessing")
    if args.best_dir:
        try:best,engines["tesseract_best"]=best_rows(args,subset,folder,cache/"readings",candidate_data["settings"]["parameters"].get("languages",args.languages))
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:errors.append({"engine":"tesseract_best","error":type(exc).__name__,"detail":str(exc)[:400]})
    tick("tesseract_best_reading")
    decisions=[decide(r,paddle.get(r["id"]),best.get(r["id"])) for r in rows]
    if args.vision_model:
        for r in [x for x in decisions if x["human_review_required"]][:args.max_vlm]:
            r["vlm"]=supervise_local(args.vision_model,r,args.vlm_timeout)
    tick("consensus_and_supervision")
    numeric_summary={"status":"not_requested"}
    if getattr(args,"numeric_lines",0):
        from numeric_audit import audit
        numeric_summary=audit(decisions,args.numeric_lines,folder,args.languages,getattr(args,"best_workers",4))
        tick("numeric_advisory_audit")
    source_meta={"pdf":str(pdf),"pdf_sha256":pdf_hash,"baseline_mapping_sha256":source_hash,
                 "candidate_mapping":str(candidate_path),"candidate_mapping_sha256":digest(candidate_path),
                 "issue":identity,"engines":engines,"printed_pages_match_pdf":printed}
    write_review(folder,decisions,source_meta)
    preserved=preservation(baseline,candidate)
    gate=protection(folder,baseline,candidate,preserved)
    tick("review_artifacts_and_preservation")
    summary={"schema":"adaptive-document-run-v2","identity":source_meta,"triage_counts":dict(Counter(p["route"] for p in triaged["pages"])),
             "mapped_pages":len(candidate_data["pages"]),"source_pages":triaged["source_pages"],
             "layout_findings":sum(len(layout_audit(p)) for p in candidate_data["pages"]),
             "coverage":coverage,"ocr_decisions":dict(Counter(r["status"] for r in decisions)),
             "challenger_errors":errors,"recovery":recovery,"preservation":preserved,"numeric_audit":numeric_summary,
             "preservation_gate":gate,"page_policy":page_policy,"stage_seconds":timings,
             "reader_work":{"paddle_requested_lines":len(rows) if args.secondary=="paddle" else 0,
                            "best_requested_lines":len(subset),"best_skipped_by_independent_agreement":len(rows)-len(subset) if args.best_dir else 0},
             "baseline_review_items":len(baseline["review"]),"candidate_review_items":len(candidate["review"]),
             "elapsed_seconds":round(time.perf_counter()-started,3),"code":code,
             "production_eligible":False,"reason":"No independently verified cross-publisher promotion evidence; baseline remains active.",
             "source_integrity":digest(pdf)==pdf_hash and digest(source)==source_hash}
    if not summary["source_integrity"]:raise ValueError("Source inputs changed during run")
    write_db(folder,original,candidate_data,baseline,candidate,decisions,summary)
    tick("audit_sqlite")
    summary["elapsed_seconds"]=round(time.perf_counter()-started,3)
    # Update SQL metadata too; avoid a stale partial timing value there.
    with sqlite3.connect(folder/"audit.sqlite") as db:
        for name in ("stage_seconds","elapsed_seconds"):
            db.execute("UPDATE metadata SET value=? WHERE key=?",(json.dumps(summary[name]),name))
    write(folder/"summary.json",summary)
    print(f"  {identity.get('publisher')} / {identity.get('edition')}: {summary['preservation']['candidate_accepted']} accepted candidates; {len(decisions)} OCR audit lines",flush=True)
    return {"folder":str(folder),"summary":summary,"status":"completed_with_challenger_errors" if errors else "completed"}

def run(args):
    root,ext,mapper,assemble=load_project(args.target)
    if args.pdf and len(args.mapping)!=1:raise ValueError("--pdf requires one --mapping")
    if args.fast_native_trial and not args.fresh_native:raise ValueError("--fast-native-trial requires --fresh-native")
    # Fail early, before any costly baseline or candidate OCR.
    if args.secondary=="paddle":
        print("Checking independent PaddleOCR environment...",flush=True)
        args.paddle_runtime=paddle_preflight(args)
        print("Paddle Python:",args.paddle_runtime["runtime"]["executable"],flush=True)
        print("Paddle prefix:",args.paddle_runtime["runtime"]["prefix"],flush=True)
    settings=installed_fingerprint(ext)
    settings["trial_code_sha256"]={p.name:digest(p) for p in sorted(HERE.glob("*.py"))}
    trial_hash=sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:20]
    base=ext/"validation";base.mkdir(exist_ok=True)
    custom=getattr(args,"run_dir",None)
    if custom:
        folder=custom.resolve()
        trial=(root/"trials"/"super-pipeline").resolve()
        if not folder.is_relative_to(trial/"runs") or folder==trial/"runs":raise ValueError("Custom directory must be inside unified trial runs")
        folder.mkdir(parents=True,exist_ok=False,mode=0o700)
        cache=trial/"cache"/trial_hash
    else:
        cache=base/"adaptive-cache"/trial_hash
        folder=Path(tempfile.mkdtemp(prefix="adaptive-intelligence-",dir=base))
    cache.mkdir(parents=True,exist_ok=True)
    print("Trial directory:",folder,flush=True)
    write(folder/"run_settings.json",settings)
    if args.secondary=="paddle":write(folder/"paddle_preflight.json",args.paddle_runtime)
    results=[]
    pairs=baseline_mappings(args,root,ext,cache,folder)
    for source,pdf in pairs:
        try:results.append(issue_run(args,root,ext,mapper,assemble,folder,cache,source,pdf,settings))
        except Exception as exc:
            results.append({"source":str(source),"status":"failed","error":type(exc).__name__,"detail":str(exc)[:400]})
            print("  Issue trial failed:",type(exc).__name__,str(exc)[:200],flush=True)
        write(folder/"adaptive_report.json",{"schema":VERSION,"issues":results,"complete":False,"production_changed":False})
    mapping_stage=folder/"mapping_stage.json"
    missing=bool(mapping_stage.exists() and read(mapping_stage).get("missing_pdf_sha256"))
    write(folder/"adaptive_report.json",{"schema":VERSION,"issues":results,"complete":not missing,
          "production_changed":False,"missing_baseline_issues":missing})
    print("Report:",folder/"adaptive_report.json",flush=True)
    return int(missing or any(x["status"]!="completed" for x in results))

def feedback(args):
    audit_path=args.issue/"ocr_audit.json";audit=read(audit_path);refs=read(args.reference)
    if refs.get("audit_sha256")!=digest(audit_path) or not refs.get("reviewer","").strip():
        raise ValueError("Exact audit hash and reviewer name required")
    samples={r["id"]:r for r in audit["samples"]};rows=[];seen=set()
    for d in refs["references"]:
        if d.get("verified") is not True:continue
        sid=d["id"]
        if sid in seen or sid not in samples:raise ValueError("Duplicate/unknown verified sample")
        seen.add(sid);r=samples[sid];text=d.get("text")
        # Crop must still be present in the original trial folder and hash match.
        crop=args.issue/"crops"/Path(r["crop"]).name
        if d.get("crop_sha256")!=r["crop_sha256"] or digest(crop)!=r["crop_sha256"]:raise ValueError("Verified crop hash mismatch")
        if not isinstance(text,str) or not text.strip():raise ValueError("Verified transcription cannot be blank")
        rows.append({"id":sid,"pdf_sha256":r["pdf_sha256"],"crop":str(crop.resolve()),"crop_sha256":r["crop_sha256"],
                     "split":split_for(r["pdf_sha256"]),"human_verified":True,"reviewer":refs["reviewer"],
                     "primary":r["primary"],"reference":text,"readings":r["readings"],
                     "metrics":{k:compare(text,v) for k,v in r["readings"].items()}})
    if not rows:raise ValueError("No human-verified references")
    if args.output.exists():raise ValueError("Output already exists; choose a new path")
    write(args.output,{"schema":"adaptive-verified-feedback-v1","audit_sha256":digest(audit_path),"records":rows})
    print(f"Verified references imported: {len(rows)}. No production modifications.");return 0

def apply_feedback(args):
    root,ext,mapper,assemble=load_project(args.target)
    audit_path=args.issue/"ocr_audit.json";audit=read(audit_path);feedback_data=read(args.feedback)
    if feedback_data.get("schema")!="adaptive-verified-feedback-v1" or feedback_data.get("audit_sha256")!=digest(audit_path):
        raise ValueError("Feedback does not belong to this exact audit")
    meta=audit["source"];source=Path(meta["candidate_mapping"]).resolve(strict=True)
    pdf=Path(meta["pdf"]).resolve(strict=True)
    if digest(source)!=meta["candidate_mapping_sha256"] or digest(pdf)!=meta["pdf_sha256"]:raise ValueError("Source hash mismatch")
    original=read(source);samples={r["id"]:r for r in audit["samples"]}
    changes={};seen=set()
    for r in feedback_data["records"]:
        sid=r["id"]
        if sid in seen or sid not in samples or r.get("human_verified") is not True:raise ValueError("Invalid verified reference")
        seen.add(sid);sample=samples[sid]
        crop=args.issue/"crops"/Path(sample["crop"]).name
        if (r["crop_sha256"]!=sample["crop_sha256"] or digest(crop)!=sample["crop_sha256"] or
            r["pdf_sha256"]!=meta["pdf_sha256"] or r["primary"]!=sample["primary"]):
            raise ValueError("Verified reference provenance differs")
        text=r["reference"]
        if not isinstance(text,str) or not text.strip() or "\n" in text or "\r" in text:raise ValueError("Line reference must be one nonempty line")
        if key(text)==key(sample["primary"]):continue
        changes.setdefault(sample["region_id"],[]).append((sample,text,r["reviewer"]))
    data=deepcopy(original);applied=[];held=[]
    for page in data["pages"]:
        changed=set()
        for region in page["regions"]:
            rid=region["id"]
            if rid not in changes:continue
            lines=region.get("ocr_lines") or []
            if not lines or region.get("text")!="\n".join(x["text"] for x in lines):
                held.append({"region_id":rid,"reason":"line_mapping_not_exact"});continue
            pending=changes[rid];indices=[x[0]["line_index"] for x in pending]
            if len(indices)!=len(set(indices)) or any(not 0<=i<len(lines) for i in indices):raise ValueError("Invalid line indices")
            for sample,text,reviewer in pending:
                i=sample["line_index"]
                if sample["page"]!=page["number"] or lines[i]["bbox"]!=sample["bbox"] or lines[i]["text"]!=sample["primary"]:raise ValueError("Line geometry or text changed")
            region.setdefault("ocr_original_text",region["text"]);region.setdefault("ocr_original_lines",deepcopy(lines))
            for sample,text,reviewer in pending:
                i=sample["line_index"];old=lines[i]["text"];lines[i]["text"]=text
                lines[i]["adaptive_verified_reference"]={"sample_id":sample["id"],"reviewer":reviewer,"crop_sha256":sample["crop_sha256"]}
                applied.append({"region_id":rid,"line_index":i,"before":old,"after":text,"sample_id":sample["id"]})
            region["text"]="\n".join(x["text"] for x in lines);changed.add(rid)
        by_id={r["id"]:r for r in page["regions"]}
        for a in page["articles"]:
            if changed.intersection([a["headline_region_id"],*a["block_ids"]]):
                a["headline"]=by_id[a["headline_region_id"]]["text"]
                # Preserve preexisting status and ownership/review checks.
                status=a.get("status")
                mapper.write_article_content(a,[by_id[r] for r in a["block_ids"]])
                if status and a.get("status")=="candidate":a["status"]=status
    if not applied:raise ValueError("No verified line corrections can be applied safely")
    if args.output.exists():raise ValueError("Choose a new output folder")
    target=copy_mapping(source,args.output,pdf)
    data["source_pdf"]=str(pdf);data["settings"]["adaptive_verified_feedback_sha256"]=digest(args.feedback)
    write(target,data)
    printed=bool(meta.get("printed_pages_match_pdf",False))
    before=assemble(source,printed_pages_match_pdf=printed);after=assemble(target,printed_pages_match_pdf=printed)
    write(args.output/"extraction.json",after)
    write(args.output/"verified_correction_report.json",{"applied":applied,"held":held,"before_after":preservation(before,after),
         "production_eligible":False,"note":"Shadow candidate only. Layout and ownership review flags retained."})
    print("Verified-correction candidate:",target);return 0

def learn(args):
    records=[];seen={}
    for path in args.feedback:
        data=read(path)
        if data.get("schema")!="adaptive-verified-feedback-v1":raise ValueError("Invalid feedback schema")
        for r in data["records"]:
            if r.get("human_verified") is not True or r["split"]!=split_for(r["pdf_sha256"]) or digest(r["crop"])!=r["crop_sha256"]:
                raise ValueError("Invalid feedback provenance")
            if r["id"] in seen:
                if seen[r["id"]]["reference"]!=r["reference"]:raise ValueError("Conflicting references")
                continue
            seen[r["id"]]=r;records.append(r)
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/"corpus.json",train_feedback(records))
    metrics={}
    for split in ("train","holdout"):
        grouped=defaultdict(list)
        for r in records:
            if r["split"]==split:
                for engine,text in r["readings"].items():
                    grouped[engine].append((compare(r["reference"],text),compare(r["reference"],r["primary"]),
                                           bool(numbers(r["reference"]) or numbers(text) or numbers(r["primary"]))))
        for engine,items in grouped.items():
            metrics.setdefault(split,{})[engine]={"paired_lines":len(items)}
            for side,idx in (("candidate",0),("same_sample_primary",1)):
                result=metrics[split][engine].setdefault(side,{})
                for name in ("cer","wer","grapheme_error"):
                    valid=[x[idx][name] for x in items if x[idx][name] is not None]
                    denominator=sum(x["reference_units"] for x in valid)
                    result[name]=sum(x["edits"] for x in valid)/denominator if denominator else None
                result["numeric_cases"]=sum(x[2] for x in items)
                result["numeric_exact_count"]=sum(x[idx]["numeric_exact"] for x in items if x[2])
        with (args.output/(split+".jsonl")).open("w",encoding="utf-8") as stream:
            for r in records:
                if r["split"]==split:stream.write(json.dumps({"image":r["crop"],"text":r["reference"],"pdf_sha256":r["pdf_sha256"],"crop_sha256":r["crop_sha256"]},ensure_ascii=False)+"\n")
    write(args.output/"evaluation.json",{"metrics":metrics,"records":len(records),"production_eligible":False,
        "note":"Selective reviewed crops are not a representative overall corpus; compare engines on the same reference subset. Actual fine-tuning not executed."})
    print("Corpus/evaluation:",args.output);return 0

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("run");r.add_argument("--target",type=Path,required=True)
    source=r.add_mutually_exclusive_group(required=True);source.add_argument("--mapping",type=Path,action="append",default=[]);source.add_argument("--report",type=Path)
    r.add_argument("--run-dir",type=Path,help="Explicit unified trial output folder")
    r.add_argument("--pdf",type=Path);r.add_argument("--model",type=Path);r.add_argument("--per-kind",type=int,default=1)
    r.add_argument("--max-issues",type=int,default=4,help="0 means all sampled issues");r.add_argument("--max-pages",type=int,default=2,help="0 = all pages for report mode")
    r.add_argument("--dpi",type=int,default=220);r.add_argument("--workers",type=int,default=4);r.add_argument("--model-threads",type=int,default=2);r.add_argument("--languages",default="tel+eng")
    r.add_argument("--fresh-native",action="store_true");r.add_argument("--fast-native-trial",action="store_true")
    r.add_argument("--printed-pages-match-pdf",action="store_true",help="Explicitly confirm printed page labels equal PDF indices, enabling installed exact-title continuation mode")
    r.add_argument("--challenge-layout",action="store_true",help="Explicit shadow re-detection on all sampled pages; ordinary fresh-native reuses raster pages")
    r.add_argument("--recover-held",action="store_true");r.add_argument("--max-regions",type=int,default=16)
    r.add_argument("--numeric-lines",type=int,default=0);r.add_argument("--max-lines",type=int,default=32);r.add_argument("--escalation-rate",type=float,default=.10)
    r.add_argument("--secondary",choices=("none","paddle"),default="none")
    r.add_argument("--secondary-python",type=Path);r.add_argument("--paddle-model-dir",type=Path)
    r.add_argument("--paddle-model-name",default="te_PP-OCRv5_mobile_rec");r.add_argument("--secondary-threads",type=int,default=2);r.add_argument("--secondary-timeout",type=int,default=1800)
    r.add_argument("--paddle-batch",type=int,default=8);r.add_argument("--best-workers",type=int,default=4)
    r.add_argument("--best-dir",type=Path);r.add_argument("--preprocess-lines",action="store_true",help="Optional non-destructive secondary OCR cleanup variants");r.add_argument("--vision-model");r.add_argument("--max-vlm",type=int,default=4);r.add_argument("--vlm-timeout",type=int,default=120)
    r.add_argument("--corpus",type=Path);r.add_argument("--gazetteer",type=Path)
    pre=sub.add_parser("preflight",help="Verify existing OCR interpreter and local model without fresh extraction")
    pre.add_argument("--secondary-python",type=Path,required=True);pre.add_argument("--paddle-model-dir",type=Path,required=True)
    f=sub.add_parser("feedback");f.add_argument("--issue",type=Path,required=True);f.add_argument("--reference",type=Path,required=True);f.add_argument("--output",type=Path,required=True)
    v=sub.add_parser("validate-articles");v.add_argument("--target",type=Path,required=True);v.add_argument("--issue",type=Path,required=True)
    v.add_argument("--inventory",type=Path,required=True);v.add_argument("--baseline-decisions",type=Path,required=True);v.add_argument("--candidate-decisions",type=Path,required=True);v.add_argument("--output",type=Path,required=True)
    a=sub.add_parser("apply-feedback");a.add_argument("--target",type=Path,required=True);a.add_argument("--issue",type=Path,required=True)
    a.add_argument("--feedback",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
    l=sub.add_parser("learn");l.add_argument("--feedback",type=Path,action="append",required=True);l.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.cmd=="run":
        if not 0<=args.numeric_lines<=200 or not 0<=args.max_issues<=200 or not 0<=args.max_pages<=500 or not 1<=args.per_kind<=20 or not 0<=args.escalation_rate<=1 or not 0<=args.max_lines<=2000 or not 1<=args.max_regions<=100 or not 120<=args.dpi<=350 or not 1<=args.workers<=8 or not 1<=args.model_threads<=8 or not 0<=args.max_vlm<=100 or not 1<=args.secondary_threads<=8 or not 1<=args.paddle_batch<=32 or not 1<=args.best_workers<=8:
            p.error("Invalid bounded trial parameters")
        if args.printed_pages_match_pdf and args.recover_held:p.error("Existing targeted recovery expects default assembly; run continuation trial separately")
        if args.secondary=="paddle" and (not args.secondary_python or not args.paddle_model_dir):p.error("Paddle needs existing --secondary-python and --paddle-model-dir")
        if args.max_pages==0:args.max_pages=None
    if args.cmd=="preflight":
        try:
            print(json.dumps(paddle_preflight(args),indent=2));return 0
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            print(str(exc),file=sys.stderr);return 2
    try:return {"run":run,"feedback":feedback,"learn":learn,"apply-feedback":apply_feedback,"validate-articles":validate_articles}[args.cmd](args)
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
        print(type(exc).__name__+":",exc,file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
