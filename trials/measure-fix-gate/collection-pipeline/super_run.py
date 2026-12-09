#!/usr/bin/env python3
"""Unified Project SUPER shadow pipeline. No automatic production promotion."""
from pathlib import Path
from datetime import datetime
from collections import Counter,defaultdict
import argparse,subprocess,sys,os,tempfile,html,time,shutil
from common import read,write,sha,contained,report_day,identity,now,IST,lock,SAVED,prior_collection_root

HERE=Path(__file__).resolve().parent
COMP=HERE/"components"
REC=COMP/"universal-collection"/"recovery.py"
ADAPT=COMP/"adaptive-intelligence-v2"/"adaptive_document.py"

def python_path(path):
    # Preserve virtual-environment executable symlink entry.
    p=Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    if not p.is_file() or not os.access(p,os.X_OK):raise ValueError(f"Python executable not found: {p}")
    return str(p)
def project(root):
    root=Path(root).resolve()
    for name in ("agent.py","acquisition.py","article-extractor/mapping.py","article-extractor/newspaper-extraction/assemble.py"):
        if not (root/name).is_file():raise ValueError(f"Missing installed project file: {name}")
    return root
def report_summary(r):
    return {"issue_date_ist":report_day(r),"records":len(r["editions"]),"statuses":dict(Counter(x.get("status","unknown") for x in r["editions"])),
            "reported_success":sum(x.get("status") in SAVED for x in r["editions"]),
            "reported_pages":sum(x.get("pages",0) for x in r["editions"] if x.get("status") in SAVED and type(x.get("pages")) is int)}
def cmd(args,root):
    print("Starting:",Path(str(args[1])).name,flush=True)
    started=time.monotonic()
    result=subprocess.run([str(a) for a in args],cwd=root)
    return {"returncode":result.returncode,"seconds":round(time.monotonic()-started,3)}
def current_day():return datetime.now(IST).date().isoformat()
def cycle_dir(run):
    return Path(tempfile.mkdtemp(prefix="cycle-",dir=run))
def component_hashes():
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(list(HERE.glob("*.py"))+list(COMP.rglob("*.py")))}
def save_state(run,state):
    state["updated_at_ist"]=now();write(run/"pipeline_report.json",state)
    dashboard(run,state)
def dashboard(run,state):
    def e(x):return html.escape(str(x))
    stage=state.get("stages",{})
    rows="".join(f"<tr><td>{e(k)}</td><td>{e(v.get('status'))}</td><td>{e(v.get('seconds','—'))}</td></tr>" for k,v in stage.items())
    counts=state.get("counts",{})
    cards="".join(f"<div class='metric'><b>{e(v)}</b><span>{e(k.replace('_',' '))}</span></div>" for k,v in counts.items())
    pubs="".join(f"<tr><td>{e(p)}</td><td>{e(v.get('reported_records',0))}</td><td>{e(v.get('eligible',0))}</td><td>{e(v.get('held',0))}</td></tr>" for p,v in state.get("publishers",{}).items())
    page=("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>SUPER pipeline status</title><style>body{font:16px system-ui;background:#101923;color:#e7f0fa;margin:0;padding:24px}main{max-width:1000px;margin:auto}"
        "h1{font-size:26px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}.metric,section{padding:16px;background:#1a2936;border:1px solid #314457;border-radius:12px;margin-bottom:14px}"
        ".metric b,.metric span{display:block}.metric b{font-size:28px}.metric span,small{color:#b1c4d4}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #314457}a{color:#8de2cb}</style>"
        f"<main><h1>Project SUPER — trial status</h1><p>{e(state.get('status'))} · {e(state.get('issue_date_ist',''))} · updated {e(state.get('updated_at_ist',''))}</p>"
        f"<p>Production unchanged. Counts and OCR agreement are not measured accuracy.</p><div class='cards'>{cards}</div>"
        f"<section><h2>Stages</h2><div class='scroll'><table><tr><th>Stage</th><th>Status</th><th>Seconds</th></tr>{rows}</table></div></section>"
        f"<section><h2>Collection eligibility</h2><div class='scroll'><table><tr><th>Publisher</th><th>Reported records</th><th>Eligible identities</th><th>Held identities</th></tr>{pubs}</table></div></section>"
        f"<section><h2>Reports</h2><p><a href='pipeline_report.json'>Pipeline JSON</a></p><p>Artifacts: {e(state.get('cycle','not started'))}</p></section></main></html>")
    dest=run/"dashboard.html";tmp=run/".dashboard.tmp";tmp.write_text(page,encoding="utf-8");tmp.replace(dest)

def stage_result(run,state,name,data):
    state["stages"][name]=data;save_state(run,state)

def collection_input(root,run,state,cfg):
    snap=run/"baseline_report.json"
    if snap.exists():
        if sha(snap)!=state.get("baseline_snapshot_sha256"):raise ValueError("Baseline snapshot changed")
        return snap
    if cfg["report"]:
        p=Path(cfg["report"])
        if sha(p)!=cfg["report_sha256"]:raise ValueError("Input report changed before snapshot")
        previous_root=prior_collection_root(root,p)
        if previous_root:
            state["collected_root"]=str(previous_root)
    else:
        attempt=Path(tempfile.mkdtemp(prefix="collection-",dir=run));out=attempt/"collected";out.mkdir()
        args=[cfg["collector_python"],root/"agent.py","--date",cfg["day"],"--output",out]
        if cfg["non_interactive"]:args+=["--non-interactive"]
        if cfg["headful"]:args+=["--headful"]
        if cfg["profile_root"]:args+=["--profile-root",cfg["profile_root"]]
        for p in cfg["collect_publishers"]:args+=["--publisher",p]
        result=cmd(args,root)
        reports=list((out/cfg["day"]).glob("report-*.json"))
        if len(reports)!=1:raise ValueError("Collector did not produce one unambiguous report")
        p=reports[0];state["collected_root"]=str(out)
        stage_result(run,state,"collection",result|{"status":"reported" if result["returncode"]==0 else "reported_with_failures","report":str(p)})
    r=read(p)
    if report_day(r)!=cfg["day"]:raise ValueError("Baseline report issue date mismatch")
    shutil.copy2(p,snap);state["baseline_snapshot_sha256"]=sha(snap);state["baseline_report_source"]=str(p)
    state["counts"]["reported_records"]=len(r["editions"])
    state["counts"]["reported_success"]=report_summary(r)["reported_success"]
    state["stages"].setdefault("collection",{"status":"existing_report_reused","seconds":0})
    save_state(run,state)
    return snap

def run_cycle(root,run,state,cfg,retry=False,automatic=False):
    snap=collection_input(root,run,state,cfg)
    baseline=read(snap)
    cycle=cycle_dir(run)
    state["counts"]={k:v for k,v in state["counts"].items() if k in {"reported_records","reported_success"}}
    state["cycle"]=str(cycle);state["status"]="running";state["stages"]={k:v for k,v in state["stages"].items() if k=="collection"}
    save_state(run,state)
    recovery_dir=contained(state.get("recovery_dir",run/"recovery"),[run])
    if cfg["recover"]:
        if not (recovery_dir/"settings.json").is_file() and recovery_dir.exists():
            recovery_dir=cycle/"recovery"
        state["recovery_dir"]=str(recovery_dir)
        save_state(run,state)
        report_file=recovery_dir/"recovery_report.json"
        complete=False
        if report_file.is_file():
            try:complete=read(report_file).get("complete") is True
            except ValueError:pass
        if retry or not complete:
            args=[cfg["collector_python"],REC,"--target",root,"--report",snap,
                  "--run-dir",recovery_dir,"--limit-per-publisher",cfg["recovery_limit"],"--attempts",cfg["attempts"],"--retry-delay",cfg["retry_delay"]]
            if (recovery_dir/"settings.json").is_file():args+=["--resume",recovery_dir]
            if automatic:args+=["--automatic-retry"]
            if cfg["previous_report"]:args+=["--previous-report",cfg["previous_report"]]
            for p in cfg["recovery_publishers"]:args+=["--publisher",p]
            if cfg["headful"]:args+=["--headful"]
            if cfg["profile_root"]:args+=["--profile-root",cfg["profile_root"]]
            result=cmd(args,root)
            if result["returncode"]==130:raise KeyboardInterrupt
            if not report_file.is_file():raise ValueError("Recovery did not produce a report")
            status="reported" if read(report_file).get("complete") else "incomplete"
            stage_result(run,state,"recovery",result|{"status":status,"report":str(report_file)})
        else:stage_result(run,state,"recovery",{"status":"existing_report_reused","report":str(report_file),"seconds":0})
    else:stage_result(run,state,"recovery",{"status":"skipped_by_request","seconds":0});recovery_dir=None
    # Handoff is revalidated on each resumed cycle, not inferred from old statuses.
    args=[cfg["collector_python"],HERE/"handoff.py","--target",root,"--report",snap,"--run",cycle]
    if recovery_dir:args+=["--recovery-run",recovery_dir]
    if state.get("collected_root"):
        args+=["--collected-root",state["collected_root"],"--baseline-source",state["baseline_report_source"]]
    result=cmd(args,root)
    if not (cycle/"verified_input_report.json").is_file():raise ValueError("Verified handoff failed")
    verified=read(cycle/"verified_input_report.json");held=read(cycle/"quarantine_report.json")["editions"]
    state["counts"].update(eligible_issues=len(verified["editions"]),held_issues=len(held),eligible_pages=sum(r["pages"] for r in verified["editions"]),
                          recovered_issues=sum(r["origin"]=="recoverable_trial_candidate" for r in verified["editions"]))
    pubs=defaultdict(Counter)
    for r in baseline["editions"]:pubs[r.get("publisher","unknown")]["reported_records"]+=1
    for r in verified["editions"]:pubs[r["publisher"]]["eligible"]+=1
    for r in held:pubs[r.get("publisher","unknown")]["held"]+=1
    state["publishers"]={p:dict(v) for p,v in pubs.items()}
    stage_result(run,state,"handoff",result|{"status":"completed" if result["returncode"]==0 else "blocked_no_verified_inputs","verified_report":str(cycle/"verified_input_report.json"),"quarantine_report":str(cycle/"quarantine_report.json")})
    if not verified["editions"]:state["status"]="blocked_no_verified_inputs";save_state(run,state);return 2
    if result["returncode"]!=0:raise ValueError("Handoff process failed")
    if cfg["inventory"]:
        result=cmd([cfg["extractor_python"],HERE/"page_inventory.py","--target",root,"--run",cycle,"--dpi",cfg["dpi"]],root)
        if not (cycle/"page_inventory.json").is_file():raise ValueError("Page inventory did not complete")
        inv=read(cycle/"page_inventory.json")
        state["counts"].update(rendered_pages=inv["counted_pages"],unique_render_keys=inv["unique_render_keys"],duplicate_occurrences=inv["duplicate_occurrences"])
        stage_result(run,state,"inventory",result|{"status":"completed" if result["returncode"]==0 else "blocked_inventory_errors","report":str(cycle/"page_inventory.json")})
        if result["returncode"]!=0:state["status"]="blocked_inventory_errors";save_state(run,state);return 2
    else:stage_result(run,state,"inventory",{"status":"skipped_by_request","seconds":0})
    if not cfg["extract"]:
        state["status"]="collection_trial_complete";save_state(run,state);return 0
    # Allow existing installed model paths; no auto package/model download.
    out=cycle/"adaptive"
    args=[cfg["extractor_python"],ADAPT,"run","--target",root,"--report",cycle/"verified_input_report.json","--run-dir",out,
          "--max-issues",cfg["max_issues"],"--per-kind",cfg["per_kind"],"--max-pages",cfg["max_pages"],
          "--max-lines",cfg["max_lines"],"--escalation-rate",cfg["escalation_rate"],"--dpi",cfg["dpi"],"--workers",cfg["workers"],
          "--model-threads",cfg["model_threads"],"--secondary",cfg["secondary"],"--fresh-native","--fast-native-trial"]
    if cfg["model"]:args+=["--model",cfg["model"]]
    if cfg["secondary"]=="paddle":args+=["--secondary-python",cfg["secondary_python"],"--paddle-model-dir",cfg["paddle_model"],"--paddle-batch",8]
    if cfg["best_dir"]:args+=["--best-dir",cfg["best_dir"],"--best-workers",4,"--preprocess-lines"]
    if cfg["numeric_lines"]:args+=["--numeric-lines",cfg["numeric_lines"]]
    result=cmd(args,root)
    q=out/"adaptive_report.json"
    if q.is_file():
        data=read(q);issues=data.get("issues",[])
        state["counts"].update(extraction_issues_completed=sum(x.get("status")=="completed" for x in issues),
                               extraction_issues_with_errors=sum(x.get("status")!="completed" for x in issues),
                               mapped_pages=sum(x.get("summary",{}).get("mapped_pages",0) for x in issues))
        stage_result(run,state,"adaptive_extraction",result|{"status":"completed" if result["returncode"]==0 else "reported_with_errors","report":str(q)})
    else:stage_result(run,state,"adaptive_extraction",result|{"status":"blocked_no_report","detail":"Check console/preflight; verified inputs remain available"})
    state["status"]="trial_complete" if result["returncode"]==0 and q.is_file() else "trial_blocked_or_partial"
    save_state(run,state);return 0 if state["status"]=="trial_complete" else 2

def config(a,root):
    source=Path(a.report).resolve() if a.report else None
    r=read(source) if source else None
    day=report_day(r) if r else current_day()
    if a.date and a.date!=day and r:raise ValueError("Date differs from report")
    if a.date and not r:
        from datetime import date
        day=date.fromisoformat(a.date).isoformat()
    best=Path(a.best_dir).absolute() if a.best_dir else root/"trials"/"ocr"/"tessdata_best"
    return {"report":str(source) if source else None,"report_sha256":sha(source) if source else None,"day":day,
            "collector_python":python_path(a.collector_python or root/".venv/bin/python"),
            "extractor_python":python_path(a.extractor_python or root/"article-extractor/.venv/bin/python") if a.inventory or not a.collection_only else None,
            "secondary":a.secondary,"secondary_python":str(Path(a.secondary_python).absolute() if a.secondary_python else root/"trials/ocr/.ocr-trial-venv/bin/python"),
            "paddle_model":str(Path(a.paddle_model).expanduser().absolute() if a.paddle_model else Path.home()/".paddlex/official_models/te_PP-OCRv5_mobile_rec"),
            "best_dir":str(best) if best.is_dir() or a.best_dir else None,"model":str(Path(a.model).absolute()) if a.model else None,
            "collect_publishers":a.collect_publisher,"recovery_publishers":a.recovery_publisher,"recover":not a.skip_recovery,
            "previous_report":str(Path(a.previous_report).absolute()) if a.previous_report else None,
            "previous_report_sha256":sha(a.previous_report) if a.previous_report else None,
            "recovery_limit":a.recovery_limit,"attempts":a.attempts,"retry_delay":a.retry_delay,"headful":a.headful,
            "non_interactive":a.non_interactive,"profile_root":str(Path(a.profile_root).absolute()) if a.profile_root else None,
            "inventory":a.inventory,"extract":not a.collection_only,"max_issues":a.max_issues,"max_pages":a.max_pages,"per_kind":a.per_kind,
            "max_lines":a.max_lines,"escalation_rate":a.escalation_rate,"dpi":a.dpi,"workers":a.workers,"model_threads":a.model_threads,"numeric_lines":a.numeric_lines}
def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("run");p.add_argument("--target",type=Path,required=True)
    src=p.add_mutually_exclusive_group(required=True);src.add_argument("--report",type=Path);src.add_argument("--collect-today",action="store_true")
    p.add_argument("--date");p.add_argument("--collector-python");p.add_argument("--extractor-python")
    p.add_argument("--collect-publisher",action="append",default=[]);p.add_argument("--recovery-publisher",action="append",default=[])
    p.add_argument("--skip-recovery",action="store_true");p.add_argument("--recovery-limit",type=int,default=2)
    p.add_argument("--attempts",type=int,default=2);p.add_argument("--retry-delay",type=int,default=30);p.add_argument("--previous-report",type=Path)
    p.add_argument("--non-interactive",action="store_true");p.add_argument("--headful",action="store_true");p.add_argument("--profile-root",type=Path)
    p.add_argument("--collection-only",action="store_true");p.add_argument("--inventory",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--max-issues",type=int,default=6);p.add_argument("--max-pages",type=int,default=2);p.add_argument("--per-kind",type=int,default=1)
    p.add_argument("--max-lines",type=int,default=64);p.add_argument("--escalation-rate",type=float,default=.15)
    p.add_argument("--secondary",choices=("paddle","none"),default="paddle");p.add_argument("--secondary-python");p.add_argument("--paddle-model")
    p.add_argument("--best-dir");p.add_argument("--model");p.add_argument("--numeric-lines",type=int,default=16)
    p.add_argument("--dpi",type=int,default=220);p.add_argument("--workers",type=int,default=4);p.add_argument("--model-threads",type=int,default=2)
    p.add_argument("--plan-only",action="store_true")
    p=sub.add_parser("resume");p.add_argument("--target",type=Path,required=True);p.add_argument("--run",type=Path,required=True)
    p.add_argument("--retry-recovery",action="store_true")
    p.add_argument("--automatic-retry",action="store_true")
    p=sub.add_parser("status");p.add_argument("--target",type=Path,required=True);p.add_argument("--run",type=Path,required=True)
    a=parser.parse_args();run=None;state=None
    try:
        root=project(a.target);base=root/"trials"/"super-pipeline"/"runs"
        if a.command=="status":
            import json
            print(json.dumps(read(contained(a.run,[base])/"pipeline_report.json"),ensure_ascii=False,indent=2));return 0
        if a.command=="run":
            if not (0<=a.recovery_limit<=300 and 1<=a.attempts<=3 and 5<=a.retry_delay<=900 and 0<=a.max_issues<=200 and 0<=a.max_pages<=500 and 1<=a.per_kind<=20 and 0<=a.max_lines<=2000 and 0<=a.numeric_lines<=200 and 0<=a.escalation_rate<=1 and 120<=a.dpi<=350 and 1<=a.workers<=8 and 1<=a.model_threads<=8):raise ValueError("Invalid bounded options")
            cfg=config(a,root)
            if a.plan_only:
                import json
                summary=report_summary(read(a.report)) if a.report else {"date":cfg["day"],"mode":"isolated fresh collection"}
                print(json.dumps({"plan":cfg,"baseline":summary,"production_changed":False,"network_used":False},indent=2));return 0
        with lock(base/".pipeline.lock"):
            if a.command=="run":
                run=Path(tempfile.mkdtemp(prefix=cfg["day"]+"-",dir=base));state={"schema":"super-pipeline-v1","issue_date_ist":cfg["day"],"status":"started","production_changed":False,"production_eligible":False,"stages":{},"counts":{},"component_hashes":component_hashes()}
                write(run/"config.json",cfg);save_state(run,state)
                retry=False;automatic=False
            else:
                run=contained(a.run,[base]);cfg=read(run/"config.json");state=read(run/"pipeline_report.json");retry=a.retry_recovery or a.automatic_retry;automatic=a.automatic_retry
                if component_hashes()!=state["component_hashes"]:raise ValueError("Installed pipeline code changed; start a new run")
                if state.get("status") in {"trial_complete","collection_trial_complete"} and not retry:
                    print("Run already complete:",run);return 0
            if cfg.get("previous_report") and sha(cfg["previous_report"])!=cfg["previous_report_sha256"]:raise ValueError("Previous report changed")
            print("Pipeline run:",run,flush=True);return run_cycle(root,run,state,cfg,retry,automatic)
    except KeyboardInterrupt:
        if run and state:state["status"]="interrupted";save_state(run,state)
        print("Interrupted; source data and checkpoints retained",flush=True);return 130
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        if run and state:state["status"]="blocked";state["error"]={"type":type(exc).__name__,"detail":str(exc)[:220]};save_state(run,state)
        print("Pipeline stopped:",type(exc).__name__,str(exc)[:240],file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
