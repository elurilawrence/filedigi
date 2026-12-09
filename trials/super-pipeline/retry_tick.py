"""Bounded same-day scheduled recovery trigger. No service installed."""
import argparse,sys,subprocess
from pathlib import Path
from datetime import datetime
from common import read,write,contained,lock,IST,now
from super_run import HERE,python_path

def due_slot(day,windows,used,at,grace=20):
    if at.date().isoformat()!=day:return None
    minute=at.hour*60+at.minute
    for s in sorted(windows):
        h,m=map(int,s.split(":"));start=h*60+m
        if start<=minute<start+grace and s not in used:return s
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=Path,required=True);p.add_argument("--run",type=Path,required=True)
    p.add_argument("--windows",required=True,help="Explicit IST HH:MM comma-separated retry windows (max 3)")
    p.add_argument("--grace-minutes",type=int,default=20);p.add_argument("--execute",action="store_true")
    a=p.parse_args();root=a.target.resolve();run=contained(a.run,[root/"trials/super-pipeline/runs"])
    windows=sorted(set(a.windows.split(",")))
    if not 1<=len(windows)<=3 or not 1<=a.grace_minutes<=60:p.error("Use one to three bounded windows")
    for w in windows:
        if len(w)!=5 or datetime.strptime(w,"%H:%M").strftime("%H:%M")!=w:p.error("Invalid HH:MM window")
    cfg=read(run/"config.json");state=read(run/"pipeline_report.json")
    if not cfg["recover"]:raise ValueError("Recovery disabled for this run")
    rec=contained(state.get("recovery_dir",""),[run])
    report=read(rec/"recovery_report.json")
    if not report.get("complete"):raise ValueError("Resume the incomplete run manually first")
    gates={"login_required","human_verification_required","access_restricted","subscription_required","publisher_rate_limited"}
    blocked={r.get("publisher") for r in report["editions"] if r.get("status") in gates}
    transient={"timeout","surface_unverified","stale_or_repeated_page","navigation_unproven","reader_exception","date_evidence_insufficient"}
    terminal={"date_conflict","page_count_conflict","navigation_conflict","previous_issue_similarity"}
    retryable=[r for r in report["editions"] if r.get("status")=="quarantined" and r.get("publisher") not in blocked
               and set(r.get("result",{}).get("reasons",[]))&transient and not set(r.get("result",{}).get("reasons",[]))&terminal]
    if not retryable:print("No transient recovery work; access and ambiguous cases remain held");return 0
    with lock(run/".retry-tick.lock"):
        file=run/"retry_schedule.json";history=read(file) if file.is_file() else {"day":cfg["day"],"windows":windows,"slots":{}}
        if history["day"]!=cfg["day"] or history["windows"]!=windows:raise ValueError("Schedule already fixed for run; do not reset retry budget")
        slot=due_slot(cfg["day"],windows,history["slots"],datetime.now(IST),a.grace_minutes)
        # A bounded tick reserves one slot before running, so crashes cannot
        # repeat a publisher request endlessly. Recovery skips access gates.
        if not slot:print("No unused due window");return 0
        print("Due IST window:",slot)
        if not a.execute:return 0
        history["slots"][slot]={"status":"reserved","time":now()};write(file,history)
        r=subprocess.run([python_path(cfg["collector_python"]),str(HERE/"super_run.py"),"resume","--target",str(root),"--run",str(run),"--automatic-retry"],cwd=root)
        history["slots"][slot].update(status="finished",returncode=r.returncode);write(file,history);return r.returncode
if __name__=="__main__":raise SystemExit(main())
