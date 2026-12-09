"""Retry only publishers with no known editions in a prior collection report.

Existing collector and login flow, separate trial output; never edits baseline.
"""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
from common import read,report_day,write,lock,SAVED

CATALOG_FAILURES={"catalog_error","publisher_unreachable","no_catalog_results","publisher_error","metadata_error"}

def select_publishers(report):
    groups={}
    for row in report["editions"]:
        name=row.get("publisher")
        if isinstance(name,str) and name:
            groups.setdefault(name,[]).append(row)
    return [name for name,rows in groups.items()
            if any(r.get("status") in CATALOG_FAILURES for r in rows)
            and all(not r.get("edition") and r.get("status") not in SAVED for r in rows)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--plan-only",action="store_true");p.add_argument("--headful",action="store_true")
    p.add_argument("--non-interactive",action="store_true");p.add_argument("--profile-root",type=Path)
    a=p.parse_args();root=a.target.resolve()
    report=read(a.report);day=report_day(report)
    pubs=select_publishers(report)
    # Reject publishers outside the actual collector's registry.
    sys.path.insert(0,str(root))
    import agent
    pubs=[name for name in pubs if name in agent.SITES]
    print(json.dumps({"date":day,"catalog_retry_publishers":pubs,"production_changed":False}),flush=True)
    if a.plan_only or not pubs:return 0
    base=root/"trials/super-pipeline/runs"
    with lock(base/".pipeline.lock"):
        run=Path(tempfile.mkdtemp(prefix=day+"-catalog-retry-",dir=base))
        attempt=Path(tempfile.mkdtemp(prefix="collection-",dir=run));out=attempt/"collected";out.mkdir()
        args=[sys.executable,str(root/"agent.py"),"--date",day,"--output",str(out)]
        for pub in pubs:args+=["--publisher",pub]
        if a.headful:args+=["--headful"]
        if a.non_interactive:args+=["--non-interactive"]
        if a.profile_root:args+=["--profile-root",str(a.profile_root.resolve())]
        print("Catalog retry archive:",out,flush=True)
        proc=subprocess.run(args,cwd=root)
        reports=sorted((out/day).glob("report-*.json"))
        write(run/"catalog_retry_summary.json",{"publishers":pubs,"returncode":proc.returncode,
              "reports":[str(r) for r in reports],"production_changed":False})
        for r in reports:print("Catalog retry report:",r)
        return proc.returncode if reports else 2

if __name__=="__main__":raise SystemExit(main())
