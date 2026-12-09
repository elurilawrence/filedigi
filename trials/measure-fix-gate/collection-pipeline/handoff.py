"""Fail-closed verified PDF handoff; keeps every distinct issue identity."""
import argparse,sys
from collections import Counter,defaultdict
from pathlib import Path
from common import read,write,sha,identity,key,row_summary,contained,report_day,SAVED,prior_collection_root

def basic_validate(row,root,allowed,day,inspect_pdf,require_manifest=True):
    if row.get("status") not in SAVED:raise ValueError("unverified_status")
    if not all(identity(row)[:3]):raise ValueError("incomplete_identity")
    if row.get("kind") not in {"main","district"}:raise ValueError("unsupported_edition_kind")
    if type(row.get("pages")) is not int or row["pages"]<=0:raise ValueError("missing_expected_count")
    p=contained(root/Path(row["file"]),allowed)
    if not p.is_file():raise ValueError("missing_pdf")
    h=sha(p)
    if row.get("sha256")!=h:raise ValueError("missing_or_changed_pdf_hash")
    if require_manifest:
        mpath=contained(root/Path(row["manifest"]),allowed)
        m=read(mpath)
        checks=(m.get("sha256")==h,m.get("publication_date")==day,m.get("publisher")==row.get("publisher"),
                m.get("edition")==row.get("edition"),m.get("edition_type")==row.get("kind"),
                str(m.get("edition_id") or "")==str(row.get("edition_id") or ""),
                str(m.get("section") or "")==str(row.get("section") or ""),
                m.get("page_count")==row["pages"],m.get("expected_pages",row["pages"])==row["pages"],m.get("verification_status")=="verified_basic",
                m.get("pdf")==p.name,len(m.get("pages",[]))==row["pages"])
        if not all(checks):raise ValueError("manifest_identity_or_quality_mismatch")
    inspected=inspect_pdf(p,row["pages"])
    if len(inspected)!=row["pages"]:raise ValueError("page_count_mismatch")
    if sha(p)!=h:raise ValueError("pdf_changed_during_validation")
    return row_summary(row)|{"status":"captured","file":str(p),"pages":row["pages"],"sha256":h,
             "trial_only":True,"verification_scope":"basic_acquisition_integrity_not_article_accuracy"}

def recovered_validate(entry,root,run,day,inspect_pdf):
    if entry.get("status")!="verified_candidate":raise ValueError("recovery_not_verified")
    r=entry["result"]
    if r.get("status")!="verified_candidate" or r.get("reasons") or not r.get("structural_pdf_verified"):raise ValueError("recovery_gate_failed")
    if r.get("date_verification",{}).get("confirmed") is not True:raise ValueError("recovery_date_unverified")
    if r.get("expected_pages")!=r.get("captured_pages") or not r.get("captured_pages"):raise ValueError("recovery_incomplete")
    if r.get("stale_check",{}).get("hold") is not False:raise ValueError("stale_page_warning_or_missing_check")
    if identity(r.get("source_identity",{}))!=identity(entry):raise ValueError("recovery_identity_mismatch")
    if [x.get("page") for x in r.get("page_acquisition",[])]!=list(range(1,r["captured_pages"]+1)):raise ValueError("recovery_sequence_unproven")
    p=contained(r["candidate_pdf"],[run])
    attempt=contained(r["attempt"],[run])
    if p.parent!=attempt:raise ValueError("recovery_attempt_mismatch")
    # Actual evidence record must agree with the summary, not only status.
    if read(attempt/"attempt.json")!=r:raise ValueError("recovery_evidence_changed")
    return basic_validate(row_summary(entry)|{"status":"captured","pages":r["captured_pages"],"file":str(p),"sha256":r["sha256"]},
                          root,[run],day,inspect_pdf,require_manifest=False)

def merge(root,baseline,recovery,recovery_run,allowed,inspect_pdf):
    day=report_day(baseline);accepted={};held=[];original=defaultdict(list)
    for row in baseline["editions"]:original[identity(row)].append(row)
    if recovery and report_day(recovery)!=day:raise ValueError("Recovery report day mismatch")
    recovered=defaultdict(list)
    for row in (recovery or {}).get("editions",[]):recovered[identity(row)].append(row)
    for ident,rows in original.items():
        good=[r for r in rows if r.get("status") in SAVED]
        item=rows[0]
        if good:
            # Preserve baseline success, never switch to a recovered file.
            # Conflicting duplicate identity is held for investigation.
            hashes={r.get("sha256") for r in good}
            try:
                if len(hashes)!=1:raise ValueError("conflicting_saved_identity")
                verified=basic_validate(good[0],root,allowed,day,inspect_pdf)
                accepted[ident]=verified|{"origin":"existing_verified_archive"}
            except (OSError,KeyError,TypeError,ValueError) as exc:
                held.append(row_summary(item)|{"status":"quarantined","reason":str(exc)[:180],"baseline_status":good[0].get("status")})
        else:
            possible=recovered.get(ident,[])
            if len(possible)==1 and possible[0].get("status")=="verified_candidate":
                try:
                    verified=recovered_validate(possible[0],root,recovery_run,day,inspect_pdf)
                    accepted[ident]=verified|{"origin":"recoverable_trial_candidate"}
                except (OSError,KeyError,TypeError,ValueError) as exc:
                    held.append(row_summary(item)|{"status":"quarantined","reason":str(exc)[:180]})
            else:
                held.append(row_summary(item)|{"status":"quarantined","reason":"recovery_not_verified" if possible else "not_recovered",
                            "baseline_status":item.get("status"),"recovery_statuses":[r.get("status") for r in possible]})
    for ident,rs in recovered.items():
        if ident not in original:held.extend(row_summary(r)|{"status":"quarantined","reason":"not_in_original_report"} for r in rs)
    verified=list(accepted.values())
    return {"schema":"super-pipeline-handoff-v1","issue_date_ist":day,"trial_only":True,"editions":verified,
            "summary":dict(Counter(r["origin"] for r in verified))},held

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--recovery-run",type=Path);p.add_argument("--collected-root",type=Path);p.add_argument("--baseline-source",type=Path)
    a=p.parse_args();root=a.target.resolve();run=contained(a.run,[root/"trials"/"super-pipeline"/"runs"])
    sys.path.insert(0,str(root));from acquisition import inspect_pdf
    allowed=[root/"downloads"]
    if a.collected_root:
        collection=a.collected_root.resolve()
        if not collection.is_relative_to(run.parent):
            # Reusing a prior failed run must not authorize arbitrary trial
            # files. Require the exact previous original dated report and
            # the same hash as the snapshot being handed off.
            source=a.baseline_source
            if not source or prior_collection_root(root,source)!=collection or sha(source)!=sha(a.report):
                raise ValueError("Previous collected archive not bound to baseline report")
        allowed.append(collection)
    recovery=None
    if a.recovery_run:
        recdir=contained(a.recovery_run,[root/"trials"/"universal-collection"/"runs",run.parent])
        recovery=read(recdir/"recovery_report.json")
    else:recdir=None
    verified,held=merge(root,read(a.report),recovery,recdir,allowed,inspect_pdf)
    write(run/"verified_input_report.json",verified);write(run/"quarantine_report.json",{"issue_date_ist":verified["issue_date_ist"],"editions":held})
    print("Handoff:",len(verified["editions"]),"eligible,",len(held),"held",flush=True)
    return 0 if verified["editions"] else 2
if __name__=="__main__":raise SystemExit(main())
