"""V14 source-bound reconstruction. Reuse/lock V13.1; never load gold in inference."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from andhra_reconstruction_v14 import EvidenceOnly, LocalOllama, Provenance, reconstruct, OLLAMA_ADAPTER_VERSION
from andhra_panel_v14_2 import PrintedPanelEvidence, PANEL_VERSION
import pymupdf

JSON=dict[str,Any]
EDITIONS=("main","district")
DEVELOPMENT_LAST=date(2026,12,3)


def read(path: Path) -> JSON:
    value=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value,dict):raise ValueError(f"Expected JSON object: {path}")
    return value


def fingerprint(path: Path) -> str:
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def verify_file(path: Path,digest: str) -> Path:
    path=path.resolve(strict=True)
    if fingerprint(path)!=digest:raise ValueError(f"Frozen file hash differs: {path}")
    return path


def atomic(path: Path,data: JSON) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and read(path)==data:return
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def frozen_inputs(root: Path,day: date) -> tuple[JSON,JSON]:
    plan=read(root/"plan.json");lock=read(root/"outputs-lock.json")
    if plan["issue_date"]!=day.isoformat() or plan.get("version")!="fresh-v13.1":
        raise ValueError("expected exact fresh V13.1 issue and date")
    verify_file(root/"plan.json",lock["plan_sha256"])
    if set(plan["editions"])!=set(EDITIONS) or set(lock["outputs"])!=set(EDITIONS):
        raise ValueError("main/district inventory mismatch")
    for kind in EDITIONS:
        e=plan["editions"][kind]
        verify_file(Path(e["pdf"]),e["pdf_sha256"])
        if e["evaluation_pages"]!=sorted({1,(e["source_pages"]+1)//2,e["source_pages"]}):
            raise ValueError("changed sample page scope")
        for info in lock["outputs"][kind].values():verify_file(Path(info["path"]),info["sha256"])
        if "v13" not in lock["outputs"][kind]:raise ValueError("V13 final output missing")
    return plan,lock


def load_maps(report: JSON,edition: JSON) -> tuple[dict[str,Provenance],dict[str,JSON],JSON]:
    manifest=report["issue"]["v13_provenance_manifest"]
    maps={};raw={}
    for name,key in (("baseline","baseline_mapping"),("retry","ocr_retry_mapping"),("recovery","recovery_mapping")):
        path=verify_file(Path(manifest[key]),manifest[key+"_sha256"])
        m=read(path)
        if m["settings"]["pdf_sha256"]!=edition["pdf_sha256"]:
            raise ValueError(f"{name}: mapping PDF identity differs")
        if sorted(p["number"] for p in m["pages"])!=list(range(1,edition["source_pages"]+1)):
            raise ValueError(f"{name}: incomplete mapping page inventory")
        for field in ("publisher","kind","edition","issue_date"):
            if m["settings"]["issue"][field]!=report["issue"][field]:
                raise ValueError(f"{name}: mapping issue identity differs")
        raw[name]=m;maps[name]=Provenance.from_mapping(name,manifest[key+"_sha256"],m)
    if report["issue"]["mapping_sha256"]!=maps["baseline"].digest:
        raise ValueError("V13 accepted report differs from its baseline mapping")
    return maps,raw,manifest


def validated_proposals(report: JSON,recovery: JSON,manifest: JSON) -> tuple[list[JSON],JSON]:
    """Replay the existing V13 accepted-fragment gate; review text alone is not trusted."""
    held=[r for r in report["review"] if r.get("reason")=="v13_conflicting_existing_story"]
    if not held:return [],{"raw_validator":None,"verification":[]}
    from run_andhra_recovery_v13 import scope_report
    from andhra_validation_v13 import assemble_continuation,candidate_index,region_index,verify_fragment
    mapping_path=Path(manifest["recovery_mapping"]).resolve(strict=True)
    raw_path=mapping_path.parent/"extraction.json";raw=read(raw_path)
    scope=scope_report(recovery,raw,mapping_path,isolated=True)
    accepted={a["candidate_id"]:a for a in raw["articles"]}
    candidates=candidate_index(recovery);regions=region_index(recovery)
    links={l["source"]["id"]:l for l in recovery["v13_links"]}
    standalone={r["candidate"]["id"]:r for r in recovery.get("v13_standalone",[])}
    proof=[];rows=[]
    for item in held:
        cid=item["article_id"]
        result=None;reason="not_a_verified_recovery_proposal"
        if cid in links:
            result,reason=assemble_continuation(links[cid],accepted,candidates,regions,report["issue"])
        elif cid in standalone and cid in candidates:
            fragment=accepted.get(cid)
            if verify_fragment(fragment,candidates[cid],regions):result=deepcopy(fragment);reason="validated_standalone"
        if result is not None:
            result["v13_recovery_provenance"]=deepcopy(manifest)
            if result==item.get("validated_fragment"):
                rows.append(result);proof.append({"candidate_id":cid,"status":"exact_validated_proposal"});continue
            reason="held_record_differs_from_replayed_validation"
        proof.append({"candidate_id":cid,"status":"held","reason":reason})
    return rows,{"raw_validator":{"path":str(raw_path.resolve()),"sha256":fingerprint(raw_path),"scope":scope},"verification":proof}


def run(root: Path,out: Path,day: date,semantic: Any) -> JSON:
    plan,lock=frozen_inputs(root,day)
    config={"version":14,"v13_plan_sha256":lock["plan_sha256"],"v13_lock_sha256":fingerprint(root/"outputs-lock.json"),
            "issue_date":day.isoformat(),"refinement_scope":plan.get("refinement_scope"),"semantic_mode":semantic.name,
            "model":getattr(semantic,"model",None),"model_digest":getattr(semantic,"digest",None),
            "model_max_calls":getattr(semantic,"max_calls",None),
            "adapter_version":OLLAMA_ADAPTER_VERSION if isinstance(semantic,LocalOllama) else None,
            "panel_version":PANEL_VERSION,"panel_implementation_sha256":fingerprint(PROJECT/"andhra_panel_v14_2.py"),
            "implementation_sha256":fingerprint(PROJECT/"andhra_reconstruction_v14.py"),
            "runner_sha256":fingerprint(Path(__file__).resolve())}
    if (out/"outputs-lock.json").exists():
        existing=read(out/"outputs-lock.json")
        if existing["config"]!=config:raise ValueError("existing V14 output configuration differs; choose --output")
        for x in existing["outputs"].values():verify_file(Path(x["path"]),x["sha256"])
        print("V14 outputs already frozen:",out)
        return read(out/"run-report.json")
    # Ensure an interrupted run cannot silently resume with different code/model.
    config_file=out/"config.json"
    if config_file.exists() and read(config_file)!=config:raise ValueError("partial run uses different config; choose --output")
    atomic(config_file,config)
    preflight=None
    if isinstance(semantic,LocalOllama):
        preflight=semantic.preflight()
        atomic(out/"model-preflight.json",preflight)
        if not preflight["passed"]:
            raise ValueError(f"Local LLM JSON preflight failed. No article processing performed. See {out/'model-preflight.json'}")
        print("Local LLM structured JSON preflight: PASS",flush=True)
    outputs={}
    summary={"status":"pending_reference","accuracy_measured":False,"config":config,
             "scope":"development_replay" if day<=DEVELOPMENT_LAST else "new_issue_preselected_pages",
             "editions":{},"model_preflight":preflight}
    for kind in EDITIONS:
        e=plan["editions"][kind]
        v13_info=lock["outputs"][kind]["v13"]
        report=read(verify_file(Path(v13_info["path"]),v13_info["sha256"]))
        issue=report["issue"]
        if (issue["publisher"]!="andhra-prabha" or issue["kind"]!=kind or issue["edition"]!=e["edition"]
            or issue["issue_date"]!=day.isoformat() or issue["pdf_sha256"]!=e["pdf_sha256"]
            or issue["complete"] is not True or issue["mapped_pages"]!=e["source_pages"]):
            raise ValueError(f"{kind}: incomplete or wrong V13 issue")
        maps,raw,manifest=load_maps(report,e)
        checkpoint=out/kind/"edition-checkpoint.json"
        if checkpoint.exists():
            saved=read(checkpoint)
            if saved["config"]!=config or saved["v13_sha256"]!=v13_info["sha256"]:
                raise ValueError(f"{kind}: saved edition checkpoint differs")
            verify_file(Path(saved["output"]["path"]),saved["output"]["sha256"])
            verify_file(out/kind/"reconstruction-audit.json",saved["audit_sha256"])
            # Mapping hashes and raw recovery report remain independently rechecked.
            raw_validator=saved.get("raw_validator")
            if raw_validator:verify_file(Path(raw_validator["path"]),raw_validator["sha256"])
            outputs[kind]=saved["output"]
            summary["editions"][kind]=saved["summary"]
            print(f"{kind}: reused exact V14 edition checkpoint",flush=True)
            continue
        proposals,validation=validated_proposals(report,raw["recovery"],manifest)
        print(f"{kind}: {len(proposals)} previously held source-validated proposals; inspecting ownership/order",flush=True)
        before_events=len(getattr(semantic,"events",[]))
        if isinstance(semantic,LocalOllama):semantic.calls=0
        # Open the same hash-verified physical PDF as V13, never a review screenshot.
        with pymupdf.open(e["pdf"]) as pdf:
            if len(pdf)!=e["source_pages"]:raise ValueError(f"{kind}: source PDF page inventory differs")
            result=reconstruct(report,proposals,maps,semantic,PrintedPanelEvidence(pdf,kind))
        if isinstance(semantic,LocalOllama):semantic.verify_model_digest()
        result["issue"]["v14_provenance"]={"version":14,"panel_version":PANEL_VERSION,"v13_extraction_sha256":v13_info["sha256"],
             "v13_mapping_manifest":manifest,"raw_recovery_validator":validation["raw_validator"],
             "semantic_mode":semantic.name,"model":config["model"],"model_digest":config["model_digest"]}
        audit=result["diagnostics"]["v14_reconstruction"]
        audit["replayed_validation"]=validation
        audit["semantic_events"]=getattr(semantic,"events",[])[before_events:]
        events=audit["semantic_events"]
        replies=sum(e["status"]=="response" for e in events)
        failed=sum(e["status"]=="failed" for e in events)
        exhausted=sum(e["status"]=="budget_exhausted" for e in events)
        semantic_status=("not_requested" if not isinstance(semantic,LocalOllama) else
                         "no_eligible_requests" if not replies and not failed and not exhausted else
                         "all_requests_failed" if not replies and failed else
                         "partial" if failed or exhausted else "responses_received")
        path=out/kind/"extraction-v14.json"
        atomic(path,result)
        atomic(out/kind/"reconstruction-audit.json",audit)
        outputs[kind]={"path":str(path.resolve()),"sha256":fingerprint(path),"v13_sha256":v13_info["sha256"]}
        accepted=sum(x["status"]=="accepted" for x in audit["ownership"])
        held=sum(x["status"]=="held" for x in audit["ownership"])+sum(x["status"]=="held" for x in validation["verification"])
        reorder=sum(x["status"]=="reordered" for x in audit["reading_order"])
        summary["editions"][kind]={"edition":e["edition"],"source_pages":e["source_pages"],"evaluation_pages":e["evaluation_pages"],
           "v13":report["summary"],"v14":result["summary"],"resolved_ownership_conflicts":accepted,
           "held_ownership_conflicts":held,"articles_reordered":reorder,
           "semantic_status":semantic_status,"llm_http_attempts":replies+failed,
           "llm_valid_json_responses":replies,"llm_failed_attempts":failed,"llm_budget_exhausted_events":exhausted,
           "output":str(path.resolve())}
        atomic(checkpoint,{"config":config,"v13_sha256":v13_info["sha256"],"output":outputs[kind],
                           "audit_sha256":fingerprint(out/kind/"reconstruction-audit.json"),
                           "raw_validator":validation["raw_validator"],"summary":summary["editions"][kind]})
        print(kind,json.dumps(summary["editions"][kind],ensure_ascii=False),flush=True)
    atomic(out/"run-report.json",summary)
    atomic(out/"outputs-lock.json",{"config":config,"outputs":outputs})
    print("Accuracy status: pending_reference. Operational counts are not quality scores.",flush=True)
    return summary


def score(root: Path,out: Path,day: date,reference_dir: Path) -> JSON:
    from benchmark_layout import scores,source_records
    from two_edition_gate import validated_reference
    from run_andhra_glyph_v12 import combine,print_score
    plan,v13_lock=frozen_inputs(root,day)
    lock=read(out/"outputs-lock.json")
    if (lock["config"]["issue_date"]!=day.isoformat()
            or lock["config"]["v13_plan_sha256"]!=v13_lock["plan_sha256"]
            or lock["config"]["v13_lock_sha256"]!=fingerprint(root/"outputs-lock.json")):
        raise ValueError("V14 output belongs to a different frozen V13 run")
    refs={};details={}
    for kind in EDITIONS:
        e=plan["editions"][kind];rp=reference_dir/f"{kind}.json"
        ref=validated_reference(rp,e)
        if ref["pdf_sha256"]!=e["pdf_sha256"]:raise ValueError("reference PDF hash mismatch")
        refs[kind]=fingerprint(rp)
        if any(a.get("reviewed_transcript") is not True for p in ref["pages"] for a in p["articles"]):
            raise ValueError(f"{kind}: not every reference transcript is explicitly verified")
        v13=v13_lock["outputs"][kind]["v13"];v14=lock["outputs"][kind]
        if v14["v13_sha256"]!=v13["sha256"]:raise ValueError("V14 baseline differs")
        details[kind]={}
        for k,d in (("v13",v13),("v14",v14)):
            report=read(verify_file(Path(d["path"]),d["sha256"]))
            details[kind][k]=scores(ref,source_records("extraction",report,e["pdf_sha256"]),.15)
    ref_lock=out/"reference-lock.json"
    if ref_lock.exists() and read(ref_lock)!=refs:raise ValueError("reference hashes changed after score")
    atomic(ref_lock,refs)
    combined=combine(details)
    def passed(x: JSON) -> bool:return all(x[k] is not None and x[k]>=.65 for k in ("complete_story_precision","complete_story_recall"))
    result={"status":"scored","scope":"development_replay_not_independent" if day<=DEVELOPMENT_LAST else "new_issue_preselected_pages",
            "reference_hashes":refs,"stages":combined,"editions":details,
            "v14_combined_65_pass":passed(combined["v14"]),
            "v14_each_edition_65_pass":all(passed(e["v14"]) for e in details.values()),
            "independent_milestone_eligible":day>DEVELOPMENT_LAST}
    atomic(out/"v14-score.json",result)
    for stage,row in combined.items():print_score(stage,row)
    print(out/"v14-score.json")
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",type=date.fromisoformat,required=True)
    p.add_argument("--v13-root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--scope",choices=("sample","all"),default="sample",help="scope if V13 must be run first")
    p.add_argument("--pdf-dir",type=Path)
    p.add_argument("--semantic",choices=("evidence","ollama"),default="evidence")
    p.add_argument("--model",default="qwen2.5:7b")
    p.add_argument("--ollama-port",type=int,default=11434)
    p.add_argument("--model-timeout",type=int,default=300)
    p.add_argument("--max-model-calls",type=int,default=60,help="maximum local LLM calls per edition")
    p.add_argument("--score",action="store_true")
    p.add_argument("--reference-dir",type=Path)
    args=p.parse_args()
    if args.date<=date(2026,12,2):p.error("use the fresh V13.1 runner for December 3 or later")
    root=(args.v13_root or PROJECT/"validation"/args.date.isoformat()/"andhra-fresh-v13").resolve()
    out=(args.output or PROJECT/"validation"/args.date.isoformat()/("andhra-reconstruction-v14-2-"+args.semantic)).resolve()
    if out==root or root in out.parents or out in root.parents:
        raise ValueError("V14 output must be separate from frozen V13 input")
    if args.score:
        score(root,out,args.date,(args.reference_dir or root/"references").resolve());return
    semantic=LocalOllama(args.model,args.ollama_port,args.model_timeout,args.max_model_calls) if args.semantic=="ollama" else EvidenceOnly()
    if not (root/"outputs-lock.json").exists():
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("run_andhra_fresh_v13.py")),"--date",args.date.isoformat(),"--output",str(root),"--scope",args.scope]
        if args.pdf_dir:cmd.extend(["--pdf-dir",str(args.pdf_dir.resolve())])
        subprocess.run(cmd,cwd=PROJECT,check=True)
    if args.pdf_dir:
        plan,_=frozen_inputs(root,args.date)
        for kind,name in (("main","main-ananthapuram-main.pdf"),("district","district-guntur.pdf")):
            verify_file(args.pdf_dir/name,plan["editions"][kind]["pdf_sha256"])
    run(root,out,args.date,semantic)


if __name__=="__main__":
    try:main()
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,subprocess.SubprocessError) as e:
        raise SystemExit(f"andhra V14: {e}") from e
