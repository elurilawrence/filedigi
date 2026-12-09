"""Frozen two-edition V15 pilot. Source mapping, ownership and reading-order graphs.
No reference labels used for inference. Original V13/V14.2 outputs untouched.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
import pymupdf
from andhra_reconstruction_v14 import EvidenceOnly,LocalOllama
from andhra_panel_v14_2 import PrintedPanelEvidence
from andhra_polygon_v15 import VERSION,LineIndex,graph_reconstruct,mapping_graph
from run_andhra_reconstruction_v14 import (
    read,atomic,fingerprint,verify_file,frozen_inputs,load_maps,validated_proposals,
)

EDITIONS=("main","district")
LAST_DEVELOPMENT=date(2026,12,3)


def verify_outputs(out: Path,lock: dict)->None:
    if set(lock["outputs"])!=set(EDITIONS):raise ValueError("incomplete V15 edition outputs")
    for row in lock["outputs"].values():
        for k in ("extraction","mapping","audit"):
            verify_file(Path(row[k]["path"]),row[k]["sha256"])
    verify_file(out/"run-report.json",lock["run_report_sha256"])


def file_record(path: Path)->dict:
    return {"path":str(path.resolve()),"sha256":fingerprint(path)}


def run(root: Path,out: Path,day: date,semantic: Any,ocr_budget: int,languages: str,timeout: int)->dict:
    if root==out or root in out.parents or out in root.parents:raise ValueError("V15 output must be separate from frozen V13")
    plan,lock=frozen_inputs(root,day)
    config={"version":VERSION,"date":day.isoformat(),"v13_plan_sha256":lock["plan_sha256"],
            "v13_lock_sha256":fingerprint(root/"outputs-lock.json"),"ocr_budget_per_edition":ocr_budget,
            "ocr_languages":languages,"ocr_timeout":timeout,"semantic":semantic.name,
            "model":getattr(semantic,"model",None),"model_digest":getattr(semantic,"digest",None),
            "max_calls":getattr(semantic,"max_calls",None),
            "code_sha256":{p.name:fingerprint(p) for p in (PROJECT/"andhra_polygon_v15.py",
                PROJECT/"andhra_reconstruction_v14.py",PROJECT/"andhra_panel_v14_2.py",
                Path(__file__).resolve(),Path(__file__).with_name("run_andhra_reconstruction_v14.py"))}}
    lock_path=out/"outputs-lock.json"
    if lock_path.exists():
        prior=read(lock_path)
        if prior["config"]!=config:raise ValueError("frozen V15 config differs; choose --output")
        verify_outputs(out,prior);print("V15 already frozen:",out);return read(out/"run-report.json")
    cfg=out/"config.json"
    if cfg.exists() and read(cfg)!=config:raise ValueError("partial V15 config differs; choose --output")
    atomic(cfg,config)
    preflight=None
    if isinstance(semantic,LocalOllama):
        preflight=semantic.preflight();atomic(out/"model-preflight.json",preflight)
        if not preflight["passed"]:raise ValueError("local model JSON preflight failed")
        print("Local LLM structured JSON preflight: PASS",flush=True)
    result={"status":"pending_reference","accuracy_measured":False,"config":config,
            "scope":"development_replay" if day<=LAST_DEVELOPMENT else "new_issue_preselected_pages",
            "editions":{},"model_preflight":preflight}
    outputs={}
    for kind in EDITIONS:
        e=plan["editions"][kind];v13_info=lock["outputs"][kind]["v13"]
        report=read(verify_file(Path(v13_info["path"]),v13_info["sha256"]))
        issue=report["issue"]
        if (issue["publisher"],issue["kind"],issue["edition"],issue["issue_date"],issue["pdf_sha256"])!=(
            "andhra-prabha",kind,e["edition"],day.isoformat(),e["pdf_sha256"]):
            raise ValueError("wrong frozen issue identity")
        if issue["complete"] is not True or issue["mapped_pages"]!=e["source_pages"]:raise ValueError("incomplete V13")
        maps,raw,manifest=load_maps(report,e)
        dest=out/kind;cp=dest/"edition-checkpoint.json"
        if cp.exists():
            saved=read(cp)
            if saved["config"]!=config or saved["v13_sha256"]!=v13_info["sha256"]:raise ValueError("checkpoint config differs")
            for v in saved["files"].values():verify_file(Path(v["path"]),v["sha256"])
            validation=saved["raw_validator"]
            if validation:verify_file(Path(validation["path"]),validation["sha256"])
            outputs[kind]=saved["files"];result["editions"][kind]=saved["summary"]
            print(kind,"reused exact checkpoint",flush=True);continue
        held,validation=validated_proposals(report,raw["recovery"],manifest)
        print(f"{kind}: {len(report['articles'])} accepted input records; {len(held)} source-validated recovery proposals",flush=True)
        before_events=len(getattr(semantic,"events",[]))
        if isinstance(semantic,LocalOllama):semantic.calls=0
        sizes={p["number"]:p["size"] for p in raw["baseline"]["pages"]}
        for name,m in raw.items():
            if any(p["size"]!=sizes[p["number"]] for p in m["pages"]):raise ValueError(f"{name} page pixel geometry differs")
        with pymupdf.open(e["pdf"]) as doc:
            if len(doc)!=e["source_pages"]:raise ValueError("source PDF page inventory differs")
            index=LineIndex(doc,sizes,ocr_budget,languages,timeout)
            out_report=graph_reconstruct(report,held,maps,index,PrintedPanelEvidence(doc,kind),semantic)
            graph=mapping_graph(out_report,maps,index,e["pdf_sha256"],raw)
        if isinstance(semantic,LocalOllama):semantic.verify_model_digest()
        audit=out_report["diagnostics"]["v15_reconstruction"]
        audit["replayed_validator"]=validation
        audit["semantic_events"]=getattr(semantic,"events",[])[before_events:]
        # Existing accepted conflicts are explicitly flagged rather than silently dropped.
        statuses={a["candidate_id"]:a["verification_status"] for a in graph["articles"]}
        for a in out_report["articles"]:a["v15_mapping_status"]=statuses.get(a["candidate_id"],"geometry_unverified")
        for row in graph["review"]:
            if row.get("reason") in {"multi_article_printed_line_claim","incomplete_line_geometry","article_geometry_incomplete"}:
                out_report["review"].append({"type":"article","reason":"v15_"+row["reason"],"evidence":row})
        from andhra_reconstruction_v14 import refresh
        refresh(out_report)
        out_report["issue"]["v15_provenance"]={"version":VERSION,"v13_sha256":v13_info["sha256"],
             "mapping_manifest":manifest,"model":config["model"],"model_digest":config["model_digest"]}
        mp=dest/"mapping-v15.json";ap=dest/"ownership-audit.json";ep=dest/"extraction-v15.json"
        atomic(mp,graph);atomic(ap,audit);atomic(ep,out_report)
        files={"mapping":file_record(mp),"audit":file_record(ap),"extraction":file_record(ep)}
        outputs[kind]=files
        events=Counter(x["status"] for x in audit["semantic_events"])
        summary={"edition":e["edition"],"source_pages":e["source_pages"],"evaluation_pages":e["evaluation_pages"],
            "v13":report["summary"],"v15":out_report["summary"],
            "accepted_recovery_proposals":sum(x["status"]=="accepted" for x in audit["ownership"]),
            "held_recovery_proposals":sum(x["status"]=="held" for x in audit["ownership"])+sum(x["status"]=="held" for x in validation["verification"]),
            "exact_disjoint_rectangle_conflicts":sum(len(x["rectangle_false_conflicts"]) for x in audit["ownership"]),
            "deduplicated_articles":sum(x["status"]=="deduplicated" for x in audit["reading_order"]),
            "reordered_articles":sum(x["status"]=="reordered" for x in audit["reading_order"]),
            "exact_line_mapped_articles":sum(x["exact_text_geometry"] for x in graph["articles"]),
            "canonical_exact_line_claims":len({x["line_id"] for x in graph["ownership_edges"]}),
            "multi_article_line_claims":sum(x["reason"]=="multi_article_printed_line_claim" for x in graph["review"]),
            "line_inventory_stats":graph["line_inventory_stats"],"llm_events":dict(events),"ocr_errors":len(graph["ocr_errors"]),
            "output":str(ep.resolve())}
        atomic(cp,{"config":config,"v13_sha256":v13_info["sha256"],"files":files,"summary":summary,
                   "raw_validator":validation["raw_validator"]})
        result["editions"][kind]=summary;print(kind,json.dumps(summary,ensure_ascii=False),flush=True)
    atomic(out/"run-report.json",result)
    atomic(lock_path,{"config":config,"outputs":outputs,"run_report_sha256":fingerprint(out/"run-report.json")})
    print("Accuracy status: pending_reference. Line geometry and operational counts are not accuracy.",flush=True)
    return result


def score(root: Path,out: Path,day: date,refs: Path,v14_root: Path|None)->dict:
    from benchmark_layout import scores,source_records
    from two_edition_gate import validated_reference
    from run_andhra_glyph_v12 import combine,print_score
    plan,v13=frozen_inputs(root,day);lock=read(out/"outputs-lock.json");verify_outputs(out,lock)
    if lock["config"]["date"]!=day.isoformat() or lock["config"]["v13_lock_sha256"]!=fingerprint(root/"outputs-lock.json"):
        raise ValueError("V15 output differs from frozen source")
    v14=None
    if v14_root and (v14_root/"outputs-lock.json").is_file():
        v14=read(v14_root/"outputs-lock.json")
        if v14["config"].get("v13_lock_sha256")!=fingerprint(root/"outputs-lock.json") or v14["config"].get("panel_version")!="14.2":
            raise ValueError("V14.2 comparator is not the same frozen input")
    details={};hashes={}
    for k in EDITIONS:
        e=plan["editions"][k];p=refs/f"{k}.json";r=validated_reference(p,e);hashes[k]=fingerprint(p)
        if r["pdf_sha256"]!=e["pdf_sha256"] or any(a.get("reviewed_transcript") is not True for pg in r["pages"] for a in pg["articles"]):
            raise ValueError("reference pages/transcripts not fully verified")
        stages={"v13":v13["outputs"][k]["v13"],"v15":lock["outputs"][k]["extraction"]}
        if v14:
            q=v14["outputs"][k]
            if q["v13_sha256"]!=stages["v13"]["sha256"]:raise ValueError("V14.2 comparator baseline differs")
            stages["v14_2"]=q
        details[k]={n:scores(r,source_records("extraction",read(verify_file(Path(f["path"]),f["sha256"])),e["pdf_sha256"]),.15)
                    for n,f in stages.items()}
    reference_lock=out/"reference-lock.json"
    if reference_lock.exists() and read(reference_lock)!=hashes:raise ValueError("references changed after previous score")
    atomic(reference_lock,hashes)
    combined=combine(details)
    result={"status":"scored","scope":"development_replay_not_independent" if day<=LAST_DEVELOPMENT else "new_issue_preselected_pages",
        "independent_milestone_eligible":day>LAST_DEVELOPMENT,"reference_hashes":hashes,"editions":details,"stages":combined,
        "v14_2_comparison_available":v14 is not None,
        "v15_65_pass":all(combined["v15"][x] is not None and combined["v15"][x]>=.65 for x in ("complete_story_precision","complete_story_recall"))}
    atomic(out/"v15-score.json",result)
    for n,r in combined.items():print_score(n,r)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,type=date.fromisoformat);p.add_argument("--v13-root",type=Path)
    p.add_argument("--output",type=Path);p.add_argument("--pdf-dir",type=Path);p.add_argument("--scope",choices=("all","sample"),default="all")
    p.add_argument("--semantic",choices=("ollama","evidence"),default="ollama");p.add_argument("--model",default="qwen3:8b")
    p.add_argument("--ollama-port",type=int,default=11434);p.add_argument("--model-timeout",type=int,default=300)
    p.add_argument("--max-model-calls",type=int,default=60);p.add_argument("--ocr-budget",type=int,default=160)
    p.add_argument("--languages",default="tel+eng");p.add_argument("--ocr-timeout",type=int,default=120)
    p.add_argument("--score",action="store_true");p.add_argument("--reference-dir",type=Path);p.add_argument("--v14-root",type=Path)
    args=p.parse_args()
    if args.date<=date(2026,12,2) or args.ocr_budget<0 or args.ocr_timeout<1:p.error("use December 3 or later and a valid OCR budget")
    base=PROJECT/"validation"/args.date.isoformat()
    root=(args.v13_root or base/"andhra-fresh-v13").resolve()
    out=(args.output or base/("andhra-polygon-v15-"+args.semantic)).resolve()
    if args.score:
        score(root,out,args.date,(args.reference_dir or root/"references").resolve(),
              (args.v14_root or base/("andhra-reconstruction-v14-2-"+args.semantic)).resolve());return
    if args.ocr_budget:
        check=subprocess.run(["tesseract","--list-langs"],capture_output=True,text=True,check=True)
        missing=set(args.languages.split("+"))-set(check.stdout.splitlines())
        if missing:raise ValueError("missing Tesseract languages: "+", ".join(sorted(missing)))
    if not (root/"outputs-lock.json").exists():
        # Reuse the existing automatic two-edition downloader. The mapper hook
        # must have been explicitly installed to get fresh full-body TSV lines.
        if "andhra_v15_line_capture" not in (PROJECT/"mapping.py").read_text(encoding="utf-8"):
            raise ValueError("install the V15 line-capture hook before downloading a new issue")
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("run_andhra_fresh_v13.py")),
             "--date",args.date.isoformat(),"--output",str(root),"--scope",args.scope]
        if args.pdf_dir:cmd+=["--pdf-dir",str(args.pdf_dir.resolve())]
        subprocess.run(cmd,cwd=PROJECT,check=True,env={**os.environ,"ARTICLE_ANDHRA_V15_LINE_CAPTURE":"1"})
    if args.pdf_dir:
        plan,_=frozen_inputs(root,args.date)
        for k,name in (("main","main-ananthapuram-main.pdf"),("district","district-guntur.pdf")):
            verify_file(args.pdf_dir/name,plan["editions"][k]["pdf_sha256"])
    semantic=LocalOllama(args.model,args.ollama_port,args.model_timeout,args.max_model_calls) if args.semantic=="ollama" else EvidenceOnly()
    run(root,out,args.date,semantic,args.ocr_budget,args.languages,args.ocr_timeout)

if __name__=="__main__":main()
