"""Run V16 on immutable V15 results; no downloads, mapping, OCR or DB writes."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from datetime import date

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from andhra_reconstruction_v14 import EvidenceOnly
from andhra_reconstruction_v16 import VERSION,V16Ollama,reconstruct
from run_andhra_reconstruction_v14 import read,atomic,fingerprint,verify_file,load_maps
from run_andhra_polygon_v15 import verify_outputs

EDITIONS=("main","district")

def frozen_input(root):
    lock=read(root/"outputs-lock.json")
    if lock.get("config",{}).get("version")!="15.0":raise ValueError("expected frozen V15 output")
    verify_outputs(root,lock)
    return lock

def safe_destination(root,out):
    if root==out or root in out.parents or out in root.parents:
        raise ValueError("V16 must use a separate sibling output directory")

def run(root,out,semantic):
    safe_destination(root,out)
    lock=frozen_input(root)
    cfg={"version":VERSION,"v15_lock_sha256":fingerprint(root/"outputs-lock.json"),
         "date":lock["config"]["date"],"semantic":semantic.name,"model":getattr(semantic,"model",None),
         "model_digest":getattr(semantic,"digest",None),"max_model_calls_per_edition":getattr(semantic,"max_calls",None),
         "code_sha256":{p.name:fingerprint(p) for p in [PROJECT/"andhra_reconstruction_v16.py",Path(__file__)]}}
    if (out/"outputs-lock.json").exists():
        previous=read(out/"outputs-lock.json")
        if previous["config"]!=cfg:raise ValueError("existing V16 uses different configuration; choose a new output directory")
        verify_file(out/"run-report.json",previous["run_report_sha256"])
        for item in previous["outputs"].values():
            for detail in item.values():verify_file(Path(detail["path"]),detail["sha256"])
        print("V16 already completed:",out);return
    config_path=out/"config.json"
    if config_path.exists() and read(config_path)!=cfg:raise ValueError("partial V16 config differs; choose a new output")
    atomic(config_path,cfg)
    if isinstance(semantic,V16Ollama):
        preflight=semantic.preflight()
        atomic(out/"model-preflight.json",preflight)
        if not preflight["passed"]:raise ValueError("local model preflight failed")
    report={"version":VERSION,"status":"pending_reference","accuracy_measured":False,"config":cfg,
            "target":{"complete_story_precision":.75,"complete_story_recall":.75},"editions":{}}
    files={}
    for kind in EDITIONS:
        v15=lock["outputs"][kind]
        before=read(verify_file(Path(v15["extraction"]["path"]),v15["extraction"]["sha256"]))
        graph=read(verify_file(Path(v15["mapping"]["path"]),v15["mapping"]["sha256"]))
        audit=read(verify_file(Path(v15["audit"]["path"]),v15["audit"]["sha256"]))
        i=before["issue"]
        if i.get("complete") is not True or i["mapped_pages"]!=i["source_pages"] or i["issue_date"]!=cfg["date"]:
            raise ValueError("incomplete or wrong-date input issue")
        if i["kind"]!=kind or graph["pdf_sha256"]!=i["pdf_sha256"]:raise ValueError("input issue identity differs")
        verify_file(Path(i["source_pdf"]),i["pdf_sha256"])
        maps,raw,manifest=load_maps(before,{"pdf_sha256":i["pdf_sha256"],"source_pages":i["source_pages"]})
        blocked=set()
        for row in graph.get("review",[]):
            if row.get("reason")=="multi_article_printed_line_claim":blocked.update(row.get("candidate_ids",[]))
        # Do not block merely because line geometry is incomplete; that is
        # exactly the V16 region fallback. Proven ownership conflicts stay held.
        for row in before["review"]:
            if row.get("reason") in {"v15_source_proof_review","v15_duplicate_line_review"}:
                blocked.add(row.get("article_id"))
        dest=out/kind
        checkpoint=dest/"edition-checkpoint.json"
        if checkpoint.exists():
            cp=read(checkpoint)
            if cp["config"]!=cfg or cp["v15_sha256"]!=v15["extraction"]["sha256"]:raise ValueError("checkpoint differs")
            for detail in cp["files"].values():verify_file(Path(detail["path"]),detail["sha256"])
            files[kind]=cp["files"];report["editions"][kind]=cp["summary"]
            print(kind,"reused validated checkpoint",flush=True);continue
        if isinstance(semantic,V16Ollama):semantic.calls=0
        event_start=len(getattr(semantic,"events",[]))
        print(f"{kind}: {len(before['articles'])} V15 articles; reading original source regions",flush=True)
        new=reconstruct(before,maps,raw,semantic,blocked)
        if isinstance(semantic,V16Ollama):semantic.verify_model_digest()
        v16=new["diagnostics"]["v16_reconstruction"]
        v16["semantic_events"]=getattr(semantic,"events",[])[event_start:]
        new["issue"]["v16_provenance"]={"version":VERSION,"v15_sha256":v15["extraction"]["sha256"],
             "mapping_manifest":manifest,"validation_only":True}
        # V15 line graph was frozen, and is NOT a new V16 ownership graph.
        # Do not publish V16 via any V15 database publication path.
        new["issue"]["publication_status"]="validation_only"
        ep=dest/"extraction-v16.json";ap=dest/"reconstruction-audit.json"
        atomic(ep,new);atomic(ap,v16)
        files[kind]={k:{"path":str(p.resolve()),"sha256":fingerprint(p)} for k,p in (("extraction",ep),("audit",ap))}
        summary={"edition":i["edition"],"source_pages":i["source_pages"],"v15":before["summary"],"v16":new["summary"],
                 "reordered_articles":v16["reordered_articles"],"merged_continuations":v16["merged_continuations"],
                 "reading_order_reasons":v16["reading_order_reasons"],"continuity_reasons":v16["continuity_reasons"],
                 "prior_v15_order_reasons":dict(Counter(x.get("reason","unknown") for x in audit.get("reading_order",[]))),
                 "model_events":dict(Counter(x.get("status") for x in v16["semantic_events"])),
                 "output":str(ep.resolve())}
        report["editions"][kind]=summary
        atomic(checkpoint,{"config":cfg,"v15_sha256":v15["extraction"]["sha256"],"files":files[kind],"summary":summary})
        print(kind,json.dumps(summary,ensure_ascii=False),flush=True)
    atomic(out/"run-report.json",report)
    atomic(out/"outputs-lock.json",{"config":cfg,"outputs":files,"run_report_sha256":fingerprint(out/"run-report.json")})
    print("V16 reconstruction complete. Accuracy pending independent reference scoring.",flush=True)

def score(root,out,refs):
    from benchmark_layout import scores,source_records
    from run_andhra_glyph_v12 import combine
    safe_destination(root,out);v15=frozen_input(root);v16=read(out/"outputs-lock.json")
    verify_file(out/"run-report.json",v16["run_report_sha256"])
    if v16["config"]["v15_lock_sha256"]!=fingerprint(root/"outputs-lock.json"):raise ValueError("V16 does not match exact V15 baseline")
    baseline=read(root/"run-report.json")
    details={};hashes={}
    for kind in EDITIONS:
        f=refs/f"{kind}.json"
        r=read(f);hashes[kind]=fingerprint(f)
        old_info=v15["outputs"][kind]["extraction"];new_info=v16["outputs"][kind]["extraction"]
        old=read(verify_file(Path(old_info["path"]),old_info["sha256"]))
        new=read(verify_file(Path(new_info["path"]),new_info["sha256"]))
        i=old["issue"]
        if r.get("pdf_sha256")!=i["pdf_sha256"] or r.get("edition")!=i["edition"]:
            raise ValueError("references must match the exact PDF and edition")
        if sorted(p["page"] for p in r["pages"])!=baseline["editions"][kind]["evaluation_pages"]:
            raise ValueError("reference must cover the frozen preselected pages")
        if not all(p.get("articles") and all(a.get("reviewed_transcript") is True for a in p["articles"]) for p in r["pages"]):
            raise ValueError("all reference pages must be independently reviewed")
        details[kind]={name:scores(r,source_records("extraction",d,i["pdf_sha256"]),.15) for name,d in (("v15",old),("v16",new))}
    ref_lock=out/"reference-lock.json"
    if ref_lock.exists() and read(ref_lock)!=hashes:raise ValueError("reference data changed since earlier score")
    atomic(ref_lock,hashes)
    total=combine(details)
    passed=all(total["v16"].get(k) is not None and total["v16"][k]>=.75 for k in ("complete_story_precision","complete_story_recall"))
    # Reviewer independent holdout quality cannot be inferred from a date or
    # a boolean field alone; score against a declared reviewed reference.
    result={"status":"scored","accuracy_measured":True,"reference_hashes":hashes,"stages":total,"editions":details,
            "v16_75_gate_passed_on_supplied_reference":passed,"note":"Independent human review and fresh holdout are required before production promotion."}
    atomic(out/"v16-score.json",result)
    print(json.dumps({"stages":total,"v16_75_gate_passed_on_supplied_reference":passed},ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--semantic",choices=("evidence","ollama"),default="evidence")
    p.add_argument("--model",default="qwen3:8b");p.add_argument("--ollama-port",type=int,default=11434)
    p.add_argument("--model-timeout",type=int,default=300);p.add_argument("--max-model-calls",type=int,default=60)
    p.add_argument("--score",action="store_true");p.add_argument("--reference-dir",type=Path)
    a=p.parse_args();root=a.input.resolve();out=a.output.resolve()
    if a.score:
        if not a.reference_dir:p.error("--score requires --reference-dir")
        score(root,out,a.reference_dir.resolve());return
    s=V16Ollama(a.model,a.ollama_port,a.model_timeout,a.max_model_calls) if a.semantic=="ollama" else EvidenceOnly()
    run(root,out,s)

if __name__=="__main__":main()
