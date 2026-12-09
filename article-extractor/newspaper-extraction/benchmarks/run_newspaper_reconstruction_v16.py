"""Publisher-independent reconstruction pilot for completed extraction reports.

Supports ordinary extraction.json reports and previous frozen V15 bundles.
No downloader, OCR, mapping, publication or database writes.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import date
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from newspaper_reconstruction_support import Provenance,EvidenceOnly
from newspaper_reconstruction_v16 import VERSION,V16Ollama,reconstruct

def read(p):
    data=json.loads(Path(p).read_text(encoding="utf-8"))
    if not isinstance(data,dict):raise ValueError(f"not a JSON object: {p}")
    return data

def fingerprint(p):
    with Path(p).open("rb") as f:return file_digest(f,"sha256").hexdigest()

def verify_file(p,digest):
    p=Path(p).resolve(strict=True)
    if not p.is_file() or not isinstance(digest,str) or fingerprint(p)!=digest:
        raise ValueError(f"source hash mismatch: {p}")
    return p

def atomic(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",encoding="utf-8",dir=p.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump(data,f,ensure_ascii=False,indent=2);f.write("\n");f.flush()
        except BaseException:tmp.unlink(missing_ok=True);raise
    try:tmp.replace(p)
    finally:tmp.unlink(missing_ok=True)

def file_record(p):
    p=Path(p).resolve(strict=True)
    return {"path":str(p),"sha256":fingerprint(p)}

def path_from_record(r,base):
    p=Path(r["path"]);return verify_file(p if p.is_absolute() else base/p,r["sha256"])

def safe_destination(root,out):
    protected=root.parent if root.is_file() else root
    if protected==out or protected in out.parents or out in protected.parents:
        raise ValueError("choose an output directory separate from input data")

def slug(s):
    return re.sub(r"[^a-z0-9]+","-",str(s).casefold()).strip("-")[:70] or "edition"

def issue_identity(i):
    fields=("publisher","edition","kind","issue_date")
    if any(not isinstance(i.get(k),str) or not i[k].strip() for k in fields):
        raise ValueError("missing newspaper, edition, kind or date metadata")
    date.fromisoformat(i["issue_date"])
    if not isinstance(i.get("pdf_sha256"),str) or not re.fullmatch(r"[a-f0-9]{64}",i["pdf_sha256"]):
        raise ValueError("missing verified PDF fingerprint")
    key=sha256(json.dumps([i[k] for k in fields]+[i["pdf_sha256"]],ensure_ascii=False).encode()).hexdigest()
    relative=Path(i["issue_date"])/slug(i["publisher"])/(slug(i["kind"])+"-"+slug(i["edition"])+"-"+key[:10])
    return key,relative.as_posix()

def discover(root):
    """Return actual extraction records and optional verified graph/audit inputs."""
    candidates=[];rejected=[]
    if root.is_file():
        return [{"extraction":file_record(root),"evaluation_pages":None}],rejected
    if not root.is_dir():raise ValueError("input is not a directory or extraction file")
    lock=root/"outputs-lock.json"
    if lock.is_file():
        data=read(lock)
        if data.get("config",{}).get("version")!="15.0":
            raise ValueError("input lock must be an existing V15 bundle; use the ordinary extraction file for other inputs")
        if not isinstance(data.get("outputs"),dict) or not data["outputs"]:raise ValueError("empty V15 bundle")
        run=read(verify_file(root/"run-report.json",data["run_report_sha256"]))
        for key,files in sorted(data["outputs"].items()):
            try:
                entry={k:file_record(path_from_record(files[k],root)) for k in ("extraction","mapping","audit")}
                entry["evaluation_pages"]=run.get("editions",{}).get(key,{}).get("evaluation_pages")
                entry["input_lock"]=file_record(lock)
                candidates.append(entry)
            except (ValueError,KeyError,TypeError,OSError) as e:
                rejected.append({"input_item":str(key),"reason":str(e)[:400]})
    else:
        # Only completed source extraction reports are eligible. Validation
        # candidates named extraction-v16.json are never rediscovered.
        for p in sorted(root.rglob("extraction.json")):
            try:candidates.append({"extraction":file_record(p),"evaluation_pages":None})
            except (ValueError,OSError) as e:rejected.append({"path":str(p),"reason":str(e)[:400]})
    return candidates,rejected

def verify_map(path,digest,i):
    p=verify_file(path,digest);m=read(p)
    settings=m.get("settings",{})
    if settings.get("pdf_sha256")!=i["pdf_sha256"]:raise ValueError("mapping PDF identity differs")
    meta=settings.get("issue",{})
    for k in ("publisher","edition","kind","issue_date"):
        if meta.get(k)!=i[k]:raise ValueError(f"mapping issue identity differs: {k}")
    if sorted(p["number"] for p in m["pages"])!=list(range(1,i["source_pages"]+1)):
        raise ValueError("mapping page inventory incomplete or duplicated")
    return p,m

def prepare(entry):
    path=path_from_record(entry["extraction"],Path.cwd());d=read(path);i=d["issue"]
    key,rel=issue_identity(i)
    if i.get("complete") is not True or type(i.get("source_pages")) is not int or i["source_pages"]<1 or i.get("mapped_pages")!=i["source_pages"]:
        raise ValueError("extraction does not cover the complete newspaper issue")
    if not isinstance(d.get("articles"),list) or not isinstance(d.get("review"),list):
        raise ValueError("invalid extraction report structure")
    # Resolve relative paths from either the extraction directory or project
    # root, accepting only the originally recorded exact fingerprint.
    pdf=Path(i["source_pdf"])
    if not pdf.is_absolute():
        alternatives=[path.parent/pdf,PROJECT/pdf,PROJECT.parent/pdf]
        pdf=next((p for p in alternatives if p.is_file() and fingerprint(p)==i["pdf_sha256"]),alternatives[0])
    pdf=verify_file(pdf,i["pdf_sha256"])
    maps={};raw={};manifest={}
    legacy=i.get("v13_provenance_manifest")
    if legacy:
        if not isinstance(legacy,dict):raise ValueError("invalid source-map manifest")
        for role,k in (("baseline","baseline_mapping"),("retry","ocr_retry_mapping"),("recovery","recovery_mapping")):
            mp=Path(legacy[k])
            if not mp.is_absolute():mp=path.parent/mp
            p,m=verify_map(mp,legacy[k+"_sha256"],i)
            maps[role]=Provenance.from_mapping(role,legacy[k+"_sha256"],m);raw[role]=m;manifest[role]=file_record(p)
    else:
        digest=i.get("mapping_sha256")
        if not digest:raise ValueError("missing source mapping fingerprint")
        mp=Path(i.get("mapping_path") or path.parent/"mapping.json")
        if not mp.is_absolute():
            candidates=[path.parent/mp,PROJECT/mp,PROJECT.parent/mp]
            mp=next((p for p in candidates if p.is_file() and fingerprint(p)==digest),candidates[0])
        # A sibling mapping may be used in a deliberately copied extraction
        # bundle, but only if its exact recorded source hash still matches.
        if not mp.exists() and (path.parent/"mapping.json").is_file():mp=path.parent/"mapping.json"
        p,m=verify_map(mp,digest,i)
        maps["baseline"]=Provenance.from_mapping("baseline",digest,m);raw["baseline"]=m;manifest["baseline"]=file_record(p)
    if i.get("mapping_sha256")!=maps["baseline"].digest:raise ValueError("baseline map does not match extraction")
    blocked=set();audit={}
    if "mapping" in entry:
        graph=read(path_from_record(entry["mapping"],Path.cwd()))
        if graph.get("pdf_sha256")!=i["pdf_sha256"]:raise ValueError("line graph belongs to a different issue")
        for row in graph.get("review",[]):
            if row.get("reason")=="multi_article_printed_line_claim":blocked.update(row.get("candidate_ids",[]))
    if "audit" in entry:audit=read(path_from_record(entry["audit"],Path.cwd()))
    for row in d["review"]:
        if row.get("reason") in {"v15_source_proof_review","v15_duplicate_line_review"}:
            if row.get("article_id"):blocked.add(row["article_id"])
    info={"issue_key":key,"output_directory":rel,"publisher":i["publisher"],"edition":i["edition"],"kind":i["kind"],
          "issue_date":i["issue_date"],"pdf":file_record(pdf),"source_pages":i["source_pages"],
          "input":entry,"source_maps":manifest}
    return info,d,maps,raw,blocked,audit

def verify_run(out,lock):
    verify_file(out/"run-report.json",lock["run_report_sha256"])
    for item in lock["outputs"].values():
        for detail in item.values():path_from_record(detail,out)

def run(root,out,semantic):
    safe_destination(root,out)
    entries,skipped=discover(root)
    if not entries:raise ValueError("no completed extraction reports found; finish extraction before reconstruction")
    # Validate each issue once, but do not keep every publisher's maps in RAM.
    # A second exact-hash preparation is done when the issue is processed.
    infos=[];groups={}
    for entry in entries:
        try:info,*_=prepare(entry)
        except (ValueError,KeyError,TypeError,OSError) as e:
            skipped.append({"path":entry["extraction"]["path"],"reason":str(e)[:400]});continue
        identity=(info["publisher"],info["kind"],info["edition"],info["issue_date"])
        groups.setdefault(identity,[]).append(info)
    for identity,values in groups.items():
        if len(values)>1:
            for item in values:skipped.append({"path":item["input"]["extraction"]["path"],"reason":"multiple extraction versions for the same newspaper issue; select one input explicitly"})
        else:infos.append(values[0])
    if not infos:raise ValueError("no eligible unique completed issues: "+json.dumps(skipped,ensure_ascii=False)[:2000])
    infos.sort(key=lambda x:(x["issue_date"],x["publisher"],x["kind"],x["edition"],x["issue_key"]))
    for info in infos:
        protected=[info["input"]["extraction"]["path"],info["pdf"]["path"],*(m["path"] for m in info["source_maps"].values())]
        for p in protected:
            src=Path(p).resolve()
            # Output may sit under the same project, but not inside any
            # individual input issue directory or around its source files.
            if src==out or out in src.parents or src.parent==out or src.parent in out.parents:
                raise ValueError("output overlaps original issue data: "+str(src))
    cfg={"version":VERSION,"input_root":str(root),"issues":infos,"skipped_inputs":skipped,"semantic":semantic.name,
         "model":getattr(semantic,"model",None),"model_digest":getattr(semantic,"digest",None),
         "max_model_calls_per_issue":getattr(semantic,"max_calls",None),
         "code_sha256":{p.name:fingerprint(p) for p in (PROJECT/"newspaper_reconstruction_v16.py",PROJECT/"newspaper_reconstruction_support.py",Path(__file__))}}
    lock_path=out/"outputs-lock.json"
    if lock_path.exists():
        old=read(lock_path)
        if old["config"]!=cfg:raise ValueError("existing reconstruction uses different exact inputs/configuration; select a new output directory")
        verify_run(out,old);print("Previously completed:",out,flush=True);return
    config_path=out/"config.json"
    if config_path.exists() and read(config_path)!=cfg:raise ValueError("partial run input/config changed; choose another output directory")
    atomic(config_path,cfg)
    if isinstance(semantic,V16Ollama):
        p=semantic.preflight();atomic(out/"model-preflight.json",p)
        if not p["passed"]:raise ValueError("local structure reviewer preflight failed")
    report={"version":VERSION,"status":"partial_pending_reference" if skipped else "pending_reference",
            "accuracy_measured":False,"target":{"complete_story_precision":.75,"complete_story_recall":.75},
            "skipped_inputs":skipped,"issues":{}}
    files={}
    for info in infos:
        key=info["issue_key"]
        actual,before,maps,raw,blocked,prior=prepare(info["input"])
        if actual!=info:raise ValueError("source changed during run")
        dest=out/info["output_directory"];checkpoint=dest/"edition-checkpoint.json"
        if checkpoint.exists():
            cp=read(checkpoint)
            if cp["config"]!=cfg or cp["issue_key"]!=key:raise ValueError("checkpoint identity differs")
            for detail in cp["files"].values():path_from_record(detail,out)
            files[key]=cp["files"];report["issues"][key]=cp["summary"]
            print(info["publisher"],info["edition"],"reused checkpoint",flush=True);continue
        if isinstance(semantic,V16Ollama):semantic.calls=0
        start=len(getattr(semantic,"events",[]))
        print(info["issue_date"],info["publisher"],info["edition"],len(before["articles"]),"articles; source-preserving reconstruction",flush=True)
        new=reconstruct(before,maps,raw,semantic,blocked)
        if isinstance(semantic,V16Ollama):semantic.verify_model_digest()
        audit=new["diagnostics"]["v16_reconstruction"]
        audit["semantic_events"]=getattr(semantic,"events",[])[start:]
        new["issue"]["v16_provenance"]={"version":VERSION,"input_extraction_sha256":info["input"]["extraction"]["sha256"],
              "source_maps":info["source_maps"],"validation_only":True}
        new["issue"]["publication_status"]="validation_only"
        ep=dest/"extraction-v16.json";ap=dest/"reconstruction-audit.json"
        atomic(ep,new);atomic(ap,audit)
        files[key]={"extraction":file_record(ep),"audit":file_record(ap)}
        summary={**{k:info[k] for k in ("publisher","kind","edition","issue_date","source_pages","output_directory")},
                 "input_summary":before["summary"],"v16":new["summary"],"reordered_articles":audit["reordered_articles"],
                 "merged_continuations":audit["merged_continuations"],"reading_order_reasons":audit["reading_order_reasons"],
                 "continuity_reasons":audit["continuity_reasons"],
                 "section_failure_reasons":audit["section_failure_reasons"],
                 "semantic_order_sections_requested":audit["semantic_order_sections_requested"],
                 "semantic_continuation_sections_requested":audit["semantic_continuation_sections_requested"],
                 "prior_order_reasons":dict(Counter(r.get("reason","unknown") for r in prior.get("reading_order",[]))),
                 "model_events":dict(Counter(r.get("status") for r in audit["semantic_events"]))}
        report["issues"][key]=summary
        atomic(checkpoint,{"config":cfg,"issue_key":key,"files":files[key],"summary":summary})
        # Keep progress inspectable if a later issue is interrupted.
        atomic(out/"run-progress.json",{"completed_issues":len(report["issues"]),"eligible_issues":len(infos),"issues":report["issues"]})
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    report["processed_issues"]=len(files);report["skipped_issue_inputs"]=len(skipped)
    atomic(out/"run-report.json",report);atomic(lock_path,{"config":cfg,"outputs":files,"run_report_sha256":fingerprint(out/"run-report.json")})
    print("Reconstruction completed:",len(files),"issues; independent accuracy pending.",flush=True)

def score(root,out,refs):
    from benchmark_layout import scores,source_records
    lock=read(out/"outputs-lock.json");verify_run(out,lock)
    if lock["config"]["input_root"]!=str(root):raise ValueError("score input differs from completed run")
    references=[]
    for p in sorted(refs.rglob("*.json")):
        try:r=read(p)
        except (ValueError,OSError):continue
        if "pdf_sha256" in r and "edition" in r and isinstance(r.get("pages"),list):references.append((p,r))
    details={};hashes={}
    for info in lock["config"]["issues"]:
        key=info["issue_key"]
        candidates=[(p,r) for p,r in references if r.get("pdf_sha256")==info["pdf"]["sha256"] and r.get("edition")==info["edition"]
                    and r.get("publisher",info["publisher"])==info["publisher"] and r.get("issue_date",info["issue_date"])==info["issue_date"]]
        if len(candidates)!=1:raise ValueError("need one independently reviewed exact-PDF reference for "+info["publisher"]+" / "+info["edition"]+" / "+info["issue_date"])
        p,r=candidates[0];hashes[key]=fingerprint(p)
        expected_pages=info["input"].get("evaluation_pages")
        actual_pages=[x["page"] for x in r["pages"]]
        if not actual_pages or len(actual_pages)!=len(set(actual_pages)) or any(type(pn) is not int or not 1<=pn<=info["source_pages"] for pn in actual_pages):
            raise ValueError("invalid reference page sample")
        if expected_pages and sorted(actual_pages)!=sorted(expected_pages):raise ValueError("reference sample differs from preselected pages")
        if not all(x.get("articles") and all(a.get("reviewed_transcript") is True for a in x["articles"]) for x in r["pages"]):
            raise ValueError("reference transcripts must be independently reviewed")
        old=read(path_from_record(info["input"]["extraction"],root))
        new=read(path_from_record(lock["outputs"][key]["extraction"],out))
        details[key]={name:scores(r,source_records("extraction",d,info["pdf"]["sha256"]),.15) for name,d in (("baseline",old),("v16",new))}
    if (out/"reference-lock.json").exists() and read(out/"reference-lock.json")!=hashes:raise ValueError("references changed after earlier score")
    atomic(out/"reference-lock.json",hashes)
    stages={}
    for stage in ("baseline","v16"):
        t={k:sum(x[stage][k] for x in details.values()) for k in ("reference_articles","predicted_articles","matched_articles","complete_articles")}
        t["complete_story_precision"]=t["complete_articles"]/t["predicted_articles"] if t["predicted_articles"] else None
        t["complete_story_recall"]=t["complete_articles"]/t["reference_articles"] if t["reference_articles"] else None
        stages[stage]=t
    passed=all(stages["v16"][k] is not None and stages["v16"][k]>=.75 for k in ("complete_story_precision","complete_story_recall"))
    atomic(out/"v16-score.json",{"status":"scored","accuracy_measured":True,"reference_hashes":hashes,"stages":stages,"issues":details,
          "v16_75_gate_passed_on_supplied_reference":passed,"note":"Only the supplied reviewed reference sample is measured; new holdouts must confirm cross-publisher accuracy."})
    print(json.dumps({"stages":stages,"v16_75_gate_passed_on_supplied_reference":passed},indent=2))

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
    semantic=V16Ollama(a.model,a.ollama_port,a.model_timeout,a.max_model_calls) if a.semantic=="ollama" else EvidenceOnly()
    run(root,out,semantic)

if __name__=="__main__":main()
