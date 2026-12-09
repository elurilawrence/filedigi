"""Andhra V13 development pilot: source-pointer linking, native recovery, OCR retry and validator audit."""
from __future__ import annotations
from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from collections import OrderedDict
import sys
import subprocess

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
import pymupdf
import pypdfium2 as pdfium

from andhra_glyph_v12 import collect_page,refine_all,separate_display_headings,structured_mapping_records
from andhra_hybrid_v11 import gate_native_ownership
from andhra_outline_v13 import replay_verified_v12,collect_outline,apply_retry_evidence
from andhra_recovery_v13 import (discover_links,build_link_candidates,discover_missing_stories,
                                 refresh_recovery,proposal_records,standalone_records)
from andhra_validation_v13 import reconcile_retry,assemble_recovery
from benchmark_layout import fingerprint,read_json,write_json,scores,source_records
from run_andhra_hybrid_v11 import MODEL_SHA256,primary_data,render_page,copy_assets
from run_andhra_glyph_v12 import combine,print_score
from two_edition_gate import validated_reference


class PageImages:
    def __init__(self,raster,mapping):
        self.raster=raster
        self.pages={p["number"]:p for p in mapping["pages"]}
        self.dpi=mapping["settings"]["parameters"].get("dpi",220)
        self.cache=OrderedDict()
    def __getitem__(self,number):
        if number not in self.cache:
            im=render_page(self.raster,number,self.dpi)
            if list(im.size)!=self.pages[number]["size"]:
                raise ValueError(f"Page {number} rendered geometry differs from baseline")
            self.cache[number]=im
            if len(self.cache)>3:self.cache.popitem(last=False)
        self.cache.move_to_end(number)
        return self.cache[number]


def load(kind,args):
    folder=args.v12_root/kind
    mpath=folder/"mapping.json";fpath=folder/"extraction-v12.json"
    mapping=read_json(mpath);final=read_json(fpath);issue=final["issue"]
    if issue["publisher"]!="andhra-prabha" or issue["kind"]!=kind or issue["issue_date"]!=args.date.isoformat():
        raise ValueError(f"{kind}: mismatched V12 issue")
    if not issue["complete"] or issue["mapped_pages"]!=issue["source_pages"]:
        raise ValueError(f"{kind}: baseline incomplete")
    if mapping["settings"].get("glyph_layout_version")!=12:
        raise ValueError(f"{kind}: expected V12 mapping")
    if fingerprint(mpath)!=issue["mapping_sha256"]:
        raise ValueError(f"{kind}: baseline mapping and final extraction hash differ")
    pdf=Path(issue["source_pdf"])
    if args.pdf_dir:pdf=args.pdf_dir/pdf.name
    ref=validated_reference(args.reference_dir/f"{kind}.json",issue)
    digest=fingerprint(pdf)
    if not digest==issue["pdf_sha256"]==mapping["settings"]["pdf_sha256"]==ref["pdf_sha256"]:
        raise ValueError(f"{kind}: source PDF hash differs")
    pages={p["number"] for p in mapping["pages"] if p.get("hybrid_v11",{}).get("status")=="hybrid_candidate"}
    if pages!={p["page"] for p in ref["pages"] if p["page"]!=1}:
        raise ValueError(f"{kind}: use the exact existing V12 development scope")
    return {"kind":kind,"folder":folder,"mapping":mapping,"mapping_path":mpath,"final":final,
            "final_path":fpath,"pdf":pdf,"digest":digest,"reference":ref,"sample":pages}


def prepare(item,primary,best):
    baseline=item["mapping"]
    retry=deepcopy(baseline)
    retry["settings"]["parameters"]["andhra_outline_v13"]=1
    retry["settings"]["outline_layout_version"]=13
    retry["source_pdf"]=str(item["pdf"].resolve())
    recover=None;new_evidence=[];changed=set();retry_diag={}
    with pymupdf.open(item["pdf"]) as doc,pdfium.PdfDocument(item["pdf"]) as raster:
        if len(doc)!=item["final"]["issue"]["source_pages"] or any(p.rotation for p in doc):
            raise ValueError("Source page count or rotation differs")
        images=PageImages(raster,baseline)
        links,diagnostics,targets=discover_links(doc,{p["number"]:p for p in baseline["pages"]},
                                                images,primary,best)
        print(f"{item['kind']}: {len(links)} qualified front links from {len(diagnostics['visible_markers'])} visible pointers",flush=True)
        recover=build_link_candidates(doc,baseline,images,links,targets,primary,best)
        recover["source_pdf"]=str(item["pdf"].resolve())
        discover_missing_stories(doc,recover,baseline,images,item["sample"],primary,best)
        refresh_recovery(recover)
        for page in recover["pages"]:
            n=page["number"]
            if page["articles"]:
                ev=collect_page(doc[n-1],page,item["kind"],images[n],primary,best)
                new_evidence.extend(ev)
                print(f"{item['kind']} recovery page {n}: {len(ev)} source-aligned regions",flush=True)
        for page in retry["pages"]:
            n=page["number"]
            if n not in item["sample"]:continue
            ev,failed=replay_verified_v12(doc[n-1],page,item["kind"],images[n],primary,best)
            outline=collect_outline(doc[n-1],ev,primary,best)
            counts=apply_retry_evidence(ev,outline)
            retry_diag[str(n)]={"verified_regions":len(ev),"replay_failed_regions":failed,**counts}
            for e in ev:
                if e.changes and e.region.get("article_id"):changed.add(e.region["article_id"])
            by={r["id"]:r for r in page["regions"]}
            for a in page["articles"]:
                if a["id"] in changed:a["text"]="\n\n".join(by[r]["text"] for r in a["block_ids"])
            print(f"{item['kind']} OCR page {n}: {counts}, replay skipped {len(failed)}",flush=True)
    return {"item":item,"retry":retry,"recovery":recover,"evidence":new_evidence,"changed":changed,
            "link_diagnostics":diagnostics,"retry_diagnostics":retry_diag}


def scope_report(mapping, raw, path, *, isolated=False):
    """Validate source identity independently of intentional recovery page coverage.

    A recovery mapping is a candidate-only pilot, not an all-article issue.
    Production still must validate its exact bytes, PDF, full page inventory,
    and only candidate IDs from this mapping. Never rewrite issue.complete.
    """
    issue=raw["issue"];expected_hash=fingerprint(path)
    expected_pdf=mapping["settings"]["pdf_sha256"]
    if issue.get("mapping_sha256")!=expected_hash:
        raise ValueError(f"Validator mapping SHA-256 mismatch: expected {expected_hash}, got {issue.get('mapping_sha256')}")
    if issue.get("pdf_sha256")!=expected_pdf:
        raise ValueError(f"Validator PDF SHA-256 mismatch: expected {expected_pdf}, got {issue.get('pdf_sha256')}")
    source_pages=mapping["summary"]["source_pages"]
    numbers=sorted(p["number"] for p in mapping["pages"])
    if (numbers!=list(range(1,source_pages+1))
            or issue.get("source_pages")!=source_pages or issue.get("mapped_pages")!=source_pages):
        raise ValueError(f"Validator page inventory mismatch: mapping {numbers}, expected {source_pages}; "
                         f"reported {issue.get('mapped_pages')}/{issue.get('source_pages')}")
    expected_issue=mapping["settings"]["issue"]
    for field in ("publisher","kind","edition","issue_date"):
        if expected_issue.get(field)!=issue.get(field):
            raise ValueError(f"Validator issue identity mismatch ({field}): "
                             f"expected {expected_issue.get(field)!r}, got {issue.get(field)!r}")
    excluded=[p["number"] for p in mapping["pages"] if not p["regions"] and not p["articles"]]
    if isolated:
        if (mapping["settings"].get("recovery_layout_version")!=13
                or mapping["settings"]["parameters"].get("andhra_recovery_v13")!=1
                or "v13_links" not in mapping):
            raise ValueError("Incomplete-report exception requires an isolated V13 recovery mapping")
        candidates={a["id"]:p["number"] for p in mapping["pages"] for a in p["articles"]}
        total=sum(len(p["articles"]) for p in mapping["pages"])
        if len(candidates)!=total:
            raise ValueError("Duplicate recovery candidate IDs")
        seen=set()
        for a in raw["articles"]:
            cid=a.get("candidate_id")
            if cid not in candidates or cid in seen or a.get("pages")!=[candidates[cid]]:
                raise ValueError(f"Validator returned unexpected, duplicate, or wrong-page recovery candidate: {cid}")
            seen.add(cid)
    complete=issue.get("complete")
    if complete is not True:
        if not (isolated and complete is False and excluded):
            raise ValueError(f"Validator issue is incomplete (complete={complete!r}, "
                             f"intentionally empty pages={excluded}, isolated={isolated})")
    return {"scope":"isolated_recovery_candidates" if isolated else "full_issue",
            "validator_complete":complete,"intentionally_empty_pages":excluded if isolated else [],
            "source_pages":source_pages,"mapped_pages":issue["mapped_pages"],
            "exact_mapping_and_pdf_verified":True}


def verified_extract(mapping,path,output,args,assembly=False):
    raw_path=output/"extraction.json"
    raw=None;scope=None
    if getattr(args,"resume",False) and raw_path.is_file():
        try:
            cached=read_json(raw_path)
            scope=scope_report(mapping,cached,path,isolated=not assembly)
            raw=cached
            print(f"Reusing exact verified validator report: {raw_path}",flush=True)
        except (OSError,ValueError,KeyError,TypeError) as error:
            print(f"Cached validator report cannot be reused: {error}; revalidating saved mapping.",flush=True)
    if raw is None:
        subprocess.run([sys.executable,str(PROJECT/"newspaper-extraction/extract_articles.py"),str(path),
                        "--output",str(raw_path)],check=True)
        raw=read_json(raw_path)
        scope=scope_report(mapping,raw,path,isolated=not assembly)
    if not assembly:
        # Keep the raw report intact; make the scope exception visible in audit.
        raw=deepcopy(raw)
        raw.setdefault("diagnostics",{})["v13_scope_validation"]=scope
        if scope["validator_complete"] is False:
            print(f"Scoped recovery accepted for fragment validation only: deliberately empty pages "
                  f"{scope['intentionally_empty_pages']}; full-issue complete=False preserved",flush=True)
        return raw
    checked=output/"validated-ownership.json"
    write_json(checked,gate_native_ownership(mapping,raw))
    assembled=output/"extraction-before-display-cleanup.json"
    subprocess.run([sys.executable,str(PROJECT/"newspaper-extraction/extract_andhra_v9.py"),
                    "--validated",str(checked),"--mapping",str(path),"--output",str(assembled)],check=True)
    return separate_display_headings(mapping,read_json(assembled),args.sample)


def prepared_paths(item,args):
    dest=args.output/item["kind"]
    return dest/"ocr-retry"/"mapping.json",dest/"recovery"/"mapping.json",dest/"preparation-checkpoint.json"


def write_if_changed(path,value):
    # Preserve byte-identical pre-existing mappings; raw validator hashes depend on these.
    if path.is_file() and read_json(path)==value:return
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    write_json(temp,value)
    temp.replace(path)


def save_prepared(prepared,args):
    item=prepared["item"];retry,recovery=prepared["retry"],prepared["recovery"]
    retry_path,recovery_path,checkpoint=prepared_paths(item,args)
    if not prepared.get("resumed"):
        refresh_recovery(recovery)
        proposal_records(recovery)
        write_if_changed(retry_path,retry);write_if_changed(recovery_path,recovery)
    write_if_changed(checkpoint,{
        "version":"13.1","pdf_sha256":item["digest"],
        "v12_mapping_sha256":fingerprint(item["mapping_path"]),
        "v12_extraction_sha256":fingerprint(item["final_path"]),
        "retry_mapping_sha256":fingerprint(retry_path),
        "recovery_mapping_sha256":fingerprint(recovery_path),
        "changed":sorted(prepared["changed"]),
        "link_diagnostics":prepared["link_diagnostics"],
        "retry_diagnostics":prepared["retry_diagnostics"],
        "resumed":prepared.get("resumed",False)})
    print(f"{item['kind']}: preparation checkpoint saved",flush=True)


def resume_prepared(item,args):
    """Reuse V13.0/13.1 maps only when same PDF, baseline layout and scope are proven."""
    retry_path,recovery_path,checkpoint=prepared_paths(item,args)
    if not retry_path.is_file() or not recovery_path.is_file():
        return None
    retry=read_json(retry_path);recovery=read_json(recovery_path);baseline=item["mapping"]
    geometry=lambda m:[(p["number"],p["size"]) for p in m["pages"]]
    for label,m in (("retry",retry),("recovery",recovery)):
        if (m["settings"]["pdf_sha256"]!=item["digest"] or
                m["settings"]["issue"]!=baseline["settings"]["issue"] or
                m["settings"].get("glyph_v11_mapping_sha256")!=baseline["settings"].get("glyph_v11_mapping_sha256") or
                geometry(m)!=geometry(baseline) or
                Path(m["source_pdf"]).resolve()!=item["pdf"].resolve()):
            raise ValueError(f"{item['kind']}: cached {label} is from a different baseline; use a new output directory")
    if (retry["settings"].get("outline_layout_version")!=13 or
            recovery["settings"].get("recovery_layout_version")!=13 or
            recovery["settings"]["parameters"].get("andhra_recovery_v13")!=1):
        raise ValueError(f"{item['kind']}: cached mapping version is not V13")
    changed=set()
    # V13 changes text only in the baseline mapping. Recheck all geometry,
    # ownership and provenance against V12 before reusing a legacy checkpoint.
    for old,new in zip(baseline["pages"],retry["pages"]):
        if [a["id"] for a in old["articles"]]!=[a["id"] for a in new["articles"]]:
            raise ValueError("Cached OCR retry changed article IDs")
        if len(old["regions"])!=len(new["regions"]):
            raise ValueError("Cached OCR retry changed region count")
        for a,b in zip(old["regions"],new["regions"]):
            if a==b:continue
            annotation=b.get("v13_outline",{})
            if (new["number"] not in item["sample"] or not annotation.get("changes")
                    or annotation.get("original_text")!=a.get("text")
                    or {k:v for k,v in a.items() if k!="text"}!=
                       {k:v for k,v in b.items() if k not in {"text","v13_outline"}}):
                raise ValueError(f"Cached OCR retry has unsupported changes to {a.get('id')}")
            if b.get("article_id"):changed.add(b["article_id"])
        for a,b in zip(old["articles"],new["articles"]):
            if a==b:continue
            if (a["id"] not in changed or {k:v for k,v in a.items() if k!="text"}!=
                    {k:v for k,v in b.items() if k!="text"}):
                raise ValueError(f"Cached OCR retry changed article structure {a['id']}")
    if checkpoint.is_file():
        meta=read_json(checkpoint)
        expected={"pdf_sha256":item["digest"],"v12_mapping_sha256":fingerprint(item["mapping_path"]),
                  "v12_extraction_sha256":fingerprint(item["final_path"]),
                  "retry_mapping_sha256":fingerprint(retry_path),
                  "recovery_mapping_sha256":fingerprint(recovery_path)}
        if any(meta.get(k)!=v for k,v in expected.items()) or set(meta["changed"])!=changed:
            raise ValueError(f"{item['kind']}: preparation checkpoint fingerprint mismatch")
        link_diag=meta["link_diagnostics"];retry_diag=meta["retry_diagnostics"]
    else:
        # The original V13 wrote both maps before validation, but did not
        # checkpoint counters. Use only information that actually survived.
        link_diag={"checkpoint_reconstructed":True,
                   "qualified_links":len(recovery["v13_links"]),
                   "visible_marker_details_available":False}
        retry_diag={"checkpoint_reconstructed":True,
                    "changed_candidate_ids":sorted(changed),
                    "note":"Original OCR counters were not saved by V13.0"}
    print(f"{item['kind']}: resuming saved recovery and OCR-retry maps; no repeat OCR",flush=True)
    return {"item":item,"retry":retry,"recovery":recovery,"evidence":[],"changed":changed,
            "link_diagnostics":link_diag,"retry_diagnostics":retry_diag,"resumed":True}

def finish(prepared,args):
    item=prepared["item"];kind=item["kind"];dest=args.output/kind
    retry,recovery=prepared["retry"],prepared["recovery"]
    proposals=proposal_records(deepcopy(recovery))
    standalone=standalone_records(recovery)
    retry_path,recovery_path,_=prepared_paths(item,args)
    base_records=source_records("extraction",item["final"],item["digest"])
    records={"v12_final":base_records,"v12_structured_mapping":structured_mapping_records(item["mapping"]),
             "v13_retry_mapping":structured_mapping_records(retry),
             "v13_recovery_candidates":proposals+standalone}
    if args.validate:
        manifest={"baseline_mapping":str(item["mapping_path"].resolve()),"baseline_mapping_sha256":fingerprint(item["mapping_path"]),
                  "ocr_retry_mapping":str(retry_path.resolve()),"ocr_retry_mapping_sha256":fingerprint(retry_path),
                  "recovery_mapping":str(recovery_path.resolve()),"recovery_mapping_sha256":fingerprint(recovery_path)}
        report=item["final"]
        recovery_scope=None
        if prepared["changed"]:
            copy_assets(retry,item["folder"],retry_path.parent,item["pdf"],retry["settings"]["parameters"].get("dpi",220))
            args.sample=item["sample"]
            rerun=verified_extract(retry,retry_path,retry_path.parent,args,assembly=True)
            report=reconcile_retry(report,rerun,prepared["changed"])
            for a in report["articles"]:
                if any(row["candidate_id"]==a["candidate_id"] and row["status"] in {"retry_accepted","newly_validated"}
                       for row in report["diagnostics"]["v13_ocr_validation"]):
                    a["v13_ocr_retry_provenance"]=manifest
            write_json(dest/"ocr-retry"/"extraction-v13-retry.json",report)
        records["v13_retry_final"]=source_records("extraction",report,item["digest"])
        if recovery["v13_links"] or recovery.get("v13_standalone"):
            verified=verified_extract(recovery,recovery_path,recovery_path.parent,args)
            recovery_scope=verified["diagnostics"]["v13_scope_validation"]
            report=assemble_recovery(report,recovery,verified,manifest)
            report["diagnostics"]["v13_scope_validation"]=recovery_scope
        else:
            report=deepcopy(report)
            report["issue"]["v13_validation_only"]=True
            report["issue"]["v13_provenance_manifest"]=manifest
            report.setdefault("diagnostics",{})["v13_recovery_validation"]=[]
        write_json(dest/"extraction-v13.json",report)
        records["v13_final"]=source_records("extraction",report,item["digest"])
        write_json(dest/"validator-audit.json",{
            "baseline_articles_ready":item["final"]["summary"]["articles_ready"],
            "v13_articles_ready":report["summary"]["articles_ready"],
            "ocr_validation":report["diagnostics"].get("v13_ocr_validation",[]),
            "recovery_validation":report["diagnostics"].get("v13_recovery_validation",[]),
            "ambiguous_native_ownership":recovery["v13_recovery_review"],
            "recovery_scope_validation":recovery_scope})
    ref=item["reference"]
    dev={**ref,"pages":[p for p in ref["pages"] if p["page"] in item["sample"]]}
    front={**ref,"pages":[p for p in ref["pages"] if p["page"]==1]}
    # Keep separate denominators and stages. Proposals alone are never final metrics.
    final_stages={s:r for s,r in records.items() if s.endswith("_final")}
    full={s:scores(ref,r,.15) for s,r in final_stages.items()}
    sample={s:scores(dev,r,.15) for s,r in records.items() if s!="v13_recovery_candidates"}
    fronts={s:scores(front,r,.15) for s,r in {**final_stages,"v13_front_candidates":proposals}.items()}
    write_json(dest/"candidate-score.json",{"non_front_development":sample,"front_page":fronts,
        "all_reviewed_pages":full,"link_diagnostics":prepared["link_diagnostics"],
        "ocr_retry_diagnostics":prepared["retry_diagnostics"],"standalone_proposals":recovery.get("v13_standalone",[]),
        "ambiguous_recovery":recovery["v13_recovery_review"]})
    for s,r in fronts.items():print_score(f"{kind} front {s}",r)
    return sample,fronts,full


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--date",type=date.fromisoformat,required=True)
    p.add_argument("--v12-root",type=Path);p.add_argument("--reference-dir",type=Path)
    p.add_argument("--pdf-dir",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--primary-tessdata",type=Path)
    p.add_argument("--best-tel",type=Path,default=PROJECT/"models/andhra-tessdata-best/tel.traineddata")
    p.add_argument("--validate",action="store_true")
    p.add_argument("--resume",action="store_true",help="Reuse verified saved mappings and validator reports")
    args=p.parse_args();base=PROJECT/"validation"/args.date.isoformat()
    args.v12_root=args.v12_root or base/"andhra-glyph-v12"
    args.reference_dir=args.reference_dir or base/"andhra-holdout/references"
    args.output=args.output or base/"andhra-recovery-v13"
    for source in (args.v12_root,args.reference_dir):
        if args.output.resolve()==source.resolve() or args.output.resolve() in source.resolve().parents or source.resolve() in args.output.resolve().parents:
            p.error("V13 output must be separate from V12 and the reference files")
    if args.validate and not all((PROJECT/"newspaper-extraction"/n).is_file() for n in ("extract_articles.py","extract_andhra_v9.py")):
        p.error("The installed production extractor and V9 assembler are required for --validate")
    if fingerprint(args.best_tel)!=MODEL_SHA256:raise ValueError("Unexpected best Telugu model hash")
    primary=primary_data(args.primary_tessdata)
    items=[load(kind,args) for kind in ("main","district")]
    with TemporaryDirectory(prefix="andhra-v13-tessdata-") as folder:
        best=Path(folder)
        (best/"tel.traineddata").symlink_to(args.best_tel.resolve())
        (best/"eng.traineddata").symlink_to((primary/"eng.traineddata").resolve())
        prepared=[]
        for item in items:
            cached=resume_prepared(item,args) if args.resume else None
            prepared.append(cached if cached is not None else prepare(item,primary,best))
        fresh=[e for item in prepared for e in item["evidence"]]
        corrections=refine_all(fresh) if fresh else {}
        # Commit BOTH edition maps before either validator can abort. On resume,
        # the regenerated edition is refined only from its own new evidence.
        for prep in prepared:save_prepared(prep,args)
    results={group:{} for group in ("non_front_development","front_page","all_reviewed_pages")}
    for prep in prepared:
        vals=finish(prep,args)
        for group,value in zip(results,vals):results[group][prep["item"]["kind"]]=value
    totals={group:combine(values) for group,values in results.items()}
    write_json(args.output/"candidate-score.json",{
        "production_validation_run":args.validate,"stages":totals,"editions":results,
        "new_fragment_ocr_corrections":corrections,
        "resumed_editions":[prep["item"]["kind"] for prep in prepared if prep.get("resumed")],
        "refinement_scope":"newly_prepared_editions_only" if any(prep.get("resumed") for prep in prepared) else "both_editions",
        "scope":"same_six_reviewed_development_pages; not independent holdout",
        "validation_only":True})
    for group,values in totals.items():
        print("\n"+group,flush=True)
        for stage,value in values.items():print_score(stage,value)
    print(args.output/"candidate-score.json")

if __name__=="__main__":
    try:main()
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as e:
        raise SystemExit(f"andhra recovery v13: {e}") from e
