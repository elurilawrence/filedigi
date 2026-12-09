"""Run Andhra Prabha V9–V13.1 on a new, unlabelled issue.

The inference path never loads reference article text. The front/middle/last
evaluation pages are chosen from the actual PDF page count. Full issue
extraction is retained; expensive native refinements cover those interior
pages by default, or all non-front pages with --scope all.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import date
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))

import pymupdf
import pypdfium2 as pdfium

from andhra_native_v10 import VERSION as NATIVE_VERSION,page_mapping
from andhra_hybrid_v11 import refine_native,merge_page,gate_native_ownership
from andhra_glyph_v12 import collect_page,refine_all,refresh_article_text,separate_display_headings
from andhra_validation_v13 import reconcile_retry,assemble_recovery
from andhra_recovery_v13 import create_recovery_mapping
from benchmark_layout import fingerprint,read_json,write_json,scores,source_records
from run_andhra_hybrid_v11 import MODEL_SHA256,primary_data,render_page,copy_assets,locate_mapping
from run_andhra_glyph_v12 import combine,print_score
from run_andhra_recovery_v13 import (scope_report,verified_extract,prepare,save_prepared,
                                       resume_prepared,prepared_paths,write_if_changed)
from two_edition_gate import validated_reference

EDITIONS={"main":("Ananthapuram Main","main-ananthapuram-main.pdf"),
          "district":("Guntur","district-guntur.pdf")}
LAST_TUNING_DATE=date(2026,12,2)
# Source fingerprints of the actual development PDFs, not article/reference text.
DEVELOPMENT_PDF_HASHES={
    "51c05582ce9bd12f9a49300f76f00086427ba88ef4ac4188d68612d574d5953a",
    "99e62121554d6bf64e724fb1374c1a61f567bc1cee51eb6fc72f288b69e883d7"
}



def sample_pages(count):
    if count<3:raise ValueError("Expected at least three newspaper pages")
    return sorted({1,(count+1)//2,count})


def refinement_pages(count,scope):
    return list(range(2,count+1)) if scope=="all" else sample_pages(count)[1:]


def run_python(script,*args,env=None):
    subprocess.run([sys.executable,str(PROJECT/"newspaper-extraction"/script),*[str(x) for x in args]],
                   cwd=PROJECT,check=True,env=env)


def verify_issue(report,kind,day):
    issue=report["issue"]
    if (issue["publisher"],issue["kind"],issue["edition"],issue["issue_date"])!=(
            "andhra-prabha",kind,EDITIONS[kind][0],day.isoformat()):
        raise ValueError(f"{kind}: wrong publisher, edition or date in extraction")
    if issue["complete"] is not True or issue["source_pages"]!=issue["mapped_pages"]:
        raise ValueError(f"{kind}: incomplete full-issue extraction")
    return issue


def baseline(kind,args):
    dest=args.output/"v9"/kind
    raw_path=dest/"extraction.json";final_path=dest/"extraction-v9.json"
    if not raw_path.is_file():
        command=["--date",args.date.isoformat(),"--publisher","andhra-prabha","--kind",kind,
                 "--edition",EDITIONS[kind][0],"--output",dest,"--overlays"]
        if args.pdf_dir:
            pdf=args.pdf_dir/EDITIONS[kind][1]
            if not pdf.is_file():raise ValueError(f"Missing requested fresh PDF: {pdf}")
            command.extend(["--pdf",pdf])
        print(f"Downloading/mapping fresh {EDITIONS[kind][0]} for {args.date}",flush=True)
        run_python("validate_edition.py",*command,env={**os.environ,"ARTICLE_ANDHRA_STORY_V9":"1"})
    raw=read_json(raw_path);issue=verify_issue(raw,kind,args.date)
    path=locate_mapping(raw,dest);mapping=read_json(path)
    pdf=Path(issue["source_pdf"]).resolve(strict=True)
    digest=fingerprint(pdf)
    if args.pdf_dir and digest!=fingerprint(args.pdf_dir/EDITIONS[kind][1]):
        raise ValueError(f"{kind}: cached/downloaded PDF differs from explicit input")
    if digest!=issue["pdf_sha256"]:
        raise ValueError(f"{kind}: downloaded PDF bytes changed")
    scope_report(mapping,raw,path)
    if mapping["settings"].get("andhra_prabha_layout_version")!=9:
        raise ValueError("Fresh baseline must use installed Andhra V9 mapper")
    # Reject inadvertent reuse of the date used for development if it is available.
    known=PROJECT/"validation"/LAST_TUNING_DATE.isoformat()/"andhra-glyph-v12"/kind/"extraction-v12.json"
    if digest in DEVELOPMENT_PDF_HASHES or (known.is_file() and read_json(known)["issue"]["pdf_sha256"]==digest):
        raise ValueError(f"{kind}: received the previously tuned December 2 PDF, not a fresh issue")
    with pymupdf.open(pdf) as doc:
        if len(doc)!=issue["source_pages"]:raise ValueError("PDF page count mismatch")
    if not final_path.is_file():
        run_python("extract_andhra_v9.py","--validated",raw_path,"--mapping",path,"--output",final_path)
    final=read_json(final_path);verify_issue(final,kind,args.date)
    if final["issue"]["mapping_sha256"]!=fingerprint(path) or final["issue"]["pdf_sha256"]!=digest:
        raise ValueError(f"{kind}: V9 assembled report does not correspond to baseline")
    return {"kind":kind,"pdf":pdf,"digest":digest,"mapping":mapping,"mapping_path":path,
            "folder":path.parent,"final":final,"final_path":final_path,
            "evaluation_pages":sample_pages(issue["source_pages"]),
            "selected":refinement_pages(issue["source_pages"],args.scope)}


def freeze_plan(items,args,primary):
    plan={"version":"fresh-v13.1","issue_date":args.date.isoformat(),"refinement_scope":args.scope,
          "telugu_best_sha256":fingerprint(args.best_tel),
          "primary_telugu_sha256":fingerprint(primary/"tel.traineddata"),
          "english_sha256":fingerprint(primary/"eng.traineddata"),
          "editions":{i["kind"]:{"edition":EDITIONS[i["kind"]][0],"pdf":str(i["pdf"]),
              "pdf_sha256":i["digest"],"source_pages":i["final"]["issue"]["source_pages"],
              "evaluation_pages":i["evaluation_pages"],"requested_refinement_pages":i["selected"],
              "v9_mapping_sha256":fingerprint(i["mapping_path"]),"v9_final_sha256":fingerprint(i["final_path"])}
              for i in items}}
    if items[0]["digest"]==items[1]["digest"]:raise ValueError("Main and district received identical PDFs")
    path=args.output/"plan.json"
    if path.is_file() and read_json(path)!=plan:raise ValueError("Existing output belongs to different sources or scope")
    write_if_changed(path,plan)
    for kind,e in plan["editions"].items():
        p=args.output/"references"/f"{kind}.json"
        if not p.exists():
            write_if_changed(p,{"edition":e["edition"],"pdf_sha256":e["pdf_sha256"],
                                "pages":[{"page":n,"reviewed":False,"articles":[]} for n in e["evaluation_pages"]]})
        else:
            r=read_json(p)
            if r["pdf_sha256"]!=e["pdf_sha256"] or sorted(x["page"] for x in r["pages"])!=e["evaluation_pages"]:
                raise ValueError("Reference template belongs to different source or sample")
        print(f"{kind}: {e['source_pages']} pages; evaluation pages {e['evaluation_pages']}; "
              f"native refinement pages {e['requested_refinement_pages']}",flush=True)
    return plan,fingerprint(path)


def native(item,args,plan_hash):
    dest=args.output/"v10"/item["kind"];path=dest/"native-mapping.json"
    if path.is_file():
        value=read_json(path)
        if (value["settings"].get("fresh_plan_sha256")!=plan_hash
                or value["settings"]["pdf_sha256"]!=item["digest"]
                or value["settings"]["v9_mapping_sha256"]!=fingerprint(item["mapping_path"])
                or [p["number"] for p in value["pages"]]!=item["selected"]):
            raise ValueError("Stale native mapping — use a new output directory")
        return path,value
    pages=[]
    dpi=item["mapping"]["settings"]["parameters"].get("dpi",220)
    old={p["number"]:p for p in item["mapping"]["pages"]}
    protected=protected_pages(item["mapping"])
    with pymupdf.open(item["pdf"]) as doc,pdfium.PdfDocument(item["pdf"]) as raster:
        for number in item["selected"]:
            p=doc[number-1]
            if number in protected or old[number].get("story_v9",{}).get("jumps"):
                mapped={"number":number,"size":old[number]["size"],"regions":[],"articles":[],
                        "review_region_ids":[],"native_v10":{"status":"protected_continuation"}}
            elif p.rotation:
                mapped={"number":number,"size":old[number]["size"],"regions":[],"articles":[],
                        "review_region_ids":[],"native_v10":{"status":"unsupported_rotation"}}
            else:
                image=render_page(raster,number,dpi)
                if list(image.size)!=old[number]["size"]:raise ValueError("Native/visual raster geometry mismatch")
                mapped=page_mapping(p,image,number)
            pages.append(mapped)
            print(f"{item['kind']} V10 page {number}: {len(mapped['articles'])} native candidates",flush=True)
    value={"settings":{"pdf_sha256":item["digest"],"native_layout_version":NATIVE_VERSION,
        "fresh_plan_sha256":plan_hash,"v9_mapping_sha256":fingerprint(item["mapping_path"]),
        "parameters":{"dpi":dpi,"pages":item["selected"]}},"source_pdf":str(item["pdf"]),
        "summary":{"source_pages":item["final"]["issue"]["source_pages"],"pages_mapped":len(pages),
                   "candidate_articles":sum(len(p["articles"]) for p in pages)},"pages":pages}
    write_if_changed(path,value)
    return path,value


def protected_pages(mapping):
    return {p for link in mapping.get("v9_story_links",[]) if link["status"]=="confirmed"
            for p in (link["source_page"],link["target_page"])}


def stage_final(item,mapping,path,dest,name,cleanup=None):
    target=dest/f"extraction-{name}.json"
    if target.is_file():
        report=read_json(target)
        scope_report(mapping,report,path)
        return report,target
    copy_assets(mapping,item["folder"],dest,item["pdf"],mapping["settings"]["parameters"].get("dpi",220))
    rawpath=dest/"extraction.json"
    if rawpath.is_file():
        raw=read_json(rawpath);scope_report(mapping,raw,path)
    else:
        run_python("extract_articles.py",path,"--output",rawpath)
        raw=read_json(rawpath);scope_report(mapping,raw,path)
    checked=dest/"validated-ownership.json";write_if_changed(checked,gate_native_ownership(mapping,raw))
    assembled=dest/"extraction-before-display-cleanup.json"
    run_python("extract_andhra_v9.py","--validated",checked,"--mapping",path,"--output",assembled)
    report=read_json(assembled);scope_report(mapping,report,path)
    if cleanup is not None:report=separate_display_headings(mapping,report,cleanup)
    write_if_changed(target,report)
    return report,target


def hybrid(item,native_path,native_map,args,primary,best,plan_hash):
    dest=args.output/"v11"/item["kind"];path=dest/"mapping.json"
    if path.is_file():
        mapping=read_json(path)
        if (mapping["settings"].get("fresh_plan_sha256")!=plan_hash or
                mapping["settings"].get("hybrid_v10_mapping_sha256")!=fingerprint(native_path)):
            raise ValueError("Stale V11 mapping")
    else:
        mapping=deepcopy(item["mapping"])
        proposals={p["number"]:p for p in native_map["pages"]}
        accepted={a["candidate_id"] for a in item["final"]["articles"]}
        protected=protected_pages(mapping)
        dpi=mapping["settings"]["parameters"].get("dpi",220)
        with pymupdf.open(item["pdf"]) as doc,pdfium.PdfDocument(item["pdf"]) as raster:
            for index,page in enumerate(mapping["pages"]):
                n=page["number"];proposal=proposals.get(n)
                if (not proposal or not proposal["articles"] or n in protected or
                        page.get("story_v9",{}).get("jumps")):
                    if n in item["selected"]:
                        page["hybrid_v11"]={"status":proposal.get("native_v10",{}).get("status","visual_fallback") if proposal else "visual_fallback"}
                    continue
                img=render_page(raster,n,dpi)
                if list(img.size)!=page["size"] or list(img.size)!=proposal["size"] or doc[n-1].rotation:
                    raise ValueError("V11 page geometry mismatch")
                candidate=refine_native(page,proposal,doc[n-1],img,primary,best)
                mapping["pages"][index]=merge_page(page,candidate,accepted)
                print(f"{item['kind']} V11 page {n}: {mapping['pages'][index].get('hybrid_v11',{}).get('status')}",flush=True)
        mapping["settings"]["parameters"]["andhra_hybrid_v11"]=1
        mapping["settings"].update(hybrid_layout_version=11,hybrid_scope="fresh_"+args.scope,
            hybrid_v9_mapping_sha256=fingerprint(item["mapping_path"]),hybrid_v10_mapping_sha256=fingerprint(native_path),
            fresh_plan_sha256=plan_hash)
        mapping["source_pdf"]=str(item["pdf"])
        pages=mapping["pages"]
        mapping["summary"].update(pages_mapped=len(pages),regions=sum(len(p["regions"]) for p in pages),
            candidate_articles=sum(len(p["articles"]) for p in pages),
            photo_crops=sum(r["kind"]=="picture" for p in pages for r in p["regions"]),
            regions_to_review=sum(len(p["review_region_ids"]) for p in pages))
        write_if_changed(path,mapping)
    final,fpath=stage_final(item,mapping,path,dest,"v11")
    sample={p["number"] for p in mapping["pages"] if p.get("hybrid_v11",{}).get("status")=="hybrid_candidate"}
    return {**item,"folder":dest,"mapping":mapping,"mapping_path":path,"final":final,"final_path":fpath,"sample":sample}


def glyph_prepare(item,args,primary,best,plan_hash):
    path=args.output/"v12"/item["kind"]/"mapping.json"
    if path.is_file():
        m=read_json(path)
        if (m["settings"].get("fresh_plan_sha256")!=plan_hash or
                m["settings"].get("glyph_v11_mapping_sha256")!=fingerprint(item["mapping_path"])):
            raise ValueError("Stale V12 mapping")
        return item,m,[],True
    m=deepcopy(item["mapping"]);evidence=[]
    dpi=m["settings"]["parameters"].get("dpi",220)
    with pymupdf.open(item["pdf"]) as doc,pdfium.PdfDocument(item["pdf"]) as raster:
        for p in m["pages"]:
            n=p["number"]
            if n not in item["sample"]:continue
            img=render_page(raster,n,dpi)
            if list(img.size)!=p["size"]:raise ValueError("V12 page geometry mismatch")
            ev=collect_page(doc[n-1],p,item["kind"],img,primary,best)
            evidence.extend(ev)
            print(f"{item['kind']} V12 page {n}: {len(ev)} aligned regions",flush=True)
    m["settings"]["parameters"]["andhra_glyph_v12"]=1
    m["settings"].update(glyph_layout_version=12,glyph_scope="fresh_"+args.scope,
                         glyph_v11_mapping_sha256=fingerprint(item["mapping_path"]))
    return item,m,evidence,False


def save_glyph(prep,args):
    item,m,evidence,cached=prep
    path=args.output/"v12"/item["kind"]/"mapping.json"
    if not cached:
        refresh_article_text(m);write_if_changed(path,m)


def glyph_finish(prep,args):
    item,m,evidence,cached=prep
    dest=args.output/"v12"/item["kind"];path=dest/"mapping.json"
    final,fpath=stage_final(item,m,path,dest,"v12",item["sample"])
    return {**item,"folder":dest,"mapping":m,"mapping_path":path,"final":final,"final_path":fpath}


def recovery_finish(prep,args):
    """Identical V13.1 validator/reconciliation gates, without benchmark labels."""
    item=prep["item"];kind=item["kind"]
    dest=args.output/kind
    retry,recovery=prep["retry"],prep["recovery"]
    rpath,cpath,_=prepared_paths(item,args)
    manifest={"baseline_mapping":str(item["mapping_path"].resolve()),"baseline_mapping_sha256":fingerprint(item["mapping_path"]),
              "ocr_retry_mapping":str(rpath.resolve()),"ocr_retry_mapping_sha256":fingerprint(rpath),
              "recovery_mapping":str(cpath.resolve()),"recovery_mapping_sha256":fingerprint(cpath)}
    report=item["final"];scope=None
    if prep["changed"]:
        copy_assets(retry,item["folder"],rpath.parent,item["pdf"],retry["settings"]["parameters"].get("dpi",220))
        args.sample=item["sample"]
        rerun=verified_extract(retry,rpath,rpath.parent,args,assembly=True)
        report=reconcile_retry(report,rerun,prep["changed"])
        adopted={row["candidate_id"] for row in report["diagnostics"]["v13_ocr_validation"]
                 if row["status"] in {"retry_accepted","newly_validated"}}
        for a in report["articles"]:
            if a["candidate_id"] in adopted:a["v13_ocr_retry_provenance"]=manifest
        write_if_changed(dest/"ocr-retry"/"extraction-v13-retry.json",report)
    if recovery["v13_links"] or recovery.get("v13_standalone"):
        verified=verified_extract(recovery,cpath,cpath.parent,args)
        scope=verified["diagnostics"]["v13_scope_validation"]
        report=assemble_recovery(report,recovery,verified,manifest)
        report["diagnostics"]["v13_scope_validation"]=scope
    else:
        report=deepcopy(report)
        report["issue"].update(v13_validation_only=True,v13_provenance_manifest=manifest)
        report.setdefault("diagnostics",{})["v13_recovery_validation"]=[]
    final_path=dest/"extraction-v13.json";write_if_changed(final_path,report)
    audit={"baseline_articles_ready":item["final"]["summary"]["articles_ready"],
           "v13_articles_ready":report["summary"]["articles_ready"],"recovery_scope_validation":scope,
           "ocr_validation":report["diagnostics"].get("v13_ocr_validation",[]),
           "recovery_validation":report["diagnostics"].get("v13_recovery_validation",[]),
           "ambiguous_native_ownership":recovery["v13_recovery_review"],
           "link_diagnostics":prep["link_diagnostics"],"ocr_retry_diagnostics":prep["retry_diagnostics"]}
    write_if_changed(dest/"validator-audit.json",audit)
    return final_path,report,audit


def freeze_outputs(root,plan_hash,paths):
    lock={"plan_sha256":plan_hash,"outputs":{kind:{stage:{"path":str(p.resolve()),"sha256":fingerprint(p)}
           for stage,p in stages.items()} for kind,stages in paths.items()}}
    path=root/"outputs-lock.json"
    if path.is_file() and read_json(path)!=lock:raise ValueError("Frozen machine outputs changed; use a new directory")
    write_if_changed(path,lock)
    return lock


def review_bundle(root,plan):
    """Blind annotation inputs: do not include OCR predictions in this ZIP."""
    target=root/"reference-inputs.zip"
    with ZipFile(target,"w",ZIP_DEFLATED) as z:
        z.write(root/"plan.json","manifest.json")
        for kind,edition in plan["editions"].items():
            z.write(edition["pdf"],EDITIONS[kind][1])
            z.write(root/"references"/f"{kind}.json",f"references/{kind}.json")
    return target


def score_frozen(root):
    plan=read_json(root/"plan.json");lock=read_json(root/"outputs-lock.json")
    if fingerprint(root/"plan.json")!=lock["plan_sha256"]:raise ValueError("Frozen source plan changed")
    results={};references={}
    for kind,e in plan["editions"].items():
        if fingerprint(e["pdf"])!=e["pdf_sha256"]:raise ValueError("Source PDF changed")
        p=root/"references"/f"{kind}.json"
        ref=validated_reference(p,e)
        if ref["pdf_sha256"]!=e["pdf_sha256"]:raise ValueError("Reference PDF hash differs")
        references[kind]=fingerprint(p)
        row={}
        for stage,desc in lock["outputs"][kind].items():
            if fingerprint(desc["path"])!=desc["sha256"]:raise ValueError("Frozen extraction report changed")
            report=read_json(desc["path"])
            row[stage]=scores(ref,source_records("extraction",report,e["pdf_sha256"]),.15)
        results[kind]=row
    ref_lock=root/"reference-lock.json"
    if ref_lock.is_file() and read_json(ref_lock)!=references:raise ValueError("Locked references changed")
    write_if_changed(ref_lock,references)
    combined=combine(results)
    def passed(row):
        return all(row[x] is not None and row[x]>=.65 for x in ("complete_story_precision","complete_story_recall"))
    score={"status":"scored","scope":"fresh_date_preselected_whole_pages","stages":combined,
           "editions":results,"reference_hashes":references,
           "v13_combined_pass":passed(combined["v13"]),
           "v13_each_edition_pass":all(passed(v["v13"]) for v in results.values())}
    write_if_changed(root/"fresh-score.json",score)
    for stage,result in combined.items():print_score(stage,result)
    print(root/"fresh-score.json",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",type=date.fromisoformat,required=True)
    p.add_argument("--scope",choices=("sample","all"),default="sample")
    p.add_argument("--pdf-dir",type=Path,help="Optional exact main/district archived PDFs")
    p.add_argument("--output",type=Path);p.add_argument("--primary-tessdata",type=Path)
    p.add_argument("--best-tel",type=Path,default=PROJECT/"models/andhra-tessdata-best/tel.traineddata")
    p.add_argument("--score",action="store_true",help="Score frozen outputs only, after independent annotation")
    args=p.parse_args()
    if args.date<=LAST_TUNING_DATE:p.error("Choose a fresh issue after 2026-12-02")
    args.output=(args.output or PROJECT/"validation"/args.date.isoformat()/"andhra-fresh-v13").resolve()
    root=args.output
    if args.score:
        if read_json(root/"plan.json")["issue_date"]!=args.date.isoformat():raise ValueError("Fresh score date mismatch")
        score_frozen(root);return
    if (root/"outputs-lock.json").is_file():
        plan=read_json(root/"plan.json");lock=read_json(root/"outputs-lock.json")
        if plan["issue_date"]!=args.date.isoformat() or plan["refinement_scope"]!=args.scope or fingerprint(root/"plan.json")!=lock["plan_sha256"]:
            raise ValueError("Existing fresh run differs; use a new output directory")
        for kind,e in plan["editions"].items():
            if fingerprint(e["pdf"])!=e["pdf_sha256"]:raise ValueError("Frozen PDF changed")
            if args.pdf_dir and fingerprint(args.pdf_dir/EDITIONS[kind][1])!=e["pdf_sha256"]:
                raise ValueError("Explicit PDF differs from frozen source")
        for stages in lock["outputs"].values():
            for d in stages.values():
                if fingerprint(d["path"])!=d["sha256"]:raise ValueError("Frozen extraction changed")
        print("Fresh run already completed and locked:",root/"run-report.json",flush=True);return
    for script in ("validate_edition.py","extract_articles.py","extract_andhra_v9.py"):
        if not (PROJECT/"newspaper-extraction"/script).is_file():raise ValueError(f"Missing installed {script}")
    if fingerprint(args.best_tel)!=MODEL_SHA256:raise ValueError("Unexpected installed best Telugu model")
    primary=primary_data(args.primary_tessdata)
    args.resume=True
    items=[baseline(kind,args) for kind in EDITIONS]
    plan,plan_hash=freeze_plan(items,args,primary)
    bundle=review_bundle(root,plan)
    print("Independent annotation inputs:",bundle,flush=True)
    with TemporaryDirectory(prefix="andhra-fresh-v13-") as folder:
        best=Path(folder)
        (best/"tel.traineddata").symlink_to(args.best_tel.resolve())
        (best/"eng.traineddata").symlink_to((primary/"eng.traineddata").resolve())
        native_items=[native(i,args,plan_hash) for i in items]
        hybrids=[hybrid(i,path,value,args,primary,best,plan_hash) for i,(path,value) in zip(items,native_items)]
        glyphs=[glyph_prepare(i,args,primary,best,plan_hash) for i in hybrids]
        glyph_evidence=[e for _,_,ev,_ in glyphs for e in ev]
        glyph_diag=refine_all(glyph_evidence) if glyph_evidence else {}
        for g in glyphs:save_glyph(g,args)
        glyph_editions=[glyph_finish(i,args) for i in glyphs]
        # V13.1 checkpoint uses its dedicated output path; V12 files stay intact.
        args.output=root/"v13"
        prepared=[]
        for item in glyph_editions:
            cached=resume_prepared(item,args)
            if cached is not None:
                prepared.append(cached)
                continue
            with pymupdf.open(item["pdf"]) as doc:
                rotated=any(p.rotation for p in doc)
            if rotated:
                # V13 requires aligned, unrotated source coordinates. Do not
                # silently guess transformations; preserve the verified V12 issue.
                retry=deepcopy(item["mapping"])
                retry["settings"].update(outline_layout_version=13)
                retry["settings"]["parameters"]["andhra_outline_v13"]=1
                rec=create_recovery_mapping(item["mapping"])
                prepared.append({"item":item,"retry":retry,"recovery":rec,"evidence":[],"changed":set(),
                    "link_diagnostics":{"status":"unsupported_rotation"},
                    "retry_diagnostics":{"status":"unsupported_rotation"}})
            else:
                prepared.append(prepare(item,primary,best))
        new_evidence=[e for p in prepared for e in p["evidence"]]
        recovery_diag=refine_all(new_evidence) if new_evidence else {}
        for prep in prepared:save_prepared(prep,args)
        finished=[recovery_finish(prep,args) for prep in prepared]
    paths={}
    status={"status":"pending_reference","accuracy_measured":False,"issue_date":args.date.isoformat(),
            "refinement_scope":args.scope,"glyph_corrections":glyph_diag,"recovery_corrections":recovery_diag,
            "editions":{}}
    for v9,v11,v12,prep,(path,final,audit) in zip(items,hybrids,glyph_editions,prepared,finished):
        kind=v9["kind"]
        paths[kind]={"v9":v9["final_path"],"v11":v11["final_path"],"v12":v12["final_path"],"v13":path}
        status["editions"][kind]={"edition":EDITIONS[kind][0],"pdf":str(v9["pdf"]),
            "pdf_sha256":v9["digest"],"source_pages":v9["final"]["issue"]["source_pages"],
            "evaluation_pages":v9["evaluation_pages"],"requested_refinement_pages":v9["selected"],
            "actual_hybrid_pages":sorted(v12["sample"]),"stages":{n:r["summary"] for n,r in
                (("v9",v9["final"]),("v11",v11["final"]),("v12",v12["final"]),("v13",final))},
            "recovered_links":len(prep["recovery"]["v13_links"]),"recovery_validation":audit["recovery_validation"],
            "final_report":str(path)}
        print(kind, status["editions"][kind]["stages"]["v13"],flush=True)
    write_if_changed(root/"run-report.json",status)
    freeze_outputs(root,plan_hash,paths)
    print("Accuracy status: pending_reference",flush=True)
    print(root/"run-report.json",flush=True)
    print(bundle,flush=True)


if __name__=="__main__":
    try:main()
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as e:
        raise SystemExit(f"fresh Andhra V13: {e}") from e
