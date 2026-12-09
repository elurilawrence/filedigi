"""Isolated candidate mapper reusing the installed generic Structure V3 engine."""
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import math,shutil
from intelligence import VERSION,digest,profile,key,numbers,layout_audit,write
from triage import raw_region,native_fast_allowed

def map_candidate_page(mapper,document,number,folder,params,triaged):
    from PIL import Image
    with closing(document[number-1]) as page:
        scale=min(params["dpi"]/72,4400/max(page.get_size()))
        with closing(page.render(scale=scale)) as bitmap:
            image=bitmap.to_pil().convert("RGB");coords=bitmap.get_posconv(page)
            with closing(page.get_textpage()) as textpage:
                initial=mapper.detect(image,params["threshold"])
                before=layout_audit({"regions":initial,"size":image.size},pre_ocr=True)
                retry=bool(before) or sum(r["kind"] in mapper.HEADINGS for r in initial)<2
                regions=mapper.recover_regions(image,deepcopy(initial),params["threshold"]) if retry else initial
                raw={};eligible=[]
                for i,r in enumerate(regions,1):
                    r["id"]=f"p{number:03d}-r{i:03d}";r["page"]=number
                    r["bbox_normalized"]=mapper.source_box(*image.size,r["bbox"])
                    if r["kind"]=="picture":continue
                    v=raw_region(textpage,coords,r);raw[r["id"]]=v
                    if r["kind"] in {"text","list_item","title","section_header"} and profile(v)["native_plausible"] and len(key(v))>=20:
                        eligible.append(r)
                checks=[];recognized={}
                if params.get("adaptive_fast_native") and triaged["all_fonts_explicit_unicode"] and triaged["route"]=="native_candidate":
                    # Select geometrically separated regions over the page;
                    # do not trust one short heading or repeated crop.
                    unique=[]
                    for r in sorted(eligible,key=lambda x:(x["bbox"][1],x["bbox"][0])):
                        if all(mapper.intersection(r["bbox"],q["bbox"])==0 for q in unique):unique.append(r)
                    if len(unique)>=3:
                        indices=sorted({0,len(unique)//2,len(unique)-1})
                        for idx in indices:
                            r=unique[idx];lines=[]
                            text,conf,retried=mapper.recognize(image,r,params["languages"],line_boxes=lines)
                            recognized[r["id"]]=(text,conf,retried,lines)
                            checks.append({"region_id":r["id"],"agree":key(text)==key(raw[r["id"]]) and numbers(text)==numbers(raw[r["id"]]),
                                           "native":raw[r["id"]],"ocr":text})
                # Fast path is only an opt-in experiment. A single reliable
                # font resource is more conservative than page-wide mixed-font trust.
                fast=native_fast_allowed(triaged,checks) and len(triaged["fonts"])==1
                for r in regions:
                    rid=r["id"]
                    if r["kind"]=="picture":
                        relative=Path("images")/f"{rid}.jpg"
                        with mapper.atomic_file(folder/relative) as stream:
                            image.crop(r["bbox"]).save(stream,format="JPEG",quality=94,subsampling=0)
                        r["file"]=relative.as_posix();continue
                    native=raw[rid]
                    meta=profile(native)
                    r["adaptive_native_raw"]=native
                    r["adaptive_native_profile"]=meta
                    if fast and meta["native_plausible"] and rid not in recognized:
                        r.update(text=mapper.clean(native),text_source="pdf",ocr_confidence=None,
                                 adaptive_route="sampled_native_fast_trial")
                        continue
                    if rid in recognized:text,conf,retried,lines=recognized[rid]
                    else:
                        lines=[]
                        text,conf,retried=mapper.recognize(image,r,params["languages"],line_boxes=lines)
                    r["adaptive_primary_raw"]=text
                    if meta["native_plausible"] and key(native)==key(text) and numbers(native)==numbers(text):
                        # Preserve original native text while retaining the
                        # independent OCR evidence; no inferred conversion.
                        r.update(text=mapper.clean(native),text_source="pdf",ocr_confidence=None,adaptive_route="native_ocr_exact_agreement")
                    else:
                        r.update(text=text,text_source="tesseract",ocr_confidence=conf,adaptive_route="primary_ocr")
                        if lines:r["ocr_lines"]=lines
                    if retried:r["ocr_retry"]=True
                mapper.flag_non_editorial(regions,*image.size,structure=True)
                articles=mapper.article_candidates(regions,*image.size,number,structure=True)
                result={"number":number,"size":list(image.size),"regions":regions,"articles":articles,
                        "review_region_ids":[r["id"] for r in regions if (r["kind"] in mapper.STORY_BLOCKS and not r.get("article_id")) or
                            (r.get("text_source")=="tesseract" and (r.get("ocr_confidence") or 0)<55)],
                        "adaptive_layout":{"pre_ocr_findings":before,"secondary_tiled_pass":retry,
                                           "initial_regions":initial if retry else [],"native_checks":checks,
                                           "native_fast_trial":fast}}
                if params["overlays"]:mapper.draw_overlay(image,regions,folder/"overlays"/f"page-{number:03d}.png")
                return result

def map_pdf(mapper,pdf,metadata,output,params,triage,model,threads,baseline_path=None,challenge=False):
    import pypdfium2 as pdfium
    from intelligence import read
    base=read(baseline_path) if baseline_path else None
    original={p["number"]:p for p in base["pages"]} if base else {}
    selected={n for n in original if challenge or (
        triage["pages"][n-1]["route"] in {"native_candidate","mixed_candidate"}
    )}
    if base and not selected:return baseline_path
    if digest(model)!=mapper.MODEL_SHA256:raise ValueError("Layout model hash differs from installed pinned Heron model")
    if triage["pdf_sha256"]!=digest(pdf):raise ValueError("PDF changed after triage")
    params={**params,"layout_mode":"structure","adaptive_version":VERSION,"adaptive_code_sha256":digest(Path(__file__)),
            "adaptive_unicode_sha256":digest(Path(__file__).with_name("intelligence.py")),
            "adaptive_triage_sha256":digest(Path(__file__).with_name("triage.py")),
            "model_sha256":mapper.MODEL_SHA256,
            "baseline_mapping_sha256":digest(baseline_path) if baseline_path else None,
            "challenged_pages":sorted(selected) if base else "all"}
    plan=mapper.prepare_issue(pdf,metadata,output,params)
    if mapper.cached_issue(plan) is not None:return plan.target
    mapper.initialize(model,threads)
    pages={}
    with pdfium.PdfDocument(pdf) as doc:
        for n in plan.numbers:
            old=mapper.read_json(plan.checkpoint(n))
            if mapper.page_is_complete(plan,old,n) and "adaptive_layout" in old:pages[n]=old;continue
            if base and n not in selected:
                p=deepcopy(original[n])
                # Preserve original assets as bytes; never refer to a wrong
                # relative path in the trial cache.
                for r in p["regions"]:
                    if r.get("file"):
                        rel=Path(r["file"]);src=(baseline_path.parent/rel).resolve();dst=(plan.destination/rel).resolve()
                        if rel.is_absolute() or not src.is_relative_to(baseline_path.parent.resolve()) or not dst.is_relative_to(plan.destination.resolve()):
                            raise ValueError("Unsafe baseline asset path")
                        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
                if params["overlays"]:
                    old_overlay=baseline_path.parent/"overlays"/f"page-{n:03d}.png"
                    dest=plan.destination/"overlays"/old_overlay.name
                    if not old_overlay.is_file():
                        raise ValueError("Reused page missing requested overlay")
                    shutil.copy2(old_overlay,dest)
                p["adaptive_layout"]={"route":"baseline_page_reused","pre_ocr_findings":[],"secondary_tiled_pass":False}
            else:
                print(f"  adaptive page {n}/{plan.source_pages}",flush=True)
                p=map_candidate_page(mapper,doc,n,plan.destination,params,triage["pages"][n-1])
            mapper.write_json(plan.checkpoint(n),p);pages[n]=p
    if digest(pdf)!=triage["pdf_sha256"]:raise ValueError("PDF changed during mapping")
    mapper.finish_issue(plan,pages)
    return plan.target
