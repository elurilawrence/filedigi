"""Read-only exact page-render inventory, not article/edition deduplication."""
import argparse,json
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
from diagnostics import atomic_json
from recovery import file_hash,VERIFIED

def inventory(root,report,dpi=220):
    import pypdfium2 as pdfium
    from contextlib import closing
    groups=defaultdict(list);errors=[];total=0
    for row in report["editions"]:
        if row.get("status") not in VERIFIED or not row.get("file"):continue
        path=(root/Path(row["file"])).resolve()
        if not path.is_relative_to(root/"downloads"):
            errors.append({"publisher":row.get("publisher"),"edition":row.get("edition"),"reason":"outside_production_downloads"});continue
        try:
            if not path.is_file():raise ValueError("missing_pdf")
            if row.get("sha256") and file_hash(path)!=row["sha256"]:raise ValueError("pdf_hash_mismatch")
            with pdfium.PdfDocument(path) as doc:
                if len(doc)!=row.get("pages"):raise ValueError("page_count_mismatch")
                local=[]
                for n in range(len(doc)):
                    with closing(doc[n]) as page:
                        size=page.get_size();scale=min(dpi/72,4400/max(size))
                        with closing(page.render(scale=scale)) as bitmap:
                            im=bitmap.to_pil().convert("RGB")
                            h=sha256(f"{im.width}x{im.height}:RGB:{size}:".encode());h.update(im.tobytes())
                            local.append((h.hexdigest(),{"publisher":row.get("publisher"),"kind":row.get("kind"),"edition":row.get("edition"),
                                    "pdf_file":str(path.relative_to(root)),"page":n+1,"width":im.width,"height":im.height}))
                for h,item in local:groups[h].append(item);total+=1
        except Exception as exc:
            errors.append({"publisher":row.get("publisher"),"edition":row.get("edition"),"error":type(exc).__name__})
    duplicates=[{"render_sha256":k,"pages":v} for k,v in groups.items() if len(v)>1]
    return {"schema":"exact-ocr-page-render-inventory-v1","dpi":dpi,"page_render_cap":4400,
       "eligible_pages_counted":total,"unique_render_geometry_keys":len(groups),
       "duplicate_page_occurrences":total-len(groups),"duplicate_groups":duplicates,"errors":errors,
       "note":"Exact raster and geometry candidate keys only. No page deletion, article identity change, or automatic OCR cache reuse. Native text and model/settings must be separately matched before reuse."}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--dpi",type=int,default=220)
    a=p.parse_args();root=a.target.resolve();out=a.output.resolve()
    if not out.is_relative_to(root/"trials"/"universal-collection"):p.error("Output must be under Agent/trials/universal-collection")
    if out.exists():p.error("Choose a new output file")
    if not 120<=a.dpi<=350:p.error("Invalid DPI")
    result=inventory(root,json.loads(a.report.read_text()),a.dpi);atomic_json(out,result)
    print(out);print({k:result[k] for k in ("eligible_pages_counted","unique_render_geometry_keys","duplicate_page_occurrences")})
    return int(bool(result["errors"]))
if __name__=="__main__":raise SystemExit(main())
