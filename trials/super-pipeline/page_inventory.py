"""Exact rendered-page inventory with geometry, provenance, and measured scope."""
from pathlib import Path
import argparse,json,sys
from common import read,write,sha,contained,report_day
from collections import defaultdict
from contextlib import closing
from hashlib import sha256

def inventory(report,dpi=220):
    import pypdfium2 as pdfium
    groups=defaultdict(list);errors=[];attempted=0
    for row in report["editions"]:
        if row.get("status")!="captured" or not row.get("trial_only"):raise ValueError("Only gated trial input permitted")
        p=Path(row["file"]);attempted+=row["pages"]
        actual=[]
        try:
            if sha(p)!=row["sha256"]:raise ValueError("hash_mismatch")
            with pdfium.PdfDocument(p) as doc:
                if len(doc)!=row["pages"]:raise ValueError("page_count_mismatch")
                for n in range(len(doc)):
                    with closing(doc[n]) as page:
                        size=page.get_size()
                        with closing(page.render(scale=min(dpi/72,4400/max(size)))) as bitmap:
                            im=bitmap.to_pil().convert("RGB")
                            h=sha256(f"{im.size}:RGB:{size}:".encode());h.update(im.tobytes())
                            actual.append((h.hexdigest(),{"publisher":row["publisher"],"kind":row["kind"],"edition":row["edition"],
                                    "edition_id":row.get("edition_id"),"section":row.get("section"),"pdf_sha256":row["sha256"],
                                    "file":str(p),"page":n+1,"width":im.width,"height":im.height}))
            if sha(p)!=row["sha256"]:raise ValueError("hash_changed_during_inventory")
            for h,r in actual:groups[h].append(r)
        except Exception as exc:errors.append({"publisher":row["publisher"],"edition":row["edition"],"error":type(exc).__name__})
    total=sum(map(len,groups.values()))
    return {"schema":"super-exact-render-v1","dpi":dpi,"page_render_cap":4400,"total_expected_pages":attempted,
            "counted_pages":total,"unique_render_keys":len(groups),"duplicate_occurrences":total-len(groups),
            "groups":[{"render_sha256":h,"occurrences":rs} for h,rs in groups.items()],"errors":errors,
            "note":"Exact OCR-render identity at these settings, not an independent quality assessment. No pages or edition provenance removed; primary OCR cache reuse not enabled."}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=Path,required=True);p.add_argument("--run",type=Path,required=True);p.add_argument("--dpi",type=int,default=220)
    a=p.parse_args();run=contained(a.run,[a.target/"trials"/"super-pipeline"/"runs"]);r=read(run/"verified_input_report.json");report_day(r)
    out=inventory(r,a.dpi);write(run/"page_inventory.json",out)
    print("Exact render inventory:",out["counted_pages"],"pages,",out["duplicate_occurrences"],"duplicate occurrences",flush=True)
    return int(bool(out["errors"]))
if __name__=="__main__":raise SystemExit(main())
