"""Read PDF metadata and text without assuming the publisher or its font names."""
from intelligence import profile, key, digest
from pathlib import Path

def inspect(pdf):
    try:import pymupdf as fitz
    except ImportError:import fitz
    rows=[]
    with fitz.open(pdf) as doc:
        if doc.needs_pass:raise ValueError("Encrypted PDF requires authorized readable input")
        for p in doc:
            raw=p.get_text("text");stats=profile(raw)
            fonts=[]
            for f in p.get_fonts(full=True):
                xref=int(f[0])
                typ,val=doc.xref_get_key(xref,"ToUnicode") if xref>0 else ("null","null")
                fonts.append({"xref":xref,"subtype":str(f[2]),"encoding":str(f[5]),
                              "explicit_unicode_map":typ not in {"null","none"} and val!="null"})
            total=max(1,p.rect.get_area())
            coverage=min(1,sum((fitz.Rect(i["bbox"]) & p.rect).get_area() for i in p.get_image_info())/total)
            route="raster_required"
            if stats["native_plausible"]:
                route="mixed_candidate" if coverage>=.65 else "native_candidate"
            elif stats["characters"]:route="untrusted_text_layer"
            rows.append({"page":p.number+1,"route":route,"rotation":p.rotation,"native_text":raw,
                         "text_profile":stats,"fonts":fonts,"image_area_estimate":round(coverage,4),
                         "all_fonts_explicit_unicode":bool(fonts and all(f["explicit_unicode_map"] for f in fonts))})
    return {"pdf_sha256":digest(pdf),"source_pages":len(rows),"pages":rows,
            "note":"Plausibility is not proof of correct glyph decoding. No guessed font conversion."}

def raw_region(textpage,coords,region):
    x0,y0,x1,y1=region["bbox"]
    corners=[coords.to_page(x,y) for x in (x0,x1) for y in (y0,y1)]
    xs,ys=zip(*corners)
    return textpage.get_text_bounded(min(xs),min(ys),max(xs),max(ys))

def native_fast_allowed(meta,checks):
    # Pilot only: use reliable embedding evidence plus three independent,
    # exact representative OCR agreements; retain route provenance. Actual
    # held-out ground truth still required for production promotion.
    return (meta["route"]=="native_candidate" and meta["all_fonts_explicit_unicode"] and
            len(checks)>=3 and all(row["agree"] for row in checks))
