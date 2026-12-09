"""Draw the source-verified line-union polygons over the exact frozen source PDF."""
from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import pymupdf
from PIL import Image, ImageDraw

from run_andhra_reconstruction_v14 import read,verify_file


def color(cid: str)->tuple[int,int,int]:
    d=sha256(cid.encode()).digest()
    return tuple(35+v%186 for v in d[:3])


def render(mapping: Path,extraction: Path,out: Path,pages: list[int]|None=None):
    g=read(mapping);r=read(extraction)
    if g["pdf_sha256"]!=r["issue"]["pdf_sha256"]:raise ValueError("mapping and extraction PDF hashes differ")
    pdf=verify_file(Path(r["issue"]["source_pdf"]),g["pdf_sha256"])
    out.mkdir(parents=True,exist_ok=True)
    with pymupdf.open(pdf) as doc:
        selected=pages or list(range(1,len(doc)+1))
        if any(not 1<=p<=len(doc) for p in selected):raise ValueError("invalid PDF page")
        for n in sorted(set(selected)):
            page=doc[n-1];pix=page.get_pixmap(matrix=pymupdf.Matrix(1.4,1.4),alpha=False)
            img=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
            draw=ImageDraw.Draw(img,"RGBA")
            for a in g["articles"]:
                cid=a["candidate_id"];col=color(cid)
                for pg in a["pages"]:
                    if pg["page"]!=n:continue
                    for role,shape in pg["roles"].items():
                        c=(235,130,20) if role=="photo" else col
                        for polygon in shape["coordinates"]:
                            for ring in polygon:
                                points=[(round(x*pix.width),round(y*pix.height)) for x,y in ring]
                                if len(points)<4:continue
                                draw.line(points,fill=(*c,220),width=2)
                        if role=="headline" and shape["coordinates"]:
                            pts=shape["coordinates"][0][0]
                            x=max(0,round(min(p[0] for p in pts)*pix.width))
                            y=max(0,round(min(p[1] for p in pts)*pix.height)-13)
                            tag=cid+("" if a["exact_text_geometry"] else " [partial]")
                            draw.text((x,y),tag,fill=(*c,255),stroke_width=1,stroke_fill=(255,255,255,230))
            img.save(out/f"page-{n:03d}.png")
    print("Overlays:",out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping",type=Path,required=True);p.add_argument("--extraction",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--pages",type=int,nargs="+")
    a=p.parse_args();render(a.mapping,a.extraction,a.output,a.pages)

if __name__=="__main__":main()
