"""V15 source-bound line geometry, orthogonal MultiPolygons, and ownership DAG.

Coordinates use an integer millionth-of-page grid (x right, y down). No
bounding hull fills gaps between columns. Legacy glyph strings are geometry
evidence only. Only exact source-text alignment authorizes text edits.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import csv
import io
import json
import os
import re
import subprocess
from typing import Any
import unicodedata

import pymupdf
from andhra_reconstruction_v14 import (
    Provenance, source_for, compact, norm, rect, conflicts as rectangle_conflict,
    coincident, ownership_evidence, preserve_assets, refresh, OwnershipRejected,
    textual_coverage, numbers, subheads, body, page_text, ratio, valid_permutation,
)
from andhra_panel_v14_2 import PrintedPanelEvidence

VERSION = "15.0"
SCALE = 1_000_000
JSON = dict[str, Any]
Box = tuple[int, int, int, int]
Point = tuple[int, int]


def grid_box(values: Any) -> Box:
    a = tuple(round(x * SCALE) for x in rect(values))
    if not (0 <= a[0] < a[2] <= SCALE and 0 <= a[1] < a[3] <= SCALE):
        raise ValueError("invalid quantized line box")
    return a


def area(a: Box) -> int:
    return (a[2]-a[0])*(a[3]-a[1])


def intersection(a: Box, b: Box) -> Box | None:
    c = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return c if c[0] < c[2] and c[1] < c[3] else None


def ioa(a: Box, b: Box) -> float:
    c = intersection(a,b)
    return area(c)/min(area(a),area(b)) if c else 0.0


def in_box(a: Box,b: Box) -> float:
    c=intersection(a,b)
    return area(c)/area(a) if c else 0.0


def normalized(a: Box) -> list[float]:
    return [x/SCALE for x in a]


def signed_area(ring: list[Point]) -> int:
    return sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]))


def simplify_ring(ring: list[Point]) -> list[Point]:
    points = ring[:-1]
    result=[]
    for i,b in enumerate(points):
        a,c=points[i-1],points[(i+1)%len(points)]
        if a[0]==b[0]==c[0] or a[1]==b[1]==c[1]:continue
        result.append(b)
    return result+[result[0]]


def point_inside(p: Point, ring: list[Point]) -> bool:
    x,y=p; hit=False
    for a,b in zip(ring,ring[1:]):
        if (a[1]>y)!=(b[1]>y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            hit=not hit
    return hit


def polygon_union(boxes: list[Box]) -> JSON:
    """Exact union of quantized axis-aligned line boxes, including holes.

    Compressed grid + boundary tracing, not a convex hull or bounding box.
    Each filled cell contributes only its exposed edges. A right-turn rule
    separates components which meet at a point. Coordinates are normalized.
    """
    boxes=sorted(set(boxes))
    if not boxes:return {"type":"MultiPolygon","coordinates":[],"area_normalized":0.0}
    xs=sorted({x for a in boxes for x in (a[0],a[2])});ys=sorted({y for a in boxes for y in (a[1],a[3])})
    xi={x:i for i,x in enumerate(xs)};yi={y:i for i,y in enumerate(ys)}
    rows=[0]*(len(ys)-1)
    for x0,y0,x1,y1 in boxes:
        mask=((1<<(xi[x1]-xi[x0]))-1)<<xi[x0]
        for j in range(yi[y0],yi[y1]):rows[j]|=mask
    # Compress grid is bounded by number of text lines. Refuse pathological
    # cardinality instead of allocating an unbounded raster.
    if len(xs)*len(ys)>4_000_000:raise ValueError("polygon grid exceeds safety limit")
    edges: dict[Point,set[Point]]=defaultdict(set)
    total=0
    def add(a: Point,b: Point):edges[a].add(b)
    for j,bits in enumerate(rows):
        while bits:
            bit=bits & -bits;i=bit.bit_length()-1;bits-=bit
            a=(xs[i],ys[j]);b=(xs[i+1],ys[j]);c=(xs[i+1],ys[j+1]);d=(xs[i],ys[j+1])
            total+=(b[0]-a[0])*(d[1]-a[1])
            if j==0 or not rows[j-1]&bit:add(a,b)
            if not rows[j]&(bit<<1):add(b,c)
            if j==len(rows)-1 or not rows[j+1]&bit:add(c,d)
            if i==0 or not rows[j]&(bit>>1):add(d,a)
    def direction(a,b):
        if b[0]>a[0]:return 0
        if b[1]>a[1]:return 1
        if b[0]<a[0]:return 2
        return 3
    rings=[]
    while edges:
        start=min(edges);cur=start;nxt=min(edges[cur]);ring=[start]
        while True:
            edges[cur].remove(nxt)
            if not edges[cur]:del edges[cur]
            ring.append(nxt)
            if nxt==start:break
            prev,cur=cur,nxt
            if cur not in edges:raise ValueError("open polygon boundary")
            incoming=direction(prev,cur)
            # Right, straight, left, then reverse.
            ranks={1:0,0:1,3:2,2:3}
            nxt=min(edges[cur],key=lambda p:(ranks[(direction(cur,p)-incoming)%4],p))
        ring=simplify_ring(ring)
        if len(set(ring[:-1]))!=len(ring)-1:raise ValueError("self-touching ambiguous polygon boundary")
        rings.append(ring)
    outer=[[r] for r in rings if signed_area(r)>0]
    for hole in (r for r in rings if signed_area(r)<0):
        # A hole vertex lies strictly in its outer ring for ordinary newspaper
        # line unions. An ambiguous touching contour is held, not filled.
        candidates=[p for p in outer if point_inside(hole[0],p[0])]
        if not candidates:raise ValueError("unresolved polygon hole")
        min(candidates,key=lambda p:signed_area(p[0])).append(hole)
    if sum(signed_area(r) for p in outer for r in p)!=2*total:
        raise ValueError("polygon area mismatch")
    return {"type":"MultiPolygon","coordinates":[[[[x/SCALE,y/SCALE] for x,y in r]
            for r in p] for p in outer],"area_normalized":total/(SCALE*SCALE)}


def native_page(page: pymupdf.Page) -> list[JSON]:
    if page.rotation:return []
    w,h=page.rect.width,page.rect.height
    out=[]
    for bi,b in enumerate(page.get_text("dict",flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]):
        for li,l in enumerate(b.get("lines",[])):
            if l["dir"][0]<.98 or not l.get("spans"):continue
            t="".join(s["text"] for s in l["spans"]).strip()
            if not t:continue
            try:box=grid_box([v/d for v,d in zip(l["bbox"],(w,h,w,h))])
            except ValueError:continue
            out.append({"id":f"p{page.number+1:03d}-native-{bi}-{li}","page":page.number+1,
                        "block":bi,"line":li,"box":box,"raw":t,"font":l["spans"][0]["font"]})
    return out


def normalized_tokens(text: str) -> str:
    # Never ignore punctuation, digits, joiners or Telugu diacritics.
    return unicodedata.normalize("NFC"," ".join(text.split()))


def exact_line_offsets(text: str, lines: list[JSON]) -> list[tuple[int,int]] | None:
    """Map line readings to original offsets, no fuzzy match or text rewriting."""
    # Compare token-by-token so source spacing may vary. Return actual offsets.
    words=list(re.finditer(r"\S+",text))
    i=0;out=[]
    for row in lines:
        wanted=str(row.get("text","")).split()
        if not wanted:return None
        end=i+len(wanted)
        if end>len(words) or any(unicodedata.normalize("NFC",x)!=unicodedata.normalize("NFC",y.group())
                                  for x,y in zip(wanted,words[i:end])):
            return None
        out.append((words[i].start(),words[end-1].end()));i=end
    return out if i==len(words) and out else None


def ocr_lines_for_region(pdf_page, region: JSON, size: list[int], languages: str, timeout: int) -> list[JSON]:
    """Re-read the original source clip with Tesseract TSV; no change to source text."""
    if pdf_page.rotation:return []
    # Render the full page only once in the caller? A clipped pixmap avoids
    # large memory allocation and retains actual pixel-origin provenance.
    w,h=pdf_page.rect.width,pdf_page.rect.height
    b=rect(region["bbox_normalized"]);sx,sy=size[0]/w,size[1]/h
    clip=pymupdf.Rect(b[0]*w,b[1]*h,b[2]*w,b[3]*h)
    pix=pdf_page.get_pixmap(matrix=pymupdf.Matrix(sx,sy),clip=clip,alpha=False)
    if pix.width<5 or pix.height<5:return []
    run=subprocess.run(["tesseract","stdin","stdout","-l",languages,"--psm","6","tsv"],
        input=pix.tobytes("png"),capture_output=True,timeout=timeout,check=False,
        env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    if run.returncode:raise RuntimeError(run.stderr.decode("utf-8",errors="replace")[:350])
    rows=defaultdict(list)
    for r in csv.DictReader(io.StringIO(run.stdout.decode("utf-8")),delimiter="\t",quoting=csv.QUOTE_NONE):
        t=(r.get("text") or "").strip()
        if r.get("level")!="5" or not t:continue
        try:
            x,y=int(r["left"])+pix.x,int(r["top"])+pix.y
            ww,hh=int(r["width"]),int(r["height"])
            if ww<=0 or hh<=0:continue
            rows[(r["block_num"],r["par_num"],r["line_num"])].append((t,x,y,x+ww,y+hh,float(r["conf"])))
        except (KeyError,TypeError,ValueError):continue
    return [{"text":" ".join(r[0] for r in rs),"bbox":[min(r[1] for r in rs),min(r[2] for r in rs),
             max(r[3] for r in rs),max(r[4] for r in rs)],"confidence":sum(r[5] for r in rs)/len(rs)}
            for rs in rows.values()]


@dataclass
class Footprint:
    quality: str
    lines: list[JSON]
    reason: str | None = None

    @property
    def exact(self):return self.quality=="exact_text_lines"
    @property
    def boxes(self):return [tuple(l["box"]) for l in self.lines]
    @property
    def ids(self):return {l["id"] for l in self.lines}


class LineIndex:
    """Canonical line inventory shared across immutable mapping versions."""
    def __init__(self,doc,sizes: dict[int,list[int]],ocr_budget: int=0,languages: str="tel+eng",timeout: int=120):
        self.doc=doc;self.sizes=sizes;self.budget=ocr_budget;self.languages=languages;self.timeout=timeout
        self.native={p.number+1:native_page(p) for p in doc}
        self.by_id={l["id"]:l for ls in self.native.values() for l in ls}
        self.observations:dict[int,list[JSON]]=defaultdict(list)
        self.cache:dict[tuple[str,str],Footprint]={}
        self.stats=Counter();self.errors=[]

    def identify(self,page: int,b: Box,text: str,declared: set[str]) -> tuple[str,Box,str]:
        # Native identity is geometry only; the OCR observation supplies text.
        candidates=[]
        for l in self.native[page]:
            if declared and l["id"] not in declared:continue
            a=tuple(l["box"]); common=intersection(a,b)
            if not common:continue
            vr=(common[3]-common[1])/min(a[3]-a[1],b[3]-b[1])
            wr=(common[2]-common[0])/max(a[2]-a[0],b[2]-b[0])
            dy=abs((a[1]+a[3])-(b[1]+b[3]))/2
            if vr>=.75 and wr>=.82 and dy<=.45*max(a[3]-a[1],b[3]-b[1]):
                candidates.append((vr+wr,l))
        candidates.sort(key=lambda e:(-e[0],e[1]["id"]))
        if candidates and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>.15):
            return candidates[0][1]["id"],b,"native_aligned_ocr"
        # For scans, canonicalize only near-identical physical observations and
        # exact transcription. Spatially distinct repeated text is never merged.
        hits=[l for l in self.observations[page] if normalized_tokens(l["text"])==normalized_tokens(text)
              and ioa(tuple(l["box"]),b)>=.95 and
              min(area(tuple(l["box"])),area(b))/max(area(tuple(l["box"])),area(b))>=.85]
        if len({l["id"] for l in hits})==1:return hits[0]["id"],b,"ocr_aligned"
        ident=f"p{page:03d}-ocr-"+sha256(json.dumps([b,normalized_tokens(text)],ensure_ascii=False).encode()).hexdigest()[:18]
        self.observations[page].append({"id":ident,"box":b,"text":text,"page":page})
        return ident,b,"ocr_geometry"

    def declared(self,r):
        p=r["page"];out=[]
        for ref in r.get("source_native_lines",[]):
            ident=f"p{p:03d}-native-{ref['block']}-{ref['line']}"
            l=self.by_id.get(ident)
            if not l:return []
            w,h=self.doc[p-1].rect.width,self.doc[p-1].rect.height
            try:provided=grid_box([v/d for v,d in zip(ref["bbox_pdf_points"],(w,h,w,h))])
            except (ValueError,KeyError):return []
            if max(abs(x-y) for x,y in zip(provided,l["box"]))>100:return []
            if in_box(tuple(l["box"]),grid_box(r["bbox_normalized"]))<.95:return []
            out.append({"id":ident,"box":l["box"],"page":p,"evidence":"verified_native_geometry"})
        return out if len({l["id"] for l in out})==len(out) else []

    def align(self,r: JSON,rows: list[JSON],declared: list[JSON]) -> Footprint | None:
        text=r.get("text","")
        offsets=exact_line_offsets(text,rows)
        if not offsets:return None
        p=r["page"];w,h=self.sizes[p];box=grid_box(r["bbox_normalized"]);ls=[]
        for row,(start,end) in zip(rows,offsets):
            try:b=grid_box([v/d for v,d in zip(row["bbox"],(w,h,w,h))])
            except (ValueError,TypeError,KeyError):return None
            if in_box(b,box)<.98:return None
            ident,b,method=self.identify(p,b,text[start:end],{l["id"] for l in declared})
            ls.append({"id":ident,"page":p,"box":b,"start":start,"end":end,
                       "evidence":method,"confidence":row.get("confidence")})
        # If a replay crop includes foreign lines outside explicitly declared
        # source-native membership, do not certify the whole region.
        if declared and any(l["id"] not in {x["id"] for x in declared} for l in ls):return None
        if len({l["id"] for l in ls})!=len(ls):return None
        return Footprint("exact_text_lines",ls)

    def region(self,source: Provenance,r: JSON,allow_ocr: bool=True) -> Footprint:
        key=(source.digest,r["id"])
        if key in self.cache:return self.cache[key]
        p=r["page"];declared=self.declared(r)
        aligned=self.align(r,r.get("ocr_lines",[]),declared)
        # Born-digital Unicode text can be matched without a second OCR.
        # Never treat legacy glyph strings as Telugu. Full text identity,
        # original line geometry and monotone source order are all required.
        if aligned is None and r.get("text_source")=="pdf" and r.get("text"):
            b=grid_box(r["bbox_normalized"]);w,h=self.sizes[p]
            candidates=[l for l in self.native[p] if in_box(tuple(l["box"]),b)>=.98]
            if declared:candidates=[self.by_id[l["id"]] for l in declared]
            rows=[{"text":l["raw"],"bbox":[x*d/SCALE for x,d in zip(l["box"],(w,h,w,h))]} for l in candidates]
            aligned=self.align(r,rows,declared)
        if aligned is None and self.budget>0 and allow_ocr and r.get("text") and r.get("kind")!="picture":
            self.budget-=1;self.stats["ocr_replays"]+=1
            if self.stats["ocr_replays"]%20==0:
                print(f"V15 OCR geometry replay: {self.stats['ocr_replays']} regions, budget remaining {self.budget}",flush=True)
            try:
                rows=ocr_lines_for_region(self.doc[p-1],r,self.sizes[p],self.languages,self.timeout)
                aligned=self.align(r,rows,declared)
            except (RuntimeError,subprocess.TimeoutExpired,ValueError) as e:
                self.errors.append({"map":source.name,"region_id":r["id"],"reason":str(e)[:350]})
        if aligned is None:
            aligned=Footprint("native_declared_geometry",declared,"text_offsets_not_verified") if declared else Footprint("unverified",[],"no_exact_line_alignment")
        self.cache[key]=aligned;self.stats[aligned.quality]+=1
        return aligned

    def slice(self,source: Provenance,ref: JSON,allow_ocr: bool=True) -> Footprint:
        r=source.resolve(ref);f=self.region(source,r,allow_ocr)
        start,end=ref.get("start",0),ref.get("end",len(r.get("text","")))
        if not f.exact:
            return f if start==0 and end==len(r.get("text","")) else Footprint("unverified",[],"partial_unaligned_region")
        ls=[l for l in f.lines if start<=l["start"] and l["end"]<=end]
        if (not ls or normalized_tokens(" ".join(r["text"][l["start"]:l["end"]] for l in ls))!=
                    normalized_tokens(r["text"][start:end])):
            return Footprint("unverified",[],"slice_cuts_line_or_text_mismatch")
        return Footprint("exact_text_lines",ls)

    def article(self,a: JSON,source: Provenance) -> dict[str,Footprint]:
        out={}
        for c in a["chunks"]:
            for ref in c["source_regions"]:
                key=slice_id(ref);out[key]=self.slice(source,ref)
        return out


def slice_id(s: JSON) -> str:
    return f"{s['page']}:{s['region_id']}:{s.get('start',0)}:{s.get('end','all')}"


def identities(fs: dict[str,Footprint]) -> set[str]:
    return {l["id"] for f in fs.values() for l in f.lines}


def complete(fs: dict[str,Footprint]) -> bool:
    return bool(fs) and all(f.exact for f in fs.values())


def line_collision(left: list[JSON],right: list[JSON]) -> bool:
    for a in left:
        for b in right:
            if a["page"]!=b["page"]:continue
            if a["id"]==b["id"]:return True
            # Different IDs can still be the same print or ambiguous partial
            # span. Never clear a real geometric overlap merely by ID.
            if ioa(tuple(a["box"]),tuple(b["box"]))>=.15:return True
    return False


def geometry_conflict(old: JSON,new: JSON,maps: dict[str,Provenance],index: LineIndex) -> tuple[bool,str]:
    """Replace a rectangle collision only when every contested text line is exact."""
    targets=[new["headline_source"]]+[x["destination_headline_source"] for x in new.get("continuation_sources",[]) if x.get("destination_headline_source")]
    if old["candidate_id"]==new["candidate_id"] or any(coincident(old["headline_source"],h) for h in targets):
        return True,"coincident_headline"
    # Avoid replaying all unrelated stories on the same page.
    def bounds(a):
        return [(s["page"],grid_box(s["bbox_normalized"])) for s in
                [a["headline_source"],*[x["destination_headline_source"] for x in a.get("continuation_sources",[]) if x.get("destination_headline_source")],
                 *[s for c in a["chunks"] for s in c["source_regions"]],
                 *[s for c in a["chunks"] for s in c.get("subheading_source_regions",[])],
                 *[s for h in a.get("display_headings",[]) for s in h.get("source_regions",[])]]]
    if any(x["page"]==y["page"] and ioa(grid_box(x["bbox_normalized"]),grid_box(y["bbox_normalized"]))>=.70
           for x in old.get("assets",[]) for y in new.get("assets",[])):
        return True,"overlapping_photo_ownership"
    if not any(p==q and intersection(a,b) for p,a in bounds(old) for q,b in bounds(new)):
        return False,"disjoint_source_envelopes"
    # Structured subheadings and captions have independent ownership. Never
    # clear broad overlaps on incomplete cross-role line evidence.
    structured=any(a.get("display_headings") or a.get("v14_2_nested_sections") or
                   any(c.get("subheading") or c.get("subheading_source_regions") for c in a["chunks"]) or
                   any(s.get("caption") for s in a.get("assets",[])) for a in (old,new))
    a=index.article(old,source_for(old,maps));b=index.article(new,source_for(new,maps))
    if not structured and complete(a) and complete(b):
        # Also shield headline/body cross-role ownership, not just body/body.
        ah=index.slice(source_for(old,maps),old["headline_source"])
        bh=[index.slice(source_for(new,maps),h) for h in targets]
        if ah.exact and all(x.exact for x in bh):
            al=[l for f in a.values() for l in f.lines]+ah.lines
            bl=[l for f in b.values() for l in f.lines]+[l for f in bh for l in f.lines]
            return (True,"shared_or_overlapping_printed_lines") if line_collision(al,bl) else (False,"disjoint_exact_multipolygons")
    return rectangle_conflict(old,new),"rectangle_fallback_incomplete_line_evidence"


def graph_order(units: list[JSON]) -> tuple[list[str]|None,list[list[str]]]:
    """Strict partial order: same-column vertical flow; fully separated columns.
    Wide/irregular columns and cross-page order remain unresolved by design."""
    edges=set()
    for i,a in enumerate(units):
        for b in units[i+1:]:
            if a["page"]!=b["page"]:continue
            x,y=a["box"],b["box"]
            wx,wy=x[2]-x[0],y[2]-y[0]
            ox=max(0,min(x[2],y[2])-max(x[0],y[0]))
            oy=max(0,min(x[3],y[3])-max(x[1],y[1]))
            if ox/min(wx,wy)>=.80 and max(wx,wy)/min(wx,wy)<=1.45:
                if x[3]<=y[1]:edges.add((a["id"],b["id"]))
                elif y[3]<=x[1]:edges.add((b["id"],a["id"]))
            elif oy/min(x[3]-x[1],y[3]-y[1])>=.65 and max(wx,wy)/min(wx,wy)<=1.45:
                if x[2]+2000<=y[0]:edges.add((a["id"],b["id"]))
                elif y[2]+2000<=x[0]:edges.add((b["id"],a["id"]))
    remaining={u["id"] for u in units};order=[]
    while remaining:
        free=sorted(remaining-{b for a,b in edges if a in remaining})
        if len(free)!=1:return None,[list(e) for e in sorted(edges)]
        k=free[0];remaining.remove(k);order.append(k)
    return order,[list(e) for e in sorted(edges)]


def reorder(a: JSON,source: Provenance,index: LineIndex,semantic: Any) -> tuple[JSON,JSON|None]:
    """Use verified line positions to order source slices, including within a
    slice when the OCR line sequence contradicts physical column flow."""
    refs=[s for c in a["chunks"] for s in c["source_regions"]]
    if not refs or len(a["pages"])!=1:return a,None
    if len(refs)>24:return a,{"status":"held","reason":"bounded_order_graph_limit"}
    if a.get("display_headings") or a.get("v14_2_nested_sections") or any(c.get("subheading") or c.get("subheading_source_regions") for c in a["chunks"]):
        return a,{"status":"held","reason":"structured_subheading_order"}
    if any(set(c)-{"id","position","subheading","text","pages","source_regions"} for c in a["chunks"]):
        return a,{"status":"held","reason":"extra_chunk_metadata"}
    source.verify(a);fs=index.article(a,source)
    if not complete(fs):return a,{"status":"held","reason":"incomplete_exact_line_evidence"}
    units=[];used=set();line_orders={};split=set()
    for s in refs:
        k=slice_id(s);f=fs[k]
        if used&f.ids:return a,{"status":"held","reason":"duplicate_printed_line_in_story"}
        used|=f.ids;bs=f.boxes
        env=(min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs))
        physical=sorted(f.lines,key=lambda l:(l["box"][1],l["box"][0],l["id"]))
        for x,y in zip(physical,physical[1:]):
            b,c=tuple(x["box"]),tuple(y["box"])
            # Allow small ascender/descender boundary contact but never
            # treat separate horizontal lanes as one vertical sequence.
            overlap=max(0,min(b[2],c[2])-max(b[0],c[0]))
            if overlap<.55*min(b[2]-b[0],c[2]-c[0]) or b[3]>c[1]+.1*min(b[3]-b[1],c[3]-c[1]):
                return a,{"status":"held","reason":"unit_contains_multiple_or_overlapping_lanes"}
        line_orders[k]=physical
        if [l["id"] for l in physical]!=[l["id"] for l in f.lines]:split.add(k)
        units.append({"id":k,"page":s["page"],"box":env,"text":source.text(s)})
    order,edges=graph_order(units);current=[u["id"] for u in units]
    if order is None:return a,{"status":"held","reason":"non_unique_or_cyclic_reading_order","edges":edges}
    if order==current and not split:return a,{"status":"verified","order":order,"edges":edges}
    by={slice_id(s):s for s in refs}
    # Model sees individual line units only for actually reversed source
    # slices. All other units remain intact. Source-ID permutation is exact.
    prompt=[];wanted=[];parts={}
    for u in units:
        k=u["id"];s=by[k]
        if k not in split:
            prompt.append({**u,"box":normalized(u["box"])});parts[k]=[k]
            continue
        f=fs[k];parts[k]=[]
        for l in f.lines:
            ident=k+"@"+l["id"]
            prompt.append({"id":ident,"page":s["page"],"box":normalized(tuple(l["box"])),
                           "text":source.text({**s,"start":l["start"],"end":l["end"]})})
        parts[k]=[k+"@"+l["id"] for l in line_orders[k]]
    wanted=[i for k in order for i in parts[k]]
    if len(prompt)>48:return a,{"status":"held","reason":"bounded_line_order_limit"}
    if semantic.order(a,prompt,wanted)!="reorder":
        return a,{"status":"held","reason":"semantic_order_not_confirmed","edges":edges,"proposal":wanted}
    result=deepcopy(a);pos=0
    for i,c in enumerate(result["chunks"],1):
        count=len(c["source_regions"]);selected=order[pos:pos+count];pos+=count
        rows=[]
        for k in selected:
            s=by[k]
            if k in split:
                rows.extend({**deepcopy(s),"start":l["start"],"end":l["end"]} for l in line_orders[k])
            else:rows.append(deepcopy(s))
        c["source_regions"]=rows;c["text"]="\n\n".join(source.text(s) for s in rows)
        c["pages"]=sorted({s["page"] for s in rows});c["position"]=i
        c["id"]=sha256(json.dumps([result["id"],VERSION,i,rows],sort_keys=True).encode()).hexdigest()
    source.verify(result)
    # Every original physical line and original line text interval occurs
    # once after restructuring, even when a region has been split.
    new_fs=index.article(result,source)
    def inventory(values):return Counter((l["id"],l["start"],l["end"]) for f in values.values() for l in f.lines)
    if not complete(new_fs) or inventory(fs)!=inventory(new_fs):
        raise ValueError("reading order changed source line inventory")
    return result,{"status":"reordered","old_order":current,"order":order,"edges":edges,
                   "line_units_reordered":sorted(split),"line_order":wanted}


def line_ownership(old: JSON,new: JSON,old_source: Provenance,new_source: Provenance,
                   index: LineIndex,panel: PrintedPanelEvidence) -> JSON:
    """V14.2 rules first; alternate proof only for exact coincident printed lines."""
    try:return ownership_evidence(old,new,old_source,new_source,panel)
    except OwnershipRejected as e:
        if str(e)!="insufficient same-page body containment":raise
        original=e.evidence
    if original.get("native_line_coverage") is not None and original["native_line_coverage"]<.90:
        raise OwnershipRejected("native source line identities do not match",original)
    old_source.verify(old,assets=True);new_source.verify(new,assets=True)
    if not set(old["pages"])<=set(new["pages"]):raise ValueError("existing pages absent")
    heads=[(new["headline_source"],new["headline"])]
    heads.extend((s,new_source.resolve(s)["text"]) for x in new.get("continuation_sources",[])
                 if (s:=x.get("destination_headline_source")))
    title=max((ratio(old["headline"],t) for h,t in heads if coincident(old["headline_source"],h)),default=0.)
    if title<.67:raise OwnershipRejected("line replacement lacks coincident printed title",original)
    a,b=index.article(old,old_source),index.article(new,new_source)
    if not (complete(a) and complete(b) and identities(a)<=identities(b)):
        raise OwnershipRejected("exact printed line containment not established",original)
    def line_text(record,src,fs):
        out={}
        for c in record["chunks"]:
            for s in c["source_regions"]:
                r=src.resolve(s)
                for l in fs[slice_id(s)].lines:
                    text=normalized_tokens(r["text"][l["start"]:l["end"]])
                    if l["id"] in out and out[l["id"]]!=text:raise ValueError("conflicting line OCR")
                    out[l["id"]]=text
        return out
    x,y=line_text(old,old_source,a),line_text(new,new_source,b)
    if any(y.get(k)!=t for k,t in x.items()):
        raise OwnershipRejected("exact line texts differ; prior OCR gate remains authoritative",original)
    if any(numbers(t)-numbers(page_text(new).get(p,"")) for p,t in page_text(old).items()):
        raise OwnershipRejected("printed numbers not preserved",original)
    if any(compact(h) not in compact(body(new)+" "+" ".join(subheads(new))) for h in subheads(old)):
        raise OwnershipRejected("existing subheadings not preserved",original)
    if old["headline_source"]["page"]==new["headline_source"]["page"] and len(compact(body(new)))<=1.02*len(compact(body(old))):
        raise OwnershipRejected("no verified extra body/front identity",original)
    cov={p:textual_coverage(t,page_text(new).get(p,"")) for p,t in page_text(old).items()}
    if min(cov.values())<.84:raise OwnershipRejected("body text coverage too low",original)
    return {**original,"title_similarity":title,"min_text_coverage":min(cov.values()),
            "line_ownership_proof":{"identities":sorted(x),"old_count":len(x),"new_count":len(y),
                                    "same_text":True,"prior_rectangle_evidence":original}}


def record_lines(a: JSON,source: Provenance,index: LineIndex) -> tuple[list[JSON],bool]:
    fs=index.article(a,source)
    heads=[a["headline_source"]]+[x["destination_headline_source"] for x in a.get("continuation_sources",[]) if x.get("destination_headline_source")]
    hs=[index.slice(source,h) for h in heads]
    return [l for f in [*fs.values(),*hs] for l in f.lines],complete(fs) and all(f.exact for f in hs)


def graph_reconstruct(report: JSON,proposals: list[JSON],maps: dict[str,Provenance],
                      index: LineIndex,panel: PrintedPanelEvidence,semantic: Any) -> JSON:
    """Atomic V15 ownership graph: plan every replacement, then commit.
    Every proposed article already passed the exact V13 recovery validator.
    Rectangles remain conservative fallbacks, not evidence of distinct content.
    """
    out=deepcopy(report);records={a["candidate_id"]:a for a in out["articles"]}
    if len(records)!=len(out["articles"]):raise ValueError("duplicate input candidate ids")
    planned={};audit=[];counts=Counter(a["candidate_id"] for a in proposals)
    for raw in proposals:
        cid=raw["candidate_id"];row={"candidate_id":cid,"status":"held","conflicts":[],"rectangle_false_conflicts":[]}
        try:
            if counts[cid]!=1 or cid in records:raise ValueError("duplicate recovery candidate")
            maps["recovery"].verify(raw,assets=True)
            before=[old for old in records.values() if rectangle_conflict(old,raw)]
            new,proof=panel.prepare(raw,records,maps);row["panel_cleanup"]=proof
            if proof["excluded"]:
                maps["recovery"].verify(new,assets=True)
                decision=semantic.coherent(new,{"panels":proof["panels"],"excluded_region_ids":[x["source"]["region_id"] for x in proof["excluded"]]})
                row["panel_coherence"]=decision
                if decision!="coherent":raise ValueError("cleaned story coherence not confirmed")
            # Prioritize disputed candidate line replay budget ahead of ordinary accepted records.
            record_lines(new,maps["recovery"],index)
            affected=[]
            for old in records.values():
                if not set(old["pages"])&set(new["pages"]):continue
                conflict,why=geometry_conflict(old,new,maps,index)
                if conflict:affected.append(old)
                elif rectangle_conflict(old,new):
                    row["rectangle_false_conflicts"].append({"candidate_id":old["candidate_id"],"reason":why})
            if not affected:
                # Existing V14.2 physical-cleanup path, or exact disjoint line
                # ownership path, both with independent semantic confirmation.
                if not before:raise ValueError("not a previously conflicting validated proposal")
                if not proof["excluded"]:
                    if not row["rectangle_false_conflicts"]:raise ValueError("no positive line disjointness proof")
                    if not record_lines(new,maps["recovery"],index)[1]:raise ValueError("new article line alignment incomplete")
                    if semantic.coherent(new,{"disjoint_multipolygon_conflicts":row["rectangle_false_conflicts"]})!="coherent":
                        raise ValueError("distinct article semantic coherence not confirmed")
            retired=[]
            for old in affected:
                entry={"existing_candidate_id":old["candidate_id"]};row["conflicts"].append(entry)
                src=source_for(old,maps)
                try:
                    cleaned,excluded=panel.partition_old(old,new,src)
                    if excluded:entry["excluded_old_regions"]=excluded
                    ev=line_ownership(cleaned,new,src,maps["recovery"],index,panel)
                    entry["evidence"]=ev
                except (ValueError,KeyError,TypeError) as e:
                    entry["reason"]=str(e)
                    if isinstance(e,OwnershipRejected):entry["evidence"]=e.evidence
                    raise
                decision=semantic.same_story(cleaned,new,ev);entry["semantic_decision"]=decision
                if decision!="same_story":raise ValueError("semantic ownership not confirmed")
                retired.append((cleaned,src))
            result=preserve_assets(new,retired,maps["recovery"])
            sections=[e["evidence"]["nested_heading_proof"] for e in row["conflicts"] if e.get("evidence",{}).get("nested_heading_proof")]
            if sections:
                result["v14_2_nested_sections"]=[s for s in sections if s["heading_relationship"]=="nested_subheading"]
                result["v14_2_navigation_markers"]=[s for s in sections if s["heading_relationship"]=="continuation_marker"]
            ids={a["candidate_id"] for a,_ in retired}
            result["v15_ownership"]={"replaced_candidate_ids":sorted(ids),"method":semantic.name}
            planned[cid]=(result,ids,row);row["status"]="planned"
        except (ValueError,KeyError,TypeError) as e:row["reason"]=str(e)
        audit.append(row)
    collisions=set()
    for i,(cid,(a,ids,_)) in enumerate(planned.items()):
        for other,(b,bids,_) in list(planned.items())[i+1:]:
            if ids&bids or geometry_conflict(a,b,maps,index)[0] or geometry_conflict(b,a,maps,index)[0]:
                collisions.update((cid,other))
    for cid,(new,ids,row) in planned.items():
        if cid in collisions:
            row.update(status="held",reason="competing_ownership_graph_claims");continue
        for ident in sorted(ids):
            out["review"].append({"type":"article","reason":"v15_superseded_source_fragment","article_id":ident,
                                  "replacement_candidate_id":cid,"validated_fragment":records.pop(ident)})
        excluded=[x for c in row["conflicts"] for x in c.get("excluded_old_regions",[])]
        excluded+=row.get("panel_cleanup",{}).get("excluded",[])
        if excluded:out["review"].append({"type":"article","reason":"v15_excluded_source_regions","article_id":cid,"excluded":excluded})
        records[cid]=new;row["status"]="accepted"
        for r in out["review"]:
            if r.get("reason")=="v13_conflicting_existing_story" and r.get("article_id")==cid:
                r["v15_resolution"]={"status":"resolved","retired_candidate_ids":sorted(ids)}
    order_audit=[]
    for cid,a in list(records.items()):
        src=source_for(a,maps)
        try:
            edited,event=deduplicate(a,src,index)
            if event:
                event["candidate_id"]=cid;order_audit.append(event)
                if event["status"]=="held":
                    out["review"].append({"type":"article","reason":"v15_duplicate_line_review","article_id":cid,"evidence":event})
                if event["status"]=="deduplicated":
                    out["review"].append({"type":"article","reason":"v15_duplicate_printed_lines","article_id":cid,
                        "validated_fragment":a,"removed":event["removed"]})
            records[cid]=edited
            ordered,e=reorder(edited,src,index,semantic)
            records[cid]=ordered
            if e:
                e["candidate_id"]=cid;order_audit.append(e)
                if e["status"]=="held":out["review"].append({"type":"article","reason":"v15_reading_order_review","article_id":cid,"evidence":e})
        except (ValueError,KeyError,TypeError) as e:
            order_audit.append({"candidate_id":cid,"status":"held","reason":str(e)})
            out["review"].append({"type":"article","reason":"v15_source_proof_review","article_id":cid,"detail":str(e)})
    out["articles"]=list(records.values());refresh(out)
    out["diagnostics"]["v15_reconstruction"]={"version":VERSION,"ownership":audit,"reading_order":order_audit}
    return out


def deduplicate(a: JSON,source: Provenance,index: LineIndex) -> tuple[JSON,JSON|None]:
    """Retire repeated *same physical* line intervals inside one existing article.
    Text alone cannot trigger deduplication. Structured chunks stay unchanged.
    """
    if a.get("display_headings") or a.get("v14_2_nested_sections") or any(c.get("subheading") or c.get("subheading_source_regions") for c in a["chunks"]):
        return a,None
    if any(set(c)-{"id","position","subheading","text","pages","source_regions"} for c in a["chunks"]):return a,None
    source.verify(a);fs=index.article(a,source)
    if not complete(fs):return a,None
    seen={};removed=[];result=deepcopy(a);chunks=[]
    for c in result["chunks"]:
        refs=[]
        for s in c["source_regions"]:
            r=source.resolve(s);ls=fs[slice_id(s)].lines
            groups=[];current=[]
            for l in ls:
                text=r["text"][l["start"]:l["end"]];k=l["id"];bb=tuple(l["box"])
                if k in seen:
                    prior,oldbox=seen[k]
                    if normalized_tokens(prior)!=normalized_tokens(text) or ioa(oldbox,bb)<.95 or min(area(oldbox),area(bb))/max(area(oldbox),area(bb))<.85:
                        return a,{"status":"held","reason":"same_printed_line_has_conflicting_ocr_or_geometry"}
                    removed.append({"source":{**s,"start":l["start"],"end":l["end"]},"text":text,
                                    "line_id":k,"mapping_sha256":source.digest})
                    if current:groups.append(current);current=[]
                else:
                    seen[k]=(text,bb);current.append(l)
            if current:groups.append(current)
            if len(groups)==1 and len(groups[0])==len(ls):refs.append(s)
            else:
                for g in groups:refs.append({**s,"start":g[0]["start"],"end":g[-1]["end"]})
        if refs:
            c["source_regions"]=refs;c["text"]="\n\n".join(source.text(s) for s in refs)
            c["pages"]=sorted({s["page"] for s in refs});chunks.append(c)
    if not removed:return a,None
    if not chunks or {p for c in chunks for p in c["pages"]}!={p for c in a["chunks"] for p in c["pages"]}:
        return a,{"status":"held","reason":"deduplication_would_erase_body_page"}
    result["chunks"]=chunks
    for i,c in enumerate(chunks,1):
        c["position"]=i;c["id"]=sha256(json.dumps([result["id"],VERSION,i,c["source_regions"]],sort_keys=True).encode()).hexdigest()
    source.verify(result)
    return result,{"status":"deduplicated","removed":removed}


def mapping_graph(report: JSON,maps: dict[str,Provenance],index: LineIndex,pdf_hash: str,
                  raw_maps: dict[str,JSON]|None=None) -> JSON:
    """Canonical physical line -> article ownership graph and per-role MultiPolygons.
    Candidate/accepted/unknown ownership is explicit. No convex hull.
    """
    graph={"version":VERSION,"pdf_sha256":pdf_hash,"coordinate_system":"normalized_top_left_y_down",
           "native_lines":[{**l,"box":normalized(tuple(l["box"]))} for p in index.native.values() for l in p],
           "regions":[],"articles":[],"ownership_edges":[],"review":[]}
    claims=defaultdict(set)
    for a in report["articles"]:
        src=source_for(a,maps);cid=a["candidate_id"];roles=defaultdict(list);refs=[]
        def add(role,s,source=src):
            f=index.slice(source,s);p=s["page"]
            row={"role":role,"source":deepcopy(s),"mapping_sha256":source.digest,"quality":f.quality,
                 "line_ids":sorted(f.ids),"reason":f.reason}
            refs.append(row)
            if not f.lines:return
            roles[(p,role)].extend(f.boxes)
            if f.exact:
                for l in f.lines:
                    claims[l["id"]].add(cid)
                    graph["ownership_edges"].append({"line_id":l["id"],"candidate_id":cid,"role":role,
                        "source":{**s,"start":l["start"],"end":l["end"]},"mapping_sha256":source.digest})
        try:
            src.verify(a)
            add("headline",a["headline_source"])
            for link in a.get("continuation_sources",[]):
                if link.get("destination_headline_source"):add("continuation_headline",link["destination_headline_source"])
            for c in a["chunks"]:
                for s in c["source_regions"]:add("body",s)
                for s in c.get("subheading_source_regions",[]):add("subheading",s)
            for d in a.get("display_headings",[]):
                for s in d.get("source_regions",[]):add("subheading",s)
            for asset in a["assets"]:
                dig=a.get("v14_asset_source_mapping_sha256",{}).get(asset["region_id"],src.digest)
                owner=next((m for m in maps.values() if m.digest==dig),None)
                if owner is None:raise ValueError("asset source mapping unknown")
                owner.resolve(asset)
                roles[(asset["page"],"photo")].append(grid_box(asset["bbox_normalized"]))
                refs.append({"role":"photo","source":deepcopy(asset),"mapping_sha256":owner.digest,"quality":"verified_crop"})
                cap=asset.get("caption")
                if isinstance(cap,dict) and cap.get("region_id"):
                    add("caption",cap,owner)
            # Geometry for V14.2 nested headings remains independent source.
            for d in a.get("v14_2_nested_sections",[])+a.get("v14_2_navigation_markers",[]):
                owner=next((m for m in maps.values() if m.digest==d.get("nested_mapping_sha256")),None)
                if owner and d.get("nested_headline_source"):add(d["heading_relationship"],d["nested_headline_source"],owner)
            pages=[]
            for p in sorted({p for p,_ in roles}):
                parts={role:polygon_union(bs) for (q,role),bs in roles.items() if q==p}
                occupied=[b for (q,role),bs in roles.items() if q==p and role!="photo" for b in bs]
                pages.append({"page":p,"roles":parts,"text_multipolygon":polygon_union(occupied)})
            # Line-level DAG: exact lines within a continuous source slice are
            # ordered only if physical vertical flow independently agrees.
            line_edges=[]
            for row in refs:
                if row["role"]!="body" or row["quality"]!="exact_text_lines":continue
                f=index.slice(src,row["source"])
                for x,y in zip(f.lines,f.lines[1:]):
                    bx,by=tuple(x["box"]),tuple(y["box"])
                    ox=max(0,min(bx[2],by[2])-max(bx[0],by[0]))
                    if bx[3]<=by[1] and ox>=.70*min(bx[2]-bx[0],by[2]-by[0]):
                        line_edges.append([x["id"],y["id"]])
            exact=all(r["quality"] in {"exact_text_lines","verified_crop"} for r in refs)
            graph["articles"].append({"candidate_id":cid,"pages":pages,"refs":refs,"line_reading_edges":line_edges,
                    "exact_text_geometry":exact,"verification_status":"exact_line_geometry" if exact else "legacy_geometry_incomplete"})
            if not exact:
                graph["review"].append({"candidate_id":cid,"reason":"incomplete_line_geometry",
                    "regions":[r["source"]["region_id"] for r in refs if r["quality"] not in {"exact_text_lines","verified_crop"}]})
        except (ValueError,KeyError,TypeError) as e:
            graph["review"].append({"candidate_id":cid,"reason":"article_geometry_incomplete","detail":str(e)})
    for lid,owners in claims.items():
        if len(owners)>1:graph["review"].append({"reason":"multi_article_printed_line_claim","line_id":lid,"candidate_ids":sorted(owners)})
    # Keep all raw layout regions (even unused/unassigned) in the canonical map.
    used={(e["mapping_sha256"],e["source"]["region_id"]) for e in graph["ownership_edges"]}
    for name,src in maps.items():
        for r in src.regions.values():
            if r.get("kind")=="picture":
                try:
                    graph["regions"].append({"map":name,"mapping_sha256":src.digest,"region_id":r["id"],"page":r["page"],"kind":"picture",
                         "quality":"crop_only","source_bbox_normalized":r["bbox_normalized"],
                         "multipolygon":polygon_union([grid_box(r["bbox_normalized"])])})
                except (KeyError,ValueError,TypeError) as e:
                    graph["review"].append({"map":name,"region_id":r["id"],"reason":"picture_geometry_invalid","detail":str(e)})
                continue
            if not r.get("text"):continue
            try:
                f=index.region(src,r,allow_ocr=False)
                row={"map":name,"mapping_sha256":src.digest,"region_id":r["id"],"page":r["page"],"kind":r.get("kind"),
                     "quality":f.quality,"reason":f.reason,"line_ids":sorted(f.ids),
                     "multipolygon":polygon_union(f.boxes),"source_bbox_normalized":r["bbox_normalized"],
                     "line_observations":[{**l,"box":normalized(tuple(l["box"]))} for l in f.lines],
                     "has_exact_owner":(src.digest,r["id"]) in used}
                if not f.lines:
                    b=grid_box(r["bbox_normalized"])
                    # Hints only: not assigned ownership; a broad region can enclose unrelated text.
                    candidates=[l for l in index.native[r["page"]] if in_box(tuple(l["box"]),b)>=.85]
                    row["unverified_native_line_candidates"]=[l["id"] for l in candidates]
                    # This visualization is expressly not certified ownership.
                    row["unverified_candidate_multipolygon"]=polygon_union([tuple(l["box"]) for l in candidates])
                graph["regions"].append(row)
            except (ValueError,KeyError,TypeError) as e:
                graph["regions"].append({"map":name,"mapping_sha256":src.digest,"region_id":r["id"],"page":r["page"],
                    "kind":r.get("kind"),"quality":"unverified","source_bbox_normalized":r.get("bbox_normalized"),"reason":str(e)})
                graph["review"].append({"map":name,"region_id":r["id"],"reason":"region_geometry_invalid","detail":str(e)})
    graph["candidate_region_edges"]=[]
    if raw_maps:
        for name,m in raw_maps.items():
            source=maps[name]
            for p in m["pages"]:
                for a in p.get("articles",[]):
                    refs=[("headline",a.get("headline_region_id"))]
                    refs.extend(("body",rid) for rid in a.get("block_ids",[]))
                    refs.extend(("photo",rid) for rid in a.get("photo_ids",[]))
                    refs.extend(("subheading",x.get("subheading_region_id")) for x in a.get("sections",[]))
                    for role,rid in sorted(set((role,rid) for role,rid in refs if rid)):
                        r=source.regions.get(rid)
                        if r is None:continue
                        f=index.region(source,r,allow_ocr=False) if r.get("text") else Footprint("crop_only",[])
                        graph["candidate_region_edges"].append({"map":name,"mapping_sha256":source.digest,
                          "candidate_id":a["id"],"region_id":rid,"role":role,"status":"proposed_not_accepted",
                          "quality":f.quality,"line_ids":sorted(f.ids)})
    graph["ocr_line_inventory"]=[{**l,"box":normalized(tuple(l["box"]))} for ls in index.observations.values() for l in ls]
    graph["line_inventory_stats"]=dict(index.stats);graph["ocr_errors"]=index.errors
    return graph
