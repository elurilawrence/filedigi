"""Printed panel evidence and numeric certificates for source-validated recovery.

No issue-specific coordinates or expected article text. Operates only on whole
validated source slices and actual vector rules from the hash-verified PDF.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from typing import Any

import pymupdf
from andhra_reconstruction_v14 import (
    JSON,Box,Provenance,area,rect,intersect,union_area,body_boxes,compact,ratio,
    numbers,coincident,source_for
)

PANEL_VERSION="14.2"
NUM=re.compile(r"\d+(?:[.,:/-]\d+)*")
PAD=.006


def contained(a: Box,b: Box) -> float:
    """Share of box A physically inside B."""
    i=intersect(a,b)
    return area(i)/area(a) if i else 0.


def horizontal_overlap(a: Box,b: Box) -> float:
    return max(0.,min(a[2],b[2])-max(a[0],b[0]))/min(a[2]-a[0],b[2]-b[0])


def expanded(a: Box,pad: float=PAD) -> Box:
    return max(0,a[0]-pad),max(0,a[1]-pad),min(1,a[2]+pad),min(1,a[3]+pad)


def normalize_box(values: Any,w: float,h: float) -> Box:
    return rect([float(x)/d for x,d in zip(values,(w,h,w,h))])


@dataclass(frozen=True)
class PageRules:
    frames: tuple[Box,...]
    horizontal: tuple[Box,...]
    vertical: tuple[Box,...]


def read_rules(page: pymupdf.Page) -> PageRules:
    """Only actual drawn strokes. No inferred white-space box or image rectangle."""
    if page.rotation:raise ValueError("panel geometry requires unrotated source page")
    w,h=page.rect.width,page.rect.height
    frames=set();horizontal=set();vertical=set()
    def normalized(values):
        # Stroked line can have zero thickness; keep its geometric endpoints.
        x0,y0,x1,y1=map(float,values)
        return (max(0,x0/w),max(0,y0/h),min(1,x1/w),min(1,y1/h))
    for d in page.get_drawings():
        if d.get("type") not in {"s","fs"} or not d.get("color") or (d.get("width") or 0)<=0:
            continue
        for item in d["items"]:
            if item[0]=="re":
                a=normalized(item[1]);dw,dh=a[2]-a[0],a[3]-a[1]
                if dw>=.08 and dh>=.055 and dw*dh<=.78:frames.add(a)
            elif item[0]=="l":
                p,q=item[1:3];a=normalized((min(p.x,q.x),min(p.y,q.y),max(p.x,q.x),max(p.y,q.y)))
                dw,dh=a[2]-a[0],a[3]-a[1]
                if dh<=.0018 and dw>=.07:horizontal.add(a)
                if dw<=.002 and dh>=.055:vertical.add(a)
    return PageRules(tuple(sorted(frames)),tuple(sorted(horizontal)),tuple(sorted(vertical)))


def destination_heads(article: JSON) -> list[JSON]:
    return [article["headline_source"]]+[link["destination_headline_source"]
       for link in article.get("continuation_sources",[]) if link.get("destination_headline_source")]


def box_union(boxes: list[Box]) -> Box:
    return min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)


def enclosing_frame(head: Box,body: list[Box],rules: PageRules) -> Box|None:
    candidates=[]
    for f in rules.frames:
        # The title may slightly overhang the top stroke in a decorative label.
        if not (f[0]-PAD<=head[0] and head[2]<=f[2]+PAD
                and f[1]-0.04<=(head[1]+head[3])/2<=f[1]+.31*(f[3]-f[1])
                and head[3]<f[3]):
            continue
        inside=[b for b in body if contained(b,expanded(f))>=.98]
        if len(set(inside))<2:continue
        if union_area(inside)<.06*area(f):continue
        candidates.append(f)
    if not candidates:return None
    candidates.sort(key=area)
    # Prefer the tightest explicit story enclosure, never a page-wide union.
    return candidates[0]


def bottom_band(head: Box,body: list[Box],rules: PageRules) -> Box|None:
    if not body:return None
    envelope=box_union(body)
    left=min(head[0],envelope[0]);right=max(head[2],envelope[2])
    eligible=[]
    for r in rules.horizontal:
        y=r[1]
        if y<head[3]+.035 or y>envelope[3]+.027:continue
        if max(0,min(right,r[2])-max(left,r[0]))<.88*(right-left):continue
        if any(b[1]<y-PAD and b[3]>y+PAD for b in body):continue
        eligible.append(r)
    if not eligible:return None
    r=min(eligible,key=lambda x:x[1])
    # All currently owned body boxes in this band must fit below the headline.
    if any(b[3]>r[1]+PAD for b in body):return None
    return (max(0,left-PAD),max(0,head[1]-PAD),min(1,right+PAD),min(1,r[1]+PAD))


class PrintedPanelEvidence:
    """PDF hash verified by the caller; original maps and exact slices remain authority."""
    name=PANEL_VERSION
    def __init__(self,doc: pymupdf.Document,edition: str):
        self.doc=doc;self.edition=edition
        self.cache: dict[int,PageRules]={}
        self.tokens: dict[int,list[tuple[str,Box,tuple]]]={}
        self.body_lines: dict[int,list[tuple[tuple[int,int],Box]]]={}
    def rules(self,p: int) -> PageRules:
        if p not in self.cache:self.cache[p]=read_rules(self.doc[p-1])
        return self.cache[p]
    def numeric_tokens(self,page: int) -> list[tuple[str,Box,tuple]]:
        if page not in self.tokens:
            from andhra_glyph_v12 import source_tokens
            p=self.doc[page-1]
            found=[]
            for tok in source_tokens(p,self.edition):
                match=tok.numeric
                if match is not None:
                    found.append((match.group(),normalize_box(tok.box,p.rect.width,p.rect.height),tok.identity))
            self.tokens[page]=found
        return self.tokens[page]

    def line_containment(self,old: JSON,new: JSON) -> JSON|None:
        """Alternative to loose detector envelope: certify every printed body line."""
        from andhra_recovery_v13 import lines_of,body_lines
        old_boxes=body_boxes(old);new_boxes=body_boxes(new)
        result={}
        for p in sorted({q for q,_ in old_boxes}):
            if p not in self.body_lines:
                page=self.doc[p-1]
                self.body_lines[p]=[((l["block"],l["line"]),normalize_box(l["box"],page.rect.width,page.rect.height))
                                    for l in body_lines(lines_of(page))]
            own=[b for q,b in old_boxes if q==p];fresh=[b for q,b in new_boxes if q==p]
            if not fresh:return None
            selected=[(ident,b) for ident,b in self.body_lines[p] if max(contained(b,a) for a in own)>=.80]
            if len(selected)<2:return None
            cover=[union_area([i for a in fresh if (i:=intersect(a,b))])/area(b) for _,b in selected]
            if min(cover)<.96:return None
            result[str(p)]={"line_count":len(selected),"minimum_line_coverage":min(cover),
                            "native_line_ids":[list(i) for i,_ in selected]}
        return result or None

    def partition_old(self,old: JSON,new: JSON,source: Provenance) -> tuple[JSON,list[JSON]]:
        """Remove old wrongly assigned whole regions only from a certified parent frame.

        Old records stay unchanged unless the complete replacement is accepted;
        excluded regions are retained with source offsets for review.
        """
        frames={x["page"]:tuple(x["enclosing_frame"]) for x in new.get("v14_2_panel_cleanup",{}).get("panels",[])
                if x.get("enclosing_frame")}
        head=old["headline_source"];f=frames.get(head["page"])
        if f is None or contained(rect(head["bbox_normalized"]),expanded(f))<.98:return old,[]
        source.verify(old,assets=True)
        result=deepcopy(old);chunks=[];excluded=[]
        for c in result["chunks"]:
            keep=[]
            for x in c["source_regions"]:
                b=rect(x["bbox_normalized"])
                if x["page"]==head["page"]:
                    hit=contained(b,expanded(f))
                    if .02<hit<.98:raise ValueError("old source region crosses certified parent frame")
                    if hit<=.02:
                        excluded.append({"source":deepcopy(x),"text":source.text(x),"mapping_sha256":source.digest,
                                         "reason":"old_region_outside_certified_parent_frame","frame":f})
                        continue
                keep.append(x)
            if len(keep)!=len(c["source_regions"]) and (c.get("subheading") or c.get("subheading_source_regions")):
                raise ValueError("old structured heading chunk crosses parent frame")
            if keep:
                c["source_regions"]=keep;c["text"]="\n\n".join(source.text(x) for x in keep)
                c["pages"]=sorted({x["page"] for x in keep});chunks.append(c)
        if not excluded:return old,[]
        if not chunks or {p for p,_ in body_boxes(old)}!={p for c in chunks for p in c["pages"]}:
            raise ValueError("old frame exclusion would erase a body page")
        for asset in old["assets"]:
            if asset["page"]==head["page"] and contained(rect(asset["bbox_normalized"]),expanded(f))<.98:
                raise ValueError("old photo outside certified parent frame")
        result["chunks"]=chunks
        for i,c in enumerate(chunks,1):c["position"]=i
        source.verify(result,assets=True)
        return result,excluded

    def prepare(self,new: JSON,records: dict[str,JSON],maps: dict[str,Provenance]) -> tuple[JSON,JSON]:
        """Exclude complete foreign slices only when an independently printed frame proves it."""
        source=maps["recovery"];source.verify(new,assets=True)
        heads=destination_heads(new)
        by_page={h["page"]:h for h in heads[1:]}
        exclusions={};panel_rows=[]
        for p,h in by_page.items():
            hb=rect(h["bbox_normalized"])
            bodies=[b for q,b in body_boxes(new) if q==p]
            if not bodies:continue
            rules=self.rules(p)
            frame=enclosing_frame(hb,bodies,rules)
            panel_rows.append({"page":p,"enclosing_frame":frame})
            foreign=[]
            for f in rules.frames:
                # A separate boxed article outside the primary headline's horizontal extent.
                if not (f[0]>=hb[2]+.008 or f[2]<=hb[0]-.008):continue
                owners=[]
                for old in records.values():
                    oh=old["headline_source"]
                    if oh["page"]!=p or contained(rect(oh["bbox_normalized"]),expanded(f))<.98:continue
                    if coincident(oh,h):continue
                    # Confirm entire existing record is truly in that other box.
                    ob=[b for q,b in body_boxes(old) if q==p]
                    if not ob or min(contained(b,expanded(f)) for b in ob)<.97:continue
                    try:source_for(old,maps).verify(old,assets=True)
                    except (ValueError,KeyError,TypeError):continue
                    owners.append(old["candidate_id"])
                if owners:foreign.append((f,owners))
            for c in new["chunks"]:
                for s in c["source_regions"]:
                    if s["page"]!=p:continue
                    b=rect(s["bbox_normalized"]);reason=None
                    if frame:
                        hit=contained(b,expanded(frame))
                        if hit<=.02:reason={"kind":"outside_enclosing_printed_frame","frame":frame}
                        elif hit<.98:
                            raise ValueError("body source crosses certified story frame; region-level split required")
                    if reason is None:
                        for f,owners in foreign:
                            hit=contained(b,expanded(f))
                            if hit>=.98:
                                reason={"kind":"separate_boxed_article","frame":f,"existing_owner_ids":owners}
                                break
                            if .10<hit<.98:raise ValueError("source crosses independent printed article box")
                    if reason:exclusions[(p,s["region_id"],s.get("start"),s.get("end"))]=reason
        if not exclusions:return deepcopy(new),{"panels":panel_rows,"excluded":[]}
        result=deepcopy(new);removed=[];chunks=[]
        for c in result["chunks"]:
            keep=[]
            for s in c["source_regions"]:
                key=(s["page"],s["region_id"],s.get("start"),s.get("end"))
                why=exclusions.get(key)
                if why:removed.append({"source":deepcopy(s),"text":source.text(s),"reason":why,
                                       "mapping_sha256":source.digest})
                else:keep.append(s)
            if len(keep)!=len(c["source_regions"]) and (c.get("subheading") or c.get("subheading_source_regions")):
                raise ValueError("cannot remove part of structured heading chunk")
            if keep:
                c["source_regions"]=keep;c["text"]="\n\n".join(source.text(s) for s in keep)
                c["pages"]=sorted({s["page"] for s in keep})
                chunks.append(c)
        if not chunks or {p for p,_ in body_boxes(new)}!={p for c in chunks for p in c["pages"]}:
            raise ValueError("panel trimming would erase a source body page")
        if len(compact(" ".join(c["text"] for c in chunks)))<200:
            raise ValueError("remaining story too short after panel cleanup")
        for asset in result["assets"]:
            for row in removed:
                if asset["page"]!=row["source"]["page"]:continue
                covered=contained(rect(asset["bbox_normalized"]),expanded(tuple(row["reason"]["frame"])))
                kind=row["reason"]["kind"]
                if (kind=="outside_enclosing_printed_frame" and covered<.98) or (kind=="separate_boxed_article" and covered>.10):
                    raise ValueError("photo ownership crosses trimmed panel; review")
        result["chunks"]=chunks
        for i,c in enumerate(chunks,1):
            c["position"]=i;c["id"]=sha256(json.dumps([result["id"],PANEL_VERSION,i,c["source_regions"]],sort_keys=True).encode()).hexdigest()
        source.verify(result,assets=True)
        proof={"panels":panel_rows,"excluded":removed}
        result["v14_2_panel_cleanup"]=proof
        return result,proof

    def nested(self,old: JSON,new: JSON,old_source: Provenance,new_source: Provenance) -> JSON|None:
        """Recognize a small printed internal heading, not an unrelated article."""
        o=old["headline_source"];ob=rect(o["bbox_normalized"]);p=o["page"]
        old_b=[b for q,b in body_boxes(old) if q==p]
        new_b=[b for q,b in body_boxes(new) if q==p]
        if not old_b or not new_b:return None
        # The internal title must be followed by its body immediately in the same column.
        follows=[b for b in old_b if -.006<=b[1]-ob[3]<=.035 and horizontal_overlap(ob,b)>=.80]
        if not follows:return None
        # Require every old body region to be enclosed by the new body's actual union.
        coverage=min(union_area([i for b in new_b if (i:=intersect(a,b))])/area(a) for a in old_b)
        line_proof=None
        if coverage<.96:
            if coverage<.90:return None
            line_proof=self.line_containment(old,new)
            if not line_proof:return None
        for head in destination_heads(new):
            if head["page"]!=p:continue
            hb=rect(head["bbox_normalized"])
            if ob[1]<hb[3]-.012 or (ob[3]-ob[1])>.55*(hb[3]-hb[1]):continue
            rules=self.rules(p)
            frame=enclosing_frame(hb,new_b,rules)
            band=bottom_band(hb,new_b,rules)
            bound=frame or band
            bound_type="enclosing_printed_frame" if frame else "horizontal_printed_divider"
            if bound is None:
                # A tall body region enclosing the old subsection title, and a
                # physical right/left rule lining the same single-column lane.
                containing=[b for b in new_b if contained(ob,expanded(b))>=.98 and horizontal_overlap(hb,b)>=.85]
                for b in containing:
                    lane=[r for r in rules.vertical if (abs(r[0]-b[0])<=.02 or abs(r[0]-b[2])<=.02)
                        and r[1]<=hb[1]+.02 and r[3]>=b[3]-.006]
                    if lane:bound=expanded(box_union([hb,b]));bound_type="printed_vertical_lane";break
            if not bound or contained(ob,expanded(bound))<.98 or any(contained(b,expanded(bound))<.98 for b in old_b):
                continue
            # A horizontal rule cutting through this subsection's immediate
            # heading-to-body transition implies an independent layout boundary.
            if any(ob[3]+.002<r[1]<min(b[1] for b in follows)-.002
                   and max(0,min(ob[2],r[2])-max(ob[0],r[0]))>=.8*(ob[2]-ob[0])
                   for r in rules.horizontal):continue
            marker=compact(old["headline"]) in {compact("మొదటిపేజీ తరువాయి"),compact("మొదటి పేజీ తరువాయి")}
            return {"heading_relationship":"continuation_marker" if marker else "nested_subheading","page":p,"panel":bound,
                    "native_line_containment":line_proof,
                    "panel_type":bound_type,"parent_headline_region_id":head["region_id"],
                    "nested_headline":old["headline"],"nested_headline_source":deepcopy(o),
                    "nested_mapping_sha256":old_source.digest,
                    "body_source_regions":[deepcopy(s) for c in old["chunks"] for s in c["source_regions"]]}
        return None

    def certify_numbers(self,old: JSON,new: JSON,old_source: Provenance,new_source: Provenance,
                        missing: dict[int,dict[str,int]]) -> list[JSON]:
        """Reconcile OCR disagreement only at the same physical printed token.

        Both OCR readings retain their original strings. The candidate's number
        must be independently certified by existing V12 embedded glyph outlines,
        match surrounding text, and lie in both original regions.
        """
        proofs=[];used=set()
        for p,wanted in missing.items():
            remaining=Counter(wanted)
            old_parts=[(s,old_source.text(s)) for c in old["chunks"] for s in c["source_regions"] if s["page"]==p]
            new_parts=[(s,new_source.text(s)) for c in new["chunks"] for s in c["source_regions"] if s["page"]==p]
            tokens=self.numeric_tokens(p)
            for os,ot in old_parts:
                for om in NUM.finditer(ot):
                    value=om.group()
                    if remaining[value]<=0:continue
                    left=ot[max(0,om.start()-56):om.start()]
                    right=ot[om.end():om.end()+56]
                    short_left=len(compact(left))<12
                    if len(compact(right))<12 or len(compact(left))<4:continue
                    alternatives=[]
                    for ns,nt in new_parts:
                        ob,nb=rect(os["bbox_normalized"]),rect(ns["bbox_normalized"])
                        overlap=intersect(ob,nb)
                        if overlap is None or area(overlap)<.90*min(area(ob),area(nb)):continue
                        for nm in NUM.finditer(nt):
                            nv=nm.group()
                            if nv==value:continue
                            l=nt[max(0,nm.start()-56):nm.start()]
                            r=nt[nm.end():nm.end()+56]
                            if short_left:
                                cl,cr=compact(left),compact(l)
                                scores=(1.0 if cr.endswith(cl) else 0.0,ratio(right,r))
                                if scores[0]!=1.0 or scores[1]<.95 or om.start()>24:continue
                            else:
                                scores=(ratio(left,l),ratio(right,r))
                                if min(scores)<.87:continue
                            certified=[(b,ident) for text,b,ident in tokens
                                      if text==nv and contained(b,expanded(overlap,.001))>=.98 and ident not in used]
                            if len(certified)!=1:continue
                            # If the old reading also appears elsewhere in the source,
                            # require the retained region to contain every certified
                            # printed instance of that value.
                            printed_old=sum(text==value and contained(b,expanded(nb,.001))>=.98 for text,b,_ in tokens)
                            if printed_old and numbers(nt)[value]!=printed_old:continue
                            b,ident=certified[0]
                            if short_left and b[1]>ob[1]+.018:continue
                            alternatives.append((sum(scores)/2,nv,b,ident,ns,nm.start(),scores))
                    alternatives.sort(key=lambda x:-x[0])
                    if not alternatives or (len(alternatives)>1 and alternatives[0][0]-alternatives[1][0]<.06):
                        continue
                    score,nv,b,ident,ns,start,scores=alternatives[0]
                    used.add(ident);remaining[value]-=1
                    proofs.append({"page":p,"old_ocr":value,"retained_source_number":nv,
                        "old_source_region":os["region_id"],"new_source_region":ns["region_id"],
                        "old_text_offset":os.get("start",0)+om.start(),"new_text_offset":ns.get("start",0)+start,
                        "native_token_identity":list(ident),"native_token_bbox":b,"context_similarity":scores,
                        "method":"certified_embedded_digit_glyphs_and_aligned_ocr_context"})
        return proofs
