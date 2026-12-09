"""Recover source-backed article continuations and conservatively repair column flow.

No reference article text, issue-specific coordinates or region IDs are used.
Only a verified visible page pointer and a unique matching printed headline
can create a cross-page proposal. Publication requires the existing validator.
"""
from __future__ import annotations
from collections import defaultdict, Counter
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
import re, math, hashlib, json
import pymupdf
from PIL import Image, ImageOps
from andhra_native_v10 import NativeLine, Group, bounding, horizontal_coverage, crop_box, separator_rules
from andhra_hybrid_v11 import (area, intersection, key, similarity, recognize_words, words_text,
                               confidence, prepared_crop, fuse_words, source_numbers, repair_numbers)
from andhra_outline_v13 import GlyphRaster, batch_words

JSON = dict[str,Any]
TEL = re.compile(r"[\u0c05-\u0c39]")
POINTER = re.compile(r"(?:➭\s*)?(\d{1,2})\s*(?:e\s*)?(?:ù\|J\s*)?˝À(?:\.{1,4})?\s*$")
FROM_FRONT = re.compile(r"^\s*\(?\s*మొదటి\s*పేజీ\s*తరువాయి\s*\)?\s*[:\-]?\s*")
BODY_FONT = "Mudrika-5"

def lines_of(page):
    out=[]
    for bi,b in enumerate(page.get_text("dict",flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]):
        for li,line in enumerate(b.get("lines",[])):
            spans=line["spans"]
            if not spans or line["dir"][0]<.98:continue
            main=max(spans,key=lambda s:len(s["text"].strip()))
            text="".join(s["text"] for s in spans).strip()
            if text:
                out.append({"block":bi,"line":li,"box":tuple(line["bbox"]),"raw":text,
                            "spans":spans,"size":float(main["size"]),"font":main["font"]})
    return out

def raw_key(s):return re.sub(r"\s+","",s).lower()
def raw_similarity(a,b):
    return SequenceMatcher(None,raw_key(a),raw_key(b),autojunk=False).ratio() if a and b else 0.
def x_overlap(a,b):
    return max(0.,min(a[2],b[2])-max(a[0],b[0]))
def overlap_fraction(a,b):
    i=intersection(a,b)
    return area(i)/max(.001,min(area(a),area(b))) if i else 0.
def box_id(box):
    return tuple(round(x,2) for x in box)

def head_group(lines):
    return {"box":bounding(r["box"] for r in lines),"lines":lines,
            "raw":" ".join(r["raw"] for r in lines),"size":max(r["size"] for r in lines)}

def display_groups(lines,page,front=False):
    # The body type is normally 11pt; front covers may use 16pt display copy.
    pool=defaultdict(list)
    low=22. if front else 19.5
    for l in lines:
        b=l["box"]
        if (l["size"]<low or b[2]-b[0]<35 or len(l["raw"])<4 or not any(c.isalpha() or ord(c)>127 for c in l["raw"])
                or l["font"].startswith(("Arial","Helvetica","Times","Zapf","Wingdings"))
                or POINTER.search(l["raw"]) or (front and b[1]<page.rect.height*.012)):
            continue
        pool[l["block"]].append(l)
    groups=[]
    for ls in pool.values():
        seq=[]
        for line in sorted(ls,key=lambda x:x["line"]):
            if seq:
                a=seq[-1];gap=line["box"][1]-a["box"][3]
                if horizontal_coverage(a["box"],line["box"])<.55 or gap>max(a["size"],line["size"])*.6:
                    groups.append(head_group(seq));seq=[]
            seq.append(line)
        if seq:groups.append(head_group(seq))
    additions=[]
    # Two different native text objects may form a stacked display headline.
    for a in groups:
        for b in groups:
            if a is b or b["box"][1]<a["box"][1]+2 or a["lines"][0]["block"]==b["lines"][0]["block"]:continue
            gap=b["box"][1]-a["box"][3]
            scale=max(a["size"],b["size"])
            if (horizontal_coverage(a["box"],b["box"])>=.75 and -.55*scale<=gap<=.25*scale
                    and min(a["size"],b["size"])>=.32*scale and
                    abs((a["box"][0]+a["box"][2])-(b["box"][0]+b["box"][2]))<=.5*max(a["box"][2]-a["box"][0],b["box"][2]-b["box"][0])):
                additions.append(head_group(a["lines"]+b["lines"]))
    return groups+additions

def visible_markers(page,lines,primary,best):
    """Require the printed numeric span and an actual pixel reading; reject hidden duplicate alternatives."""
    raw=[]
    for line in lines:
        s=line["raw"];m=POINTER.search(s)
        if not m and re.fullmatch(r"\d{1,2}",s):
            n=next((t for t in lines if t["block"]==line["block"] and t["raw"].strip()=="˝À"),None)
            if n:m=re.fullmatch(r"(\d{1,2})",s)
        if not m:continue
        digits=[span for span in line["spans"] if re.fullmatch(r"\s*\d{1,2}\s*",span["text"])]
        if not digits:continue
        b=tuple(digits[-1]["bbox"])
        raw.append({"box":b,"value":int(m[1]),"raw":s,"block":line["block"],"line":line["line"]})
    clusters=[]
    for row in raw:
        c=next((c for c in clusters if overlap_fraction(c[0]["box"],row["box"])>.8),None)
        if c is None:clusters.append([row])
        else:c.append(row)
    images=[]; masks=[]
    for i,cluster in enumerate(clusters):
        b=bounding(r["box"] for r in cluster)
        rect=pymupdf.Rect(b[0]-1,b[1]-1,b[2]+1,b[3]+1)
        pix=page.get_pixmap(matrix=pymupdf.Matrix(7,7),clip=rect,alpha=False)
        im=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        # PSM 8 sees the original printed badge; OCR must also agree with a native pointer.
        images.append((i,im))
        # Colored digits on black/colored badges: isolate the foreground hue.
        for color in ("red","yellow"):
            mask=Image.new("L",im.size)
            mask.putdata([0 if (r>120 and r>1.35*g and r>1.35*b if color=="red"
                                else r>130 and g>110 and b<.6*min(r,g)) else 255
                          for r,g,b in im.getdata()])
            bounds=ImageOps.invert(mask).getbbox()
            if bounds and (bounds[2]-bounds[0])*(bounds[3]-bounds[1])>20:
                cropped=ImageOps.expand(mask.crop(bounds),border=14,fill=255)
                masks.append(((i,color),cropped))
    v1=batch_words(images,primary,"eng",8,"0123456789");v2=batch_words(images,best,"eng",8,"0123456789")
    colored=batch_words(masks,primary,"eng",7,"0123456789")
    out=[]
    for i,c in enumerate(clusters):
        values={r["value"] for r in c}
        votes=[]
        for readings in (v1,v2):
            text,conf=readings.get(i,("",0))
            nums=re.findall(r"\d+",text)
            if len(nums)==1 and int(nums[0]) in values and conf>=40:votes.append(int(nums[0]))
        for (idx,color),(text,conf) in colored.items():
            if idx==i and text.strip().isdigit() and int(text) in values and conf>=60:
                votes.append(int(text))
        # Distinct overprinted hidden values are never resolved from raw order.
        if not votes or len(set(votes))!=1:
            continue
        candidate=votes[0];matches=[r for r in c if r["value"]==candidate]
        if candidate<2 or candidate>len(page.parent):continue
        out.append({**matches[0],"alternatives":sorted(values),"pixel_votes":votes})
    return out

def read_head(page,group,image,old_page,primary,best,raster=None):
    if "headline" in group:return
    # Use tight isolated glyph lines for hard typography, and original image crops as independent evidence.
    raster=raster or GlyphRaster(page)
    images=[]
    for i,l in enumerate(group["lines"]):
        im=raster.line(l["block"],l["line"])
        if im is not None:images.append((i,im))
    results=[]
    for model in (primary,best):
        vals=batch_words(images,model,"tel",7)
        if len(vals)==len(group["lines"]):
            results.append({"text":" ".join(vals[i][0] for i in range(len(group["lines"]))),
                            "confidence":sum(vals[i][1] for i in vals)/len(vals),"method":"isolated_outline"})
    box=crop_box(group["box"],(page.rect.width,page.rect.height),image.size)
    for model in (primary,best):
        w=recognize_words(prepared_crop(image,box),model,"tel",6)
        if w:results.append({"text":words_text(w),"confidence":confidence(w),"method":"visible_crop"})
    for r in old_page.get("regions",[]):
        if r["kind"] not in {"title","section_header"}:continue
        norm=r["bbox_normalized"]
        b=tuple(v*d for v,d in zip(norm,(page.rect.width,page.rect.height)*2))
        inter=intersection(b,group["box"])
        if inter and area(inter)/max(area(b),area(group["box"]))>=.65 and r.get("text"):
            results.append({"text":r["text"],"confidence":r.get("ocr_confidence") or 0,
                            "method":"existing_region","region_id":r["id"]})
    good=[r for r in results if len(TEL.findall(r["text"]))>=5 and len(TEL.findall(r["text"]))>=.6*len(re.findall(r"[A-Za-z\u0c05-\u0c39]",r["text"]))]
    # Reject noisy OCR that unexpectedly includes surrounding body lines.
    good=[r for r in good if len(key(r["text"]))<=max(25,1.45*len(raw_key(group["raw"])))]
    best_row=max(good,key=lambda r:(r["confidence"],len(key(r["text"])))) if good else None
    if best_row and len(group["lines"])>1:
        # A headline with stacked type must retain every printed title line.
        complete=[r for r in good if r["method"]=="isolated_outline" and r["confidence"]>=55
                  and key(best_row["text"]) in key(r["text"]) and len(key(r["text"]))>len(key(best_row["text"]))]
        if complete:best_row=max(complete,key=lambda r:(len(key(r["text"])),r["confidence"]))
    group["headline"]=best_row["text"].strip() if best_row else ""
    group["headline_confidence"]=best_row["confidence"] if best_row else 0.
    group["readings"]=results

def nearby(marker,head,page):
    x=(marker["box"][0]+marker["box"][2])/2;y=(marker["box"][1]+marker["box"][3])/2
    b=head["box"];w=b[2]-b[0]
    if y<b[1]-head["size"]*.30 or y-b[3]>page.rect.height*.33:return None
    dx=max(b[0]-x,x-b[2],0)
    if dx>max(22,min(page.rect.width*.24,w*.75)):return None
    return max(0.,y-b[3])/page.rect.height + 1.3*dx/page.rect.width

def discover_links(doc,old_pages,images,primary,best):
    front=doc[0];fl=lines_of(front)
    markers=visible_markers(front,fl,primary,best)
    heads=display_groups(fl,front,True)
    proposals=[]
    candidates={}
    for dest in sorted({m["value"] for m in markers}):
        p=doc[dest-1];ls=lines_of(p);groups=display_groups(ls,p)
        candidates[dest]=(ls,groups)
        for h in heads:
            for marker in markers:
                if marker["value"]!=dest:continue
                dist=nearby(marker,h,front)
                if dist is None:continue
                for t in groups:
                    raw=raw_similarity(h["raw"],t["raw"])
                    if raw<.73 or min(len(raw_key(h["raw"])),len(raw_key(t["raw"])))<9:continue
                    proposals.append({"front":h,"target":t,"marker":marker,"page":dest,"raw_similarity":raw,
                                      "score":raw-.6*dist+.06*min(1.,len(raw_key(h["raw"]))/35)})
    # Read only plausible matching titles, rather than every decorative front block.
    front_engine=GlyphRaster(front); engines={}
    for row in proposals:
        h,t,dest=row["front"],row["target"],row["page"]
        read_head(front,h,images[1],old_pages[1],primary,best,front_engine)
        if dest not in engines:engines[dest]=GlyphRaster(doc[dest-1])
        read_head(doc[dest-1],t,images[dest],old_pages[dest],primary,best,engines[dest])
        title_agreement=similarity(h["headline"],t["headline"])
        row["headline_similarity"]=title_agreement
        row["score"]+=.06*title_agreement
    valid=[r for r in proposals if r["front"]["headline"] and r["front"]["headline_confidence"]>=55 and
           r["target"]["headline"] and (r["headline_similarity"]>=.68 or r["raw_similarity"]>=.94)]
    valid.sort(key=lambda r:-r["score"])
    selected=[];ambiguous=[]
    for row in valid:
        conflicts=[r for r in selected if overlap_fraction(row["front"]["box"],r["front"]["box"])>.45 or
                   (row["page"]==r["page"] and overlap_fraction(row["target"]["box"],r["target"]["box"])>.45) or
                   box_id(row["marker"]["box"])==box_id(r["marker"]["box"])]
        if conflicts:continue
        alternatives=[r for r in valid if r is not row and box_id(r["marker"]["box"])==box_id(row["marker"]["box"]) and
                      overlap_fraction(r["front"]["box"],row["front"]["box"])<.30 and r["score"]>=row["score"]-.045]
        if alternatives:ambiguous.append(row);continue
        selected.append(row)
    return selected,{"visible_markers":markers,"plausible_links":len(proposals),"qualified_links":len(valid),
                     "ambiguous_links":len(ambiguous)},candidates

def body_lines(lines):
    body_blocks={l["block"] for l in lines if l["font"]==BODY_FONT and 8.5<=l["size"]<=13.5}
    return [l for l in lines if (l["font"]==BODY_FONT or
             l["font"].startswith("AP") and l["font"].endswith("-Normal") and l["block"] in body_blocks)
             and 8.5<=l["size"]<=13.5 and len(l["raw"])>=2]

def panel_for(page,head,lines,heads):
    """Expand into printed column panels using actual long rules and competing headlines."""
    b=head["box"];base=11.;w,h=page.rect.width,page.rect.height
    bodies=body_lines(lines)
    if not bodies:return None
    content=(min(l["box"][0] for l in bodies),min(l["box"][1] for l in bodies),
             max(l["box"][2] for l in bodies),max(l["box"][3] for l in bodies))
    rules=separator_rules(page,base)
    vertical=[r for r in rules if r[2]-r[0]<2.5 and r[3]-r[1]>12*base and
              r[1]<b[3]+6*base and r[3]>b[1]+3*base]
    horizontal=[r for r in rules if r[3]-r[1]<2.5 and r[2]-r[0]>=max(.65*(b[2]-b[0]),6*base)]
    lower=[r for r in horizontal if r[1]>b[3]+2.5*base and x_overlap(r,b)>=.77*(b[2]-b[0])]
    bottom=min(lower,key=lambda x:x[1]) if lower else None
    x0,x1=(bottom[0]-8,bottom[2]+8) if bottom else (b[0]-2*base,b[2]+2*base)
    # Long enclosing dividers have priority over a cross-page horizontal rule.
    left=[r[0] for r in vertical if r[0]<b[0]+base*.25]
    right=[r[0] for r in vertical if r[0]>b[2]-base*.25]
    if left:x0=max(x0,max(left)+1) if bottom else max(left)+1
    if right:x1=min(x1,min(right)-1) if bottom else min(right)-1
    y1=bottom[1]+1 if bottom else content[3]+2
    y0=b[3]-min(head["size"]*.48,3*base)
    upper=[r for r in horizontal if r[1]<b[1]+max(base*.3,head["size"]*.25) and x_overlap(r,b)>=.8*(b[2]-b[0])]
    # Allow columns beside a large headline to start above it only when a
    # physical panel is bounded below; this avoids pulling adjacent old stories.
    if bottom and bottom[2]-bottom[0]>b[2]-b[0]+base*2:
        y0=max(content[1]-1,b[1]-3*base,max((r[1] for r in upper),default=b[1]-3*base)-1)
    # Competing headlines in the same column establish a hard stop.
    for other in heads:
        a=other["box"]
        if overlap_fraction(a,b)>.22 or set((l["block"],l["line"]) for l in other["lines"]) & set((l["block"],l["line"]) for l in head["lines"]):continue
        if a[1]>b[3]+base*1.5 and a[1]<y1 and x_overlap(a,(x0,0,x1,h))>.55*(a[2]-a[0]) and other["size"]>=max(22,head["size"]*.48):
            y1=min(y1,a[1])
        # If adjacent headline starts in the same vertical band, do not cross its column.
        if a[1]<b[3]+4*base and a[3]>y0 and other["size"]>=max(22,head["size"]*.45):
            if a[2]<b[0]-base*.2 and x0<a[2]:x0=max(x0,a[2]+base*.3)
            if a[0]>b[2]+base*.2 and x1>a[0]:x1=min(x1,a[0]-base*.3)
    x0=max(content[0]-2,x0);x1=min(content[2]+2,x1)
    if x1<=x0 or y1<=y0:return None
    return (x0,y0,x1,y1)

def inside_line(l,panel,heading=None):
    b=l["box"];x0,y0,x1,y1=panel
    if not (b[0]>=x0-3 and b[2]<=x1+3 and (b[1]+b[3])/2>=y0 and (b[1]+b[3])/2<=y1):return False
    return heading is None or overlap_fraction(b,heading)<.30

def column_groups(lines,base=11.):
    """Recover even short native body lines and preserve top-to-bottom column flow."""
    columns=[]
    for line in sorted(lines,key=lambda l:(-(l["box"][2]-l["box"][0]),l["box"][0],l["box"][1])):
        b=line["box"]
        fits=[]
        for c in columns:
            anchor=c[0]["box"]
            if horizontal_coverage(b,anchor)>=.80 and (
                    abs(b[0]-anchor[0])<=1.9*base or abs(b[2]-anchor[2])<=1.9*base or
                    anchor[0]-2<=b[0] and b[2]<=anchor[2]+2):
                fits.append(c)
        if fits:min(fits,key=lambda c:abs((b[0]+b[2])-(c[0]["box"][0]+c[0]["box"][2]))).append(line)
        else:columns.append([line])
    groups=[]
    for c in sorted(columns,key=lambda c:min(l["box"][0] for l in c)):
        cur=[]
        for l in sorted(c,key=lambda l:(l["box"][1],l["box"][0])):
            if cur and l["box"][1]-cur[-1]["box"][3]>1.8*base:
                groups.append(cur);cur=[]
            cur.append(l)
        if cur:groups.append(cur)
    # Merge short paragraph starts / ends into their horizontally compatible column.
    return groups

def destination_groups(page,head,lines,heads):
    panel=panel_for(page,head,lines,heads)
    if panel is None:return [],None
    rows=[l for l in body_lines(lines) if inside_line(l,panel,head["box"])]
    # Light filled panels are standalone explanations. Read main columns first,
    # then bounded panels, never merge a tint-box line into adjacent prose.
    sidebars=[]
    for d in page.get_drawings():
        fill=d.get("fill")
        rect=tuple(d["rect"])
        if not fill or len(fill)!=3 or min(fill)<.75 or min(fill)>.985 or area(rect)>area(panel)*.65:
            continue
        if rect[2]-rect[0]<6*11 or rect[3]-rect[1]<3*11 or overlap_fraction(rect,panel)<.96:
            continue
        sub=[l for l in rows if inside_line(l,rect)]
        if len(sub)<3:continue
        # Vote tables/narrow labels are not body paragraphs; preserve them in
        # diagnostic geometry instead of treating them as continuous prose.
        if sum(len(l["raw"]) for l in sub)/len(sub)<22 and len({round(l["box"][0]/12) for l in sub})>2:
            rows=[l for l in rows if l not in sub]
            continue
        sidebars.append((rect,sub))
        rows=[l for l in rows if l not in sub]
    return column_groups(rows)+[g for rect,sub in sorted(sidebars,key=lambda t:(t[0][1],t[0][0]))
                                 for g in column_groups(sub)],panel

def front_groups(page,head,marker,lines,other_heads):
    a=head["box"];x0=a[0]-20;x1=max(a[2]+20,marker["box"][2]+8)
    y0=a[3]-8;y1=marker["box"][3]+2
    # If the badge is above a lead, the next display headline or panel edge is its lower boundary.
    if y1-y0<page.rect.height*.12 and not any(l["font"]==BODY_FONT for l in lines):
        y1=min([h["box"][1] for h in other_heads if h["box"][1]>a[3]+15 and x_overlap(h["box"],(x0,0,x1,1))>.4*(h["box"][2]-h["box"][0])]+[page.rect.height*.99])
    rows=[l for l in body_lines(lines) if inside_line(l,(x0,y0,x1,y1),a)]
    if not any(l["font"]==BODY_FONT for l in lines):
        # District covers use massive multi-line typography for leads. Only
        # contiguous prose blocks, not small display captions, are candidates.
        pool=defaultdict(list)
        for l in lines:
            if 12<=l["size"]<=18 and inside_line(l,(x0,y0,x1,y1),a) and l["font"]=="PallaviBold":
                pool[l["block"]].append(l)
        rows=[l for ls in pool.values() if len(ls)>=6 for l in ls]
    return column_groups(rows,11. if any(l["font"]==BODY_FONT for l in lines) else 16.)

def region_from_lines(page,number,rows,region_id,kind,image):
    b=bounding(l["box"] for l in rows)
    box=crop_box(b,(page.rect.width,page.rect.height),image.size)
    return {"id":region_id,"page":number,"kind":kind,"bbox":box,"bbox_pdf_points":list(b),
            "bbox_normalized":[box[0]/image.width,box[1]/image.height,box[2]/image.width,box[3]/image.height],
            "source_native_lines":[{"block":l["block"],"line":l["line"],"bbox_pdf_points":list(l["box"]),
                                    "font":l["font"],"font_size":l["size"]} for l in rows],
            "text_source":"tesseract","layout_source":"native_pdf_typography","layout_score":None}

def read_body(page,region,image,primary,best):
    crop=prepared_crop(image,region["bbox"])
    a=recognize_words(crop,primary,"tel+eng",6); b=recognize_words(crop,best,"tel+eng",6)
    if not a:return False
    words,changes=fuse_words(a,b)
    numbers=repair_numbers(words,region,source_numbers(page),image,(page.rect.width,page.rect.height),primary)
    region["text"]=words_text(words)
    region["ocr_confidence"]=confidence(words)
    region["v11_ocr"]={"primary_text":words_text(a),"alternative_text":words_text(b),"word_changes":changes,
                         "number_trials":numbers,"primary_confidence":confidence(a)}
    return bool(region["text"].strip())

def append_article(page,new_page,head,groups,image,primary,best,role):
    """Build isolated candidates. The actual extractor must validate these source regions."""
    number=page.number+1
    next_id=lambda: f"p{number:03d}-z{len(new_page['regions'])+1:04d}"
    title=region_from_lines(page,number,head["lines"],next_id(),"title",image)
    title.update(text=head["headline"],ocr_confidence=round(head["headline_confidence"],1),
                 v13_headline_readings=head["readings"])
    if not title["text"]:return None
    new_page["regions"].append(title); rid=title["id"]; article_id="a-"+rid
    if not groups:
        # Front title-only anchors remain as source provenance, not articles.
        title["v13_role"]="front_pointer_headline"
        return {"anchor":rid,"id":article_id,"body":False,"page":number}
    body=[]
    for rows in groups:
        region=region_from_lines(page,number,rows,next_id(),"text",image)
        if not read_body(page,region,image,primary,best):
            # One missing fragment prevents auto assembly of the entire story.
            new_page["regions"].append({**region,"review_reason":"v13_fragment_ocr_failed"})
            for r in body:r.pop("article_id",None);r["review_reason"]="v13_incomplete_story"
            title["review_reason"]="v13_incomplete_story"
            return None
        region["article_id"]=article_id
        new_page["regions"].append(region);body.append(region)
    title["article_id"]=article_id
    ids=[r["id"] for r in body]
    article={"id":article_id,"page":number,"headline":title["text"],"headline_region_id":rid,
             "block_ids":ids,"ordered_region_ids":ids,"photo_ids":[],"continuation_pages":[],
             "status":"candidate","text":"\n\n".join(r["text"] for r in body),
             "sections":[{"subheading_region_id":None,"subheading":None,"body_region_ids":ids}],
             "v13_role":role}
    new_page["articles"].append(article)
    return {"anchor":rid,"id":article_id,"body":True,"page":number}

def clean_continuation_text(text):
    m=FROM_FRONT.match(text)
    return (text[m.end():],True) if m else (text,False)

def body_text(article,page):
    by={r["id"]:r for r in page["regions"]}
    return "\n\n".join(by[r]["text"] for r in article["block_ids"])

def lead_relationship(front,dest):
    """Classify duplicate leads without a language model or reference transcript."""
    if not front.strip():return "pointer_only"
    continuation=FROM_FRONT.match(dest)
    a,b=key(front),key(dest)
    if not a or not b:return "unresolved"
    # Exact printed repetition or near-identical first lead.
    lead=b[:len(a)]
    if len(a)>=50 and len(lead)>=.85*len(a) and similarity(a,lead)>=.86:
        return "repeated_lead"
    if continuation:return "explicit_continuation"
    # Independently printed introduction and long matching story: retain both
    # only where there is no large duplicated segment.
    s=SequenceMatcher(None,a,b[:max(len(a)*2,350)],autojunk=False)
    common=s.find_longest_match()
    if common.size>=max(65,.32*len(a)):
        return "unresolved"
    if len(a)>=80 and len(b)>=150:return "distinct_intro"
    return "unresolved"

def create_recovery_mapping(baseline):
    m=deepcopy(baseline)
    for page in m["pages"]:
        page["regions"]=[];page["articles"]=[];page["review_region_ids"]=[]
        page["region_provenance"]={};page.pop("hybrid_v11",None);page.pop("story_v9",None)
    m["v9_story_links"]=[];m["continuation_candidates"]=[]
    m["settings"]["recovery_layout_version"]=13
    m["settings"]["parameters"]["andhra_recovery_v13"]=1
    m["v13_links"]=[];m["v13_recovery_review"]=[]
    return m

def build_link_candidates(doc,baseline,images,links,targets,primary,best):
    mapping=create_recovery_mapping(baseline)
    by={p["number"]:p for p in mapping["pages"]}
    source=doc[0];fl=lines_of(source);fh=display_groups(fl,source,True)
    assigned=defaultdict(set)
    for row in links:
        number=row["page"];p=doc[number-1]
        ls,heads=targets[number]
        try:
            bodies,panel=destination_groups(p,row["target"],ls,heads)
            leads=front_groups(source,row["front"],row["marker"],fl,fh)
            # Guard against candidate overlap / double ownership at native line level.
            all_dest={(l["block"],l["line"]) for g in bodies for l in g}
            all_front={(l["block"],l["line"]) for g in leads for l in g}
            if not bodies or sum(map(len,bodies))<4 or assigned[number]&all_dest or assigned[1]&all_front:
                mapping["v13_recovery_review"].append({"reason":"unresolved_native_panel_or_shared_line",
                    "page":number,"headline":row["front"]["headline"],"marker":row["marker"]})
                continue
            before={n:(len(by[n]["regions"]),len(by[n]["articles"])) for n in (1,number)}
            dest=append_article(p,by[number],row["target"],bodies,images[number],primary,best,"continuation_target")
            front=append_article(source,by[1],row["front"],leads,images[1],primary,best,"continuation_front")
            if not dest or not front:
                for n,(rn,an) in before.items():
                    del by[n]["regions"][rn:];del by[n]["articles"][an:]
                mapping["v13_recovery_review"].append({"reason":"fragment_ocr_failed","page":number,
                    "headline":row["front"]["headline"],"marker":row["marker"]})
                continue
            assigned[number].update(all_dest);assigned[1].update(all_front)
            mapping["v13_links"].append({"source":front,"target":dest,"marker":row["marker"],"panel":panel,
                    "raw_similarity":row["raw_similarity"],"headline_similarity":row["headline_similarity"]})
        except (ValueError,RuntimeError) as error:
            mapping["v13_recovery_review"].append({"reason":"source_recovery_failed","page":number,
                                                  "message":str(error),"marker":row["marker"]})
    return mapping

def refresh_recovery(mapping):
    for p in mapping["pages"]:
        by={r["id"]:r for r in p["regions"]}
        for a in p["articles"]:
            a["text"]="\n\n".join(by[r]["text"] for r in a["block_ids"])
        p["review_region_ids"]=[r["id"] for r in p["regions"] if r.get("review_reason")]
    mapping["summary"].update(regions=sum(len(p["regions"]) for p in mapping["pages"]),
        candidate_articles=sum(len(p["articles"]) for p in mapping["pages"]),
        photo_crops=sum(r["kind"]=="picture" for p in mapping["pages"] for r in p["regions"]),
        regions_to_review=sum(len(p["review_region_ids"]) for p in mapping["pages"]))

def proposal_records(mapping):
    p={p["number"]:p for p in mapping["pages"]}
    a={a["id"]:a for page in p.values() for a in page["articles"]}
    r={r["id"]:r for page in p.values() for r in page["regions"]}
    records=[]
    for link in mapping["v13_links"]:
        front,target=link["source"],link["target"]
        if target["id"] not in a or (front["body"] and front["id"] not in a):continue
        left=a[front["id"]]["text"] if front["body"] else ""
        right=a[target["id"]]["text"]
        relation=lead_relationship(left,right)
        link["lead_relationship"]=relation
        if relation=="unresolved":continue
        clean,_=clean_continuation_text(right)
        text=(left+"\n\n"+clean) if relation in {"explicit_continuation","distinct_intro"} else clean
        records.append({"id":front["id"],"page":1,"headline":r[front["anchor"]]["text"],
                        "headline_box":r[front["anchor"]]["bbox_normalized"],"body":text})
    return records


def native_region_boxes(page):
    """Map old detector boxes back into the same PDF coordinate system."""
    sx,sy=page["size"]
    return {r["id"]:r for r in page["regions"]}


def line_covered(line,region,page,source_page):
    """Compare line coverage, not equality of container rectangle sizes."""
    b=region.get("bbox_pdf_points")
    if b is None:
        b=[x*s for x,s in zip(region["bbox_normalized"],(source_page.rect.width,source_page.rect.height)*2)]
    i=intersection(line["box"],b)
    return bool(i and area(i)>=.75*area(line["box"]))


def native_box(region,source_page):
    if region.get("bbox_pdf_points"):
        return tuple(region["bbox_pdf_points"])
    return tuple(v*s for v,s in zip(region["bbox_normalized"],(source_page.rect.width,source_page.rect.height)*2))


def discover_missing_stories(doc,mapping,baseline,images,pages,primary,best):
    """P2/P3: independent recovery for missing headlines and unowned column rows.

    Existing candidates are not deleted. A repaired candidate must demonstrate
    source coverage, and later pass normal validation. Reference articles are
    deliberately not an input.
    """
    old_pages={p["number"]:p for p in baseline["pages"]}
    new_pages={p["number"]:p for p in mapping["pages"]}
    mapping.setdefault("v13_standalone",[])
    for number in sorted(pages):
        if number==1:continue
        p=doc[number-1];old=old_pages[number];new=new_pages[number]
        lines=lines_of(p);heads=display_groups(lines,p);old_by={r["id"]:r for r in old["regions"]}
        covered_ids={(r["block"],r["line"]) for x in new["regions"] for r in x.get("source_native_lines",[])}
        considered=set()
        for h in sorted(heads,key=lambda x:(-x["size"],-len(x["lines"]),x["box"][1],x["box"][0])):
            if h["size"]<24 or len(raw_key(h["raw"]))<10:continue
            hid={(r["block"],r["line"]) for r in h["lines"]}
            if hid & considered or hid & covered_ids:continue
            # Match existing headline by geometry alone; ambiguity is an explicit review.
            old_matches=[]
            for a in old["articles"]:
                r=old_by[a["headline_region_id"]]
                b=native_box(r,p);i=intersection(b,h["box"])
                if i and area(i)/max(area(b),area(h["box"]))>=.60:
                    old_matches.append(a)
            if len(old_matches)>1:continue
            original=old_matches[0] if old_matches else None
            groups,panel=destination_groups(p,h,lines,heads)
            all_lines=[l for g in groups for l in g]
            ids={(l["block"],l["line"]) for l in all_lines}
            if not panel or len(all_lines)<5 or ids&covered_ids:continue
            old_body=[old_by[r] for r in (original["block_ids"] if original else []) if r in old_by]
            missed=[l for l in all_lines if not any(line_covered(l,r,old,p) for r in old_body)]
            if original and (len(missed)<2 or len(missed)<.12*len(all_lines)):continue
            if original and any(not any(line_covered(l,r,old,p) for l in all_lines)
                                for r in old_body if r["kind"]=="text" and len(r.get("text",""))>50):
                mapping["v13_recovery_review"].append({"reason":"column_repair_would_drop_old_body",
                    "page":number,"original_candidate_id":original["id"]})
                continue
            # Never claim body rows already owned by a different old story.
            conflicting=[]
            for a in old["articles"]:
                if original and a["id"]==original["id"]:continue
                blocks=[old_by[r] for r in a["block_ids"] if r in old_by]
                count=sum(any(line_covered(l,r,old,p) for r in blocks) for l in all_lines)
                if count>=max(2,.15*len(all_lines)):
                    conflicting.append(a["id"])
            if conflicting:
                mapping["v13_recovery_review"].append({"reason":"native_orphan_ownership_ambiguous","page":number,
                    "box_pdf_points":h["box"],"other_candidates":conflicting})
                continue
            read_head(p,h,images[number],old,primary,best)
            if not h["headline"] or h["headline_confidence"]<70:continue
            if original and similarity(h["headline"],original["headline"])<.75:continue
            candidate=append_article(p,new,h,groups,images[number],primary,best,
                                     "column_repair" if original else "missing_story")
            considered.update(hid)
            if candidate:
                covered_ids.update(ids|hid)
                mapping["v13_standalone"].append({"candidate":candidate,
                    "original_candidate_id":original["id"] if original else None,
                    "panel_pdf_points":panel,"native_body_lines":len(all_lines),"previously_uncovered_lines":len(missed)})
    return mapping


def standalone_records(mapping):
    by={p["number"]:p for p in mapping["pages"]}
    out=[]
    for row in mapping.get("v13_standalone",[]):
        spec=row["candidate"];page=by[spec["page"]]
        candidate=next(a for a in page["articles"] if a["id"]==spec["id"])
        head=next(r for r in page["regions"] if r["id"]==candidate["headline_region_id"])
        out.append({"id":candidate["id"],"page":page["number"],"headline":head["text"],
                    "headline_box":head["bbox_normalized"],"body":candidate["text"]})
    return out
