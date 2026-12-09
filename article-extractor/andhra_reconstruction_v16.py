"""V16 reconstruction pilot: preserve exact source text; order/continuation only.

V15 exact-line results remain immutable. Region geometry can establish a
conservative column order when full line footprints are unavailable. Cross-page
merges require printed navigation evidence, uniqueness and semantic approval.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
from hashlib import sha256
import json
import re
import unicodedata

from andhra_reconstruction_v14 import Provenance, source_for, rect, norm, refresh, LocalOllama

VERSION="16.0"
BODY_KINDS={"text","list_item","paragraph"}
FORWARD=re.compile(r"(?:వివరాలు\s*)?(?:[→►»›•●]\s*)?(\d{1,2})\s*(?:వ|న)?\s*పే\s*[జబ]\s*[ీి]\s*లో(?:\s*(?:కొనసాగింపు|చదవండి))?[.…!\s]*$|\bcontinued\s+(?:on|to)\s+page\s+(\d{1,2})[.…!\s]*$",re.I)
BACKWARD=re.compile(r"(?:(మొదట[ిే])|(\d{1,2})\s*(?:వ|న)?)\s*పే[జబ][ీి]\s*(?:తరువాయి|కొనసాగింపు|నుంచి|నుండి)|\bcontinued\s+from\s+page\s+(\d{1,2})\b",re.I)
STOP={"వార్తలు","వివరాలు","కొనసాగింపు","పేజీ","పేజీలో","తరువాయి","ఆంధ్రప్రభ","మొదటి","continued","page","from","the","and","for","with","that","this"}


def words(text):
    clean=unicodedata.normalize("NFC",text).replace("\u200c","").replace("\u200d","").casefold()
    result=[];buf=[]
    for c in clean:
        if unicodedata.category(c)[0] in "LM":
            buf.append(c)
        elif buf:result.append("".join(buf));buf=[]
    if buf:result.append("".join(buf))
    return [w for w in result if len(w)>=3 and w not in STOP]


def compact(text):return "".join(words(text))
def title_similarity(a,b):
    x,y=compact(a),compact(b)
    return SequenceMatcher(None,x,y,autojunk=False).ratio() if x and y else 0.0

def article_body(a):return "\n\n".join(c["text"] for c in a["chunks"])

def chunk_id(a,n,refs):
    return sha256(json.dumps([VERSION,a["id"],n,refs],sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def mid_x(b):return (b[0]+b[2])/2
def xoverlap(a,b):return max(0.,min(a[2],b[2])-max(a[0],b[0]))
def yoverlap(a,b):return max(0.,min(a[3],b[3])-max(a[1],b[1]))
def width(b):return b[2]-b[0]
def height(b):return b[3]-b[1]

def lane_related(a,b):
    return (xoverlap(a,b)>=.72*min(width(a),width(b)) and
            max(width(a),width(b))<=1.7*min(width(a),width(b)) and
            abs(mid_x(a)-mid_x(b))<=.42*max(width(a),width(b)))


def order_region_lanes(units):
    """A complete lane partition, not row-wise sort or a free LLM permutation."""
    if not units:return None,"empty",[]
    if len(units)==1:return [units[0]["id"]],"single",[]
    lanes=[]
    for u in sorted(units,key=lambda v:(mid_x(v["box"]),v["box"][1],v["id"])):
        compatible=[i for i,lane in enumerate(lanes) if all(lane_related(u["box"],v["box"]) for v in lane)]
        if len(compatible)>1:return None,"ambiguous_lane_membership",[]
        if compatible:lanes[compatible[0]].append(u)
        else:lanes.append([u])
    envelopes=[]
    for lane in lanes:
        lane.sort(key=lambda u:(u["box"][1],u["box"][0],u["id"]))
        for l,r in zip(lane,lane[1:]):
            if l["box"][3]>r["box"][1]+.08*min(height(l["box"]),height(r["box"])):
                return None,"overlapping_blocks_in_lane",[]
        boxes=[u["box"] for u in lane]
        envelopes.append((min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)))
    indexed=sorted(zip(envelopes,lanes),key=lambda x:x[0][0])
    for (a,_),(b,_) in zip(indexed,indexed[1:]):
        # A horizontal gap and shared vertical reading band are mandatory.
        # Hold stacked sidebars/panels instead of blindly reading left to right.
        if a[2]+.002>b[0]:return None,"overlapping_or_spanning_lanes",[]
        if max(width(a),width(b))>1.9*min(width(a),width(b)):return None,"unequal_panel_widths",[]
        if yoverlap(a,b)<.18*min(height(a),height(b)):return None,"separate_vertical_panels",[]
    order=[u["id"] for _,lane in indexed for u in lane]
    geometry="single_lane" if len(lanes)==1 else "multi_column"
    return order,geometry,[[u["id"] for u in lane] for _,lane in indexed]


def region_key(ref):return (ref["page"],ref["region_id"],ref.get("start"),ref.get("end"))
def refs(a):return [r for c in a["chunks"] for r in c["source_regions"]]

def inventory(a):
    return Counter(region_key(r) for r in refs(a))

def source_collision(a,source,owners):
    # Same mapping ID claimed by unrelated accepted stories is not a safe order
    # candidate. Existing exact V15 line collisions are separately held by caller.
    return any(owners.get((source.digest,r["page"],r["region_id"]),set())-{a["candidate_id"]} for r in refs(a))

def region_units(group,source):
    out=[];seen=set();boxes=set()
    for i,r in enumerate(group):
        v=source.resolve(r)
        if v.get("kind") not in BODY_KINDS or v.get("review_reason"):
            raise ValueError("unclear_body_region_role")
        # Partial regions share the same encompassing rectangle. Do not infer
        # their sequence from it; V15 exact-line path remains the authority.
        if r.get("start",0)!=0 or r.get("end",len(v["text"]))!=len(v["text"]):
            raise ValueError("partial_region_requires_line_geometry")
        k=region_key(r);b=rect(r["bbox_normalized"])
        if k in seen or b in boxes:raise ValueError("duplicate_or_coincident_regions")
        seen.add(k);boxes.add(b)
        out.append({"id":f"R{i+1}","page":r["page"],"box":b,"text":source.text(r),"ref":r})
    return out


def order_article(a,source,semantic,owners):
    """Keep the original article intact unless the permutation is proven."""
    cid=a["candidate_id"];event={"candidate_id":cid,"status":"unchanged","sections":[]}
    try:
        source.verify(a,assets=True)
        if source_collision(a,source,owners):raise ValueError("source_region_claimed_by_another_article")
        if len(refs(a))<2:return a,{**event,"reason":"single_region"}
        # Preserve section boundaries, subheadings, page continuity and assets.
        # Plain chunks may be packing boundaries; move original regions across
        # those only on a single page, preserving original chunk lengths in refs.
        structured=bool(a.get("display_headings") or a.get("v14_2_nested_sections") or any(c.get("subheading") or c.get("subheading_source_regions") for c in a["chunks"]))
        if a.get("display_headings") or a.get("v14_2_nested_sections"):
            return a,{**event,"status":"held","reason":"display_section_structure_requires_review"}
        if any(set(c)-{"id","position","subheading","text","pages","source_regions","subheading_source_regions"} for c in a["chunks"]):
            return a,{**event,"status":"held","reason":"additional_chunk_metadata"}
        if len(a["pages"])==1 and not structured:
            groups=[list(range(len(a["chunks"])))]
        else:groups=[[i] for i in range(len(a["chunks"]))]
        edited=deepcopy(a);changed=False
        for group in groups:
            original=[r for i in group for r in a["chunks"][i]["source_regions"]]
            if len(original)<2:continue
            if len({r["page"] for r in original})!=1:
                event["sections"].append({"chunks":group,"status":"held","reason":"cross_page_chunk_preserved"});continue
            if len(original)>36:
                event["sections"].append({"chunks":group,"status":"held","reason":"bounded_region_order_limit"});continue
            try:units=region_units(original,source)
            except (ValueError,KeyError,TypeError) as e:
                event["sections"].append({"chunks":group,"status":"held","reason":str(e)});continue
            proposed,why,lanes=order_region_lanes(units)
            row={"chunks":group,"geometry":why,"lanes":lanes,"before":[u["ref"]["region_id"] for u in units]}
            if proposed is None:
                row.update(status="held",reason=why);event["sections"].append(row);continue
            before=[u["id"] for u in units]
            if proposed==before:
                row.update(status="unchanged",reason="already_matches_lane_order");event["sections"].append(row);continue
            lookup={u["id"]:u for u in units}
            row["after"]=[lookup[i]["ref"]["region_id"] for i in proposed]
            if why=="multi_column":
                # Multi-column order must be independently confirmed by the
                # local structure reviewer; no blind left-to-right mutation.
                clean=[{k:v for k,v in u.items() if k!="ref"} for u in units]
                if semantic.order(a,clean,proposed)!="reorder":
                    row.update(status="held",reason="multi_column_sequence_not_confirmed");event["sections"].append(row);continue
            new=[deepcopy(lookup[k]["ref"]) for k in proposed];offset=0
            for i in group:
                c=edited["chunks"][i];n=len(c["source_regions"]);r=new[offset:offset+n];offset+=n
                c["source_regions"]=r;c["text"]="\n\n".join(source.text(s) for s in r)
                c["pages"]=sorted({s["page"] for s in r});c["id"]=chunk_id(a,c["position"],r)
            changed=True;row.update(status="reordered",reason="source_regions_permuted");event["sections"].append(row)
        if not changed:
            if any(x["status"]=="held" for x in event["sections"]):event["status"]="held";event["reason"]="section_order_unresolved"
            else:event["reason"]="existing_order_preserved"
            return a,event
        source.verify(edited,assets=True)
        if inventory(edited)!=inventory(a) or edited["headline"]!=a["headline"] or edited["assets"]!=a["assets"] or edited["pages"]!=a["pages"]:
            raise ValueError("source_inventory_changed_during_reorder")
        edited["v16_reading_order"]={"source_mapping_sha256":source.digest,"sections":event["sections"]}
        return edited,{**event,"status":"reordered","reason":"source_inventory_verified"}
    except (ValueError,KeyError,TypeError,RuntimeError) as e:
        return a,{**event,"status":"held","reason":str(e)[:250]}


def forward_target(t):
    m=FORWARD.search(t or "")
    return int(m[1] or m[2]) if m else None

def backward_source(t):
    m=BACKWARD.search((t or "")[:220])
    return (1 if m[1] else int(m[2] or m[3])) if m else None

def _pointer_owner(marker,candidates,regions):
    """Standalone pointer may sit just beneath its own final column.
    Require a unique physical match; uncertain ownership remains held."""
    try:box=rect(marker["bbox_normalized"])
    except (KeyError,ValueError,TypeError):return None
    if width(box)>.18 or height(box)>.04:return None
    scored={}
    for cid,a in candidates.items():
        for rid in a.get("block_ids",[]):
            r=regions.get(rid)
            if not r or r.get("kind") not in BODY_KINDS or r.get("review_reason") or r.get("article_id")!=cid:continue
            b=rect(r["bbox_normalized"])
            if xoverlap(box,b)<.85*width(box):continue
            gap=box[1]-b[3]
            # Pointer inside the final lines or immediately below.
            if not -.018<=gap<=.018:continue
            score=abs(gap)+.10*abs(box[2]-b[2])
            scored[cid]=min(score,scored.get(cid,score))
    ordered=sorted(scored,key=lambda k:(scored[k],k))
    if not ordered or len(ordered)>1 and scored[ordered[1]]-scored[ordered[0]]<.008:return None
    return ordered[0]


def collect_forward(raw):
    """Read immutable navigation evidence; cautiously resolve standalone pointers."""
    links=defaultdict(list);audit=[]
    for page in raw["pages"]:
        p=page["number"];regions={r["id"]:r for r in page["regions"]}
        navigation={r["id"]:r for r in page.get("region_provenance",{}).get("navigation",[])}
        candidates={a["id"]:a for a in page.get("articles",[])}
        for j in page.get("story_v9",{}).get("jumps",[]):
            if j.get("source_page")!=p:continue
            rid=j.get("region_id");cid=j.get("article_id");r=regions.get(rid) or navigation.get(rid)
            target=forward_target(j.get("marker",""))
            if target is None or target!=j.get("target_page"):
                audit.append({"status":"held","reason":"unproven_printed_marker","source_page":p,"region_id":rid});continue
            if not r:
                audit.append({"status":"held","reason":"pointer_region_absent","source_page":p,"target_page":target,"region_id":rid});continue
            original=r.get("raw_text_v9",r.get("text",""))
            if forward_target(original)!=target:
                audit.append({"status":"held","reason":"marker_not_present_in_original_region","source_page":p,"region_id":rid});continue
            assigned=cid in candidates and (r.get("article_id")==cid or rid in candidates[cid].get("block_ids",[]) or rid==candidates[cid].get("headline_region_id"))
            method="mapped_owner"
            if not assigned:
                recovered=_pointer_owner(r,candidates,regions)
                if not recovered or cid and cid!=recovered:
                    audit.append({"status":"held","reason":"unowned_printed_pointer","source_page":p,"target_page":target,"region_id":rid});continue
                cid=recovered;method="unique_adjacent_column"
            links[cid].append({"source_page":p,"target_page":target,"region_id":rid,"marker":j["marker"],"ownership":method})
        for cid,a in candidates.items():
            for rid in [a.get("headline_region_id"),*a.get("block_ids",[])]:
                r=regions.get(rid)
                if not r or r.get("article_id")!=cid:continue
                t=r.get("raw_text_v9",r.get("text",""))
                target=forward_target(t)
                if target is not None and not any(x["region_id"]==rid for x in links[cid]):
                    links[cid].append({"source_page":p,"target_page":target,"region_id":rid,"marker":t[-100:],"ownership":"mapped_owner"})
    return links,audit


def collect_backward(raw):
    result=defaultdict(list)
    for page in raw["pages"]:
        candidates={a["id"]:a for a in page.get("articles",[])}
        for r in page["regions"]:
            # Use the actual printed region, even when a continuation heading
            # was excluded from the body by earlier mapping/extraction.
            cid=r.get("article_id")
            if cid not in candidates or r.get("review_reason"):continue
            t=r.get("raw_text_v9",r.get("text",""))
            source=backward_source(t)
            if source is not None:
                result[cid].append({"source_page":source,"target_page":page["number"],
                    "region_id":r["id"],"marker":t[:220]})
    return result


def destination_evidence(source,target,marker,back_markers=()):
    src_page=marker["source_page"];dst_page=marker["target_page"]
    backs={b["source_page"] for b in back_markers}
    if len(backs)>1:return None
    back=next(iter(backs)) if backs else backward_source(target["headline"]+"\n"+article_body(target)[:200])
    if back is not None and back!=src_page:return None
    score=title_similarity(source["headline"],target["headline"])
    # The continuation need not repeat the headline; independent reciprocal
    # pointer plus overlapping distinctive boundary terms is stronger.
    left=set(words(source["headline"]+" "+article_body(source)[-1000:]))
    right=set(words(target["headline"]+" "+article_body(target)[:1000]))
    shared=sorted(left&right)
    if back==src_page:
        if score<.45 and len(shared)<2:return None
    elif score<.80 or len(shared)<2:return None
    if len(compact(article_body(target)))<50:return None
    return {"source_page":src_page,"target_page":dst_page,"forward_marker":marker,
            "backward_source_page":back,"backward_markers":list(back_markers),"headline_similarity":round(score,4),"shared_terms":shared[:30],
            "rank":round((.60 if back==src_page else 0)+score+.025*min(len(shared),8),4)}


class V16Ollama(LocalOllama):
    def continuation(self,source,target,evidence):
        sid,tid=source["candidate_id"],target["candidate_id"]
        schema={"type":"object","additionalProperties":False,"required":["source_id","target_id","decision"],
            "properties":{"source_id":{"type":"string","enum":[sid]},"target_id":{"type":"string","enum":[tid]},
              "decision":{"type":"string","enum":["same_continuation","different_story","uncertain"]}}}
        out=self._chat("Do these two printed fragments form one continuous newspaper story in the given direction? "
                       "The printed forward and backward cues, headline and actual ending/beginning must support the link. "
                       "Same subject or related event alone is not a continuation. Choose uncertain if ambiguous. "
                       "Never create missing text or a new heading.",
                {"source_id":sid,"target_id":tid,"source_headline":source["headline"],"target_headline":target["headline"],
                 "source_end":article_body(source)[-2400:],"target_beginning":article_body(target)[:2400],
                 "printed_evidence":evidence},schema)
        return bool(out and out.get("source_id")==sid and out.get("target_id")==tid and out.get("decision")=="same_continuation")


def merge_pair(left,right,source,evidence):
    source.verify(left,assets=True);source.verify(right,assets=True)
    if set(left["pages"])&set(right["pages"]):raise ValueError("continuation_pages_overlap")
    if set(inventory(left))&set(inventory(right)):raise ValueError("duplicate_source_intervals")
    # Don't swallow a separate structured title/section or a link already
    # resolved by the earlier pipeline.
    if left.get("continuation_sources") or right.get("continuation_sources") or right.get("display_headings") or right.get("v14_2_nested_sections"):
        raise ValueError("existing_continuation_or_nested_structure")
    a,b=compact(article_body(left)),compact(article_body(right))
    if min(len(a),len(b))>=85 and (a in b or b in a):
        raise ValueError("duplicate_body_not_continuation")
    merged=deepcopy(left);assets={(r["page"],r["region_id"]) for r in merged["assets"]}
    for r in right["assets"]:
        if (r["page"],r["region_id"]) not in assets:merged["assets"].append(deepcopy(r));assets.add((r["page"],r["region_id"]))
    for c in right["chunks"]:
        new=deepcopy(c);new["position"]=len(merged["chunks"])+1
        new["id"]=chunk_id(left,new["position"],new["source_regions"])
        merged["chunks"].append(new)
    merged["pages"]=sorted(set(left["pages"])|set(right["pages"]))
    merged["continuation_sources"]=[{"article_id":right["id"],"candidate_id":right["candidate_id"],
         "headline_source":deepcopy(right["headline_source"]),"source_page":evidence["source_page"],"target_page":evidence["target_page"],
         "jump_region_id":(evidence.get("forward_marker") or evidence["backward_markers"][0])["region_id"]}]
    merged["v16_continuity"]={"source_mapping_sha256":source.digest,"evidence":evidence}
    source.verify(merged,assets=True)
    if inventory(merged)!=inventory(left)+inventory(right):raise ValueError("continuation_changed_source_inventory")
    return merged


def continuation_plan(report,records,maps,raw,semantic,blocked):
    """Plan only mutually unique links; same provenance map required."""
    all_records=dict(records);held=set();audit=[]
    for r in report["review"]:
        if r.get("reason")!="continuation_unresolved" or not isinstance(r.get("validated_fragment"),dict):continue
        a=r["validated_fragment"];cid=a.get("candidate_id")
        if not cid or cid in all_records:continue
        try:source_for(a,maps).verify(a,assets=True)
        except (KeyError,TypeError,ValueError):continue
        all_records[cid]=deepcopy(a);held.add(cid)
    owner=defaultdict(set)
    for cid,a in all_records.items():
        try:
            src=source_for(a,maps)
            src.verify(a,assets=True)
            for r in refs(a):owner[(src.digest,r["page"],r["region_id"])].add(cid)
        except (KeyError,TypeError,ValueError):blocked.add(cid)
    forward={};backward={};
    for name,m in raw.items():
        links,errors=collect_forward(m)
        forward[name]=links;backward[name]=collect_backward(m)
        audit.extend({**e,"map":name} for e in errors)
    for name,links in forward.items():
        for cid,markers in links.items():
            if cid not in all_records:
                audit.append({"candidate_id":cid,"map":name,"status":"held","reason":"origin_not_source_validated","markers":markers})
    proposals=[]
    for cid,a in all_records.items():
        try:src=source_for(a,maps)
        except (KeyError,ValueError):continue
        markers=forward[src.name].get(cid,[])
        if not markers:continue
        row={"candidate_id":cid,"status":"held","markers":markers}
        targets={(j["source_page"],j["target_page"]) for j in markers}
        if len(targets)!=1:
            row["reason"]="competing_printed_page_references";audit.append(row);continue
        m=markers[0];p=m["source_page"];q=m["target_page"]
        if q==p or q not in {x["number"] for x in raw[src.name]["pages"]}:
            row["reason"]="printed_page_not_in_current_pdf";audit.append(row);continue
        if cid in blocked or source_collision(a,src,owner) or a["pages"]!=[p] or a.get("continuation_sources"):
            row["reason"]="source_fragment_not_safe";audit.append(row);continue
        options=[]
        for tid,b in all_records.items():
            if tid==cid or tid in blocked or b["pages"]!=[q] or b.get("continuation_sources"):continue
            try:bs=source_for(b,maps)
            except (KeyError,ValueError):continue
            if bs.digest!=src.digest or source_collision(b,bs,owner):continue
            e=destination_evidence(a,b,m,backward[src.name].get(tid,[]))
            if e:options.append((tid,b,e))
        options.sort(key=lambda x:(-x[2]["rank"],x[0]))
        row["candidates"]=[{"candidate_id":tid,**e} for tid,_,e in options[:8]]
        if not options or len(options)>1 and options[0][2]["rank"]-options[1][2]["rank"]<.14:
            row["reason"]="no_unique_printed_destination";audit.append(row);continue
        tid,b,e=options[0]
        if tid in forward[src.name]:
            row["reason"]="destination_has_unresolved_forward_link";audit.append(row);continue
        # A backward marker corroborates the printed page. Without it, exact
        # strong repeated headline is necessary, but never enough on its own.
        if e["backward_source_page"] is None and e["headline_similarity"]<.92:
            row["reason"]="printed_page_equivalence_not_corroborated";audit.append(row);continue
        row.update(target_candidate_id=tid,evidence=e,status="proposed")
        audit.append(row);proposals.append((cid,tid,a,b,src,e,row))
    # Recover links where destination explicitly says "continued from page N"
    # but no reliable matching forward pointer reached the old linker.
    already={(x[0],x[1]) for x in proposals}
    for name,links in backward.items():
        src=maps[name]
        all_pages={p["number"] for p in raw[name]["pages"]}
        for tid,markers in links.items():
            if any(x[1]==tid for x in proposals):continue
            row={"target_candidate_id":tid,"status":"held","backward_markers":markers}
            if tid not in all_records:
                row["reason"]="destination_not_source_validated";audit.append(row);continue
            b=all_records[tid]
            pairs={(m["source_page"],m["target_page"]) for m in markers}
            if len(pairs)!=1 or tid in blocked or source_for(b,maps).digest!=src.digest or source_collision(b,src,owner):
                row["reason"]="backward_marker_owner_or_page_ambiguous";audit.append(row);continue
            p,q=next(iter(pairs))
            if p==q or p not in all_pages or b["pages"]!=[q] or b.get("continuation_sources"):
                row["reason"]="backward_source_page_unavailable";audit.append(row);continue
            options=[]
            for cid,a in all_records.items():
                if cid==tid or cid in blocked or a["pages"]!=[p] or a.get("continuation_sources"):continue
                if source_for(a,maps).digest!=src.digest or source_collision(a,src,owner):continue
                fw=forward[name].get(cid,[])
                inrange={j["target_page"] for j in fw if j["target_page"] in all_pages}
                if inrange and inrange!={q}:continue
                marker=next((j for j in fw if j["target_page"]==q),None)
                e=destination_evidence(a,b,marker or {"source_page":p,"target_page":q},markers)
                if not e:continue
                # Backward-only attachment demands more than generic subject words.
                if not marker and (e["headline_similarity"]<.66 or len(e["shared_terms"])<3):continue
                e["forward_marker"]=marker;e["method"]="backward_marker_origin_matching" if not marker else "reciprocal_printed_markers"
                options.append((cid,a,e))
            options.sort(key=lambda x:(-x[2]["rank"],x[0]))
            row["candidates"]=[{"candidate_id":cid,**e} for cid,_,e in options[:8]]
            if not options or len(options)>1 and options[0][2]["rank"]-options[1][2]["rank"]<.18:
                row["reason"]="backward_origin_not_unique";audit.append(row);continue
            cid,a,e=options[0]
            if (cid,tid) in already:continue
            row.update(candidate_id=cid,status="proposed",evidence=e)
            audit.append(row);proposals.append((cid,tid,a,b,src,e,row));already.add((cid,tid))
    claims=Counter(x[1] for x in proposals);origins=Counter(x[0] for x in proposals);involved=set(origins)
    merged=set()
    for cid,tid,a,b,src,e,row in proposals:
        if claims[tid]!=1 or origins[cid]!=1 or tid in involved:
            row.update(status="held",reason="competing_continuation_ownership");continue
        try:
            confirm=getattr(semantic,"continuation",None)
            if not confirm or not confirm(a,b,e):
                row.update(status="held",reason="continuation_semantics_not_confirmed");continue
            new=merge_pair(a,b,src,e)
        except (ValueError,KeyError,TypeError,RuntimeError) as exc:
            row.update(status="held",reason=str(exc)[:250]);continue
        records[cid]=new;records.pop(tid,None);merged.add(tid)
        row.update(status="merged",reason="source_bound_unique_continuation",recovered_held_origin=cid in held)
    return audit,merged


def reconstruct(report,maps,raw,semantic,blocked=None):
    out=deepcopy(report);blocked=set(blocked or [])
    records={a["candidate_id"]:a for a in out["articles"]}
    if len(records)!=len(out["articles"]):raise ValueError("duplicate input candidate IDs")
    owners=defaultdict(set)
    for cid,a in records.items():
        try:
            src=source_for(a,maps);src.verify(a,assets=True)
            for r in refs(a):owners[(src.digest,r["page"],r["region_id"])].add(cid)
        except (KeyError,TypeError,ValueError):blocked.add(cid)
    order_audit=[]
    for cid,a in list(records.items()):
        if cid in blocked:
            order_audit.append({"candidate_id":cid,"status":"held","reason":"existing_source_or_line_ownership_conflict"});continue
        # Exact-line V15 reorder already applied: don't undo it.
        if a.get("v15_mapping_status")=="exact_line_geometry" or a.get("v15_reading_order"):
            order_audit.append({"candidate_id":cid,"status":"unchanged","reason":"prefer_v15_exact_line_geometry"});continue
        src=source_for(a,maps);new,event=order_article(a,src,semantic,owners);records[cid]=new;order_audit.append(event)
    links,merged=continuation_plan(out,records,maps,raw,semantic,blocked)
    out["articles"]=list(records.values());refresh(out)
    out["diagnostics"]["v16_reconstruction"]={"version":VERSION,"reading_order":order_audit,"continuity":links,
            "reordered_articles":sum(r["status"]=="reordered" for r in order_audit),"merged_continuations":len(merged),
            "reading_order_reasons":dict(Counter(r.get("reason","unknown") for r in order_audit)),
            "continuity_reasons":dict(Counter(r.get("reason","unknown") for r in links)),
            "accuracy_measured":False}
    return out
