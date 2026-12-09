"""Validation-only V13 reconciliation. Never promote a rejected mapping candidate."""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from typing import Any
from andhra_hybrid_v11 import key, similarity, area, intersection
from andhra_recovery_v13 import lead_relationship, FROM_FRONT
from andhra_glyph_v12 import comparable_text

JSON = dict[str, Any]


def region_index(mapping):
    return {r["id"]:r for p in mapping["pages"] for r in p["regions"]}


def candidate_index(mapping):
    return {a["id"]:a for p in mapping["pages"] for a in p["articles"]}


def source_ids(record):
    return list(dict.fromkeys((r["page"],r["region_id"]) for c in record["chunks"] for r in c["source_regions"]))


def refresh_summary(report):
    report["summary"].update(
        articles_ready=len(report["articles"]),
        chunks=sum(len(a["chunks"]) for a in report["articles"]),
        photos=sum(len(a["assets"]) for a in report["articles"]),
        review_items=len(report["review"]))
    report.setdefault("diagnostics",{})["review_by_reason"]=dict(Counter(r.get("reason","unknown") for r in report["review"]))


def validation_failures(report):
    out=defaultdict(list)
    for row in report.get("review",[]):
        ident=row.get("article_id") or row.get("candidate_id")
        if ident:
            out[ident].append({"reason":row.get("reason"),"issues":row.get("issues",[])})
    return out


def reconcile_retry(baseline,rerun,changed):
    """Adopt ordinary validated OCR retries; keep a V12 article if retry fails or loses ownership."""
    result=deepcopy(baseline)
    old={a["candidate_id"]:a for a in result["articles"]}
    new={a["candidate_id"]:a for a in rerun["articles"]}
    failures=validation_failures(rerun); diagnostics=[]
    for cid in sorted(changed):
        a,b=old.get(cid),new.get(cid)
        if b is None:
            diagnostics.append({"candidate_id":cid,"status":"baseline_preserved" if a else "rejected",
                                "reasons":failures.get(cid,[])})
            continue
        if a and (a["pages"]!=b["pages"] or source_ids(a)!=source_ids(b)
                  or a["headline_source"]["region_id"]!=b["headline_source"]["region_id"]
                  or set(r["region_id"] for r in a["assets"])!=set(r["region_id"] for r in b["assets"])):
            diagnostics.append({"candidate_id":cid,"status":"baseline_preserved",
                                "reason":"source_ownership_changed"})
            continue
        old[cid]=deepcopy(b)
        diagnostics.append({"candidate_id":cid,"status":"retry_accepted" if a else "newly_validated"})
    result["articles"]=list(old.values())
    result.setdefault("diagnostics",{})["v13_ocr_validation"]=diagnostics
    refresh_summary(result)
    return result


def verify_fragment(record,candidate,regions):
    """Exact candidate identity, printed source region IDs, pages and body coverage."""
    if not record or record["candidate_id"]!=candidate["id"]:
        return False
    if record["headline_source"]["region_id"]!=candidate["headline_region_id"]:
        return False
    if comparable_text(record["headline"])!=comparable_text(regions[candidate["headline_region_id"]]["text"]):
        return False
    if record["pages"]!=[candidate["page"]] or not record["chunks"]:
        return False
    if source_ids(record)!=[(candidate["page"],r) for r in candidate["block_ids"]]:
        return False
    ranges=defaultdict(list)
    for chunk in record["chunks"]:
        if not chunk["text"].strip():return False
        portions=[]
        for source in chunk["source_regions"]:
            rid=source["region_id"]
            region=regions.get(rid)
            if not region or region.get("article_id")!=candidate["id"]:
                return False
            start,end=source.get("start",0),source.get("end",len(region["text"]))
            if not (0<=start<=end<=len(region["text"])):return False
            ranges[rid].append((start,end))
            portions.append(region["text"][start:end])
        if comparable_text("\n\n".join(portions))!=comparable_text(chunk["text"]):return False
    for rid in candidate["block_ids"]:
        mask=sorted(ranges[rid])
        text=regions[rid]["text"]
        pos=0
        for start,end in mask:
            if text[pos:start].strip() and start>pos:return False
            pos=max(pos,end)
        if text[pos:].strip():return False
    return True


def head_source(region):
    return {k:region[k] for k in ("page","bbox","bbox_normalized","text_source","ocr_confidence")
            if k in region}|{"region_id":region["id"]}


def trim_marker(chunks,regions):
    """Remove a confirmed leading continuation label only with exact source-offset accounting."""
    if not chunks:return []
    chunk=chunks[0]
    match=FROM_FRONT.match(chunk["text"])
    if not match:return []
    prefix=match.group()
    first=chunk["source_regions"][0]
    src=regions[first["region_id"]]["text"]
    start=first.get("start",0);end=first.get("end",len(src))
    fragment=src[start:end]
    if not fragment.startswith(prefix) or len(prefix)>len(fragment):
        # Do not damage offsets; keep the original text and mark the label for review.
        return []
    proof={"region_id":first["region_id"],"page":first["page"],"start":start,
           "end":start+len(prefix),"text":prefix}
    chunk["text"]=chunk["text"][len(prefix):]
    if start+len(prefix)==end:
        chunk["source_regions"].pop(0)
    else:
        first["start"]=start+len(prefix)
    if not chunk["text"].strip():
        chunks.pop(0)
    return [proof]


def body(record):
    return "\n".join(c["text"] for c in record["chunks"])


def rekey_chunks(record):
    for i,c in enumerate(record["chunks"],1):
        c["position"]=i
        c["id"]=sha256(f"{record['id']}:{i}:{c['id']}".encode()).hexdigest()


def assemble_continuation(link,accepted,candidates,regions,issue):
    origin,dest=link["source"],link["target"]
    a=accepted.get(origin["id"]);b=accepted.get(dest["id"])
    if dest["id"] not in candidates or not verify_fragment(b,candidates[dest["id"]],regions):
        return None,"target_not_validated_or_ownership_mismatch"
    if origin["body"] and (origin["id"] not in candidates or not verify_fragment(a,candidates[origin["id"]],regions)):
        return None,"front_not_validated_or_ownership_mismatch"
    heading=regions[origin["anchor"]]
    if heading.get("ocr_confidence",0)<55 or not heading.get("text","").strip():
        return None,"front_title_not_verified"
    # A pointer and a unique matched title are required in the source proposal.
    if (link["marker"]["value"]!=dest["page"] or
        link["raw_similarity"]<.73 or not link["marker"].get("pixel_votes")):
        return None,"unverified_continuation_link"
    left=body(a) if origin["body"] else "";right=body(b)
    relation=lead_relationship(left,right)
    if relation=="unresolved":return None,"lead_relationship_unresolved"
    result=deepcopy(b)
    result["candidate_id"]=origin["id"]
    result["id"]=sha256(f"{issue['id']}:v13:{origin['id']}:{dest['id']}".encode()).hexdigest()
    result["headline"]=heading["text"]
    result["headline_source"]=head_source(heading)
    destination=deepcopy(b["chunks"])
    trimmed=trim_marker(destination,regions)
    result["chunks"]=(deepcopy(a["chunks"]) if relation in {"distinct_intro","explicit_continuation"} else [])+destination
    if not result["chunks"]:return None,"empty_assembled_body"
    result["pages"]=sorted({origin["page"],dest["page"]})
    result["assets"]=list(deepcopy(b["assets"]))
    if a:
        ids={r["region_id"] for r in result["assets"]}
        result["assets"].extend(deepcopy(r) for r in a["assets"] if r["region_id"] not in ids)
    result["continuation_sources"]=[{"front_candidate_id":origin["id"],"target_candidate_id":dest["id"],
        "target_article_id":b["id"],"front_page":origin["page"],"target_page":dest["page"],
        "destination_headline_source":b["headline_source"],"marker":link["marker"],
        "relationship":relation,"removed_navigation_text":trimmed}]
    if relation=="repeated_lead" and a:
        result["continuation_sources"][0]["repeated_lead_source_regions"]=[r for c in a["chunks"] for r in c["source_regions"]]
    rekey_chunks(result)
    return result,"validated_continuation"


def body_boxes(record):
    return [(r["page"],r["bbox_normalized"]) for c in record["chunks"] for r in c["source_regions"]
            if r.get("bbox_normalized")]


def overlap_ratio(left,right):
    total=sum(area(b) for _,b in left)
    if not total:return 0.
    amount=0.
    for p,b in left:
        amount+=min(area(b),sum(area(i) for q,a in right if p==q and (i:=intersection(a,b))))
    return amount/total


def coincident_head(a,b):
    x=a["headline_source"];y=b["headline_source"]
    if x["page"]!=y["page"] or not x.get("bbox_normalized") or not y.get("bbox_normalized"):return False
    i=intersection(x["bbox_normalized"],y["bbox_normalized"])
    return bool(i and area(i)>=.65*min(area(x["bbox_normalized"]),area(y["bbox_normalized"])))


def merge_one(records,new,diagnostics,review,old_candidates=()):
    """Conservatively replace only a contained duplicate; retain unrelated baseline articles."""
    remove=[]
    fresh=body_boxes(new)
    for cid,old in records.items():
        a=body_boxes(old)
        shared=overlap_ratio(a,fresh);reverse=overlap_ratio(fresh,a)
        title=similarity(old["headline"],new["headline"])
        same_head=coincident_head(old,new)
        # The destination heading is permitted to differ from the front wording;
        # use its retained source geometry as independent duplicate evidence.
        destination_match=any(coincident_head(old,{"headline_source":x["destination_headline_source"]})
                              for x in new.get("continuation_sources",[]))
        old_terms={key(w) for w in body(old).split() if len(key(w))>=4}
        new_terms={key(w) for w in body(new).split() if len(key(w))>=4}
        term_coverage=len(old_terms&new_terms)/max(1,len(old_terms))
        if shared>=.92 and term_coverage>=.80 and (same_head or destination_match or cid in old_candidates) and title>=.60:
            remove.append(cid)
        elif same_head or shared>=.20 or reverse>=.20:
            diagnostics.append({"candidate_id":new["candidate_id"],"status":"held",
                                "reason":"conflicting_existing_story","existing_candidate_id":cid,
                                "existing_coverage":round(shared,4)})
            review.append({"type":"article","reason":"v13_conflicting_existing_story",
                           "article_id":new["candidate_id"],"validated_fragment":new,
                           "existing_candidate_id":cid})
            return False
    for cid in remove:
        old=records.pop(cid)
        ids={r["region_id"] for r in new["assets"]}
        new["assets"].extend(deepcopy(r) for r in old["assets"] if r["region_id"] not in ids)
        review.append({"type":"article","reason":"v13_superseded_duplicate",
                       "article_id":cid,"validated_fragment":old,"replacement_candidate_id":new["candidate_id"]})
    records[new["candidate_id"]]=new
    diagnostics.append({"candidate_id":new["candidate_id"],"status":"accepted",
                        "retired_duplicate_ids":remove})
    return True


def assemble_recovery(baseline,mapping,validated,manifest):
    report=deepcopy(baseline)
    records={a["candidate_id"]:a for a in report["articles"]}
    accepted={a["candidate_id"]:a for a in validated["articles"]}
    candidates=candidate_index(mapping);regions=region_index(mapping)
    failures=validation_failures(validated);diagnostics=[]
    for link in mapping["v13_links"]:
        result,reason=assemble_continuation(link,accepted,candidates,regions,baseline["issue"])
        cid=link["source"]["id"]
        if result is None:
            diagnostics.append({"candidate_id":cid,"status":"held","reason":reason,
                "source_validation":failures.get(cid,[]),"target_validation":failures.get(link["target"]["id"],[])})
            report["review"].append({"type":"article","reason":"v13_"+reason,"article_id":cid,
                                     "continuation_evidence":link})
            continue
        result["v13_recovery_provenance"]=deepcopy(manifest)
        merge_one(records,result,diagnostics,report["review"])
    for row in mapping.get("v13_standalone",[]):
        cid=row["candidate"]["id"];r=accepted.get(cid)
        if not verify_fragment(r,candidates[cid],regions):
            diagnostics.append({"candidate_id":cid,"status":"held","reason":"standalone_not_validated",
                                "validation":failures.get(cid,[])})
            continue
        r=deepcopy(r);r["v13_recovery_provenance"]=deepcopy(manifest)
        merge_one(records,r,diagnostics,report["review"],[row["original_candidate_id"]])
    report["articles"]=list(records.values())
    report.setdefault("diagnostics",{})["v13_recovery_validation"]=diagnostics
    report["diagnostics"]["v13_unresolved_geometry"]=mapping.get("v13_recovery_review",[])
    # Preserve the unmodified baseline issue mapping identity. New recovered
    # records explicitly carry the separately validated source map and hash.
    report["issue"]["v13_provenance_manifest"]=deepcopy(manifest)
    report["issue"]["v13_validation_only"]=True
    refresh_summary(report)
    return report
