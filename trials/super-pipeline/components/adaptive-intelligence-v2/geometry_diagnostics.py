"""Advisory article matching. Never reassign production article IDs."""
from hashlib import sha256
from collections import defaultdict
from difflib import SequenceMatcher
from intelligence import key
import json,math

def anchor(article):
    src=article.get("headline_source") or {}
    box=src.get("bbox_normalized")
    if not isinstance(box,(tuple,list)) or len(box)!=4 or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in box):return None
    if not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):return None
    if type(src.get("page")) is not int:return None
    return src["page"],tuple(box)
def content(article):
    return key(article.get("headline","")+"\n"+"\n".join(c.get("text","") for c in article.get("chunks",[])))
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));i=x*y
    area=lambda z:(z[2]-z[0])*(z[3]-z[1])
    return i/(area(a)+area(b)-i) if i else 0.0
def fingerprint(issue,article):
    loc=anchor(article)
    if not loc:return None
    # Exact content+geometry review key; a changed crop/text must not
    # silently inherit a prior identity. This is not a production ID.
    payload=[issue.get("pdf_sha256"),issue.get("publisher"),issue.get("edition"),issue.get("kind"),
             loc[0],[round(x,6) for x in loc[1]],sha256(content(article).encode()).hexdigest()]
    return sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest()
def score(a,b):
    loc=anchor(a);other=anchor(b)
    if not loc or not other or loc[0]!=other[0]:return None
    geometry=iou(loc[1],other[1])
    if geometry<.25:return None
    headline=SequenceMatcher(None,key(a.get("headline",""))[:600],key(b.get("headline",""))[:600],autojunk=False).ratio()
    # Bound comparison length, don't assign identity on an expensive fuzzy pass.
    body=SequenceMatcher(None,content(a)[:2000],content(b)[:2000],autojunk=False).ratio()
    if headline<.40 and body<.60:return None
    return {"headline_iou":round(geometry,5),"headline_similarity":round(headline,5),"body_prefix_similarity":round(body,5),
            "score":round(.4*geometry+.3*headline+.3*body,5)}
def review(baseline,candidate,exact_matches):
    matched_b={r["baseline_id"] for r in exact_matches};matched_c={r["candidate_id"] for r in exact_matches}
    b=[a for a in baseline["articles"] if a["candidate_id"] not in matched_b]
    c=[a for a in candidate["articles"] if a["candidate_id"] not in matched_c]
    options=defaultdict(list);reverse=defaultdict(list);pairs=[]
    for a in b:
        for n in c:
            result=score(a,n)
            if result:
                row={"baseline_id":a["candidate_id"],"candidate_id":n["candidate_id"],**result}
                options[a["candidate_id"]].append(row);reverse[n["candidate_id"]].append(row)
    def best(rows):return sorted(rows,key=lambda x:(-x["score"],x["baseline_id"],x["candidate_id"]))
    for aid,rows in options.items():
        rr=best(rows);top=rr[0];back=best(reverse[top["candidate_id"]])
        decisive=lambda x:len(x)==1 or x[0]["score"]-x[1]["score"]>=.10
        if top["score"]>=.65 and decisive(rr) and decisive(back) and back[0]["baseline_id"]==aid:pairs.append(top)
    return {"schema":"geometry-advisory-v1","matches_proposed_for_review":pairs,
        "ambiguous_or_unmatched_baseline":[a["candidate_id"] for a in b if a["candidate_id"] not in {p["baseline_id"] for p in pairs}],
        "ambiguous_or_unmatched_candidate":[a["candidate_id"] for a in c if a["candidate_id"] not in {p["candidate_id"] for p in pairs}],
        "baseline_keys":[{"candidate_id":a["candidate_id"],"source_fingerprint":fingerprint(baseline.get("issue",{}),a)} for a in baseline["articles"]],
        "candidate_keys":[{"candidate_id":a["candidate_id"],"source_fingerprint":fingerprint(candidate.get("issue",{}),a)} for a in candidate["articles"]],
        "note":"Rectangle IoU, normalized text similarity and exact fingerprints are review aids only. No fuzzy merge, ID replacement or promotion."}
