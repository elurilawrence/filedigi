"""Publisher-neutral Unicode, layout evidence, evaluation and feedback."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize, category, name
import json
import math
import re
import tempfile

VERSION = "adaptive-document-v2"
TEXT_ROLES = {"title","section_header","text","list_item","caption","footnote"}
HEADINGS = {"title","section_header"}
BODY = {"text","list_item"}

def digest(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        p=Path(f.name)
        try:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
        except BaseException:p.unlink(missing_ok=True);raise
    p.replace(path)

def key(value):
    # Only canonical equivalence and whitespace, never delete shaping controls,
    # punctuation, digits, vowel signs or transliterate scripts.
    return " ".join(normalize("NFC",str(value)).split())

def numbers(text):
    return ["".join(x.split()) for x in re.findall(r"[+−-]?\s*\d+(?:[.,:/-]\d+)*(?:\s*[%‰])?",normalize("NFC",text))]

def scripts(text):
    counts=Counter()
    for c in text:
        if category(c).startswith(("L","M")):
            label=name(c,"").split(" ",1)[0] or "UNKNOWN"
            # Latin includes accented Latin letters; marks remain independent.
            counts[label]+=1
    return dict(counts)

def profile(text):
    text=str(text);visible=[c for c in text if not c.isspace()]
    bad=sum(c=="\ufffd" or category(c) in {"Co","Cs","Cn"} or
            (category(c)=="Cc" and not c.isspace()) for c in visible)
    meaningful=sum(category(c)[0] in "LMN" for c in visible)
    orphan=0
    for token in text.split():
        if token and category(token[0]).startswith("M"):orphan+=1
    ratio=bad/max(1,len(visible)); meaningful_ratio=meaningful/max(1,len(visible))
    flags=[]
    if not meaningful:flags.append("no_text")
    if bad:flags.append("invalid_unicode")
    if orphan:flags.append("leading_combining_marks")
    if visible and meaningful_ratio<.50:flags.append("low_text_density")
    if re.search(r"(?:\ufffd|Ã.|Â.){2,}",text):flags.append("possible_mojibake")
    return {"characters":len(visible),"letters_marks_digits":meaningful,"invalid_count":bad,
            "garbage_ratio":round(ratio,4),"scripts":scripts(text),"leading_marks":orphan,
            "flags":flags,"native_plausible":bool(meaningful>=4 and not flags)}

def graphemes(s):
    # Require a segmentation implementation that actually handles Indic
    # conjuncts. Never present naive code-point splitting as akshara accuracy.
    try:import regex
    except ImportError:return None
    if len(regex.findall(r"\X","క్ష"))!=1:return None
    return regex.findall(r"\X",key(s))

def distance(a,b):
    if len(a)<len(b):a,b=b,a
    old=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):row.append(min(row[-1]+1,old[j]+1,old[j-1]+(x!=y)))
        old=row
    return old[-1]

def compare(reference,hypothesis):
    r,h=key(reference),key(hypothesis);rg,hg=graphemes(r),graphemes(h)
    def metric(a,b):
        d=distance(a,b)
        return {"edits":d,"reference_units":len(a),"error_rate":round(d/len(a),6) if a else None}
    return {"cer":metric(r,h),"wer":metric(r.split(),h.split()),
            "grapheme_error":metric(rg,hg) if rg is not None and hg is not None else None,
            "numeric_exact":numbers(r)==numbers(h),"exact":r==h}

def bbox_valid(box,size):
    return isinstance(box,(list,tuple)) and len(box)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in box) and 0<=box[0]<box[2]<=size[0] and 0<=box[1]<box[3]<=size[1]

def intersection(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(a):return (a[2]-a[0])*(a[3]-a[1])

def layout_audit(page,pre_ocr=False):
    regions=page["regions"];size=page["size"];findings=[]
    def rid(r,i):return r.get("id",f"box-{i}")
    valid=[]
    for i,r in enumerate(regions):
        if not bbox_valid(r.get("bbox"),size):findings.append({"reason":"invalid_bbox","ids":[rid(r,i)]})
        elif r["kind"] in TEXT_ROLES and not r.get("review_reason"):
            valid.append((rid(r,i),r))
            if not pre_ocr and r["kind"] in BODY and not r.get("article_id"):
                findings.append({"reason":"unassigned_body","ids":[rid(r,i)]})
    for i,(a,x) in enumerate(valid):
        for b,y in valid[i+1:]:
            ratio=intersection(x["bbox"],y["bbox"])/min(area(x["bbox"]),area(y["bbox"]))
            if ratio<.25:continue
            # Contained/duplicate candidates may be legitimate. Only flag
            # crossing ownership or conflicting non-contained text boxes.
            if not pre_ocr and x.get("article_id") and y.get("article_id") and x["article_id"]!=y["article_id"]:
                findings.append({"reason":"competing_ownership","ids":[a,b]})
            elif ratio<.85 and x["kind"] in BODY and y["kind"] in BODY:
                findings.append({"reason":"crossing_text_boxes","ids":[a,b]})
    if not any(r["kind"] in HEADINGS for _,r in valid) and any(r["kind"] in BODY for _,r in valid):
        findings.append({"reason":"body_without_detected_headings","ids":[]})
    return findings

def semantic_role(region,page):
    kind=region["kind"];reason=region.get("review_reason","")
    if reason=="advertisement_label":return {"role":"advertisement_candidate","evidence":"explicit_ad_label"}
    if kind=="page_header":
        return {"role":"page_header_or_masthead_candidate","evidence":"detector_header"}
    if kind=="page_footer":return {"role":"page_footer","evidence":"detector_footer"}
    if kind=="picture":return {"role":"photo_or_graphic","evidence":"detector_picture"}
    if kind=="caption":return {"role":"caption","evidence":"detector_caption"}
    if kind in HEADINGS:return {"role":"headline_or_subheading","evidence":"detector_heading"}
    # A short explicit author-introduction label may be a byline. It must
    # have a geometrically plausible heading above; do not infer personal names.
    text=region.get("text","").strip()
    if kind in BODY and len(text.splitlines())<=2 and len(text.split())<=16 and re.match(r"^(?:by\s+|రచన\s*[:：]|రిపోర్టర్\s*[:：])",text,re.I):
        a=region["bbox"]
        for heading in page["regions"]:
            if heading["kind"] in HEADINGS and heading["bbox"][3]<=a[1]:
                b=heading["bbox"]
                x=max(0,min(a[2],b[2])-max(a[0],b[0]))
                if x>=.5*(a[2]-a[0]) and a[1]-b[3]<=2*(a[3]-a[1]):
                    return {"role":"byline_candidate","evidence":"explicit_author_label_and_heading_geometry"}
    return {"role":kind,"evidence":"detector_role"}

def graph(mapping,extraction):
    """Explicit graph from existing validated generic assembly; no new guessed ownership."""
    nodes=[];edges=[];errors=[];seen=set();owner=defaultdict(set)
    for p in mapping["pages"]:
        for r in p["regions"]:
            rid=r["id"]
            if rid in seen:raise ValueError("duplicate region identifier")
            seen.add(rid)
            nodes.append({"id":rid,"type":r["kind"],"page":p["number"],"bbox":r["bbox"],
                          "text_source":r.get("text_source"),"review_reason":r.get("review_reason"),"semantic":semantic_role(r,p)})
        for a in p["articles"]:
            aid=a["id"];nodes.append({"id":aid,"type":"article_candidate","page":p["number"]})
            sequence=[a.get("headline_region_id"),*a.get("block_ids",[])]
            for n,rid in enumerate(sequence):
                if rid not in seen:errors.append({"article":aid,"reason":"missing_region","region":rid});continue
                edges.append({"from":aid,"to":rid,"relation":"headline" if not n else "body_order","ordinal":n})
                owner[rid].add(aid)
                if n and sequence[n-1] in seen:edges.append({"from":sequence[n-1],"to":rid,"relation":"reading_order_candidate"})
            for photo in a.get("photo_ids",[]):
                edges.append({"from":aid,"to":photo,"relation":"photo_candidate"});owner[photo].add(aid)
    for r,owners in owner.items():
        if len(owners)>1:errors.append({"region":r,"reason":"multiple_candidate_owners","owners":sorted(owners)})
    for a in extraction["articles"]:
        pages=a["pages"];aid=a["id"];nodes.append({"id":aid,"type":"assembly_accepted_candidate","pages":pages})
        edges.append({"from":aid,"to":a["candidate_id"],"relation":"accepted_root"})
        for asset in a["assets"]:
            edges.append({"from":aid,"to":asset["region_id"],"relation":"accepted_photo"})
            if asset.get("caption"):edges.append({"from":asset["region_id"],"to":asset["caption"]["region_id"],"relation":"accepted_caption"})
        # Assembly resolves only explicit, validated continuation chains.
        for first,second in zip(pages,pages[1:]):edges.append({"from":aid,"relation":"verified_by_assembly_continuation","from_page":first,"to_page":second})
    return {"nodes":nodes,"edges":edges,"ambiguities":errors}

def corpus_signals(text,corpus):
    if not corpus:return {}
    freqs=corpus.get("words",{}); grams=corpus.get("trigrams",{})
    tokens=key(text).casefold().split();chars=key(text).casefold()
    trigrams=[chars[i:i+3] for i in range(max(0,len(chars)-2))]
    return {"known_word_ratio":round(sum(t in freqs for t in tokens)/max(1,len(tokens)),4),
            "known_trigram_ratio":round(sum(t in grams for t in trigrams)/max(1,len(trigrams)),4),
            "advisory_only":True}

def split_for(pdf_sha):
    # All lines of an issue stay together; no crop leakage into held-out test.
    return "holdout" if int(pdf_sha[:8],16)%5==0 else "train"

def train_feedback(records):
    words=Counter();grams=Counter();confusions=Counter()
    for r in records:
        if r["split"]!="train":continue
        s=key(r["reference"]).casefold()
        words.update(s.split());grams.update(s[i:i+3] for i in range(max(0,len(s)-2)))
        # Aligned substitutions only. Avoid inventing correspondence on
        # length-changing strings; report those separately in evaluation.
        a,b=graphemes(r["primary"]),graphemes(r["reference"])
        if a is not None and b is not None and len(a)==len(b):
            confusions.update((x,y) for x,y in zip(a,b) if x!=y)
    return {"words":dict(words),"trigrams":dict(grams),"confusions":[{"from":x,"to":y,"count":n} for (x,y),n in confusions.most_common()],"training_records":sum(r["split"]=="train" for r in records)}
