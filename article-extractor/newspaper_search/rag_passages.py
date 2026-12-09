"""Exact excerpt IDs for compact grounded answers. No model-generated quote."""
from __future__ import annotations
import re
import unicodedata
from typing import Any

MAX_PASSAGE=560
MAX_SPANS_PER_ANSWER=3
MAX_CLAIMS=4
MAX_CLAIM_CHARS=420

SPAN_ANSWER_SCHEMA={"type":"object","additionalProperties":False,"required":["status","claims"],
 "properties":{
 "status":{"type":"string","enum":["answered","insufficient_evidence","conflicting_evidence"]},
 "claims":{"type":"array","maxItems":MAX_CLAIMS,"items":{"type":"object","additionalProperties":False,
       "required":["text","evidence_ids"],"properties":{
          "text":{"type":"string","minLength":1,"maxLength":MAX_CLAIM_CHARS},
          "evidence_ids":{"type":"array","minItems":1,"maxItems":MAX_SPANS_PER_ANSWER,
                          "uniqueItems":True,"items":{"type":"string","minLength":1,"maxLength":30}}
       }}}
 }}


def passage_intervals(text:str,max_chars:int=MAX_PASSAGE)->list[tuple[int,int]]:
    """Cover the source exactly with contiguous, readable excerpt boundaries."""
    if not isinstance(text,str) or not text:return []
    if not 80<=max_chars<=700:raise ValueError("invalid passage size")
    out=[];a=0
    while a<len(text):
        remain=len(text)-a
        if remain<=max_chars:out.append((a,len(text)));break
        # Avoid cutting mid sentence if a reasonable earlier boundary exists.
        lo=a+max_chars//2;hi=a+max_chars
        m=list(re.finditer(r"[.!?।](?:\s|$)|\n\n+",text[lo:hi]))
        if m:cut=lo+m[-1].end()
        else:
            whites=list(re.finditer(r"\s+",text[lo:hi]))
            cut=lo+whites[-1].end() if whites else hi
        # Never deliberately split a vowel sign/joiner from its base.
        def continuation(ch):return unicodedata.category(ch).startswith("M") or ch in "\u200c\u200d"
        while cut>a and cut<len(text) and (continuation(text[cut]) or text[cut-1] in "\u200c\u200d"):
            cut-=1
        if cut<=a:cut=hi
        out.append((a,cut));a=cut
    # A very short final fragment can be preserved inside the previous span.
    if len(out)>1 and out[-1][1]-out[-1][0]<24 and out[-1][1]-out[-2][0]<=700:
        out[-2:]=[(out[-2][0],out[-1][1])]
    return out


def passages(context:list[dict])->tuple[list[dict],dict[str,dict]]:
    entries=[];by={}
    for row in context:
        sid=row["id"];d=row["doc"];parts=[]
        for n,(a,b) in enumerate(passage_intervals(d.text),1):
            pid=f"{sid}.{n}";v=d.text[a:b]
            if not v.strip():continue
            parts.append({"id":pid,"text":v})
            by[pid]={"parent_id":sid,"start":a,"end":b,"text":v}
        if parts:
            entries.append({"chunk":sid,"headline":d.headline,"subheading":d.subheading,
                  "publisher":d.publisher,"edition":d.edition,"issue_date":d.issue_date,
                  "pages":list(d.pages),"evidence_status":d.evidence_status,"passages":parts})
    return entries,by


def resolve(raw:dict,context:list[dict],by:dict[str,dict],validate_answer)->list[dict]:
    """Convert model-selected IDs into exact quotations and run existing checks."""
    if not isinstance(raw,dict) or set(raw)!={"status","claims"} or raw["status"] not in {"answered","insufficient_evidence","conflicting_evidence"} or not isinstance(raw["claims"],list):
        raise ValueError("invalid compact answer schema")
    if raw["status"]!="answered":
        if raw["claims"]:raise ValueError("abstention contained claims")
        return []
    if not 1<=len(raw["claims"])<=MAX_CLAIMS:raise ValueError("invalid number of compact answer claims")
    converted=[];ids=[]
    doc_by={x["id"]:x["doc"] for x in context}
    for c in raw["claims"]:
        if not isinstance(c,dict) or set(c)!={"text","evidence_ids"} or not isinstance(c["text"],str) or not 1<=len(c["text"])<=MAX_CLAIM_CHARS:
            raise ValueError("invalid compact claim")
        es=c["evidence_ids"]
        if (not isinstance(es,list) or not 1<=len(es)<=MAX_SPANS_PER_ANSWER or
                any(not isinstance(e,str) for e in es) or len(set(es))!=len(es)):
            raise ValueError("invalid compact evidence IDs")
        evidence=[]
        for pid in es:
            p=by.get(pid)
            if not p:raise ValueError("unknown evidence passage ID")
            d=doc_by[p["parent_id"]]
            if d.text[p["start"]:p["end"]]!=p["text"]:
                raise ValueError("stored passage offsets differ")
            evidence.append({"id":p["parent_id"],"quote":p["text"]})
        converted.append({"text":c["text"],"evidence":evidence});ids.append(es)
    checked=validate_answer({"status":raw["status"],"claims":converted},context)
    for c,es in zip(checked,ids):
        for e,pid in zip(c["evidence"],es):
            p=by[pid];e["evidence_span_id"]=pid
            e["chunk_text_start"]=p["start"];e["chunk_text_end"]=p["end"]
    return checked
