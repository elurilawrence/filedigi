"""Exhaustive archived article lookup, separate from generative Q&A.

Names are compared through bounded, deterministic Unicode/phonetic keys.
The original source is never rewritten. A short-name hit is an explicitly
labeled name mention, not proof of a person's identity. No embedding or LLM
call is needed, even if the model service is stopped.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import unicodedata as ud

from rag_core import Filters,index_connect,get_snapshot,read_doc,RAG_VERSION
from rag_language import language_hint
from rag_transliteration import VOWELS,CONSONANTS,SIGNS,VIRAMA,NASAL,LABIAL,JOINERS

_WORD=re.compile(r"[\u0c00-\u0c7f\u200c\u200d]+|[A-Za-z0-9\u00c0-\u024f\u0300-\u036f]+")
_LOOKUP_EN=re.compile(
    r"^(?:(?:please\s+)?(?:give\s+me|show\s+me|show|find|list|fetch|get\s+me|get|display|search\s+for|retrieve)\s+)?"
    r"(?:(?:all|the|any)\s+)*(?:news\s+articles|newes|news|articles|reports|stories|content|data)"
    r"\s+(?:related\s+to|about|on|regarding|mentioning|containing|with\s+(?:the\s+)?name)\s+(.+?)$",
    re.I)
_LOOKUP_WHERE=re.compile(
    r"^(?:(?:give\s+me|show\s+me|show|find|list|fetch|get|retrieve)\s+)?(?:(?:all|the)\s+)*"
    r"(?:news|newes|articles|reports|data|content)\s+where\s+(.+?)\s+(?:name\s+)?"
    r"(?:is\s+present|is\s+mentioned|appears|is\s+found)$",re.I)
_LOOKUP_ROMAN=re.compile(
    r"^(.+?)\s+(?:gurinchi|gurunchi|gurinichi)\s+(?:all\s+)?(?:news|newes|vaartalu|vaarthalu)\s+"
    r"(?:ivvu|ivvandi|cheppu|cheppandi|chupinchu|chupinchandi|show|give\s+me)$",re.I)
_LOOKUP_TE=re.compile(r"^(.+?)\s+గురించి\s+(?:అన్ని\s+)?వార్తలు\s+(?:ఇవ్వు|ఇవ్వండి|చూపించు|చూపించండి|చెప్పు|చెప్పండి)$")
_QUESTION_START=re.compile(r"^(?:who|what|when|where|why|how|whether|did|does|is|are)\b",re.I)
_SUFFIXES={"","ni","nu","ku","ki","to","lo","pai","ga","garu","gari","yokka","nunchi","nundi",
           "valla","paina","gurinchi","daggara"}

def clean_name(text:str)->str:
    return " ".join(ud.normalize("NFC",text).strip().strip(" .?!;:'\"“”").split())

def extract_lookup_target(question:str)->str|None:
    """Route explicit requests to show/list news, not factual interrogatives."""
    q=clean_name(question)
    for pat in (_LOOKUP_EN,_LOOKUP_WHERE,_LOOKUP_ROMAN,_LOOKUP_TE):
        m=pat.fullmatch(q)
        if m:
            target=clean_name(m.group(1))
            if 2<=len(target)<=180 and not _QUESTION_START.match(target):
                return target
    return None


# Search transcription preserves the Telugu vowel identity. Presentation
# transliteration deliberately spells both long vowels differently for
# readability; using that output as a search key loses e/i and o/u distinctions.
_SEARCH_VOWELS={**VOWELS,"ఆ":"a","ఈ":"i","ఊ":"u","ఏ":"e","ఓ":"o"}
_SEARCH_SIGNS={**SIGNS,"ా":"a","ీ":"i","ూ":"u","ే":"e","ో":"o"}

def _telugu_key(word):
    out=[];i=0
    while i<len(word):
        c=word[i]
        nxt=word[i+1] if i+1<len(word) else ""
        if c in CONSONANTS:
            out.append(CONSONANTS[c])
            if nxt==VIRAMA:
                i+=1
                if i+1<len(word) and word[i+1] in JOINERS:i+=1
            elif nxt in _SEARCH_SIGNS:
                out.append(_SEARCH_SIGNS[nxt]);i+=1
            else:out.append("a")
        elif c in _SEARCH_VOWELS:out.append(_SEARCH_VOWELS[c])
        elif c in NASAL:
            out.append("m" if not nxt or nxt in LABIAL else "n")
        elif c=="ః":out.append("h")
        elif c=="ౝ":out.append("n")
        elif c.isdecimal():out.append(str(ud.decimal(c)))
        else:return "" # unclear script is not guessed
        i+=1
    return "".join(out)

@lru_cache(maxsize=65_536)
def phonetic_token(token:str)->str:
    token=ud.normalize("NFC",token)
    if any("\u0c00"<=c<="\u0c7f" for c in token):
        token=_telugu_key(token)
        if not token:return ""
    token="".join(c for c in ud.normalize("NFKD",token.casefold()) if not ud.combining(c))
    token=re.sub(r"[^a-z0-9]","",token)
    token=re.sub(r"([aeiou])\1+",r"\1",token)
    # A generic romanization convention, not a dictionary of people's names.
    token=token.replace("ayudu","aidu").replace("ayudi","aidi")
    return token

@lru_cache(maxsize=65_536)
def relaxed_token(key:str)->str:
    """Second-tier phonetic equivalence, explicitly labeled on results.

    Conventional transliteration differences: v/w; aspirated/unaspirated
    consonants; s/sh; doubled consonants; terminal i/y; avu/ao.
    This is not fuzzy edit-distance matching or identity resolution.
    """
    key=key.replace("w","v").replace("sh","s")
    key=key.replace("chh","ch")
    key=re.sub(r"([kgjtdpb])h",r"\1",key)
    key=key.replace("avu","ao")
    key=re.sub(r"([a-z])\1+",r"\1",key)
    if key.endswith("y") and len(key)>2:key=key[:-1]+"i"
    return key

def phrase_key(text:str,relaxed=False)->str:
    parts=[phonetic_token(m.group()) for m in _WORD.finditer(text)]
    if not parts or not all(parts):return ""
    return "".join(relaxed_token(k) if relaxed else k for k in parts)


def build_aliases(query:str, aliases=(), include_short=True)->list[dict]:
    target=clean_name(query)
    if not 2<=len(target)<=180:raise ValueError("name/phrase must be 2..180 characters")
    if len(aliases)>12:raise ValueError("at most 12 explicit alternate names")
    rows=[];seen=set()
    def add(value,kind):
        value=clean_name(value)
        k=phrase_key(value)
        if not 2<=len(k)<=180 or k in seen:return
        seen.add(k);rows.append({"name":value,"key":k,"relaxed_key":phrase_key(value,relaxed=True),"kind":kind})
    add(target,"full_name")
    if not rows:raise ValueError("name/phrase has no supported Telugu/Latin text")
    for alias in aliases:
        if not isinstance(alias,str) or len(alias)>180:raise ValueError("invalid explicit alias")
        add(alias,"explicit_alias")
    # Keep a distinctive multi-part given name when the final token is omitted
    # by the newspaper. Never match a surname alone. Report it as a short
    # name, not a verified identity; disable with --exact-name.
    parts=list(_WORD.finditer(target))
    if include_short and len(parts)>=2:
        prefix=target[:parts[-2].end()]
        if len(phrase_key(prefix))>=(8 if len(parts)>=3 else 10):
            add(prefix,"short_name")
    return sorted(rows,key=lambda r:(r["kind"]=="short_name",-len(r["key"])))


def _adjacent(text,prev,cur):
    gap=text[prev.end():cur.start()]
    return not gap or all(c.isspace() or c in "-‐‑–" for c in gap) or (
        len(prev.group())==1 and prev.group().isascii() and gap.strip()==".")

def _matches_key(value,key,last_is_telugu,relaxed=False):
    if value==key:return True
    if not last_is_telugu:return False
    suffixes={relaxed_token(s) for s in _SUFFIXES} if relaxed else _SUFFIXES
    if value.startswith(key) and value[len(key):] in suffixes:return True
    # Inflected Telugu names ending -du can take -di-ni/-di-ki etc.
    if key.endswith("du") and value.startswith(key[:-1]+"i") and value[len(key):] in suffixes:
        return True
    return False

def find_mentions(text:str,aliases:list[dict])->list[dict]:
    """Return source offsets using dynamic normalized and phonetic keys."""
    if not aliases:return []
    words=list(_WORD.finditer(text))
    keys=[phonetic_token(w.group()) for w in words]
    broad=[relaxed_token(k) for k in keys]
    relaxed_keys=[(a,a.get("relaxed_key") or phrase_key(a["name"],relaxed=True)) for a in aliases]
    result=[];i=0
    maxlen=max(len(a["key"]) for a in aliases)
    while i<len(words):
        joined="";relaxed="";best=None
        for j in range(i,min(i+40,len(words))):
            if not keys[j] or (j>i and not _adjacent(text,words[j-1],words[j])):break
            joined+=keys[j];relaxed+=broad[j]
            if len(joined)>maxlen+18:break
            telugu=any("\u0c00"<=c<="\u0c7f" for c in words[j].group())
            hit=next((a for a in aliases if _matches_key(joined,a["key"],telugu)),None)
            method="normalized_spelling"
            if hit is None:
                # Only broaden substantial name/phrase keys, never arbitrary
                # short initials or single-letter abbreviations.
                hit=next((a for a,k in relaxed_keys if len(k)>=5 and _matches_key(relaxed,k,telugu,relaxed=True)),None)
                method="phonetic_variant"
            if hit is not None:
                best=(j,hit,method)
            if not (any(a["key"].startswith(joined) for a in aliases) or
                    any(len(k)>=5 and k.startswith(relaxed) for _,k in relaxed_keys)):
                break
        if best is None:i+=1;continue
        j,a,method=best
        start,end=words[i].start(),words[j].end()
        result.append({"start":start,"end":end,"text":text[start:end],
                       "matched_name":a["name"],"match_kind":a["kind"],"match_method":method})
        i=j+1
    return result


def _article(docs,aliases):
    # Input rows are already sorted within a single issue/article.
    # Combine only this article's stored chunks, so a name split over an
    # adjacent chunk can be found. Never join across article boundaries.
    positions=[];parts=[];offset=0
    for d in docs:
        if parts:offset+=1
        positions.append((offset,offset+len(d.text),d))
        parts.append(d.text);offset+=len(d.text)
    body="\n".join(parts)
    matches=[]
    matched_keys=set()
    for m in find_mentions(body,aliases):
        overlapping=[d for start,end,d in positions if start<m["end"] and end>m["start"]]
        if len(overlapping)>1 and any(left.position is None or right.position is None or
             right.position!=left.position+1 for left,right in zip(overlapping,overlapping[1:])):
            continue  # never create a name across an absent or unknown chunk boundary
        keys=[d.chunk_id for d in overlapping]
        matched_keys.update(keys)
        matches.append({**m,"field":"body","chunk_ids":keys})
    seen=set()
    for d in docs:
        for field in ("headline","subheading"):
            text=getattr(d,field)
            if not text or (field,text) in seen:continue
            seen.add((field,text))
            for m in find_mentions(text,aliases):
                matched_keys.add(d.chunk_id)
                matches.append({**m,"field":field,"chunk_ids":[d.chunk_id]})
    if not matches:return None
    first=docs[0]
    chunks=[{"position":d.position,"text":d.text,"matched":d.chunk_id in matched_keys,**d.citation()} for d in docs]
    return {
       "issue_key":first.issue_key,"article_id":first.article_id,"publisher":first.publisher,
       "edition":first.edition,"kind":first.kind,"issue_date":first.issue_date,
       "headline":first.headline,"subheading":first.subheading,
       "pages":sorted({p for d in docs for p in d.pages}),
       "source_url":first.source_url,"chunk_count":len(docs),
       "matched_chunk_ids":[d.chunk_id for d in docs if d.chunk_id in matched_keys],
       "match_count":len(matches),"mentions":matches,
       "chunks":chunks,
       "match_kinds":sorted({m["match_kind"] for m in matches}),
    }


def lookup_mentions(path:Path,target:str,filters:Filters=Filters(),*,aliases=(),
                    include_short=True,language="auto",question=None)->dict:
    """Read one SQLite snapshot and scan every eligible stored article."""
    names=build_aliases(target,aliases,include_short)
    where,args=filters.sql()
    results=[];scanned=0;article_count=0
    with index_connect(path) as c:
        c.execute("BEGIN")
        snap=get_snapshot(c)
        coverage=c.execute("SELECT MIN(issue_date),MAX(issue_date),COUNT(DISTINCT issue_key) FROM rag_docs d WHERE "+where,args).fetchone()
        docs=[];last=None
        rows=c.execute("SELECT d.payload FROM rag_docs d WHERE "+where+
                       " ORDER BY d.issue_date DESC,d.issue_key,d.article_id,d.position IS NULL,d.position,d.key",args)
        for row in rows:
            d=read_doc(row);scanned+=1
            identity=(d.issue_key,d.article_id)
            if docs and identity!=last:
                article_count+=1
                a=_article(docs,names)
                if a:results.append(a)
                docs=[]
            docs.append(d);last=identity
        if docs:
            article_count+=1
            a=_article(docs,names)
            if a:results.append(a)
    matched=[k for a in results for k in a["matched_chunk_ids"]]
    lang=language if language!="auto" else (language_hint(question or target) or "en")
    answer="\n\n".join("\n".join([a["headline"],*(d["text"] for d in a["chunks"])]) for a in results)
    # This is preserved archive content, not a generated answer; retain the
    # exact raw source in chunks even when the request is in English.
    return {
        "status":"matches_found" if results else "no_matches",
        "response_type":"mention_search","response_language":lang,
        "target":target,"query":question or target,"aliases":names,"answer":answer,
        "claims":[],"articles":results,
        "article_count":len(results),"matched_chunk_count":len(matched),
        "returned_chunk_count":sum(a["chunk_count"] for a in results),
        "mention_count":sum(a["match_count"] for a in results),
        "scanned_articles":article_count,"scanned_chunks":scanned,
        "retrieved_chunk_ids":matched,"snapshot":snap,
        "archive_coverage":{"earliest_publication_date":coverage[0],"latest_publication_date":coverage[1],"issues":coverage[2]},
        "rag_version":RAG_VERSION,"model_events":[],"llm_used":False,
        "source_text_preserved":True,
        "coverage_note":"All eligible indexed chunks scanned; uncertain OCR spellings and unindexed newspapers may still be missed. Short/phonetic matches are mentions, not identity verification."
    }
