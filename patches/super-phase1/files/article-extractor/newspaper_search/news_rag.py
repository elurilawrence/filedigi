"""Newspaper Archive RAG V3.1 — reader-friendly answers and adaptive retrieval."""
from __future__ import annotations

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[2])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from rag_core import (VERSION,RAG_VERSION,EMBED_MODEL,ANSWER_MODEL,LocalOllama,Filters,ask,search,
                      sync_index,index_connect,get_snapshot,normalized,tokens)
from rag_mysql import connect,inspect,read_corpus,publish
from rag_language import prepare_query,UI
from rag_mentions import lookup_mentions
from rag_adaptive import ask_adaptive, page_result, MODES, SIZES
from rag_display import format_archive_clean, format_mentions_clean, format_factual_clean

PROJECT=Path(__file__).resolve().parents[1]
DEFAULT_INDEX=PROJECT/"var"/"newspaper-rag"/"index.sqlite3"


def display(value:dict)->None:print(json.dumps(value,ensure_ascii=False,indent=2))


def add_filters(p,retrieval=True):
    p.add_argument("--date",help="exact publication date YYYY-MM-DD")
    p.add_argument("--from-date");p.add_argument("--to-date")
    p.add_argument("--edition");p.add_argument("--publisher");p.add_argument("--kind",choices=("main","district"))
    p.add_argument("--strict-geometry",action="store_true",help="only V15 exact line geometry records")
    if retrieval:
        p.add_argument("--top-k",type=int,default=12);p.add_argument("--lexical-only",action="store_true")


def filters(a):
    if a.date and (a.from_date or a.to_date):raise ValueError("use --date or a date range, not both")
    return Filters(a.date or a.from_date,a.date or a.to_date,a.publisher,a.edition,a.kind,a.strict_geometry)


def format_mentions(r,matches_only=False,show_evidence=False):
    """Display all matched articles with original source text, not LLM answers."""
    lang=r.get("response_language","en")
    heading={
        "en":("News mentioning", "articles", "matching chunks", "Matched text", "Source"),
        "te":("ఈ పేరుతో ఉన్న వార్తలు", "కథనాలు", "మ్యాచ్ అయిన భాగాలు", "సరిపోలిన పదాలు", "మూలం"),
        "roman-te":("Ee peru unna news", "articles", "matching chunks", "Match ayina peru", "Source")
    }[lang]
    print(f"\n{heading[0]}: {r['target']}")
    print(f"{r['article_count']} {heading[1]} | {r['matched_chunk_count']} {heading[2]} | {r['mention_count']} mentions")
    if not r["articles"]:
        print({"en":"No matching name was found in the selected indexed newspaper data.",
               "te":"ఎంచుకున్న పత్రిక పాఠ్యంలో ఈ పేరు కనిపించలేదు.",
               "roman-te":"Select chesina newspaper data lo ee peru dorakaledu."}[lang])
    for n,a in enumerate(r["articles"],1):
        print("\n"+"="*68)
        print(f"{n}. {a['headline']}")
        if a["subheading"]:print(a["subheading"])
        page=", ".join(map(str,a["pages"])) or "not stored"
        print(f"{heading[4]}: {a['publisher']} | {a['edition']} | {a['issue_date']} | Page(s): {page}")
        seen=set()
        for m in a["mentions"]:
            key=(m["text"],m["match_kind"],m.get("match_method","normalized_spelling"))
            if key not in seen:
                seen.add(key);print(f"{heading[3]}: {m['text']} [{m['match_kind']}; {m.get('match_method','normalized_spelling')}]")
        print()
        for d in a["chunks"]:
            if matches_only and not d["matched"]:continue
            if show_evidence:
                print(f"[chunk {d['chunk_id']} | pages {d['pages']} | matched={d['matched']}]")
            print(d["text"])
        if a.get("source_url"):print("\n"+a["source_url"])
    cov=r["archive_coverage"]
    print("\n"+"="*68)
    print(f"Scanned: {r['scanned_articles']} articles / {r['scanned_chunks']} chunks; no top-k limit, no LLM.")
    print(f"Indexed publications: {cov['earliest_publication_date'] or 'none'} to {cov['latest_publication_date'] or 'none'} ({cov['issues']} issues)")
    print("Original extracted text. Short-name and phonetic matches are not identity verification; OCR errors and unindexed issues may be missed.")


def format_archive(r,show_evidence=False):
    lang=r["response_language"]
    labels={
      "en":{"found":"Matching articles","chunks":"Retrieved chunks","edition":"Complete matching editions",
            "other":"Mentions in other editions","name":"Name matches","topic":"Topic matches",
            "literal":"Literal matches (relevance not fully checked)","all":"Archive articles",
            "source":"Source","page":"PDF pages","overview":"Coverage","fallback":"Original source excerpt (summary not verified)",
            "partial":"Some excerpt summaries could not be verified.","empty":"No matching articles in the selected indexed archive.",
            "original":"Original extracted content","next":"Use next / prev / :open NUMBER / :size small|medium|large|extra-large.",
            "dates":"Publication dates","displayed":"Displaying","unresolved":"Articles with unresolved topic classification",
            "scope":"Retrieval scope","warning":"Indexed newspaper data, not a claim of complete printed-paper coverage. OCR errors may remain."},
      "te":{"found":"సరిపోలిన కథనాలు","chunks":"తిరిగి పొందిన పాఠ్య భాగాలు","edition":"సరిపోలిన ఎడిషన్లలోని అన్ని కథనాలు",
            "other":"ఇతర ఎడిషన్లలో ప్రస్తావనలు","name":"పేరు ప్రస్తావించిన కథనాలు","topic":"విషయానికి సంబంధించిన కథనాలు",
            "literal":"పదప్రస్తావన మాత్రమే (సంబంధితత పూర్తిగా నిర్ధారణ కాలేదు)","all":"నిల్వ చేసిన కథనాలు",
            "source":"మూలం","page":"PDF పేజీలు","overview":"శోధన పరిధి","fallback":"మూల పాఠ్యం (సారాంశం నిర్ధారణ కాలేదు)",
            "partial":"కొన్ని భాగాల సారాంశాలు నిర్ధారణ కాలేదు.","empty":"ఎంచుకున్న సూచీకృత పత్రికల్లో సరిపోలిన కథనాలు లేవు.",
            "original":"అసలు సేకరించిన పాఠ్యం","next":"తదుపరి కోసం next, గత పేజీ కోసం prev, పూర్తి కథనం కోసం :open NUMBER.",
            "dates":"పత్రిక తేదీలు","displayed":"చూపిస్తున్న కథనాలు","unresolved":"సంబంధితత నిర్ధారణ కాని కథనాలు",
            "scope":"శోధన రకం","warning":"సూచీకరించిన పత్రిక పాఠ్యం మాత్రమే; OCR పొరపాట్లు ఉండవచ్చు. ముద్రిత పత్రికలోని మొత్తం వార్తలు అని నిర్ధారణ కాదు."},
      "roman-te":{"found":"Dorikina articles","chunks":"Retrieve chesina chunks","edition":"Matching editions lo anni articles",
            "other":"Vere editions lo mentions","name":"Peru unna articles","topic":"Topic matches",
            "literal":"Literal matches (relevance confirm kaaledu)","all":"Archive articles",
            "source":"Source","page":"PDF pages","overview":"Search coverage","fallback":"Original source excerpt (summary confirm kaaledu)",
            "partial":"Konni excerpt summaries confirm kaaledu.","empty":"Select chesina archive lo matching articles levu.",
            "original":"Original extracted text","next":"Next / prev / :open NUMBER / :size extra-large use cheyandi.",
            "dates":"Paper dates","displayed":"Chupistunna articles","unresolved":"Relevance confirm kaani articles",
            "scope":"Search scope","warning":"Indexed newspaper text maatrame. OCR lo errors undavachu; printed paper mottham ani guarantee kaadu."}
    }[lang]
    if r["status"]=="clarification_required":
        print("\n"+r["answer"]);return
    cov=r["coverage"];pg=r["pagination"]
    print(f"\n{labels['found']}: {r['article_count']} | {labels['chunks']}: {r['returned_chunk_count']}")
    print(f"{labels['scope']}: {r['scope']} | Size: {r['response_size']}")
    if r.get("target"):print(r["target"])
    dates=r["archive_coverage"]
    if dates["earliest_publication_date"]:
        print(f"{labels['dates']}: {dates['earliest_publication_date']} — {dates['latest_publication_date']} ({dates['issues']} issues)")
    print("Index synced:",r["snapshot"].get("synced_at","unknown"))
    expected=cov.get("metadata_articles_expected")
    if expected is not None:
        print(f"{labels['edition']}: {cov['metadata_articles_retrieved']}/{expected}")
        if not r["matched_editions"]:print("No matching edition metadata; only separately labeled mentions can be returned.")
    print(f"{labels['overview']}: {cov['eligible_articles_scanned']} articles / {cov['eligible_chunks_scanned']} chunks scanned")
    if cov.get("articles_with_unresolved_segments"):
        print(f"{labels['unresolved']}: {cov['articles_with_unresolved_segments']}")
    if r["query_plan"]["intent"]=="analytics":
        print(f"\n{r['counts_by'].upper()} | articles | chunks")
        for x in r["counts"]:print(f"{x['name']} | {x['articles']} | {x['chunks']}")
    if not r["articles"]:
        print(labels["empty"] if r["status"]!="classification_incomplete" else labels["unresolved"])
    relation={"district_edition":"edition","edition":"edition","other_edition_mention":"other",
              "name_mention":"name","topic_model_match":"topic","topic_literal_unverified":"literal","archive":"all"}
    current=None
    for a in r["articles"]:
        rel=relation.get(a["relation"],"all")
        if rel!=current:
            print("\n--- "+labels[rel]+" ---");current=rel
        print(f"\n{a['number']}. {a['headline']}")
        print(f"   [{labels['source']}] {a['publisher']} | {a['edition']} | {a['issue_date']} | {labels['page']}: "+", ".join(map(str,a["pages"])))
        for claim in a.get("claims",[]):
            ids=list(dict.fromkeys(e["id"] for e in claim["evidence"]))
            print("   "+claim["text"]+" "+" ".join(f"[{i}]" for i in ids))
            if show_evidence:
                for e in claim["evidence"]:print(f"   [{e['id']}] chunk {e['chunk_id']} | {labels['page']} {e['pages']}: {e['quote']}")
        if a.get("summary_status")=="partial":print("   "+labels["partial"])
        if a.get("original_excerpt"):
            print("   "+labels["fallback"]+": "+a["original_excerpt"]["text"])
        if a.get("chunks"):
            print("   "+labels["original"]+":")
            for c in a["chunks"]:
                if c.get("subheading"):print("   "+c["subheading"])
                if show_evidence:print(f"   [chunk {c['chunk_id']} | {labels['page']} {c['pages']}]")
                print(c["text"])
    print(f"\n{labels['displayed']}: {pg['first_article']}–{pg['last_article']} / {pg['total_articles']} (page {pg['page']}/{pg['pages']})")
    if pg["pages"]>1:print(labels["next"]+f"  One-shot CLI: --page {min(pg['page']+1,pg['pages'])}.")
    if r["response_size"] in ("medium","large"):
        print(f"Verified summaries: {cov['articles_with_verified_summaries']}/{cov['displayed_articles']} | "
              f"Verified evidence slices: {cov['summary_spans_verified']}/{cov['summary_spans_selected']}")
    print(labels["warning"])
    if show_evidence and r.get("summary_errors"):print("Summary diagnostics:",r["summary_errors"])


def format_answer(r,show_evidence=False,matches_only=False,interactive=False):
    if not show_evidence:
        if r.get("response_type")=="archive_search":return format_archive_clean(r,interactive)
        if r.get("response_type")=="mention_search":return format_mentions_clean(r,matches_only)
        return format_factual_clean(r)
    if r.get("response_type")=="archive_search":return format_archive(r,show_evidence)
    if r.get("response_type")=="mention_search":
        return format_mentions(r,matches_only,show_evidence)
    lang=r.get("response_language","en")
    ui=UI.get(lang,UI["en"])
    if r["status"]=="answered":
        print()
        for c in r["claims"]:
            ids=list(dict.fromkeys(e["id"] for e in c["evidence"]))
            print(c["text"]," ".join(f"[{i}]" for i in ids),flush=True)
        print("\n"+ui["sources"]+":")
        seen=set()
        for claim in r["claims"]:
            for e in claim["evidence"]:
                key=(e["source"],e["article_id"],e["chunk_id"],e["quote"]) if show_evidence else (
                    e["id"],e["publisher"],e["edition"],e["issue_date"],e["article_id"],tuple(e["pages"]))
                if key in seen:continue
                seen.add(key)
                pg=", ".join(map(str,e["pages"])) if e["pages"] else ui["none"]
                print(f"[{e['id']}] {e['publisher']} | {e['edition']} | {e['issue_date']} | {ui['page']}: {pg}")
                if show_evidence:
                    print(f"  {e['headline']}\n  {ui['chunk']}: {e['chunk_id']}\n  {ui['evidence']}: {e['quote']}\n  {ui['status']}: {e['evidence_status']}")
                    if e["source_url"]:print("  "+ui["source"]+":",e["source_url"])
        if show_evidence:print("\n"+r["quality_note"])
        elif r.get("partial_answer"):
            print({"en":"Note: Other candidate details could not be confirmed.",
                   "te":"గమనిక: మరికొన్ని వివరాలను నిర్ధారించలేకపోయాం.",
                   "roman-te":"Note: Inka konni details confirm kaaledu."}[lang])
        if not show_evidence:
            if r.get("literal_rendered_claim_count",0):
                print("Note: Some sentences use literal Roman Telugu.")
            print({"en":"Source: indexed newspaper text; OCR may contain errors.",
                   "te":"మూలం: సూచీకరించిన వార్తాపత్రిక పాఠ్యం; OCR పొరపాట్లు ఉండవచ్చు.",
                   "roman-te":"Source: indexed newspaper text; OCR lo errors undavachu."}[lang])
    else:
        print("\n"+r["answer"],flush=True)
        if r["status"] in {"model_output_failed","verification_failed","retrieval_failed"}:
            print("Diagnostic:",r["reason"])
            failed=[e for e in r.get("model_events",[]) if e.get("status")=="failed"]
            if failed:
                e=failed[-1]
                print("Model stage:",e.get("stage"),"| stop reason:",e.get("done_reason"),"| generated tokens:",e.get("eval_count"))
    coverage=r.get("archive_coverage",{})
    latest=coverage.get("latest_publication_date")
    if latest:
        label={"en":"Indexed newspaper dates","te":"సూచీకరించిన పత్రిక తేదీలు","roman-te":"Archive paper dates"}[lang]
        first=coverage.get("earliest_publication_date")
        print(f"{label}: {first if first==latest else str(first)+' to '+latest} ({coverage['issues']} issues)")
    if show_evidence:
        print(ui["snapshot"]+":",r["snapshot"]["synced_at"],"|",r["snapshot"]["chunks"],ui["chunks"])


@_telemetry_instrument("rag.evaluate")
def evaluate(index:Path,path:Path,ollama,model:str,semantic:bool,top_k:int,expand=True,adaptive=False):
    """User-authored QA gold. No automatic labels from LLM output."""
    cases=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases,list) or not cases:raise ValueError("expected nonempty QA gold case array")
    rows=[];benchmark_hash=None
    for i,c in enumerate(cases):
        q=c["question"];wanted=set(map(str,c.get("expected_chunk_ids",[])))
        terms=c.get("required_answer_terms",[]);no_answer=c.get("expect_abstain",False)
        if type(no_answer) is not bool or not isinstance(terms,list) or any(not isinstance(t,str) or not t.strip() for t in terms):raise ValueError("invalid QA gold")
        if not no_answer and (not wanted or not terms):raise ValueError("answerable cases require independently verified expected chunks and critical terms")
        if no_answer and (wanted or terms):raise ValueError("abstention gold contains positive answer evidence")
        f=Filters(**c.get("filters",{}))
        if adaptive:
            ans=ask_adaptive(index,q,ollama,f,model,c.get("language","auto"),top_k,semantic,expand,
                             mode=c.get("mode","auto"),size=c.get("response_size","extra-large"))
            if ans.get("response_type")=="archive_search" and ans["status"]!="clarification_required":
                ans=page_result(ans,1,0,ollama,model)
        else:ans=ask(index,q,ollama,f,model,c.get("language","auto"),top_k,semantic,expand)
        found=set(ans.get("retrieved_chunk_ids",[]))
        h=ans["snapshot"]["corpus_hash"]
        if benchmark_hash is None:benchmark_hash=h
        elif h!=benchmark_hash:raise ValueError("index changed during multilingual QA benchmark")
        expected_language=c.get("expected_language")
        if expected_language not in (None,"te","en","roman-te"):raise ValueError("invalid expected_language")
        language_pass=ans.get("response_language")==expected_language if expected_language else None
        is_lookup=ans.get("response_type") in {"mention_search","archive_search"}
        cited=({d["chunk_id"] for a in ans["articles"] for d in a.get("chunks",[])} | {e["chunk_id"] for claim in ans.get("claims",[]) for e in claim["evidence"]} if is_lookup else
               {e["chunk_id"] for claim in ans["claims"] for e in claim["evidence"]})
        matched=all(normalized(t).casefold() in normalized(ans["answer"]).casefold() for t in terms)
        # Technical failures/clarification are not successful evidence abstentions.
        # Partial answers require review rather than being counted as full passes.
        partial=bool(ans.get("partial_answer",False) or ans.get("coverage",{}).get("articles_with_unresolved_segments",0))
        expected_count=c.get("expected_article_count")
        if expected_count is not None and (type(expected_count) is not int or expected_count<0):
            raise ValueError("expected_article_count must be an independently verified nonnegative integer")
        count_pass=(ans.get("article_count")==expected_count) if expected_count is not None else None
        passed=((ans["status"] in {"insufficient_evidence","conflicting_evidence","no_matches"}) if no_answer else
                (ans["status"] in {"answered","matches_found"} and not partial and matched and bool(cited&wanted))) and language_pass is not False and count_pass is not False
        rows.append({"case":c.get("id",i+1),"question":q,"expected_abstain":no_answer,
                     "retrieval_any_expected":bool(found&wanted) if wanted else None,
                     "retrieval_recall":len(found&wanted)/len(wanted) if wanted else None,
                     "critical_terms_pass":matched if not no_answer else None,
                     "cited_expected_chunk":bool(cited&wanted) if wanted else None,
                     "expected_language":expected_language,"response_language_pass":language_pass,
                     "expected_article_count":expected_count,"article_count_pass":count_pass,
                     "partial_answer":partial,"passed_automatic_checks":passed,"result":ans})
        print("QA case",i+1,"PASS" if passed else "CHECK",flush=True)
    pos=[r for r in rows if not r["expected_abstain"]];neg=[r for r in rows if r["expected_abstain"]]
    lang=[r for r in rows if r["response_language_pass"] is not None]
    return {"cases":len(rows),"corpus_hash":benchmark_hash,
        "partial_answers":sum(r["partial_answer"] for r in rows),
        "adaptive_evaluation":adaptive,
        "article_count_pass_rate":(sum(r["article_count_pass"] is True for r in rows)/sum(r["article_count_pass"] is not None for r in rows)) if any(r["article_count_pass"] is not None for r in rows) else None,
        "technical_failures":sum(r["result"]["status"] in {"model_output_failed","verification_failed","retrieval_failed"} for r in rows),
        "response_language_selection_pass_rate":sum(r["response_language_pass"] for r in lang)/len(lang) if lang else None,
        "retrieval_recall_at_k":sum(r["retrieval_recall"] for r in pos)/len(pos) if pos else None,
        "retrieval_hit_rate_at_k":sum(r["retrieval_any_expected"] for r in pos)/len(pos) if pos else None,
        "answer_critical_term_and_source_pass_rate":sum(r["passed_automatic_checks"] for r in pos)/len(pos) if pos else None,
        "abstention_pass_rate":sum(r["passed_automatic_checks"] for r in neg)/len(neg) if neg else None,
        "note":"Automatic critical-term/source checks are not a human factual-correctness rating. Review answers against the original PDF.",
        "rows":rows}


@_telemetry_instrument("rag.cli")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version",action="version",version=RAG_VERSION)
    p.add_argument("--index",type=Path,default=DEFAULT_INDEX)
    p.add_argument("--ollama-port",type=int,default=11434)
    p.add_argument("--timeout",type=int,default=240)
    s=p.add_subparsers(dest="command",required=True)
    s.add_parser("inspect",help="inspect existing DB columns and counts, read-only")
    y=s.add_parser("publish-v15",help="explicitly publish a complete locked V15 report in separate versioned MySQL tables")
    y.add_argument("output_dir",type=Path)
    y=s.add_parser("sync",help="atomic snapshot of accepted MySQL chunks into hybrid search index")
    y.add_argument("--source",choices=("archive","published","both"),default="both")
    y.add_argument("--embedding-model",default=EMBED_MODEL)
    y.add_argument("--lexical-only",action="store_true")
    y.add_argument("--max-chunks",type=int,default=100_000)
    y.add_argument("--batch",type=int,default=16)
    y=s.add_parser("status")
    y=s.add_parser("inventory",help="read indexed issue and headline metadata without an LLM")
    y.add_argument("--limit",type=int,default=30)
    y=s.add_parser("doctor",help="local JSON generation and indexed embedding preflight; no DB write")
    y.add_argument("--model",default=ANSWER_MODEL)
    y.add_argument("--embedding-model",default=EMBED_MODEL)
    y=s.add_parser("search");y.add_argument("question");add_filters(y)
    y.add_argument("--model",default=ANSWER_MODEL)
    y.add_argument("--no-query-expansion",action="store_true")
    y=s.add_parser("mentions",help="find all archived name/phrase mentions without an LLM")
    y.add_argument("name");y.add_argument("--alias",action="append",default=[],help="explicit alternate name; repeat as needed")
    y.add_argument("--exact-name",action="store_true",help="do not include inferred shorter names")
    y.add_argument("--matches-only",action="store_true",help="plain view: only chunks that contain a matched name")
    y.add_argument("--json",action="store_true")
    y.add_argument("--evidence",action="store_true")
    y.add_argument("--language",choices=("auto","te","en","roman-te"),default="auto")
    add_filters(y,retrieval=False)
    for cmd in ("ask","chat"):
        y=s.add_parser(cmd)
        if cmd=="ask":y.add_argument("question")
        y.add_argument("--model",default=ANSWER_MODEL);y.add_argument("--language",choices=("auto","te","en","roman-te"),default="auto")
        y.add_argument("--json",action="store_true");y.add_argument("--evidence",action="store_true",help="show original source excerpts and diagnostics");add_filters(y)
        y.add_argument("--no-query-expansion",action="store_true")
        y.add_argument("--mode",choices=MODES,default="auto")
        y.add_argument("--size",choices=SIZES,default="auto",help="response detail; broad scope never changes")
        y.add_argument("--page-size",type=int,default=20,help="articles per display page; 0 means all")
        y.add_argument("--page",type=int,default=1,help="display page for a comprehensive result")
        y.add_argument("--matches-only",action="store_true",help="plain mention-search view: only matching chunks")
    y=s.add_parser("eval");y.add_argument("gold",type=Path);y.add_argument("--output",type=Path,required=True)
    y.add_argument("--model",default=ANSWER_MODEL);y.add_argument("--top-k",type=int,default=12);y.add_argument("--lexical-only",action="store_true")
    y.add_argument("--no-query-expansion",action="store_true")
    y.add_argument("--adaptive",action="store_true",help="evaluate V3 routing and comprehensive coverage; optional gold expected_article_count")
    a=p.parse_args();idx=a.index.resolve();ollama=LocalOllama(a.ollama_port,a.timeout)
    if a.command=="inspect":
        with connect() as db:display(inspect(db))
        return
    if a.command=="publish-v15":
        with connect() as db:display(publish(db,a.output_dir))
        return
    if a.command=="sync":
        with connect() as db:docs=read_corpus(db,a.source,a.max_chunks)
        print(f"Loaded {len(docs)} accepted stored DB chunks. Building index...",flush=True)
        display(sync_index(idx,docs,ollama,None if a.lexical_only else a.embedding_model,a.source,a.batch));return
    if a.command=="status":
        with index_connect(idx) as c:display({"rag_version":RAG_VERSION,**get_snapshot(c)})
        return
    if a.command=="inventory":
        if not 1<=a.limit<=500:raise ValueError("inventory limit must be 1..500")
        with index_connect(idx) as c:
            c.execute("BEGIN");snap=get_snapshot(c)
            rows=[dict(x) for x in c.execute("SELECT issue_date,publisher,edition,kind,COUNT(DISTINCT article_id) articles,COUNT(*) chunks "
                    "FROM rag_docs GROUP BY issue_key,issue_date,publisher,edition,kind ORDER BY issue_date DESC,edition")]
            examples=[];seen=set()
            for r in c.execute("SELECT payload FROM rag_docs ORDER BY issue_date DESC,edition,article_id,position"):
                d=json.loads(r["payload"]);key=(d["issue_key"],d["article_id"])
                if key in seen:continue
                seen.add(key);examples.append({k:d[k] for k in ("issue_date","edition","headline","article_id","chunk_id","pages")})
                if len(examples)>=a.limit:break
        display({"rag_version":RAG_VERSION,"snapshot":snap,"issues":rows,"headline_samples":examples});return
    if a.command=="doctor":
        report={"rag_version":RAG_VERSION,"index_path":str(idx),"chat_preflight":None,"embedding_preflight":None}
        if idx.exists():
            with index_connect(idx) as c:report["snapshot"]=get_snapshot(c)
        try:
            report["chat_preflight"]=ollama.preflight(a.model)
            m=a.embedding_model;md=ollama.model_digest(m)
            vectors=ollama.embed(m,["Telugu language test"])
            if len(vectors)!=1 or ollama.model_digest(m)!=md:raise ValueError("embedding preflight mismatch")
            snap=report.get("snapshot",{})
            compatible=(not snap.get("embedding_model") or
                        (snap["embedding_model"]==m and snap["embedding_digest"]==md and snap["embedding_dimensions"]==len(vectors[0])))
            report["embedding_preflight"]={"passed":True,"model":m,"dimensions":len(vectors[0]),"index_compatible":compatible}
            report["passed"]=compatible
        except (ValueError,RuntimeError) as e:
            report["passed"]=False;report["reason"]=str(e)[:200]
        report["model_events"]=ollama.events
        display(report)
        if not report["passed"]:raise SystemExit(1)
        return
    if a.command=="search":
        plan=prepare_query(a.question,ollama,a.model,"auto",not a.no_query_expansion)
        snap,hits=search(idx,a.question,filters(a),ollama,a.top_k,not a.lexical_only,
                          plan.retrieval_queries[1:])
        display({"snapshot":snap,"query_plan":plan.as_dict(),"hits":[{**h,"doc":asdict(h["doc"])} for h in hits]});return
    if a.command=="mentions":
        r=lookup_mentions(idx,a.name,filters(a),aliases=a.alias,include_short=not a.exact_name,language=a.language)
        display(r) if a.json else format_answer(r,a.evidence,a.matches_only)
        return
    if a.command in {"ask","chat"}:
        f=filters(a)
        if not 0<=a.page_size<=500 or a.page<1:raise ValueError("page-size must be 0..500; page must be >=1")
        session={"result":None,"page":a.page,"size":None,"cache":{}}
        def emit(result):
            display(result) if a.json else format_answer(result,a.evidence,a.matches_only,a.command=="chat")
        def show(page=None,size=None,page_size=None):
            result=session["result"]
            if result is None:raise ValueError("No comprehensive result to display yet")
            if page is None:page=session["page"]
            return emit(page_result(result,page,a.page_size if page_size is None else page_size,
                ollama,a.model,size or session["size"],a.matches_only,session["cache"]))
        def one(q):
            result=ask_adaptive(idx,q,ollama,f,a.model,a.language,a.top_k,not a.lexical_only,
                not a.no_query_expansion,mode=a.mode,size=a.size)
            if result.get("response_type")=="archive_search" and result["status"]!="clarification_required":
                session.update(result=result,page=a.page,size=result["response_size"],cache={})
                show()
            else:
                session.update(result=None,page=a.page,size=None,cache={})
                emit(result)
        def command(q):
            parts=q.split();cmd=parts[0].casefold()
            if not session["result"]:return False
            if cmd in {"next","more",":next","prev",":prev"} and len(parts)==1:
                n=session["page"]+(-1 if cmd in {"prev",":prev"} else 1);show(n);session["page"]=n;return True
            if cmd==":page" and len(parts)==2:
                n=int(parts[1]);show(n);session["page"]=n;return True
            if cmd in {":open","open"} and len(parts)==2:
                show(int(parts[1]),"extra-large",1);return True
            if cmd==":size" and len(parts)==2:
                v=parts[1].lower()
                if v not in SIZES[1:]:raise ValueError("size: small, medium, large, extra-large")
                show(size=v);session["size"]=v;return True
            if cmd==":all" and len(parts)==1:
                show(1,"extra-large",0);return True
            return False
        if a.command=="ask":one(a.question)
        else:
            print(f"Newspaper Archive Q&A | {RAG_VERSION} | Telugu, English, Roman Telugu. Type exit to stop.")
            print("Ask a question about the newspapers. Type exit to stop.")
            while True:
                try:q=input("\nQuestion> ").strip()
                except (EOFError,KeyboardInterrupt):break
                if q.casefold() in {"exit","quit"}:break
                if q:
                    try:
                        if not command(q):one(q)
                    except (ValueError,RuntimeError) as e:
                        if a.evidence or a.json:print("Error:",e,file=sys.stderr)
                        else:print("Sorry, I couldn't complete that request. Please try again.")
        return
    if a.command=="eval":
        r=evaluate(idx,a.gold,ollama,a.model,not a.lexical_only,a.top_k,not a.no_query_expansion,a.adaptive)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        if a.output.exists():raise ValueError("evaluation output already exists; choose a new file")
        a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        display({k:v for k,v in r.items() if k!="rows"})


if __name__=="__main__":
    try:main()
    except (ValueError,RuntimeError,OSError) as e:
        if "ask" in sys.argv[1:] and "--evidence" not in sys.argv and "--json" not in sys.argv:
            print("Sorry, I couldn't complete that request. Please try again.",file=sys.stderr)
        else:print(f"news-rag: {e}",file=sys.stderr)
        raise SystemExit(1)
