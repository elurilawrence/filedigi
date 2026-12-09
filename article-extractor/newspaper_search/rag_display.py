"""Reader-facing newspaper answers. Developer diagnostics stay in --json / --evidence."""
from __future__ import annotations
from datetime import date
import re
import unicodedata

from rag_language import answer_language_valid
from rag_reader_quality import collapse_claims,reader_claim_rejection,site_location_claim

WORDS={
    "en":{
        "found":"{n} news reports found.",
        "empty":"I couldn't find any matching news reports in the available newspapers.",
        "unclear":"I couldn't confirm a reliable answer from the available newspaper reports.",
        "clarify":"Could you tell me a little more about the news you're looking for?",
        "other":"Reports from other editions",
        "related":"Other reports that may be related",
        "page":"p.","pages":"pp.","source":"Sources","edition":"edition",
        "unreadable":"Details of these reports could not be read clearly enough to summarize:",
        "partial":"Some other details could not be confirmed.",
        "location":"The available reports do not clearly identify the location.",
        "more":"More news is available.",
        "incomplete":"There may be other relevant reports whose details could not be confirmed.",
        "open":"To read the original of a report, type open followed by its number.",
        "original":"Original newspaper text",
        "raw_note":"Some words in the original text may be unclear.",
        "showing":"Showing reports {first}–{last} / {total}.",
        "next":"Type next for more reports.",
        "counts":"News reports by {group}","count_row":"{name}: {n} reports",
        "date":"date","publisher":"newspaper","group_edition":"edition",
    },
    "te":{
        "found":"{n} వార్తా కథనాలు లభించాయి.",
        "empty":"అందుబాటులో ఉన్న పత్రికల్లో ఈ విషయానికి సంబంధించిన వార్తలు కనిపించలేదు.",
        "unclear":"అందుబాటులో ఉన్న వార్తల ఆధారంగా నమ్మకమైన సమాధానం ఇవ్వలేకపోయాను.",
        "clarify":"మీరు వెతుకుతున్న వార్త గురించి ఇంకొంచెం వివరంగా చెప్పగలరా?",
        "other":"ఇతర ఎడిషన్లలో వచ్చిన వార్తలు",
        "related":"సంబంధం ఉండవచ్చని కనిపించిన ఇతర వార్తలు",
        "page":"పేజీ","pages":"పేజీలు","source":"మూల పత్రికలు","edition":"ఎడిషన్",
        "unreadable":"ఈ వార్తల వివరాలు స్పష్టంగా చదవలేకపోయాను:",
        "partial":"మరికొన్ని వివరాలను నిర్ధారించలేకపోయాను.",
        "location":"అందుబాటులో ఉన్న వార్తల్లో స్థలం పేరు స్పష్టంగా పేర్కొనలేదు.",
        "more":"ఇంకా వార్తలు అందుబాటులో ఉన్నాయి.",
        "incomplete":"ఇంకా సంబంధిత వార్తలు ఉండవచ్చు; వాటి వివరాలు నిర్ధారించలేకపోయాను.",
        "open":"అసలు వార్తను చదవడానికి open అని టైప్ చేసి వార్త సంఖ్యను ఇవ్వండి.",
        "original":"పత్రికలోని అసలు వార్త",
        "raw_note":"అసలు పాఠ్యంలో కొన్ని పదాలు అస్పష్టంగా ఉండవచ్చు.",
        "showing":"చూపిస్తున్న వార్తలు {first}–{last} / {total}.",
        "next":"మరిన్ని వార్తల కోసం next అని టైప్ చేయండి.",
        "counts":"{group} వారీగా వార్తలు","count_row":"{name}: {n} వార్తలు",
        "date":"తేదీ","publisher":"పత్రిక","group_edition":"ఎడిషన్",
    },
    "roman-te":{
        "found":"{n} vaarthalu dorikayi.",
        "empty":"Andubaatulo unna patrikallo ee vishayaniki sambandhinchina vaarthalu dorakaledu.",
        "unclear":"Andubaatulo unna vaarthala aadharanga nammakamaina samadhanam cheppalekapoyanu.",
        "clarify":"Meeru vetukutunna vaartha gurinchi konchem vivaranga cheppagalara?",
        "other":"Vere editions lo vachina vaarthalu",
        "related":"Sambandham undavachani anipinchina itara vaarthalu",
        "page":"page","pages":"pages","source":"Aadharamaina patrikalu","edition":"edition",
        "unreadable":"Ee vaarthala vivaralu spashtanga chadavalekapoyanu:",
        "partial":"Inka konni vivaralanu nirdharinchalekapoyanu.",
        "location":"Andubaatulo unna vaarthallo sthalam peru spashtanga cheppaledu.",
        "more":"Inka vaarthalu andubaatulo unnayi.",
        "incomplete":"Inka sambandhita vaarthalu undavachu; vaati vivaralu nirdharinchalekapoyanu.",
        "open":"Asalu vaartha chadavadaniki open ani type chesi vaartha number ivvandi.",
        "original":"Patrikaloni asalu vaartha",
        "raw_note":"Asalu vaarthalo konni padalu spashtanga undakapovachu.",
        "showing":"Chupistunna vaarthalu {first}–{last} / {total}.",
        "next":"Marinni vaarthala kosam next ani type cheyandi.",
        "counts":"{group} vaariga vaarthalu","count_row":"{name}: {n} vaarthalu",
        "date":"thedee","publisher":"patrika","group_edition":"edition",
    },
}
MONTHS={
    "en":"January February March April May June July August September October November December".split(),
    "te":"జనవరి ఫిబ్రవరి మార్చి ఏప్రిల్ మే జూన్ జూలై ఆగస్టు సెప్టెంబర్ అక్టోబర్ నవంబర్ డిసెంబర్".split(),
    "roman-te":"January February March April May June July August September October November December".split(),
}


def words(result):
    lang=result.get("response_language","en")
    return WORDS.get(lang,WORDS["en"])


def safe(text,flat=True):
    """Preserve the content; strip terminal control codes and flatten line wrapping."""
    text=str(text or "")
    text=re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "",text)
    text="".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in {"Cc","Cs"} )
    return " ".join(text.split()) if flat else text.strip()


def format_date(day,lang):
    try:d=date.fromisoformat(day)
    except (ValueError,TypeError):return safe(day)
    return f"{d.day} {MONTHS.get(lang,MONTHS['en'])[d.month-1]} {d.year}"


def publisher_name(name):
    return safe(name).replace("-"," ").replace("_"," ").title()


def source_key(a):
    return (a.get("publisher",""),a.get("edition",""),a.get("issue_date",""))


def source_title(key,lang):
    pub,edition,day=key
    labels=WORDS.get(lang,WORDS["en"])
    return " · ".join(x for x in (publisher_name(pub),f"{safe(edition)} {labels['edition']}" if edition else "",format_date(day,lang)) if x)


def page_note(pages,labels):
    valid=sorted({p for p in pages if type(p) is int and p>0})
    if not valid:return ""
    return "("+(labels["page"] if len(valid)==1 else labels["pages"])+" "+", ".join(map(str,valid))+")"


def _plain_claims(a,lang):
    out=[];seen=set()
    for c in collapse_claims(a.get("claims",[])):
        t=safe(c.get("text"))
        if not t or t in seen or not answer_language_valid(t,lang):continue
        seen.add(t);out.append((t,c.get("evidence",[])))
    return out


def _claim_pages(citations):
    return {page for c in citations for page in c.get("pages",[]) if type(page) is int}


def _source_group(a):
    rel=a.get("relation")
    if rel=="other_edition_mention":return "other"
    if rel=="topic_literal_unverified":return "related"
    return "main"


def _print_original(a,labels,lang,number):
    heading=safe(a.get("headline"))
    print(f"\n{number}. {heading}".rstrip())
    # This mode is requested explicitly and preserves newspaper text in its
    # original language, even when the question uses a different language.
    for c in a.get("chunks",[]):
        if c.get("subheading"):print(safe(c["subheading"]))
        print(safe(c.get("text"),flat=False))


def format_archive_clean(r, interactive=False):
    labels=words(r);lang=r.get("response_language","en")
    if r["status"]=="clarification_required":
        print("\n"+labels["clarify"]);return
    articles=r.get("articles",[])
    if r["status"]=="classification_incomplete" and not articles:
        print("\n"+labels["unclear"]);return
    if not articles:
        print("\n"+labels["empty"]);return
    analytics=r.get("query_plan",{}).get("intent")=="analytics"
    raw=r.get("response_size")=="extra-large"
    if analytics:
        group={"publisher":labels["publisher"],"date":labels["date"],"edition":labels["group_edition"]}.get(r.get("counts_by"),labels["publisher"])
        print(labels["counts"].format(group=group)+":")
        for row in r.get("counts",[]):
            name=row["name"]
            if r.get("counts_by")=="publisher":name=publisher_name(name)
            if r.get("counts_by")=="date":name=format_date(name,lang)
            print("  "+labels["count_row"].format(name=safe(name),n=row["articles"]))
        if r.get("response_size")=="small":
            if r.get("coverage",{}).get("articles_with_unresolved_segments"):print(labels["incomplete"])
            return
    groups={}
    for a in articles:
        groups.setdefault((_source_group(a),source_key(a)),[]).append(a)
    incomplete=False;failed_any=False;last_group=None;shown_any=False
    location_failed=any(a.get("location_unconfirmed") or any(
        reader_claim_rejection(c.get("text","")) and site_location_claim(c.get("text",""))
        for c in a.get("claims",[])) for a in articles)
    location_shown=False
    for (group,key),members in groups.items():
        visible=[]
        for a in members:
            if raw:visible.append((a,[]));continue
            claims=_plain_claims(a,lang)
            if r.get("response_size")=="small":claims=claims[:1]
            if claims:visible.append((a,claims))
            else:failed_any=True
        if not visible:continue
        if group!=last_group and group!="main":print("\n"+labels[group])
        last_group=group
        print("\n"+source_title(key,lang))
        if raw:print(labels["original"])
        for a,claims in visible:
            if raw:
                _print_original(a,labels,lang,a["number"]);shown_any=True;continue
            for t,citations in claims:
                print("\n"+t)
                shown_any=True
                if site_location_claim(t):location_shown=True
            if a.get("summary_status")=="partial" and r.get("response_size")=="large":incomplete=True
    if not shown_any and not (location_failed and not location_shown):
        print("\n"+labels["unclear"])
    if location_failed and not location_shown:print("\n"+labels["location"])
    elif (failed_any or incomplete) and shown_any:print("\n"+labels["partial"])
    if r.get("coverage",{}).get("articles_with_unresolved_segments"):print("\n"+labels["incomplete"])
    if raw:print("\n"+labels["raw_note"])
    pg=r.get("pagination",{})
    if pg.get("has_next"):
        print("\n"+(labels["next"] if interactive else labels["more"]))


def format_mentions_clean(r,matches_only=False):
    """Explicit mention command is a request for original newspaper text."""
    labels=words(r);lang=r.get("response_language","en")
    arts=r.get("articles",[])
    if not arts:print("\n"+labels["empty"]);return
    group=None
    for n,a in enumerate(arts,1):
        key=source_key(a)
        if key!=group:print("\n"+source_title(key,lang)+"\n"+labels["original"]);group=key
        c=[x for x in a.get("chunks",[]) if not matches_only or x.get("matched",False)]
        _print_original({**a,"chunks":c},labels,lang,n)
    print("\n"+labels["raw_note"])


def format_factual_clean(r):
    labels=words(r);lang=r.get("response_language","en")
    if r["status"]!="answered":
        print("\n"+(labels["clarify"] if r["status"]=="clarification_required" else labels["location"] if r.get("location_unconfirmed") else labels["unclear"]))
        return
    claims=_plain_claims(r,lang)
    if not claims:print("\n"+labels["unclear"]);return
    shown=[];sources={}
    for t,citations in claims:
        # Group sources by newspaper/edition/date instead of exposing
        # internal evidence IDs. Keep pages from the actual stored evidence.
        for c in citations:
            k=source_key(c)
            sources.setdefault(k,set()).update(c.get("pages",[]))
        shown.append(t)
    print("\n"+"\n\n".join(shown))
    if sources:
        print("\n"+labels["source"]+":")
        for k,p in sources.items():print("  "+source_title(k,lang))
    if r.get("location_unconfirmed") and not any(site_location_claim(t) for t,_ in claims):
        print("\n"+labels["location"])
    elif r.get("partial_answer"):print("\n"+labels["partial"])
