"""Date, stale-page and exact pixel identity checks for collection only."""
import re,subprocess,unicodedata
from datetime import date,datetime
from hashlib import sha256
from urllib.parse import urlsplit,parse_qs,unquote
from pathlib import Path
from PIL import Image,ImageOps
from io import BytesIO
from acquisition import visual_signature,inspect_pdf

TELUGU_MONTHS=("జనవరి","ఫిబ్రవరి","మార్చి","ఏప్రిల్","మే","జూన్","జూలై","ఆగస్టు","సెప్టెంబర్","అక్టోబర్","నవంబర్","డిసెంబర్")
def decimal_text(text):
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)

def observed_dates(text):
    """Explicit complete publication dates in reader title/path/control only."""
    result=set()
    value=unquote(text or "")
    patterns=(
        (r"(?<!\d)\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\d)", ("%Y-%m-%d",)),
        (r"(?<!\d)\d{1,2}[-/]\d{1,2}[-/]\d{4}(?!\d)", ("%d-%m-%Y",)),
        (r"\b\d{1,2}[-/\s]+[A-Za-z]{3,9}[-/,\s]+(?:\d{4}|\d{2})\b",
            ("%d-%b-%Y","%d-%B-%Y","%d-%b-%y","%d-%B-%y")),
        (r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}\b",("%b-%d-%Y","%B-%d-%Y")),
    )
    for pattern,formats in patterns:
        for match in re.findall(pattern,value):
            candidate=re.sub(r"[-/,\s]+","-",match)
            for fmt in formats:
                try:result.add(datetime.strptime(candidate,fmt).date().isoformat());break
                except ValueError:pass
    return result


def dates(text,b):
    text=decimal_text(str(text or ""))
    result=observed_dates(text)
    if callable(getattr(b,"observed_dates",None)):result.update(b.observed_dates(text))
    for i,month in enumerate(TELUGU_MONTHS,1):
        for pattern in (r"(?<!\d)(\d{1,2})[\s,.-]+"+month+r"[\s,.-]+(\d{4})(?!\d)",
                        month+r"[\s,.-]+(\d{1,2})[\s,.-]+(\d{4})(?!\d)"):
            for d,y in re.findall(pattern,text):
                try:result.add(date(int(y),i,int(d)).isoformat())
                except ValueError:pass
    return result

def date_sources(page,b):
    p=urlsplit(page.url)
    url=dates(p.path,b)
    for k,v in parse_qs(p.query).items():
        if k.casefold() in {"date","edate","issue_date","issuedate","publicationdate","publication_date","currenteditiondate"}:
            for x in v:url|=dates(x,b)
    # A URL or selected calendar alone is requested state, not sufficient
    # proof. Title and printed masthead are distinct signal categories.
    title=dates(page.title(),b)
    controls=set()
    for scope in b.reader_scopes(page):
        try:controls|=dates(b.selected_dates(scope),b)
        except Exception:pass
    return {"url":sorted(url),"reader_title":sorted(title),"selected_control":sorted(controls)}

def masthead_dates(image,b,languages="tel+eng"):
    # Generic relative upper-page inspection, not an article extraction rule.
    # Exact date tokens only; no language model correction or guessed year.
    crop=image.crop((0,0,image.width,max(1,round(image.height*.22))))
    if crop.width>3000:
        crop.thumbnail((3000,1000),Image.Resampling.LANCZOS)
    stream=BytesIO();ImageOps.grayscale(crop).save(stream,format="PNG")
    try:
        proc=subprocess.run(["tesseract","stdin","stdout","-l",languages,"--psm","11"],input=stream.getvalue(),
                 capture_output=True,timeout=30,env={**__import__("os").environ,"OMP_THREAD_LIMIT":"1"})
        if proc.returncode:return {"status":"ocr_unavailable","dates":[]}
        return {"status":"read","dates":sorted(dates(proc.stdout.decode("utf-8",errors="replace"),b))}
    except (OSError,subprocess.SubprocessError):
        return {"status":"ocr_unavailable","dates":[]}

def decide_date(day,sources,masthead=()):
    # If a real date in any trusted signal conflicts, quarantine rather
    # than outvote it. Masthead can contain other dates -> conservative.
    combined=set().union(*(set(v) for v in sources.values()),set(masthead))
    if combined-{day}:return False,"date_conflict"
    # A requested date in the URL plus a calendar selection may be the
    # same request echoed twice. Require actual title or masthead evidence.
    # A title by itself is not independent proof either.
    printed=day in masthead
    title=day in sources.get("reader_title",())
    requested=day in sources.get("url",()) or day in sources.get("selected_control",())
    if (printed and (title or requested)) or (title and requested):return True,"date_confirmed"
    return False,"date_evidence_insufficient"

def pixel_digest(image):
    # Exact normalized full-resolution raster; cross-edition equality only.
    im=image.convert("RGB")
    h=sha256(f"{im.width}x{im.height}:RGB:".encode());h.update(im.tobytes())
    return h.hexdigest()

def difference_hash(image):
    # Perceptual warning only; never proof of a duplicate.
    preview=ImageOps.grayscale(image).resize((9,8),Image.Resampling.LANCZOS)
    pix=list(preview.get_flattened_data() if hasattr(preview,"get_flattened_data") else preview.getdata())
    value=0
    for y in range(8):
        for x in range(8):value=(value<<1)|int(pix[y*9+x]>pix[y*9+x+1])
    return f"{value:016x}"

def first_page_preview(path):
    try:import pymupdf as fitz
    except ImportError:import fitz
    with fitz.open(str(path)) as doc:
        page=doc[0];scale=1000/max(page.rect.width,page.rect.height)
        pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),colorspace=fitz.csGRAY,alpha=False)
        im=Image.frombytes("L",(pix.width,pix.height),pix.samples)
        return {"visual_sha256":visual_signature(im),"dhash":difference_hash(im)}

def stale_check(candidate,previous):
    if previous is None:return {"status":"previous_verified_issue_unavailable","hold":False}
    a=first_page_preview(candidate);b=first_page_preview(previous)
    d=(int(a["dhash"],16)^int(b["dhash"],16)).bit_count()
    exact=a["visual_sha256"]==b["visual_sha256"]
    return {"status":"exact_previous_page_match" if exact else "similarity_warning" if d<=4 else "different_preview",
            "distance":d,"hash_bits":64,"hold":exact or d<=4,
            "note":"Visual similarity is warning evidence, not proof of stale publication."}
