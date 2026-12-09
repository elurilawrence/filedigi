"""Authorized e-paper browser adapters.

Publisher navigation, explicit download controls and visible page capture are used here.
No subscription/CAPTCHA bypass, guessed assets, automatic purchases, or
credential logging. Unknown edition/date/page count fails closed.
"""
from __future__ import annotations

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)

from contextlib import contextmanager
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, urljoin, unquote, parse_qs, urlunsplit
import os
import re
import shutil
import time
import hashlib
import unicodedata
from collection_diagnostics import error_evidence, reader_evidence

from PIL import Image
from acquisition import (MAX_PAGES, MAX_FILE_BYTES, QualityError, append_lossless_image,
                         file_sha256, validate_pdf, inspect_pdf)
from page_capture import DEVICE_SCALE, VIEWPORT, find_surface, capture_raster, MAX_IMAGE_BYTES
from pypdf import PdfReader, PdfWriter
from playwright.sync_api import sync_playwright, TimeoutError as BrowserTimeout
from publisher_auth import (interactive_sign_in, terminal_sign_in, interactive_terminal,
                            human_check_visible, password_field_visible,
                            eenadu_terminal_sign_in, prepare_eenadu_login, EENADU_LOGIN, LOGIN_ENTRY)

TIMEOUT=30_000
PROFILE_ROOT=Path.home()/".local"/"share"/"newspaper-agent"/"profiles"
# Published official login page, not inferred credentials or hidden endpoint.
LOGIN_ENTRIES={"visalaandhra":"https://epaper.visalaandhra.com/Login/LoginPage",
               "sakshi":"https://epaper.sakshi.com/Login/LoginPage"}
# This publisher has a public/full-issue PDF reader. Use only an actual
# dated PDF resource exposed by that reader; never construct media paths.
FULL_PDF_READERS={"surya"}
OPEN_EDITION=re.compile(r"^(?:(?:change|select|switch|choose)\s+(?:an?\s+)?(?:editions?|cit(?:y|ies)|regions?|states?)|available editions|editions?|cities)$",re.I)
OPEN_SUPPLEMENT=re.compile(r"^(?:change|select|switch|choose)\s+(?:a\s+)?(?:supplement|district)(?:s| edition)?$",re.I)
PLACEHOLDER=re.compile(r"^(?:(?:please\s+)?(?:select|choose|change|switch)\s+(?:an?\s+)?(?:edition|supplement|district|date|city|state|page)(?:s| edition)?|select|choose|loading)(?:\s*\.\.\.)?$",re.I)
OPEN_DATE=re.compile(r"^(?:change|select|choose|pick)\s+(?:a\s+)?date$|^explore archives$",re.I)
FULL_DOWNLOAD=re.compile(r"^(?:download\s+(?:the\s+)?(?:full\s+|entire\s+|complete\s+)?(?:pdf|edition|newspaper|e[- ]?paper|paper)|download all pages)$",re.I)
PAGE_DOWNLOAD=re.compile(r"^(?:download current page|download page|d['’]?load image|download full page)$",re.I)
NEXT_PAGE=re.compile(r"^(?:next page|next newspaper page|page next|go to next page)$",re.I)
PREV_PAGE=re.compile(r"^(?:previous page|prev page|previous newspaper page|go to previous page)$",re.I)
FIRST_PAGE=re.compile(r"^(?:first page|go to first page)$",re.I)
EXPLICIT_WHOLE=re.compile(r"^download\s+(?:the\s+)?(?:(?:full|entire|complete)\s+(?:pdf|edition|newspaper|e[- ]?paper|paper)|all pages)$",re.I)
ACCESS=re.compile(r"login required|please log\s*in to (?:read|access|view|continue)|please sign\s*in to (?:read|access|view|continue)|sign\s*in required|you need to subscribe|please purchase this volume|subscription required|subscribe to (?:read|access|view) this (?:issue|edition|volume)|access denied|session expired|verify you are human|captcha required",re.I)
UNAVAILABLE=re.compile(r"no edition today|no issue available|edition not available|this volume has no pages|no newspaper available",re.I)
EXCLUDE=re.compile(r"\b(?:magazines?|calendar|panchangam|special(?: issues?| editions?)?|sunday magazine|year book|hindi|urdu|life edition|success edition)\b|swatantra vaartha|darwaza|break the corona",re.I)
CONTROLS=re.compile(r"^(?:home|login|log in|signup|sign up|register|logout|subscribe|download|download pdf|all pages|select edition|change edition|select date|change date|search|menu|close|next|previous|about us|contact us|privacy policy|terms and conditions|newspapers?|magazines?|editions?|supplements?|view packages|main editions|district editions|other cities)$",re.I)
GROUP=re.compile(r"edition|newspaper|district|supplement|\bmain\b|\b(?:tabs?|tabloids?)\b|andhra pradesh|telangana|karnataka|chennai|hyderabad|cities|regional|states?",re.I)
CATALOG_JS=r"""() => {
  const rows=[]; let heading='';
  const clean=x=>(x||'').trim().replace(/\s+/g,' ');
  const shown=e=>!!(e.getClientRects().length && getComputedStyle(e).visibility!=='hidden');
  const selector='h1,h2,h3,h4,h5,h6,[role=heading],a[href],button,[role=button],[role=option],[role=menuitem],[role=combobox],[role=listbox] > *,[aria-haspopup],[onclick],[data-edition-id],[data-editionid],[data-edition],[eid],li,select';
  for (const e of document.querySelectorAll(selector)) {
    if (/^H[1-6]$/.test(e.tagName) || e.getAttribute('role')==='heading') {
      const h=clean(e.innerText||e.textContent);
      if(h && h.length<100 && shown(e))heading=h;
      continue;
    }
    const img=e.querySelector('img[alt]');
    let text=clean(e.getAttribute('aria-label')||e.innerText||e.textContent||e.getAttribute('title')||img?.getAttribute('alt'));
    const rawHref=e.getAttribute('href')||'';
    const href=(e.tagName==='A' && rawHref && !/^(#|javascript:)/i.test(rawHref))?(e.href||rawHref):rawHref;
    const groups=[heading];
    let node=e;
    for(let i=0;node && i<7;i++,node=node.parentElement){
      if(node.getAttribute('aria-label'))groups.push(clean(node.getAttribute('aria-label')));
      const prev=node.previousElementSibling;
      if(prev && (/^H[1-6]$/.test(prev.tagName)||prev.getAttribute('role')==='heading'))groups.push(clean(prev.innerText||prev.textContent));
      // Summit/other reader menus sometimes use a plain caption DIV.
      if(prev && !prev.querySelector('a,button,li,select') && clean(prev.innerText||'').length<80 &&
         /editions?|district|supplements?|andhra pradesh|telangana|other cities|newspapers/i.test(clean(prev.innerText||'')))
           groups.push(clean(prev.innerText||''));
      if(node.tagName==='UL' && node.parentElement?.tagName==='LI'){
        const a=node.parentElement.querySelector(':scope > a,:scope > button');
        if(a)groups.push(clean(a.innerText||a.textContent));
      }
    }
    const optionControl=!!(e.getAttribute('role')==='option'||e.closest('[role=listbox]')||
                           e.getAttribute('role')==='menuitem');
    if(optionControl){
      const box=e.closest('[role=listbox],[role=menu]');
      if(box?.id){
        const trigger=[...document.querySelectorAll('[aria-controls]')].find(t=>t.getAttribute('aria-controls')===box.id);
        if(trigger)groups.push(clean(trigger.getAttribute('aria-label')||trigger.getAttribute('title')||trigger.innerText||''));
      }
      if(box?.getAttribute('aria-label'))groups.push(clean(box.getAttribute('aria-label')));
    }
    // A generic "Read edition"/"Read now" link may be in a dated
    // publication card. Require a local heading, date and page evidence;
    // don't promote the global page title to an edition.
    let cardRead=false;
    if(href && /^(?:read (?:edition|now|newspaper|e[- ]?paper)|view (?:edition|newspaper)|latest edition)$/i.test(text)){
      let card=e.parentElement;
      for(let depth=0;card && depth<4;depth++,card=card.parentElement){
        const h=card.querySelectorAll('h1,h2,h3,h4,h5,h6,[role=heading]');
        const t=clean(card.innerText);
        if(h.length===1 && t.length<450 && /(?:\b\d{1,3}\s*pages?\b|\bpages?\s*[:=]\s*\d{1,3}\b)/i.test(t) &&
           /(?:\b\d{1,2}[-/ ](?:\d{1,2}|[A-Za-z]{3,9})[-/ ,]+\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b)/i.test(t)){
          const label=clean(h[0].innerText);
          if(label && label.length<95){text=label;cardRead=true;break;}
        }
      }
    }
    const group=groups.filter(Boolean).join(' | ');
    const localGroup=groups.slice(1).filter(Boolean).join(' | ');
    const visible=shown(e);
    const editionAttr=e.getAttribute('data-edition-id')||e.getAttribute('data-editionid')||e.getAttribute('data-edition')||e.getAttribute('eid')||'';
    if(e.tagName==='SELECT'){
      const labelled=clean([e.getAttribute('aria-label'),e.getAttribute('title'),e.name,e.id,
                           ...(Array.from(e.labels||[]).map(x=>x.innerText)),e.options[0]?.text].filter(Boolean).join(' '));
      if(visible && /edition|supplement|district|cit(?:y|ies)|region|state/i.test(labelled)){
        for(const option of e.options){
          const t=clean(option.text);
          if(!option.disabled && option.value && t)
            rows.push({text:t,href:'',group:group+' | '+labelled,localGroup:localGroup+' | '+labelled,visible:true,
                       editionAttr:'',actionable:true,selectorId:e.id||'',selectorName:e.name||'',
                       selectValue:option.value,selectLabel:labelled});
        }
      }
      continue;
    }
    // Plain leaf LI is legitimate in JS edition menus with delegated clicks.
    // Never use a parent group containing its own descendants as an edition.
    if(e.tagName==='LI' && e.querySelector('li,a[href],button,[role=option],select'))continue;
    if(!['option','menuitem'].includes(e.getAttribute('role')) && e.querySelector('[role=option],[role=menuitem]'))continue;
    const leafList=e.tagName==='LI' && !e.querySelector('ul,ol');
    rows.push({text,href,group,localGroup,visible,editionAttr,cardRead,id:e.id||'',
               actionable:e.tagName==='A'||e.tagName==='BUTTON'||e.hasAttribute('onclick')||
                          ['button','option','menuitem'].includes(e.getAttribute('role'))||!!editionAttr||leafList||optionControl,
               optionControl,
               hasChildren:!!e.querySelector('ul,ol')||e.getAttribute('aria-haspopup')==='true'||e.getAttribute('aria-haspopup')==='listbox'});
  }
  return rows;
}"""


class PublisherCatalogError(ValueError):
    def __init__(self,status,message,evidence=None):
        super().__init__(message)
        self.status=status
        self.evidence=evidence

def safe_origin(url,site):
    p,s=urlsplit(url),urlsplit(site)
    return (p.scheme=="https" and p.hostname and s.hostname and p.hostname.removeprefix("www.")==s.hostname.removeprefix("www.") and not p.username and
            not p.password and p.port in (None,443))


def profile_dir(publisher,root=None):
    root=Path(root or PROFILE_ROOT)
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    p=root/publisher
    p.mkdir(mode=0o700,exist_ok=True)
    if p.is_symlink() or root.is_symlink():raise ValueError("Browser profile directory cannot be a symlink")
    os.chmod(p,0o700)
    return p

@contextmanager
def browser_session(publisher,args,headful=False,scale=1):
    profile=profile_dir(publisher,getattr(args,"profile_root",None))
    with sync_playwright() as pw:
        kw={"headless":not (headful or getattr(args,"headful",False)),"accept_downloads":True,
            "viewport":VIEWPORT,"device_scale_factor":scale}
        exe=os.environ.get("NEWSPAPER_BROWSER_EXECUTABLE")
        if not exe and not Path(pw.chromium.executable_path).is_file():
            exe=shutil.which("chromium") or shutil.which("google-chrome")
        if exe:kw["executable_path"]=exe
        context=pw.chromium.launch_persistent_context(str(profile),**kw)
        try:yield context
        finally:context.close()

def login(publisher,site,args,*,source=None,expected_gate="",explicit=True):
    if not interactive_terminal() or getattr(args,"non_interactive",False):
        print(f"  {publisher}: sign-in needs an interactive terminal.",flush=True)
        return False
    # Use only a previously observed public reader URL, or the configured
    # official login entry. No credentials are requested on external SSO.
    target=LOGIN_ENTRIES.get(publisher,site)
    if source and safe_origin(source,site) and (publisher not in LOGIN_ENTRIES or expected_gate=="human_verification_required"):
        target=source
    terminal_mode=not getattr(args,"headful",False)
    terminal_eenadu=publisher=="eenadu" and terminal_mode
    if publisher=="eenadu":
        target=EENADU_LOGIN
    try:
        with browser_session(publisher,args,headful=not terminal_mode) as context:
            page=context.pages[0] if context.pages else context.new_page()
            page.goto(target,wait_until="domcontentloaded",timeout=TIMEOUT)
            page.wait_for_timeout(1200)
            if terminal_eenadu:
                return eenadu_terminal_sign_in(context,page,safe_origin)
            if terminal_mode:
                if publisher=="sakshi" and safe_origin(page.url,site):
                    from sakshi import dismiss_cookie_notice
                    try:dismiss_cookie_notice(page)
                    except Exception:pass
                return terminal_sign_in(page,publisher,site,safe_origin,access_status,control,
                                        explicit=explicit,expected_gate=expected_gate)
            if publisher=="eenadu" and not human_check_visible(page):
                try:prepare_eenadu_login(page,safe_origin)
                except Exception:pass
            return interactive_sign_in(page,publisher,site,safe_origin,access_status,control,
                                       explicit=explicit,expected_gate=expected_gate)
    except (KeyboardInterrupt,EOFError):
        print(f"  {publisher}: sign-in skipped.",flush=True)
        return False
    except Exception as exc:
        if terminal_mode:
            print(f"  {publisher}: headless sign-in browser could not complete ({type(exc).__name__}). Check the local browser/profile and connection.",flush=True)
        else:
            print(f"  {publisher}: visible sign-in browser could not complete ({type(exc).__name__}). Run in a graphical Ubuntu/remote desktop session.",flush=True)
        return False



def body_text(page):
    texts=[]
    for frame in reader_scopes(page):
        try:texts.append(frame.locator("body").inner_text(timeout=3000)[:125_000])
        except Exception:continue
    return "\n".join(texts)[:250_000]


def reader_scopes(page):
    scopes=[page]
    for frame in getattr(page,"frames",[]):
        if frame!=getattr(page,"main_frame",None) and safe_origin(frame.url,page.url):
            scopes.append(frame)
    return scopes

class PublisherAccessError(PermissionError):
    def __init__(self,status):
        self.status=status
        super().__init__(status)


AUTH_GATE_STATUSES={"login_required","human_verification_required","access_restricted","subscription_required"}


def access_status(page):
    text=body_text(page)
    if TITLE_ARCHIVE.fullmatch(urlsplit(page.url).path) and re.search(r"already subscribed\s*\??\s*[-–:]?\s*log\s*in to read",text,re.I):
        return "login_required"
    if re.search(r"you need to subscribe|please purchase this volume|subscription required|subscribe to (?:read|access|view) this (?:issue|edition|volume)",text,re.I):
        return "subscription_required"
    for scope in reader_scopes(page):
        if human_check_visible(scope):
            return "human_verification_required"
    if re.search(r"login required|please log\s*in to (?:read|access|view|continue)|please sign\s*in to (?:read|access|view|continue)|sign\s*in required|session expired",text,re.I):
        return "login_required"
    if any(password_field_visible(scope) for scope in reader_scopes(page)):
        return "login_required"
    if ACCESS.search(text):return "access_restricted"
    return ""


def require_access(page):
    gate=access_status(page)
    if gate:raise PublisherAccessError(gate)



def open_page(page,url,site):
    if not safe_origin(url,site):raise ValueError("Edition URL is outside publisher origin")
    page.goto(url,wait_until="domcontentloaded",timeout=TIMEOUT)
    page.wait_for_timeout(1400)
    if not safe_origin(page.url,site):
        raise PermissionError("Publisher redirected to an external authentication or unavailable site")

def control(page,pattern):
    # Restrict to visible controls or links with publisher-provided exact
    # accessible names; never select payment/account controls.
    for scope in reader_scopes(page):
        dialog=scope.get_by_role("dialog").filter(visible=True)
        for locator in (dialog.get_by_role("button",name=pattern),dialog.get_by_role("link",name=pattern),
                        scope.get_by_role("button",name=pattern),scope.get_by_role("link",name=pattern),
                        scope.get_by_text(pattern,exact=True)):
            visible=locator.filter(visible=True)
            if visible.count():
                return visible.first
        candidates=scope.locator("[title],[aria-label],[data-original-title],[data-bs-original-title]").filter(visible=True)
        # Retrieve attributes in one browser call rather than per-element
        # round trips; useful for long newspaper thumbnail lists.
        labels=candidates.evaluate_all("(els)=>els.map(e=>[e.getAttribute('title'),e.getAttribute('aria-label'),e.getAttribute('data-original-title'),e.getAttribute('data-bs-original-title')])")
        for i,values in enumerate(labels):
            if any(v and pattern.fullmatch(v.strip()) for v in values):return candidates.nth(i)
    return None

def open_menu(page,pattern):
    e=control(page,pattern)
    if e is None:return False
    try:e.click(timeout=5000);page.wait_for_timeout(1000);return True
    except Exception:return False

def clean_label(text):
    text=" ".join((text or "").split())
    text=re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[-/ ](?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)[-/ ,]+(?:\d{4}|\d{2})\b","",text,flags=re.I).strip(" -|")
    return text

def known_route(publisher,url):
    p=urlsplit(url);path=p.path.lower()
    if publisher in {"prajasakti","nava-telangana"}:
        return bool(re.fullmatch(r"/(?:newspaper|supplement)/[^/]+-\d+(?:/\d{4}-\d{2}-\d{2})?/?",path))
    if publisher=="vaartha":
        return (path=="/epaper/default/open" and bool(parse_qs(p.query).get("id"))) or bool(re.fullmatch(r"/view/\d+/[^/]+/?",path))
    # Common publicly linked Readwhere title/reader routes (all publisher IDs
    # originate in the DOM). Not restricted to particular publishers.
    if re.fullmatch(r"/t/\d+(?:/(?:latest|[^/]+))?/?",path):return True
    if re.match(r"/(?:r/\d+|reader/\d+|\d+/[^/]+/\d{2}-\d{2}-\d{4})(?:/|$)",path):return True
    # Public publication/city route; exclude other titles on a shared portal.
    if re.fullmatch(r"/timesepaper/publication-[a-z0-9-]+,city-[a-z0-9-]+\.cms",path):
        from publisher_registry import PUBLICATIONS
        scope=PUBLICATIONS[publisher].title_scope if publisher in PUBLICATIONS else ""
        return not scope or ("publication-"+scope.replace(" ","-")+",city-") in path
    if re.search(r"/(?:article|stories|story|news)/",path):return False
    params={k.casefold() for k in parse_qs(p.query)}
    if params & {"eid","editionid","edition_id","edition","paperid","newspaperid","districtid","cityid"}:return True
    return bool(re.search(r"/(?:edition|editions|newspaper|district|reader|epaper)/[^/]+",path) or
                re.search(r"/(?:edition|epaper|newspaper)[^/]*\.(?:php|aspx|asp)$",path))

def label_key(value):
    # Unicode marks are significant in Telugu. Fold only layout punctuation
    # and spaces; preserve letters, digits, and combining marks.
    return "".join(c for c in unicodedata.normalize("NFC",value).casefold()
                   if unicodedata.category(c)[0] in "LNM")

def catalogue_route_key(url):
    p=urlsplit(url)
    title=re.fullmatch(r"/t/(\d+)(?:/latest)?/?",p.path,re.I)
    if title:
        # /t/id and /t/id/latest point to the same observed title. Keep
        # any unknown query parameters: they may select a real edition.
        params=tuple(sorted((k,tuple(v)) for k,v in parse_qs(p.query).items()
                            if k.casefold()!="s" and not k.casefold().startswith("utm_")))
        return (p.hostname,"title",title.group(1),params)
    return (p.hostname,p.path.rstrip("/"),tuple(sorted((k,tuple(v)) for k,v in parse_qs(p.query).items())))

def catalogue_link_priority(row):
    path=urlsplit(row["source"]).path.rstrip("/")
    return (bool(re.search(r"/latest$",path,re.I)),bool(row.get("edition_id")),bool(re.search(r"\bmain\b",row["name"],re.I)),bool(row.get("section")))


def classify(label,group,url,language,publisher=""):
    # Explicit edition label outranks broad page headings.
    low=(label+" "+group).casefold()
    district=r"district|supplement|\b(?:tabs?|tabloids?)\b"
    if re.search(district,label,re.I) or "/supplement/" in url:return "district"
    if re.search(r"\bmain\b",label,re.I):return "main"
    if re.search(district,low):return "district"
    if publisher=="v6-velugu" and not re.search(r"\bmain\b",label,re.I):
        return "district"
    if language=="te" and re.search(r"andhra pradesh|telangana|newspapers|regional",group,re.I):
        if label.casefold() not in {"andhra pradesh","telangana"}:return "district"
    return "main"

def select_catalog_rows(rows,publisher,site,language):
    out={};clicks={}
    for row in rows:
        label=clean_label(row.get("text"))
        group=row.get("group","")
        if row.get("optionControl") and row.get("menuLabel"):
            group += " | "+row["menuLabel"]+" options"
        if not label or len(label)>95 or len(label)<2 or CONTROLS.fullmatch(label) or PLACEHOLDER.fullmatch(label.strip("- ")):continue
        if re.fullmatch(r"(?:all editions|all cities|all newspapers|all supplements|close(?: ad| advertisement)?|dismiss(?: ad| advertisement)?|read now\s*[»›]?)",label,re.I):continue
        if re.search(r"\bread now\s*[»›]?$",label,re.I) and not row.get("cardRead"):continue
        if re.search(r"click here|latest edition|^load more$|^view packages$|^logout$|^delete my account$|^go to landing page$|^crop and share$|^subscribe now$",label,re.I):continue
        if EXCLUDE.search(label) or EXCLUDE.search(group):continue
        if re.fullmatch(r"(?:sign in|sign out|log out|(?:log\s*in|sign\s*in) to (?:read|access|view|continue)|read now|read edition|read newspaper|view edition|buy now|subscribe now|purchase|already subscribed\??|forgot password|(?:my )?account|download(?: pdf| edition| page)?|select (?:city|state|region)|previous page|next page|print view)",label,re.I):continue
        if not re.search(r"[A-Za-z\u0c00-\u0c7f]",label):continue
        # The shared official viewer has a separate English Telangana Today
        # section. Never collect NT district editions under that publisher.
        if publisher=="namasthe-telangana" and ("telangana today" in label.casefold() or
             any(x.strip().casefold()=="telangana today" for x in group.split("|"))):continue
        if publisher=="telangana-today" and "telangana today" not in label.casefold():continue
        if publisher=="the-hindu" and re.search(r"supplement",row.get("selectLabel",""),re.I):continue
        raw=row.get("href","")
        url=urljoin(site,raw) if raw and not raw.lower().startswith(("#","javascript:")) else ""
        direct=bool(url and safe_origin(url,site) and (known_route(publisher,url) or (row.get("cardRead") and row.get("visible"))))
        # Shared-title portal scope. City links are accepted only if the
        # actual public route belongs to this publication; otherwise require
        # the publication's explicit label in the edition/card/menu context.
        from publisher_registry import PUBLICATIONS
        title_scope=PUBLICATIONS[publisher].title_scope if publisher in PUBLICATIONS else ""
        if title_scope:
            scope_slug=title_scope.replace(" ","-")
            route_title=re.search(r"/publication-([a-z0-9-]+),city-",urlsplit(url).path,re.I)
            if route_title and route_title.group(1).casefold()!=scope_slug:continue
            if not route_title and title_scope not in (label+" "+row.get("localGroup",group)).casefold():continue
        in_group=bool(GROUP.search(group))
        eid=row.get("editionAttr","")
        native=bool(row.get("selectValue"))
        if not (direct or (row.get("actionable") and (in_group or eid or native))):continue
        if not direct and not eid and not native and "localGroup" in row:
            if not (GROUP.search(row.get("localGroup","")) or
                    (row.get("optionControl") and row.get("menuLabel"))):continue
        if url and not safe_origin(url,site):continue
        if url and not direct and not eid and urlsplit(url).path not in {"","/"}:continue
        if url and re.search(r"/(?:login|signin|sign-in|register|subscribe|subscription|payment|purchase|checkout|privacy|contact|about|terms|article|story|stories|news)(?:/|$)",urlsplit(url).path,re.I):continue
        if not direct and not row.get("visible"):continue
        if not direct and not native and row.get("hasChildren"):continue
        # Brand/home navigation is not a paper edition. The shared English
        # publisher is allowed when the named menu is the actual issue control.
        if url and urlsplit(url).path in {"","/"} and not eid and not native and not direct:continue
        if publisher!="telangana-today" and not direct and not eid and not native and norm(label)==norm(publisher):continue
        kind=classify(label,group,url,language,publisher)
        if direct:
            old=out.get(url)
            v={"name":label,"kind":kind,"source":url,"section":group,"route":"link","target_label":label,"edition_id":eid}
            # Prefer the real parent section instead of the duplicate card
            # without any scope; retain the more informative main label.
            if old is None or catalogue_link_priority(v)>catalogue_link_priority(old):
                out[url]=v
        else:
            k=(label_key(label),kind,eid,row.get("selectValue",""),row.get("selectorId",""),row.get("selectorName",""))
            if k not in clicks or (row.get("menuLabel") and not clicks[k]["menu_label"]):
                clicks[k]={"name":label,"kind":kind,"source":site,"section":group,
                    "route":"select" if native else "click","target_label":label,"edition_id":eid,
                    "selector_id":row.get("selectorId",""),"selector_name":row.get("selectorName",""),
                    "select_value":row.get("selectValue",""),"menu_label":row.get("menuLabel","")}
    # First merge the exact same URL. Then collapse only route aliases
    # with an equivalent observed display label; never guess city aliases.
    aliases={}
    for v in out.values():
        key=(catalogue_route_key(v["source"]),label_key(v["name"]))
        if key not in aliases or catalogue_link_priority(v)>catalogue_link_priority(aliases[key]):
            aliases[key]=v
    direct_names={(label_key(x["name"]),x["kind"]) for x in aliases.values()}
    return list(aliases.values())+[v for k,v in clicks.items() if k[:2] not in direct_names]

def safe_catalog_info(page):
    # Restricted to general UI control labels, not newspaper text or account
    # information. This gives actionable server-side evidence of a changed menu.
    try:
        labels=[]
        for row in page.evaluate(CATALOG_JS):
            t=clean_label(row.get("text"))
            if row.get("visible") and len(t)<65 and re.fullmatch(r"[A-Za-z0-9 _-]+",t or "") and re.search(r"edition|supplement|date|login|sign in|subscribe",t,re.I):
                if t not in labels:labels.append(t)
        return ", ".join(labels[:10]) or "no recognized edition controls"
    except Exception:return "reader controls unavailable"

def catalog(page,publisher,site,language,expand_names=()):
    try:open_page(page,site,site)
    except PermissionError:raise
    except Exception as exc:
        evidence=error_evidence(exc)
        raise PublisherCatalogError("publisher_unreachable",
            "Could not open the publisher reader ("+type(exc).__name__+": "+evidence["category"]+").",
            evidence=evidence) from None
    rows=[];opened=set();previous_size=-1;found=[]
    for _ in range(5):
        rows+=page.evaluate(CATALOG_JS)
        for key,pattern in (("edition",OPEN_EDITION),("supplement",OPEN_SUPPLEMENT)):
            if key=="supplement" and publisher=="the-hindu":continue
            if key not in opened:
                e=control(page,pattern)
                try:
                    label=(e.inner_text(timeout=1000).strip() or e.get_attribute("aria-label") or
                           e.get_attribute("title") or e.get_attribute("data-original-title") or "") if e is not None else ""
                except Exception:label=""
                before_rows=page.evaluate(CATALOG_JS)
                def row_key(row):
                    return (row.get("text"),row.get("href"),row.get("editionAttr"),row.get("selectValue"))
                previously_visible={row_key(r) for r in before_rows if r.get("visible")}
                if open_menu(page,pattern):
                    opened.add(key)
                    new=page.evaluate(CATALOG_JS)
                    for r in new:
                        if (label and len(label)<65 and r.get("visible") and
                            (r.get("optionControl") or (row_key(r) not in previously_visible and
                         r.get("actionable") and (r.get("editionAttr") or r.get("selectValue") or GROUP.search(r.get("localGroup","")))))):
                            r["menuLabel"]=label
                            r["group"]=r.get("group","")+" | "+label+" options"
                    rows+=new
        found=select_catalog_rows(rows,publisher,site,language)
        if found and len(found)==previous_size:break
        previous_size=len(found)
        page.wait_for_timeout(1300)

    # Some existing Summit hierarchy rows represent groups with multiple
    # issues. Resolve only actual discovered group labels via publisher UI,
    # never substitute guessed IDs or pre-populated district lists.
    for name in dict.fromkeys(expand_names):
        try:
            exact=page.get_by_text(name,exact=True).filter(visible=True)
            if exact.count()!=1:
                open_menu(page,OPEN_EDITION)
                exact=page.get_by_text(name,exact=True).filter(visible=True)
            if exact.count()!=1:continue
            previous=page.url
            previous_id=parse_qs(urlsplit(previous).query).get("eid",[""])[0]
            exact.first.click(timeout=3500)
            page.wait_for_timeout(900)
            if access_status(page):break
            rows+=page.evaluate(CATALOG_JS)
            eid=parse_qs(urlsplit(page.url).query).get("eid",[""])[0]
            if eid.isdecimal() and eid!=previous_id and page.url!=previous and safe_origin(page.url,site):
                shown=page.evaluate("() => Array.from(document.querySelectorAll('h1,h2,.selected-edition,.edition-name,[aria-selected=true]')).filter(e=>e.getClientRects().length).map(e=>e.innerText||'').join(' ')")
                if norm(name) in norm(page.title()+" "+shown):
                    # Actual observed reader URL with the selected edition,
                    # not the previous default reader or a group ID.
                    rows.append({"text":name,"href":page.url,"group":"District Editions",
                                 "visible":True,"actionable":True,"editionAttr":eid})
            open_page(page,site,site)
            open_menu(page,OPEN_EDITION)
        except Exception:continue
    found=select_catalog_rows(rows,publisher,site,language)
    if not found:
        require_access(page)
        if control(page,LOGIN_ENTRY) is not None:
            raise PublisherAccessError("login_required")
        raise PublisherCatalogError("catalog_error","No actual edition options found. Visible controls: "+safe_catalog_info(page))
    return found


@_telemetry_instrument("acquisition.browser_discover")
def discover(publisher,site,language,args,edition_factory,expand_names=()):
    with browser_session(publisher,args) as context:
        page=context.new_page()
        try:
            try:
                rows=catalog(page,publisher,site,language,expand_names)
            except PublisherCatalogError:
                # Some readers expose their edition switcher on the official
                # homepage, not on a reader deep link. Same origin only.
                parsed=urlsplit(site)
                root=urlunsplit((parsed.scheme,parsed.netloc,"/","",""))
                if root==site:raise
                rows=catalog(page,publisher,root,language,expand_names)
            return [edition_factory(publisher=r.pop("publisher",publisher),**r) for r in rows]
        except PublisherCatalogError as error:
            if getattr(args,"diagnostics",False):
                error.reader_evidence=reader_evidence(page,site)
            raise
        finally:page.close()

def date_present(text,day):
    t=unquote(text or "").casefold()
    d=date.fromisoformat(day);m=d.strftime("%b").casefold();full=d.strftime("%B").casefold()
    pats=[rf"(?<!\d){d.year}[-/]0?{d.month}[-/]0?{d.day}(?!\d)",
          rf"(?<!\d)0?{d.day}[-/]0?{d.month}[-/]{d.year}(?!\d)",
          rf"\b0?{d.day}[-/\s]+(?:{m}|{full})[-/,\s]+{d.year}\b",
          rf"\b(?:{m}|{full})\s+0?{d.day}\s*,?\s*{d.year}\b",
          rf"\b0?{d.day}[-/\s]+(?:{m}|{full})[-/,\s]+{str(d.year)[-2:]}\b"]
    return any(re.search(x,t) for x in pats)

# Public issue links, not guessed URLs. Common catalogue/reader structures
# are detected from actual anchors, regardless of publisher.
TITLE_ARCHIVE = re.compile(r"/t/[0-9]+(?:/latest)?/?$", re.I)
DATED_READER = re.compile(
    r"/(?:reader/)?([0-9]+)/([^/]+)/([0-9]{1,2}-(?:[0-9]{1,2}|[A-Za-z]{3,9})-[0-9]{2,4})(?:/page/1/1)?/?$", re.I)

def reader_issue_links(rows, current_url, day, site, edition_name):
    """Return one unambiguous dated issue target or None."""
    if not safe_origin(current_url,site) or not TITLE_ARCHIVE.fullmatch(urlsplit(current_url).path):return None
    wanted=label_key(edition_name)
    groups={}
    for row in rows:
        href=row.get("href","")
        if not href or not safe_origin(href,site) or not row.get("visible"):continue
        u=urlsplit(href)
        match=DATED_READER.fullmatch(unquote(u.path))
        if not match or observed_dates(match.group(3))!={day}:continue
        if u.query or u.fragment:continue
        issue_id,slug,_=match.groups()
        # Match the actual edition identity, not merely a shared date or
        # the site-wide masthead. A card for a different sibling is unsafe.
        if not wanted or label_key(slug)!=wanted:continue
        displayed=observed_dates(row.get("label",""))
        if displayed and displayed!={day}:continue
        groups.setdefault((issue_id,label_key(slug)),set()).add(href)
    if len(groups)!=1:return None
    links=next(iter(groups.values()))
    # These aliases were actually published on the same page and resolve to
    # the same issue ID. Prefer the reader's explicitly first-page link.
    return sorted(links,key=lambda url: ("/page/1/1" not in urlsplit(url).path,
                                         not urlsplit(url).path.startswith("/reader/"),url))[0]

SHORT_ISSUE = re.compile(r"/r/([0-9]+)/?$",re.I)

def archive_title_match(observed,requested):
    # A catalogue may name a place alone while its explicit heading calls
    # the same place a district supplement or tabloid. Only these generic
    # type suffixes may vary; e.g. East and West remain distinct.
    def base(value):
        return label_key(re.sub(r"\s+(?:tabloid|district|supplement|edition)$","",value.strip(),flags=re.I))
    return bool(base(requested)) and base(observed.replace("-"," "))==base(requested.replace("-"," "))

def archive_heading(page,edition):
    source=urlsplit(edition.source).path.rstrip("/")
    actual=urlsplit(page.url).path.rstrip("/")
    if not TITLE_ARCHIVE.fullmatch(actual) or actual.removesuffix("/latest")!=source.removesuffix("/latest"):return None
    headings=page.locator("h1,h2").filter(visible=True).all_inner_texts()
    found={h.strip() for h in headings if archive_title_match(h,edition.name)}
    return next(iter(found)) if len(found)==1 else None

def short_issue_candidates(rows,day,site):
    eligible=set()
    for row in rows:
        url=row.get("href","")
        if not url or not row.get("visible") or not safe_origin(url,site):continue
        u=urlsplit(url)
        if u.query or u.fragment or not SHORT_ISSUE.fullmatch(u.path):continue
        # The actual anchor must carry the full publication date, not a
        # site-wide clock, adjacent unrelated issue or inferred date.
        if observed_dates(row.get("label",""))!={day}:continue
        eligible.add(url.rstrip("/"))
    return eligible

def short_issue_link(rows,day,site):
    eligible=short_issue_candidates(rows,day,site)
    return next(iter(eligible)) if len(eligible)==1 else None

def short_issue_arrival(page,url,heading,edition,day,site):
    """Reconfirm actual redirect, not an ID derived from the requested day."""
    expected=SHORT_ISSUE.fullmatch(urlsplit(url).path)
    path=urlsplit(page.url).path
    match=DATED_READER.fullmatch(unquote(path))
    if not expected or not match or not safe_origin(page.url,site):return False
    issue_id,slug,date_string=match.groups()
    return (issue_id==expected.group(1) and label_key(slug)==label_key(heading)
            and archive_title_match(heading,edition.name)
            and observed_dates(date_string)=={day} and issue_date_confirmed(page,day))

def exact_date_link(page,day,site,edition=None):
    rows=[]
    for scope in reader_scopes(page):
        rows.extend(scope.locator("a[href]").evaluate_all(r"""els=>els.map(e=>({
            href:e.href, visible:!!e.getClientRects().length&&getComputedStyle(e).visibility==='visible',
            label:[e.innerText,e.title,e.getAttribute('aria-label'),e.querySelector('img')?.alt].filter(Boolean).join(' ')
        }))"""))
    if TITLE_ARCHIVE.fullmatch(urlsplit(page.url).path):
        if edition is None or not edition_confirmed(page,edition):return None
        direct=reader_issue_links(rows,page.url,day,site,edition.name)
        heading=archive_heading(page,edition)
        # Keep direct and short routes consistent. More than one different
        # issue is ambiguity, not a reason to pick the first.
        canonical=reader_issue_links(rows,page.url,day,site,heading) if heading else None
        if direct and canonical and direct!=canonical:return None
        direct=direct or canonical
        shorts=short_issue_candidates(rows,day,site) if heading else set()
        if len(shorts)>1:return None
        short=next(iter(shorts)) if shorts else None
        if short and direct:
            if SHORT_ISSUE.fullmatch(urlsplit(short).path).group(1)!=DATED_READER.fullmatch(unquote(urlsplit(direct).path)).group(1):return None
        return direct or short
    candidates=set()
    # Existing dated archive route. Bind to the current issue root where
    # available, instead of accepting another edition's date link.
    root=re.match(r"(/(?:newspaper|supplement)/[^/]+)(?:/|$)",urlsplit(page.url).path,re.I)
    for row in rows:
        href=row.get("href","")
        if not href or not row.get("visible") or not safe_origin(href,site):continue
        path=urlsplit(href).path
        match=re.fullmatch(r"(/(?:newspaper|supplement)/[^/]+)/(\d{4}-\d{2}-\d{2})/?",path)
        if not match or match.group(2)!=day or not root or match.group(1)!=root.group(1):continue
        candidates.add(href)
    return next(iter(candidates)) if len(candidates)==1 else None


def literal_control_pattern(label):
    # Python's re.escape also escapes spaces, hyphens and punctuation.
    # Escape only regexp metacharacters common to Python and ECMAScript;
    # do not send unnecessary identity escapes to browser locators.
    escaped="".join("\\"+c if c in r"\.^$*+?{}[]()|/" else c for c in label)
    return re.compile("^"+escaped+"$",re.I)

def selected_dates(page):
    # Restrict to explicit date controls/selected publication labels, not all
    # dates in the page (which can include advertisements and archive lists).
    try:
        return page.evaluate(r"""() => Array.from(document.querySelectorAll('input[type=date],input[readonly][name*=date i],input[readonly][id*=date i],select[name*=date i],[aria-selected=true],[data-selected=true],.selected-date,.issue-date,.edition-date'))
        .filter(e=>e.getClientRects().length).map(e=>e.value||e.getAttribute('data-date')||e.innerText||'').join(' ')""")[:5000]
    except Exception:return ""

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

def issue_date_confirmed(page,day):
    title_date=observed_dates(page.title())
    path_date=observed_dates(urlsplit(page.url).path)
    control_date=observed_dates(selected_dates(page))
    evidence=title_date|path_date|control_date
    # Archive selection and visible issue must agree when both are dated.
    return evidence=={day}


def pick_date(page,day,site,edition=None):
    link=exact_date_link(page,day,site,edition)
    if link:
        short=SHORT_ISSUE.fullmatch(urlsplit(link).path)
        heading=archive_heading(page,edition) if short and edition else None
        open_page(page,link,site)
        if short and not access_status(page):
            if not heading or not short_issue_arrival(page,link,heading,edition,day,site):
                raise PublisherAccessError("edition_unverified")
        return True
    # A title catalogue is not a calendar widget. Matching its date text
    # alone can select an unrelated issue or a non-interactive heading.
    if TITLE_ARCHIVE.fullmatch(urlsplit(page.url).path):return False
    if open_menu(page,OPEN_DATE):
        link=exact_date_link(page,day,site,edition)
        if link:open_page(page,link,site);return True
    inputs=page.locator("input[type=date]").filter(visible=True)
    if inputs.count()==1:
        inputs.first.fill(day,timeout=5000)
        inputs.first.dispatch_event("change");page.wait_for_timeout(1600)
        return True
    d=date.fromisoformat(day)
    labels={day,d.strftime("%d/%m/%Y"),d.strftime("%d-%m-%Y"),d.strftime("%b %d, %Y"),d.strftime("%d %B %Y"),d.strftime("%d-%b-%Y"),d.strftime("%d-%B-%y"),d.strftime("%d-%B-%Y"),d.strftime("%d %b %Y")}
    for label in labels:
        e=control(page,literal_control_pattern(label))
        if e is not None:
            e.click(timeout=5000);page.wait_for_timeout(1400);return True
    return False

def norm(text):
    return re.sub(r"[\W_]+","",unquote(text or "").casefold(),flags=re.UNICODE)

def edition_confirmed(page,edition):
    title=page.title()
    selected=page.evaluate("""() => Array.from(document.querySelectorAll('h1,h2,[aria-selected=true],.selected-edition,.edition-name')).filter(e=>e.getClientRects().length).map(e=>e.innerText||'').join(' ')""")
    if edition.route=="select":
        chosen=page.locator("select").filter(visible=True).evaluate_all("(els)=>els.map(x=>x.selectedOptions[0]?.text||'')")
        if any(norm(s)==norm(edition.name) for s in chosen):return True
    k=norm(edition.name)
    if k and any(k in norm(v) for v in (page.url,title,selected)):return True
    if edition.edition_id and parse_qs(urlsplit(page.url).query).get("eid")==[edition.edition_id]:return True
    # Exact archive path selected through publisher's own dated link.
    src=urlsplit(edition.source).path.rstrip("/")
    target=urlsplit(page.url).path.rstrip("/")
    if edition.route=="link" and re.fullmatch(r"/(?:newspaper|supplement)/[^/]+-\d+",src):
        return target.startswith(src+"/")
    return False

def open_edition(page,edition,day,site):
    if edition.route=="select":
        open_page(page,edition.source,site)
        if edition.menu_label:
            open_menu(page,literal_control_pattern(edition.menu_label))
        else:open_menu(page,OPEN_EDITION)
        sels=page.locator("select").filter(visible=True)
        if edition.selector_id:
            candidates=sels.evaluate_all("(els)=>els.map(x=>x.id)")
            indexes=[i for i,x in enumerate(candidates) if x==edition.selector_id]
        elif edition.selector_name:
            candidates=sels.evaluate_all("(els)=>els.map(x=>x.name)")
            indexes=[i for i,x in enumerate(candidates) if x==edition.selector_name]
        else:
            candidates=sels.evaluate_all("(els)=>els.map(x=>Array.from(x.options).map(o=>o.value))")
            indexes=[i for i,x in enumerate(candidates) if edition.select_value in x]
        if len(indexes)!=1:return "edition_unverified"
        sels.nth(indexes[0]).select_option(edition.select_value,timeout=TIMEOUT)
        page.wait_for_timeout(1700)
    elif edition.route=="click":
        open_page(page,edition.source,site)
        if edition.menu_label:
            open_menu(page,literal_control_pattern(edition.menu_label))
        else:open_menu(page,OPEN_EDITION)
        e=None
        eid=edition.edition_id
        if eid and re.fullmatch(r"[A-Za-z0-9_-]+",eid):
            exact=page.locator(f'[data-edition-id="{eid}"],[data-editionid="{eid}"],[data-edition="{eid}"],[eid="{eid}"]').filter(visible=True)
            if exact.count()==1:e=exact.first
        if e is None:
            for role in ("option","menuitem"):
                exact=page.get_by_role(role,name=edition.target_label,exact=True).filter(visible=True)
                if exact.count()==1:
                    e=exact.first;break
        if e is None:
            exact=page.get_by_text(edition.target_label,exact=True).filter(visible=True)
            if exact.count()!=1:return "edition_unverified"
            e=exact.first
        e.click(timeout=TIMEOUT);page.wait_for_timeout(1700)
    else:
        open_page(page,edition.source,site)
    gate=access_status(page)
    if gate:return gate
    # A public title/card page may expose a distinct normal reader link.
    # Do not click offers, trials, payments, or subscription CTAs.
    if not TITLE_ARCHIVE.fullmatch(urlsplit(page.url).path) and not page_position(page):
        entry=control(page,re.compile(r"^(?:read now|read edition|read newspaper|view edition|open edition)$",re.I))
        if entry is not None:
            try:
                entry.click(timeout=5000);page.wait_for_timeout(1400)
                if not safe_origin(page.url,site):return "access_restricted"
            except Exception:pass
        gate=access_status(page)
        if gate:return gate
    # The archive-list vendors navigate through actual dated links.
    if TITLE_ARCHIVE.fullmatch(urlsplit(page.url).path) or not issue_date_confirmed(page,day):
        pick_date(page,day,site,edition)
    gate=access_status(page)
    if gate:return gate
    if UNAVAILABLE.search(body_text(page)):return "no_issue_for_date"
    if not edition_confirmed(page,edition):return "edition_unverified"
    # A requested query parameter alone does not prove the publisher actually
    # served the requested day. Use an issue title/selected date or the
    # publisher's dated issue path (not the request's edate query).
    if TITLE_ARCHIVE.fullmatch(urlsplit(page.url).path) or not issue_date_confirmed(page,day):
        return "date_unverified"
    return ""

def page_menu_options(data):
    """Resolve a page menu from publisher labels, never infer count from IDs."""
    label=data["label"]
    if re.search(r"page.?size|per.?page|rows|items",label,re.I):return None
    entries=data["options"]
    labels=[r["text"] for r in entries]
    explicit=[re.fullmatch(r"Page\s+0?([1-9]\d*)",t,re.I) for t in labels]
    numbered=bool(explicit) and all(explicit) and [int(m.group(1)) for m in explicit]==list(range(1,len(labels)+1))
    if numbered and len(entries)<=MAX_PAGES:
        indices=[r.get("index") for r in entries]
        selected=data.get("selected_index")
        # Values can be blank or duplicate when site JavaScript uses the
        # selected index. Exact page labels supply independent count/order.
        if all(type(i) is int for i in indices) and len(set(indices))==len(indices) and selected in indices:
            return indices,selected
    if explicit and all(explicit) and not numbered:return None
    named=bool(re.search(r"page",label,re.I))
    if not named and not numbered:return None
    options=[x["value"] for x in entries if x["value"]]
    if options and all(options) and len(options)==len(set(options)) and len(options)<=MAX_PAGES and data["selected"] in options:
        return options,data["selected"]
    return None

def page_menu(page):
    matches=[]
    for scope in reader_scopes(page):
        menus=scope.locator("select").filter(visible=True)
        for i in range(min(menus.count(),30)):
            sel=menus.nth(i)
            data=sel.evaluate(r"""x=>({label:[x.id,x.name,x.getAttribute('aria-label'),x.title].join(' '),
                selected:x.value,selected_index:x.selectedIndex, options:[...x.options]
                  .filter(o=>!o.disabled&&!/^(?:select|choose)(?: a)?(?: page)?\s*\.?\.?\.?$/i.test(o.text.trim()))
                  .map(o=>({index:o.index,value:o.value,text:o.text.trim()}))})""")
            resolved=page_menu_options(data)
            if resolved:matches.append((sel,*resolved))
    return matches[0] if len(matches)==1 else None


def surya_page_inventory(page):
    """Suryaa reader's published, contiguous thumbnail links and selected title.

    Observed live: /view/<issue-id>/<edition-slug>[/<page>] and
    a.epaper-thumb-link labelled "Page N". No issue or page IDs are guessed.
    Read the inventory on each page, independently of responsive duplicate
    menus or changing generated selector names.
    """
    if not safe_origin(page.url,"https://www.suryaepaper.com/"):
        return None
    path=urlsplit(page.url).path.rstrip("/")
    match=re.fullmatch(r"(/view/\d+/[^/]+)(?:/([1-9]\d*))?",path)
    if not match:return None
    root=match.group(1)
    current_match=re.search(r"\bPage\s+([1-9]\d*)\b",page.title(),re.I)
    if not current_match:return None
    current=int(current_match.group(1))
    if match.group(2) and int(match.group(2))!=current:return None
    if not match.group(2) and current!=1:return None
    try:
        rows=page.evaluate(r"""() => Array.from(document.querySelectorAll('a.epaper-thumb-link[href]'))
          .map(e=>({label:(e.innerText||e.textContent||e.title||'').trim(),href:e.href}))""")
    except Exception:return None
    links={}
    for r in rows:
        label=re.fullmatch(r"Page\s+([1-9]\d*)",r.get("label",""),re.I)
        href=r.get("href","")
        if not label or not safe_origin(href,page.url):continue
        number=int(label.group(1))
        target=urlsplit(href)
        if target.path.rstrip("/")!=root+"/"+str(number):continue
        if target.query or target.fragment:continue
        if number in links and links[number]!=href:return None
        links[number]=href
    if not links or len(links)>MAX_PAGES or set(links)!=set(range(1,len(links)+1)) or current not in links:
        return None
    # The live reader also exposes a full, numbered Page N selector. When
    # present, require it to agree with the thumbnail inventory; never treat
    # a truncated or virtualized thumbnail list as a complete issue.
    try:
        menus=page.evaluate(r"""() => Array.from(document.querySelectorAll('select[name^="epaper-pager-"]'))
          .map(s=>({selected:s.selectedOptions[0]?.text.trim()||'',labels:[...s.options].filter(o=>!o.disabled).map(o=>o.text.trim())}))""")
    except Exception:menus=[]
    if not menus:return None
    expected=[f"page {n}" for n in range(1,len(links)+1)]
    if any([x.casefold() for x in m.get("labels",[])]!=expected or
           m.get("selected","").casefold()!=f"page {current}" for m in menus):
        return None
    return current,links


def page_position(page,*,diagnostic=False):
    if safe_origin(page.url,"https://www.suryaepaper.com/"):
        inventory=surya_page_inventory(page)
        if inventory:return {"inventory":[inventory[0],len(inventory[1])]} if diagnostic else (inventory[0],len(inventory[1]))
    text=body_text(page);results=[]
    for pattern in (r"\bpage\s+(\d{1,3})\s*(?:of|/)\s*(\d{1,3})\b",r"(?m)^\s*(\d{1,3})\s*/\s*(\d{1,3})\s*$"):
        results += [(int(a),int(b)) for a,b in re.findall(pattern,text,re.I) if 1<=int(a)<=int(b)<=MAX_PAGES]
    votes={"body":list(results)}
    # Some readers render "Page [input] of N"; the actual selected page
    # number is not present in body.innerText. Require a local page widget.
    try:
        for scope in reader_scopes(page):
            pairs=scope.evaluate(r"""() => {
              const out=[];
              for(const input of document.querySelectorAll('input')){
                if(!input.getClientRects().length || !/^\d{1,3}$/.test(input.value))continue;
                const label=[input.id,input.name,input.title,input.getAttribute('aria-label')].filter(Boolean).join(' ');
                let parent=input.parentElement;
                for(let n=0;parent && n<3;n++,parent=parent.parentElement){
                  const t=(parent.innerText||'').trim().replace(/\s+/g,' ');
                  if(t.length>65)break;
                  const m=/(?:\bof\b|\/)\s*(\d{1,3})\b/i.exec(t);
                  if(m && (/\bpage\b/i.test(t)||/page/i.test(label))){
                    out.push([Number(input.value),Number(m[1])]);break;
                  }
                }
              }
              for(const e of document.querySelectorAll('[aria-label],[title],[data-original-title],[data-bs-original-title]')){
                if(!e.getClientRects().length || getComputedStyle(e).visibility!=='visible')continue;
                for(const attr of ['aria-label','title','data-original-title','data-bs-original-title']){
                  const t=(e.getAttribute(attr)||'').trim();
                  const m=/^page\s+(\d{1,3})\s*(?:of|\/)\s*(\d{1,3})$/i.exec(t);
                  if(m)out.push([Number(m[1]),Number(m[2])]);
                }
              }
              // Metadata must explicitly declare both current and total.
              for(const root of document.querySelectorAll('[data-page-count],[data-total-pages]')){
                const total=Number(root.getAttribute('data-page-count')||root.getAttribute('data-total-pages'));
                if(!root.getClientRects().length||!Number.isInteger(total)||total<1||total>240)continue;
                const controls=[...root.querySelectorAll('[aria-current=page],[aria-selected=true],[data-selected=true]')];
                if(root.matches('[aria-current=page],[aria-selected=true],[data-selected=true]'))controls.push(root);
                const current=[];
                for(const e of controls){
                  if(!e.getClientRects().length)continue;
                  const label=e.getAttribute('aria-label')||e.getAttribute('title')||e.innerText||'';
                  const match=/^page\s+(\d{1,3})$/i.exec(label.trim());
                  const raw=e.getAttribute('data-page-number')||(match&&match[1]);
                  if(raw&&/^\d{1,3}$/.test(raw))current.push(Number(raw));
                }
                const values=[...new Set(current)];
                if(values.length===1)out.push([values[0],total]);
              }
              return out;
            }""")
            results.extend((a,b) for a,b in pairs if 1<=a<=b<=MAX_PAGES)
    except Exception:pass
    votes["widget"]=list(set(results)-set(votes["body"]))
    menu=page_menu(page)
    if menu:
        _,options,selected=menu
        result=(options.index(selected)+1,len(options))
        votes["menu"]=[result]
        results.append(result)
    else:votes["menu"]=[]
    if diagnostic:return votes
    results=set(results)
    return next(iter(results)) if len(results)==1 else None


def page_number(page):
    pos=page_position(page)
    if pos:return pos[0]
    nums={int(x) for x in re.findall(r"(?im)^\s*Page\s+(\d{1,3})\s*$",body_text(page)) if 1<=int(x)<=MAX_PAGES}
    return next(iter(nums)) if len(nums)==1 else None


def nav_control(page,pattern):
    e=control(page,pattern)
    if e is not None:return e
    # Reader-specific common icon names; do not use global 'Next' links.
    selectors={
        NEXT_PAGE.pattern:"#Next_Page,#nextPage,#btnNextPage,.next-page,.nextPage",
        PREV_PAGE.pattern:"#Prev_Page,#prevPage,#btnPrevPage,.prev-page,.previous-page",
        FIRST_PAGE.pattern:"#First_Page,#firstPage,#btnFirstPage,.first-page",
    }
    choices=page.locator(selectors[pattern.pattern]).filter(visible=True)
    return choices.first if choices.count()==1 else None


def enabled(e):
    if e is None or not e.is_visible() or not e.is_enabled():return False
    return not e.evaluate("""n=>Boolean(n.closest('[disabled],[aria-disabled=true],.disabled')
        ||getComputedStyle(n).pointerEvents==='none')""")


def disabled(e):
    # An absent/disappearing button is NOT proof of the end of the paper.
    return e is not None and e.is_visible() and not enabled(e)


def download_control(page,pattern,target):
    # A first click may reveal a confirmation modal. Only another explicit
    # Download PDF / Download Page control may be clicked, never purchase.
    for _ in range(2):
        require_access(page)
        button=control(page,pattern)
        if button is None:return False
        href=button.get_attribute("href") if button.evaluate("(e)=>e.tagName")=="A" else ""
        try:
            with page.expect_download(timeout=15_000) as event:
                button.click(timeout=8000)
            download=event.value
            download.save_as(str(target))
            if target.stat().st_size>MAX_FILE_BYTES:raise ValueError("Download exceeds maximum file size")
            return True
        except BrowserTimeout:
            # A visible, explicitly labeled PDF link may open inline instead
            # of triggering browser download. Request only this observed URL
            # within the authorized browser context, never guess a resource.
            if href and re.search(r"\.pdf(?:$|\?)",href,re.I):
                url=urljoin(page.url,href)
                if safe_origin(url,page.url):
                    response=page.request.get(url,timeout=TIMEOUT,max_redirects=0)
                    if response.status in (401,403):raise PermissionError("Publisher download restricted")
                    if response.status==429:raise RuntimeError("Publisher rate limited")
                    data=response.body()
                    if response.ok and data.startswith(b"%PDF-") and len(data)<=MAX_FILE_BYTES:
                        target.write_bytes(data);return True
            page.wait_for_timeout(500)
            if pattern.pattern.startswith("^(?:download|") and control(page,FULL_DOWNLOAD) is not None:
                pattern=FULL_DOWNLOAD
    return False

def append_downloaded_page(writer,path):
    data=path.read_bytes()
    if data.startswith(b"%PDF-"):
        reader=PdfReader(BytesIO(data))
        if reader.is_encrypted or len(reader.pages)!=1:raise QualityError("Current page download is not a single PDF page")
        if not validate_pdf(path,1):raise QualityError("Downloaded page failed PDF quality checks")
        writer.add_page(reader.pages[0])
        return {"method":"publisher_page_pdf"}
    with Image.open(BytesIO(data)) as im:
        return append_lossless_image(writer,im)|{"method":"publisher_page_image"}


def wait_position(page,wanted,total):
    for _ in range(15):
        require_access(page)
        if page_position(page)==(wanted,total):return
        page.wait_for_timeout(450)
    raise ValueError("Publisher page navigation did not advance to expected page")


def full_pdf_candidate(url,base,site,edition,day):
    """Accept only a same-origin publisher-observed, dated full-issue file."""
    full=urljoin(base,url or "")
    if not safe_origin(full,site):return None
    p=urlsplit(full);path=unquote(p.path)
    if not path.casefold().endswith(".pdf") or not date_present(path,day):return None
    if re.search(r"/pages?/(?:\d+)(?:/|$)|(?:^|[/_-])(?:page|pg)[_-]?\d+(?:[._/-]|$)",path,re.I):
        return None
    label=norm(edition.name)
    short=norm(re.sub(r"\b(?:main|edition|district|tab)\b","",edition.name,flags=re.I))
    filename=norm(Path(path).stem)
    if not any(k and len(k)>=3 and k in filename for k in (label,short)):return None
    return urlunsplit((p.scheme,p.netloc,p.path,p.query,""))

def embedded_pdf_urls(page, *, surya=False):
    """Visible document embeds and explicit full-PDF links in the live reader."""
    try:
        rows=page.evaluate(r"""() => Array.from(document.querySelectorAll('iframe[src],embed[src],object[data],a[href]'))
          .filter(e=>e.getClientRects().length && getComputedStyle(e).visibility!=='hidden')
          .map(e=>({tag:e.tagName,url:e.getAttribute('src')||e.getAttribute('data')||e.getAttribute('href')||'',
                    label:(e.getAttribute('aria-label')||e.getAttribute('title')||e.innerText||'').trim(),
                    suryaPDF:e.matches('a.btn-pdfdownload[href]')}))""")
    except Exception:return []
    urls=[]
    for row in rows:
        raw=row.get("url","")
        if not raw:continue
        if row.get("tag")=="A" and not FULL_DOWNLOAD.fullmatch(row.get("label","")):
            if not (surya and row.get("suryaPDF") and row.get("label","").casefold() in {"pdf","download pdf",""}):
                continue
        absurl=urljoin(page.url,raw)
        urls.append(absurl)
        # A visible PDF viewer can expose the actual file in its own URL.
        if row.get("tag") in {"IFRAME","EMBED","OBJECT"}:
            for key,vals in parse_qs(urlsplit(absurl).query).items():
                if key.casefold() in {"file","pdf","document","url"}:
                    urls.extend(urljoin(absurl,x) for x in vals)
    return urls

def full_pdf_resources(page,observed,edition,day,site):
    """Actual full-paper resource loaded by the authorized reader only."""
    urls=embedded_pdf_urls(page,surya=edition.publisher=="surya" and safe_origin(page.url,site))
    urls += [x.url for x in observed]
    valid=[]
    for url in urls:
        candidate=full_pdf_candidate(url,page.url,site,edition,day)
        if candidate and candidate not in valid:valid.append(candidate)
    return valid

def download_original_pdf(page,observed,edition,day,directory,site,issue_path,atomic_write,position=None):
    require_access(page)
    candidates=full_pdf_resources(page,observed,edition,day,site)
    if not candidates:return None
    if len(candidates)!=1:
        return {"status":"page_count_unverified","detail":"More than one dated full-issue PDF resource; cannot choose safely"}
    target=candidates[0]
    data=None
    # Reuse a fully loaded HTTP 200 resource where available. Range replies
    # are not complete PDF files and are never merged or accepted as such.
    for response in observed:
        if full_pdf_candidate(response.url,page.url,site,edition,day)==target and response.status==200:
            try:
                content=response.body()
                if content.startswith(b"%PDF-") and len(content)<=MAX_FILE_BYTES:
                    data=content;break
            except Exception:pass
    if data is None:
        # The public PDF link is visibly offered by the confirmed edition.
        # Use the current normal browser session and same-origin Referer.
        options={"timeout":TIMEOUT,"max_redirects":0}
        if edition.publisher=="surya":
            parsed=urlsplit(page.url)
            options["headers"]={"Referer":urlunsplit((parsed.scheme,parsed.netloc,parsed.path,"",""))}
        response=page.request.get(target,**options)
        if response.status in (401,403):raise PermissionError("Publisher PDF access restricted")
        if response.status==429:return {"status":"publisher_rate_limited"}
        if response.status!=200:return {"status":"publisher_resource_missing","detail":f"Full PDF returned HTTP {response.status}"}
        header=response.headers.get("content-length","")
        if header.isdecimal() and int(header)>MAX_FILE_BYTES:return {"status":"incomplete_pdf","detail":"Full PDF exceeds configured size"}
        data=response.body()
    if not data.startswith(b"%PDF-") or len(data)>MAX_FILE_BYTES:
        return {"status":"incomplete_pdf","detail":"Publisher resource was not a complete PDF file"}
    try:
        reader=PdfReader(BytesIO(data))
        if reader.is_encrypted:return {"status":"access_restricted","detail":"Publisher PDF is encrypted"}
        count=len(reader.pages)
    except Exception:return {"status":"incomplete_pdf","detail":"Unreadable original PDF"}
    # A one-page file without an independent one-page declaration is not
    # sufficient proof of an entire daily newspaper.
    if not 1<=count<=MAX_PAGES or (position and count!=position[1]) or (count==1 and not position):
        return {"status":"incomplete_pdf","detail":"Original PDF page count is inconsistent or unconfirmed","pages":count}
    destination=issue_path(edition,directory)
    digest=hashlib.sha256(data).hexdigest()
    with TemporaryDirectory(prefix="epaper-original-") as d:
        temp=Path(d)/"original.pdf";temp.write_bytes(data)
        if not validate_pdf(temp,count):
            return {"status":"incomplete_pdf","detail":"Original PDF failed structural or duplicate-page checks","pages":count}
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest()==digest:
            status="already_saved"
        else:
            atomic_write(destination,lambda f:f.write(data));status="downloaded"
    return {"status":status,"file":str(destination),"pages":count,"sha256":digest,
            "acquisition_method":"publisher_original_pdf",
            "page_count_source":"publisher_reader_and_original_pdf" if position else "publisher_original_full_pdf"}


def native_image_loader(page,site):
    """Reuse only a loaded, visible same-origin image requested by the reader."""
    def load(url):
        if not safe_origin(url,site) or access_status(page):return None
        try:
            response=page.request.get(url,timeout=TIMEOUT,max_redirects=0)
            if response.status in (401,403):
                raise PermissionError("Publisher image access restricted")
            if response.status==429:
                raise RuntimeError("Publisher rate limited")
            if response.status!=200:return None
            mime=response.headers.get("content-type","").casefold()
            size=response.headers.get("content-length","")
            if not mime.startswith("image/") or (size.isdecimal() and int(size)>MAX_IMAGE_BYTES):return None
            data=response.body()
            return data if len(data)<=MAX_IMAGE_BYTES else None
        except (PermissionError,RuntimeError):raise
        except Exception:return None
    return load


def official_issue_download(page,destination,atomic_write,expected=None):
    """Try the publisher's whole-PDF control before raster acquisition.

    Without independent page count, only an explicitly whole-issue-labelled
    Download control and a multi-page valid PDF establish completeness.
    """
    pattern=FULL_DOWNLOAD
    button=control(page,pattern)
    if button is None:
        generic=re.compile(r"^(?:download|డౌన్‌లోడ్|డౌన్లోడ్)$",re.I)
        if expected is not None:
            pattern=generic;button=control(page,pattern)
        # A generic download without a declared count is insufficient.
        if button is None:return None
    explicit=any(EXPLICIT_WHOLE.fullmatch(x.strip()) for x in [
        button.get_attribute("aria-label") or "",button.get_attribute("title") or "",
        button.get_attribute("data-original-title") or "",button.inner_text(timeout=2000)])
    if expected is None and not explicit:return None
    with TemporaryDirectory(prefix="epaper-official-") as d:
        path=Path(d)/"download.pdf"
        if not download_control(page,pattern,path):return None
        require_access(page)
        try:
            pages=inspect_pdf(path,expected)
        except QualityError:return None
        if not expected and len(pages)<2:return None
        destination.parent.mkdir(parents=True,exist_ok=True)
        def copy(f):
            with path.open("rb") as source:shutil.copyfileobj(source,f)
        atomic_write(destination,copy)
        return {"status":"downloaded","file":str(destination),"pages":len(pages),
                "acquisition_method":"publisher_original_pdf",
                "page_count_source":"publisher_reader" if expected else "explicit_full_issue_download"}


def confirm_issue(page,edition,day,site):
    require_access(page)
    if not safe_origin(page.url,site) or not edition_confirmed(page,edition):
        raise QualityError("Edition changed or could not be reconfirmed")
    if not issue_date_confirmed(page,day):
        raise QualityError("Publication date changed or could not be reconfirmed")


def select_page(page,n,total):
    if safe_origin(page.url,"https://www.suryaepaper.com/"):
        inventory=surya_page_inventory(page)
        if inventory and len(inventory[1])==total and n in inventory[1]:
            if inventory[0]!=n:
                open_page(page,inventory[1][n],page.url)
                wait_position(page,n,total)
            return True
    menu=page_menu(page)
    if menu and len(menu[1])==total:
        sel,options,_=menu
        item=options[n-1]
        if type(item) is int:sel.select_option(index=item,timeout=TIMEOUT)
        else:sel.select_option(item,timeout=TIMEOUT)
        wait_position(page,n,total)
        return True
    # Reader thumbnail controls are accepted only when the publisher's
    # independent total is known and each number maps to one visible action.
    for scope in reader_scopes(page):
        regions=scope.locator("[aria-label*='page thumbnail' i],.page-thumbnails,.pageThumbnails,#pageThumbnails,.thumbnail-list,[data-page-count],[data-total-pages]").filter(visible=True)
        if regions.count()!=1:continue
        choices=regions.locator("a,button,[role=button],[role=option]").filter(visible=True)
        labels=choices.evaluate_all("""els=>els.map(e=>(e.getAttribute('aria-label')||e.getAttribute('title')||e.innerText||'').trim())""")
        matches=[i for i,t in enumerate(labels) if re.fullmatch(r"(?:page\s+)?0?"+str(n),t,re.I)]
        if len(matches)==1:
            choices.nth(matches[0]).click(timeout=TIMEOUT)
            wait_position(page,n,total)
            return True
    return False


def reach_first(page,total):
    pos=page_position(page)
    if pos and pos[0]==1:return
    if total and select_page(page,1,total):return
    first=nav_control(page,FIRST_PAGE)
    if enabled(first):
        first.click(timeout=TIMEOUT);page.wait_for_timeout(600)
        if total:wait_position(page,1,total);return
    if total:
        pos=page_position(page)
        if not pos or pos[1]!=total:raise QualityError("Cannot confirm page position")
        for n in range(pos[0]-1,0,-1):
            prev=nav_control(page,PREV_PAGE)
            if not enabled(prev):raise QualityError("Cannot navigate to the first page")
            prev.click(timeout=TIMEOUT);wait_position(page,n,total)
        if page_position(page)==(1,total):return
    else:
        # With no total, require explicit first boundary, not just a large
        # image shown on the issue landing page.
        if page_number(page)==1 or disabled(nav_control(page,PREV_PAGE)) or disabled(nav_control(page,FIRST_PAGE)):
            return
    raise QualityError("First newspaper page could not be established")


def dismiss_site_promotions(page):
    require_access(page)
    explicit=re.compile(r"^(?:close ad|close advertisement|dismiss ad|dismiss advertisement)$",re.I)
    button=control(page,explicit)
    if button is None:
        containers=page.locator(".advertisement,.promotion,.promo-popup,.ad-popup,[aria-label='advertisement' i]").filter(visible=True)
        buttons=containers.get_by_role("button",name=re.compile(r"^(?:close|dismiss|×)$",re.I)).filter(visible=True)
        if buttons.count()==1:button=buttons.first
    if button is not None:
        try:button.click(timeout=1500);page.wait_for_timeout(300)
        except Exception:pass


def normal_page_view(page,site):
    require_access(page)
    patterns=(re.compile(r"^(?:single page(?: view)?|one page(?: view)?)$",re.I),
              re.compile(r"^(?:fit page|fit to page|fit full page|fit whole page|fit page to screen)$",re.I))
    changed=False
    for pattern in patterns:
        e=control(page,pattern)
        if e is not None:
            try:
                # Only use actual normal reader actions, never remove overlays.
                is_action=e.evaluate("""n=>n.matches('button,a,[role=button]')&&
                  (!n.matches('a[href]')||/^https:/i.test(n.href))""")
                if is_action and e.is_enabled():
                    e.click(timeout=2500);page.wait_for_timeout(700);changed=True
            except Exception:pass
            if not safe_origin(page.url,site):raise PublisherAccessError("access_restricted")
            require_access(page)
    require_access(page)
    return changed


@_telemetry_instrument("acquisition.page_capture")
def capture_visible_page(page,site,previous_signature=None):
    last="No unambiguous single-page newspaper image/canvas was detected"
    for attempt in range(12):
        require_access(page)
        if attempt==2:normal_page_view(page,site)
        dismiss_site_promotions(page)
        surface=find_surface(page,safe_origin,site)
        if surface is not None:
            try:
                from page_capture import snapshot_info
                before=snapshot_info(surface)
                im,info=capture_raster(surface,native_loader=native_image_loader(page,site))
                if info["visual_sha256"]!=previous_signature:
                    page.wait_for_timeout(400)
                    now=snapshot_info(surface)
                    if info["method"]=="original_page_image":
                        if (now["w"],now["h"])==im.size and before["source"]==now["source"]:
                            return im,info
                    else:
                        newer,check=capture_raster(surface)
                        if check["visual_sha256"]==info["visual_sha256"]:return newer,check
                last="Reader still shows the previous page or an unstable render"
            except QualityError as exc:
                last=str(exc)
            finally:surface.dispose()
        page.wait_for_timeout(500)
    raise QualityError(last)


def retain_partial(writer,destination,day,atomic_write):
    """Never place an incomplete issue under a scanner's *.pdf input path."""
    if not len(writer.pages):return None
    archive=destination.parent.parent.parent
    quarantine=archive.parent/(archive.name+"-incomplete")/day/destination.parent.name
    quarantine.mkdir(parents=True,exist_ok=True)
    path=quarantine/(destination.stem+"-"+str(time.time_ns())+".partial")
    atomic_write(path,writer.write)
    return str(path)


@_telemetry_instrument("acquisition.reader_pages")
def collect_reader_pages(page,edition,day,site,destination,atomic_write,total):
    writer=PdfWriter();methods=[];seen=set();seen_rasters=set();previous=None
    try:
        reach_first(page,total)
        if not total and not enabled(nav_control(page,NEXT_PAGE)):
            if not disabled(nav_control(page,NEXT_PAGE)) or page_number(page)!=1:
                raise QualityError("Reader has neither a page count nor a verifiable next-page boundary")
        known=total
        with TemporaryDirectory(prefix="epaper-page-") as d:
            for n in range(1,(known or MAX_PAGES)+1):
                confirm_issue(page,edition,day,site)
                pos=page_position(page)
                if known:
                    wait_position(page,n,known)
                elif page_number(page) is not None and page_number(page)!=n:
                    raise QualityError("Reader page labels are not sequential")
                if not known and pos:
                    known=pos[1]
                    if pos[0]!=n:raise QualityError("Late page count conflicts with observed traversal")
                # Try the visible current-page download only when the reader
                # can verify an independent page number. Otherwise use stable
                # visible surfaces, which also prove the navigation changed.
                path=Path(d)/f"page-{n}.bin"
                info=None
                if known and control(page,PAGE_DOWNLOAD) is not None:
                    if download_control(page,PAGE_DOWNLOAD,path):
                        digest=file_sha256(path)
                        if digest in seen:raise QualityError("Publisher returned repeated page download")
                        try:
                            info=append_downloaded_page(writer,path)
                            seen.add(digest)
                        except (QualityError,OSError,ValueError) as _phase1_error:
                            _telemetry_exception("pipeline.handled_exception", _phase1_error)
                            info=None
                    confirm_issue(page,edition,day,site)
                    if page_position(page)!=(n,known):raise QualityError("Page download changed the reader position")
                if info is None:
                    im,info=capture_visible_page(page,site,previous)
                    sig=info["visual_sha256"]
                    if sig in seen_rasters:raise QualityError("Reader repeated a previously captured page")
                    seen_rasters.add(sig);previous=sig
                    append_lossless_image(writer,im)
                methods.append(info)
                confirm_issue(page,edition,day,site)
                if known and page_position(page)!=(n,known):raise QualityError("Page position changed during capture")
                if known and n==known:break
                nxt=nav_control(page,NEXT_PAGE)
                if not known and disabled(nxt):break
                if known and select_page(page,n+1,known):continue
                if not enabled(nxt):raise QualityError("Next page unavailable before a verified edition end")
                if n==MAX_PAGES:raise QualityError("Reader exceeded maximum page count without verified end")
                nxt.click(timeout=TIMEOUT)
                if known:wait_position(page,n+1,known)
                else:
                    # Arrival must be confirmed by a changed, stable raster in
                    # the following iteration. A disappearing next control
                    # or loop does not count as end.
                    page.wait_for_timeout(800)
            else:
                raise QualityError("Reader did not establish the last page")
        count=len(methods)
        if known and count!=known:raise QualityError("Edition page count mismatch")
        if not known and not disabled(nav_control(page,NEXT_PAGE)):
            raise QualityError("Last page boundary unverified")
        destination.parent.mkdir(parents=True,exist_ok=True)
        atomic_write(destination,writer.write)
        kinds={p["method"] for p in methods}
        method=next(iter(kinds)) if len(kinds)==1 else "mixed"
        return {"status":"captured" if "screenshot" in kinds or "original_page_image" in kinds else "downloaded",
                "pages":count,"file":str(destination),"acquisition_method":method,
                "page_count_source":"publisher_page_count_or_menu" if known else "verified_first_to_disabled_next",
                "page_acquisition":methods}
    except PermissionError as exc:
        _telemetry_exception("pipeline.handled_exception", exc)
        row={"status":getattr(exc,"status","access_restricted"),"detail":"Publisher access changed; sign in locally with --login "+edition.publisher,
             "captured_pages":len(methods),"expected_pages":total}
        try:
            partial=retain_partial(writer,destination,day,atomic_write)
            if partial:row["partial_file"]=partial
        except Exception as _phase1_error:
            _telemetry_exception("pipeline.handled_exception", _phase1_error)
            pass
        return row
    except RuntimeError as exc:
        _telemetry_exception("pipeline.handled_exception", exc)
        if str(exc)=="Publisher rate limited":
            row={"status":"publisher_rate_limited","captured_pages":len(methods)}
            try:
                partial=retain_partial(writer,destination,day,atomic_write)
                if partial:row["partial_file"]=partial
            except Exception as _phase1_error:
                _telemetry_exception("pipeline.handled_exception", _phase1_error)
                pass
            return row
        detail=f"Reader capture stopped ({type(exc).__name__})"
        row={"status":"incomplete_pdf" if methods else "page_capture_unverified","detail":detail,
             "captured_pages":len(methods),"expected_pages":total}
        try:
            partial=retain_partial(writer,destination,day,atomic_write)
            if partial:row["partial_file"]=partial
        except Exception as _phase1_error:
            _telemetry_exception("pipeline.handled_exception", _phase1_error)
            pass
        return row
    except Exception as exc:
        _telemetry_exception("pipeline.handled_exception", exc)
        detail=str(exc) if isinstance(exc,QualityError) else f"Reader capture stopped ({type(exc).__name__}: {error_evidence(exc)['category']})"
        row={"status":"incomplete_pdf" if methods else "page_capture_unverified","detail":detail,
             "captured_pages":len(methods),"expected_pages":total,"failure_evidence":error_evidence(exc)}
        try:
            partial=retain_partial(writer,destination,day,atomic_write)
            if partial:row["partial_file"]=partial
        except Exception as _phase1_error:
            _telemetry_exception("pipeline.handled_exception", _phase1_error)
            pass
        return row


@_telemetry_instrument("acquisition.browser_issue")
def browser_download_one(page,edition,day,directory,site,issue_path,atomic_write):
    observed=[]
    def note_response(response):
        try:
            if safe_origin(response.url,site) and urlsplit(response.url).path.casefold().endswith(".pdf"):
                observed.append(response)
        except Exception as _phase1_error:
            _telemetry_exception("pipeline.handled_exception", _phase1_error)
            pass
    if edition.publisher in FULL_PDF_READERS:page.on("response",note_response)
    try:
        status=open_edition(page,edition,day,site)
        if status:return {"status":status}
        pos=page_position(page)
        for _ in range(5):
            if pos or (edition.publisher in FULL_PDF_READERS and full_pdf_resources(page,observed,edition,day,site)):break
            page.wait_for_timeout(800);pos=page_position(page)
        destination=issue_path(edition,directory)
        if pos and validate_pdf(destination,pos[1]):
            return {"status":"already_saved","pages":pos[1],"file":str(destination),"page_count_source":"publisher_page_count_or_menu"}
        if edition.publisher=="surya":
            # "PDF" on the Suryaa reader is a whole-issue public hyperlink.
            # Cross-check its actual day/edition filename AND independent
            # reader inventory when available. A 401/403/429 must stop.
            original=download_original_pdf(page,observed,edition,day,directory,site,issue_path,atomic_write,pos)
            if original and original["status"] in {"downloaded","already_saved","access_restricted","publisher_rate_limited"}:
                return original
        official=official_issue_download(page,destination,atomic_write,pos[1] if pos else None)
        if official:return official
        # A failed control may navigate away/open a download dialog. Restore
        # the actual selected issue before performing the fallback.
        confirm_issue(page,edition,day,site)
        if edition.publisher in FULL_PDF_READERS and edition.publisher!="surya":
            original=download_original_pdf(page,observed,edition,day,directory,site,issue_path,atomic_write,pos)
            if original and original["status"] in {"downloaded","already_saved","access_restricted","publisher_rate_limited"}:
                return original
        pos=page_position(page)
        return collect_reader_pages(page,edition,day,site,destination,atomic_write,pos[1] if pos else None)
    finally:
        if edition.publisher in FULL_PDF_READERS:page.remove_listener("response",note_response)


@_telemetry_instrument("acquisition.browser_capture")
def capture_editions(editions,day,directory,args,site,issue_row,issue_path,atomic_write):
    results=[]; diagnostic_samples=set()
    if not editions:return results
    with browser_session(editions[0].publisher,args,scale=DEVICE_SCALE) as context:
        for index,e in enumerate(editions):
            page=context.new_page()
            try:
                for attempt in range(2):
                    try:
                        result=browser_download_one(page,e,day,directory,site,issue_path,atomic_write)
                        break
                    except (BrowserTimeout,TimeoutError) as _phase1_error:
                        _telemetry_exception("pipeline.handled_exception", _phase1_error)
                        if attempt:raise
                        time.sleep(1.0)
                results.append(issue_row(e)|result)
            except PermissionError as exc:
                _telemetry_exception("pipeline.handled_exception", exc)
                status=getattr(exc,"status","access_restricted")
                detail="Redirected issue identity did not match the selected archive" if status=="edition_unverified" else "Publisher access restricted; sign in where required"
                results.append(issue_row(e)|{"status":status,"detail":detail})
            except Exception as ex:
                # Do not print session URLs, account data or tracebacks.
                _telemetry_exception("pipeline.handled_exception", ex)
                evidence=error_evidence(ex)
                results.append(issue_row(e)|{"status":"error","detail":f"Browser adapter: {type(ex).__name__} ({evidence['category']})","failure_evidence":evidence})
            finally:
                if len(results)==index+1 and getattr(args,"diagnostics",False):
                    row=results[-1]
                    key=(row["status"],row.get("detail",""))
                    if row["status"] not in {"downloaded","captured","already_saved"} and key not in diagnostic_samples and len(diagnostic_samples)<3:
                        row["reader_evidence"]=reader_evidence(page,site,e,day)
                        diagnostic_samples.add(key)
                page.close()
            gate=results[-1]["status"]
            if gate in {"login_required","human_verification_required"}:
                results.extend(issue_row(rest)|{"status":gate,"detail":"Pending publisher sign-in"} for rest in editions[index+1:])
                break
            time.sleep(0.7)
    return results
