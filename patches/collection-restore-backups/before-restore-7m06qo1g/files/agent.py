"""Agent 1 — collect authorized Telugu and English e-paper editions."""

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
import gzip
import hashlib
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pypdf import PdfReader, PdfWriter
from acquisition import inspect_pdf, validate_pdf, write_manifest, QualityError

from publisher_registry import (
    PUBLICATIONS, SITES, ENGLISH, BROWSER_ENTRIES, browser_entry, canonical_publisher,
)

PUBLIC_ADAPTERS = {"andhra-prabha", "prajasakti", "nava-telangana"}
EXISTING_CATALOGS = {"eenadu", "sakshi", "andhra-jyothy"}
BROWSER_CATALOGS = set(SITES) - PUBLIC_ADAPTERS - EXISTING_CATALOGS
NON_NEWSPAPER = re.compile(r"\b(?:magazines?|calendar|panchangam|hindi|urdu|special issues?)\b|swatantra vaartha", re.I)
HOSTS = {urlsplit(site).hostname for site in (*SITES.values(), *BROWSER_ENTRIES.values())} | {
    "epaper-cdn.prabhanews.com", "admin.prajasakti.com"
}
# Allow only actual URLs returned by the public issue reader on a publisher's
# own domain; no arbitrary external hosts or guessed CDN URLs.
PUBLISHER_SUFFIXES = (".prajasakti.com", ".navatelangana.com")
IST = timezone(timedelta(hours=5, minutes=30))


def validate_url(url):
    target = urlsplit(url)
    approved = target.hostname in HOSTS or (target.hostname and target.hostname.endswith(PUBLISHER_SUFFIXES))
    if (target.scheme != "https" or not approved
            or target.username or target.password or target.port not in (None, 443)):
        raise ValueError("URL is outside the configured publisher hosts")


class PublisherRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@_telemetry_instrument("acquisition.http")
def fetch(url, *, ajax=False, limit=8_000_000):
    validate_url(url)
    headers = {"User-Agent": "AP-Telugu-Newspaper-Agent/1.0", "Accept-Encoding": "identity"}
    if ajax:
        headers["X-Requested-With"] = "XMLHttpRequest"
    request = Request(url, headers=headers)
    for attempt in range(2):
        try:
            with build_opener(PublisherRedirect).open(request, timeout=20) as response:
                content = response.read(limit + 1)
            break
        except (URLError, TimeoutError) as error:
            if attempt or isinstance(error, HTTPError) and error.code not in (502, 503, 504):
                raise
            sleep(1)
    if content.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=BytesIO(content)) as stream:
            content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Publisher response exceeds the configured size limit")
    return content


def read_json(url, *, ajax=False):
    data = json.loads(fetch(url, ajax=ajax))
    return json.loads(data) if isinstance(data, str) else data


class IssueHTML(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.links = set()
        self.meta = {}
        self.feed(content.decode("utf-8"))

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "a" and attrs.get("href"):
            self.links.add(attrs["href"])
        if tag == "meta" and attrs.get("property"):
            self.meta[attrs["property"]] = attrs.get("content", "")


@dataclass(frozen=True)
class Edition:
    publisher: str
    kind: str
    name: str
    source: str
    status: str = ""
    manifest: str = ""
    edition_id: str = ""
    parent_id: str = ""
    parent_name: str = ""
    section: str = ""
    route: str = "link"
    target_label: str = ""
    filename_suffix: str = ""
    parent_choices: tuple = ()
    selector_id: str = ""
    selector_name: str = ""
    select_value: str = ""
    menu_label: str = ""


@_telemetry_instrument("acquisition.catalog")
def prabha_catalog(day):
    publisher = "andhra-prabha"
    site = SITES[publisher]
    editions = {}
    for link in IssueHTML(fetch(site)).links:
        # The homepage emits an unescaped &section parameter, which HTMLParser
        # reads as the legacy &sect entity followed by "ion".
        parts = urlsplit(urljoin(site, link.replace("§ion=", "&section=")))
        if parts.hostname != urlsplit(site).hostname or parts.path.rstrip("/") != "/viewer":
            continue
        args = parse_qs(parts.query)
        section = args.get("section", [""])[0]
        name = args.get("edition", [""])[0]
        if NON_NEWSPAPER.search(section+" "+name):
            continue
        kind = ("district" if re.search(r"district|supplement|\btabs?\b",section,re.I)
                else "main" if re.search(r"main|city|regional",section,re.I) else None)
        if not kind or not name:
            continue
        issue = site + "viewer/?" + urlencode({"date": day, "section": section, "edition": name})
        manifest = site + "api/issues/" + "/".join(quote(part, safe="") for part in (day, section, name)) + "/"
        editions[section, kind, name] = Edition(publisher, kind, name, issue, manifest=manifest, section=section)
    return list(editions.values())


PRAJA_ROUTE = re.compile(r"/(newspaper|supplement)/([a-z0-9-]+-\d+)(?:/(\d{4}-\d{2}-\d{2}))?/?")
PRAJA_PAGE = re.compile(r'"name"\s*:\s*"Page (\d+)"\s*,\s*"pdfUrl"\s*:\s*"([^"]+)"')


@_telemetry_instrument("acquisition.catalog")
def praja_catalog(day, publisher="prajasakti"):
    site = SITES[publisher]
    known = {}
    for link in IssueHTML(fetch(site)).links:
        parts = urlsplit(urljoin(site, link))
        match = PRAJA_ROUTE.fullmatch(parts.path)
        if not match or parts.hostname != urlsplit(site).hostname:
            continue
        group, slug, _ = match.groups()
        name = slug.rsplit("-", 1)[0].replace("-", " ").title()
        if name == "Mainkurnool":
            name = "Kurnool"
        if NON_NEWSPAPER.search(name):
            continue
        kind = "main" if group == "newspaper" else "district"
        # Nava Telangana publishes main and regional issues under one
        # newspaper route. Preserve route provenance and use label scope.
        if publisher=="nava-telangana" and "main" not in name.casefold() and group=="newspaper":
            kind="district"
        known[kind, slug] = Edition(publisher, kind, name, site + f"{group}/{slug}/{day}",section=group)
    return list(known.values())


def listing(publisher, kind, name, edition_id, day_slash, status):
    name = " ".join(name.replace("ㅤ", " ").split())
    source = SITES[publisher] + "Home/Index?" + urlencode({"eid": edition_id, "edate": day_slash})
    if publisher == "sakshi":
        source = SITES[publisher] + "Home/FullPage?" + urlencode({"eid": edition_id, "edate": day_slash})
    return Edition(publisher, kind, name, source, status=status, edition_id=str(edition_id))


@_telemetry_instrument("acquisition.catalog")
def external_catalog(publisher, day):
    site = SITES[publisher]
    day_slash = date.fromisoformat(day).strftime("%d/%m/%Y")
    if publisher == "eenadu":
        mains = read_json(site + "Login/GetMailEditionPages?" + urlencode({"Date": day_slash}), ajax=True)
        items = {}
        for main in mains:
            name = str(main.get("EditionName","")).strip()
            parent_id = str(main.get("editionID",""))
            if not name or not parent_id.isdecimal() or main.get("Date")!=day_slash or NON_NEWSPAPER.search(name):
                continue
            items["main",parent_id]=Edition(publisher,"main",name,site,edition_id=parent_id,
                parent_id=parent_id,parent_name=name,section=name)
            try:
                districts=read_json(site+"Login/GetDistrictEditionPages?"+urlencode({
                    "DistrictEditionId":parent_id,"Date":day_slash}),ajax=True)
            except (OSError,ValueError,TypeError,KeyError):
                # Don't lose all other state catalogs if one parent is unavailable.
                items["catalog",parent_id]=Edition(publisher,"district",name+" district catalog",site,
                    status="catalog_error",parent_id=parent_id,parent_name=name,section=name)
                continue
            for row in districts:
                label=str(row.get("EditionName","")).strip()
                eid=str(row.get("editionID",""))
                if not label or not eid.isdecimal() or row.get("Date")!=day_slash or NON_NEWSPAPER.search(label):continue
                if eid==parent_id:continue
                key=("district",eid)
                old=items.get(key)
                choice=(parent_id,name)
                if old is None:
                    items[key]=Edition(publisher,"district",label,site,edition_id=eid,
                        parent_id=parent_id,parent_name=name,section=name,parent_choices=(choice,))
                elif choice not in old.parent_choices:
                    parents=tuple(sorted((*old.parent_choices,choice),key=lambda x:(int(x[0]),x[1])))
                    items[key]=replace(old,parent_id=parents[0][0],parent_name=parents[0][1],
                        section=parents[0][1],parent_choices=parents)
        return list(items.values())

    # Preserve the established publisher endpoints; do not restrict to a
    # fixed state, district list, or a single main edition.
    groups = read_json(site + "Home/GetDefaultFirstpagesListServiceDynamic?"
                       + urlencode({"currenteditiondate": day_slash}), ajax=True)
    if not isinstance(groups,dict):
        raise ValueError("Unexpected edition catalog structure")
    items={}
    for group,rows in groups.items():
        if not isinstance(rows,list) or NON_NEWSPAPER.search(str(group)):continue
        group_kind="main" if str(group)=="0" or "main" in str(group).casefold() else "district"
        for row in rows:
            if not isinstance(row,dict):continue
            name=str(row.get("Location","")).strip()
            eid=str(row.get("EditionID",""))
            if not name or not eid.isdecimal() or row.get("EditionDate")!=day_slash or NON_NEWSPAPER.search(name):continue
            # Group 0/1 are the established main/district catalogs. If a
            # publisher adds a group, accept it only when its scope is explicit.
            if str(group) not in {"0","1"} and not re.search(r"main|district|regional|city|state|edition",str(group),re.I):
                explicit=str(row.get("EditionType",""))+" "+str(row.get("Category",""))
                if not re.search(r"main|district|regional|city|state",explicit,re.I):continue
            kind="main" if re.search(r"\bmain\b",name,re.I) else group_kind
            items[eid]=replace(listing(publisher,kind,name,eid,day_slash,"subscription_check"),section=str(group))
    if publisher == "andhra-jyothy":
        try:
            hierarchy = read_json(site+"Home/GetEditionsHierarchy",ajax=True)
            for group in hierarchy:
                category=str(group.get("org_location","")).strip()
                if NON_NEWSPAPER.search(category):continue
                for row in group.get("editionlocation",[]):
                    name=str(row.get("Editionlocation","")).strip()
                    eid=str(row.get("EditionId",""))
                    if not name or NON_NEWSPAPER.search(name):continue
                    kind="main" if "main" in name.casefold() else "district"
                    if eid.isdecimal() and str(row.get("EditionCount",""))=="1":
                        items.setdefault(eid,replace(listing(publisher,kind,name,eid,day_slash,"subscription_check"),section=category))
                    elif not any(x.name.casefold()==name.casefold() for x in items.values()):
                        # A hierarchy entry with multiple children is not a
                        # single edition. Report unresolved UI scope, don't guess.
                        items["group",category,name]=Edition(publisher,kind,name,site,
                            status="catalog_link_only",section=category,route="click",target_label=name)
        except (OSError,ValueError,TypeError,KeyError):pass
    return list(items.values())


def issue_pages(edition, day):
    if edition.manifest:
        data = read_json(edition.manifest)
        if not isinstance(data, list):
            raise ValueError("Unexpected issue manifest")
        pages = [(int(row["page_number"]), row.get("file")) for row in data]
        expected_prefix = f"/epapers/{day}/"
        if any(url and not urlsplit(url).path.startswith(expected_prefix) for _, url in pages):
            raise ValueError("The PDF paths do not confirm the requested issue date")
        return pages

    content = fetch(edition.source)
    title = IssueHTML(content).meta.get("og:title", "")
    issue_date = date.fromisoformat(day)
    month = ("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec").split()[issue_date.month - 1]
    if not re.search(rf"\b{month} 0?{issue_date.day}, {issue_date.year}\b", title):
        return []

    # Next.js embeds the reader's issue data as JSON strings in the page.
    documents = []
    for match in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', content.decode("utf-8")):
        documents.append(json.loads(match.group(1)))
    pages = PRAJA_PAGE.findall("".join(documents))
    if not pages:
        raise ValueError("No PDF page list found in the public issue reader")
    return [(int(number), url) for number, url in pages]


def issue_row(edition):
    # Only preserve public edition parameters, not profile/session tokens.
    p=urlsplit(edition.source)
    allowed={"eid","id","date","edate","section","edition","view","pgid","s"}
    public_query=urlencode([(k,v) for k,values in parse_qs(p.query).items() if k.casefold() in allowed for v in values])
    source=f"{p.scheme}://{p.hostname}{p.path}"+("?"+public_query if public_query else "")
    return {"publisher": edition.publisher, "kind": edition.kind, "edition": edition.name,
            "source": source,"section":edition.section,"edition_id":edition.edition_id,
            "parent_choices":[{"id":key,"name":name} for key,name in edition.parent_choices],
            "catalog_route":edition.route}


def issue_path(edition, directory):
    name = re.sub(r"[^a-z0-9]+", "-", edition.name.casefold()).strip("-")
    if not name:
        # Some menus label editions entirely in Telugu. Keep compatible ASCII
        # filenames and retain the unmodified edition name in the report.
        stable=edition.edition_id or hashlib.sha256((edition.section+"|"+edition.name).encode("utf-8")).hexdigest()[:12]
        name="edition-"+re.sub(r"[^a-z0-9]+","-",stable.casefold()).strip("-")
    if edition.filename_suffix:
        name += "-"+re.sub(r"[^a-z0-9]+","-",edition.filename_suffix.casefold()).strip("-")
    return directory / edition.publisher / f"{edition.kind}-{name}.pdf"


def existing_pdf(destination, expected_pages):
    return validate_pdf(destination, expected_pages)


@_telemetry_instrument("acquisition.direct_capture")
def save_issue(edition, day, directory, catalog_only):
    row = issue_row(edition)
    if edition.status or catalog_only:
        return row | {"status": edition.status or "catalogued"}
    try:
        pages = sorted(issue_pages(edition, day), key=lambda page: page[0])
        if not pages:
            return row | {"status": "no_issue_for_date"}
        if [number for number, _ in pages] != list(range(1, len(pages) + 1)):
            raise ValueError("Page numbers are incomplete or repeated")
        if any(not url for _, url in pages):
            return row | {"status": "incomplete_pdf", "pages": len(pages)}
        destination = issue_path(edition, directory)
        if existing_pdf(destination, len(pages)):
            return row | {"status": "already_saved", "file": str(destination), "pages": len(pages)}
        writer = PdfWriter()
        seen_pages=set()
        for number, url in pages:
            content = fetch(url, limit=35_000_000)
            if not content.startswith(b"%PDF-"):
                raise ValueError(f"Page {number} did not return a PDF")
            page_hash=hashlib.sha256(content).digest()
            if page_hash in seen_pages:
                raise ValueError(f"Publisher returned repeated content at page {number}")
            seen_pages.add(page_hash)
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted or len(reader.pages) != 1:
                raise ValueError(f"Expected one PDF page for issue page {number}")
            writer.add_page(reader.pages[0])
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(destination, writer.write)
        return row | {"status": "downloaded", "file": str(destination), "pages": len(pages),
                      "acquisition_method": "publisher_page_pdf", "page_count_source": "publisher_page_manifest"}
    except HTTPError as error:
        _telemetry_exception("pipeline.handled_exception", error)
        status = {401: "access_restricted", 403: "access_restricted", 404: "publisher_resource_missing",
                  429: "publisher_rate_limited"}.get(error.code, "error")
        return row | {"status": status, "detail": f"HTTP {error.code}"}
    except Exception as error:
        _telemetry_exception("pipeline.handled_exception", error)
        return row | {"status": "error", "detail": str(error)}


def atomic_write(destination, write):
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
        if destination.suffix.casefold() == ".pdf":
            inspect_pdf(temporary)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@_telemetry_instrument("acquisition.collect")
def collect(publisher, day, directory, args):
    try:
        if publisher=="visalaandhra":
            from visalaandhra import discover_editions
            editions=discover_editions(day,args,Edition)
        elif publisher in PUBLIC_ADAPTERS:
            try:
                editions = prabha_catalog(day) if publisher == "andhra-prabha" else praja_catalog(day,publisher)
            except HTTPError as exc:
                _telemetry_exception("pipeline.handled_exception", exc)
                if exc.code==429:
                    return [{"publisher":publisher,"source":SITES[publisher],"status":"publisher_rate_limited"}]
                editions=[]
            except Exception as _phase1_error:
                _telemetry_exception("pipeline.handled_exception", _phase1_error)
                editions = []
            if not editions:
                from publisher_browser import discover
                editions = discover(publisher,browser_entry(publisher),"te",args,Edition)
        elif publisher in EXISTING_CATALOGS:
            try:
                editions=external_catalog(publisher,day)
            except Exception as _phase1_error:
                _telemetry_exception("pipeline.handled_exception", _phase1_error)
                if publisher=="eenadu":raise
                from publisher_browser import discover
                editions=discover(publisher,browser_entry(publisher),"te",args,Edition)
            if publisher in {"andhra-jyothy","sakshi"}:
                try:
                    from publisher_browser import discover
                    unresolved=[e.name for e in editions if e.status=="catalog_link_only"]
                    ui=discover(publisher,browser_entry(publisher),"te",args,Edition,expand_names=unresolved)
                    known_ids={e.edition_id for e in editions if e.edition_id}
                    known_names={(e.kind,e.name.casefold()) for e in editions if e.status!="catalog_link_only"}
                    additions=[]
                    for e in ui:
                        if e.edition_id and e.edition_id.isdecimal():
                            if e.edition_id in known_ids:continue
                            # Use the established full-page reader URL only for
                            # explicitly discovered edition IDs.
                            direct=listing(publisher,e.kind,e.name,e.edition_id,
                                           date.fromisoformat(day).strftime("%d/%m/%Y"),"subscription_check")
                            e=replace(direct,section=e.section)
                            known_ids.add(e.edition_id)
                        elif (e.kind,e.name.casefold()) in known_names:
                            continue
                        additions.append(e)
                        known_names.add((e.kind,e.name.casefold()))
                    resolved={(e.kind,e.name.casefold()) for e in additions
                              if e.edition_id or e.route in {"link","select"}}
                    editions=[e for e in editions if e.status!="catalog_link_only" or (e.kind,e.name.casefold()) not in resolved]+additions
                except Exception as _phase1_error:
                    _telemetry_exception("pipeline.handled_exception", _phase1_error)
                    pass
        else:
            from publisher_browser import discover
            editions=discover(publisher,browser_entry(publisher),"en" if publisher in ENGLISH else "te",args,Edition)
    except PermissionError as exc:
        _telemetry_exception("pipeline.handled_exception", exc)
        return [{"publisher":publisher,"source":SITES[publisher],"status":getattr(exc,"status","access_restricted"),
                 "detail":"Publisher access must be verified before collection"}]
    except Exception as error:
        _telemetry_exception("pipeline.handled_exception", error)
        if type(error).__name__=="PublisherCatalogError":
            row={"publisher":publisher,"source":browser_entry(publisher),"status":error.status,"detail":str(error)}
            if getattr(error,"evidence",None):row["failure_evidence"]=error.evidence
            if getattr(error,"reader_evidence",None):row["reader_evidence"]=error.reader_evidence
            return [row]
        from collection_diagnostics import error_evidence
        evidence=error_evidence(error)
        return [{"publisher": publisher, "source": SITES[publisher],
                 "status": "catalog_error", "detail": f"{type(error).__name__}: publisher catalogue could not be verified ({evidence['category']})",
                 "failure_evidence":evidence}]
    if not editions:
        return [{"publisher": publisher, "source": SITES[publisher], "status": "no_catalog_results"}]
    editions.sort(key=lambda item: (item.kind != "main", item.name.casefold(),item.section))
    # Resolve filename identity before filtering, so a one-edition pilot
    # and the complete daily collection use the same output paths.
    same=Counter((e.kind,e.name.casefold()) for e in editions)
    editions=[replace(e,filename_suffix=(e.edition_id+"-"+e.parent_id).strip("-") or
                       hashlib.sha256((e.section+"|"+e.source).encode()).hexdigest()[:10])
              if same[e.kind,e.name.casefold()]>1 else e for e in editions]
    if args.edition:
        search = args.edition.casefold()
        editions = [edition for edition in editions if search in edition.name.casefold()]
    if args.kind:
        editions = [edition for edition in editions if edition.kind == args.kind]
    if args.limit_per_publisher:
        editions = editions[:args.limit_per_publisher]
    if not editions:return []
    if args.catalog_only:
        return [issue_row(e)|{"status":e.status or "catalogued"} for e in editions]
    blocked=[issue_row(e)|{"status":e.status} for e in editions if e.status in {"catalog_error","catalog_link_only"}]
    editions=[e for e in editions if e.status not in {"catalog_error","catalog_link_only"}]
    if not editions:return blocked
    if publisher=="visalaandhra":
        try:
            from visalaandhra import capture_editions
            return blocked+capture_editions(editions,day,directory,args,issue_row,issue_path,existing_pdf,atomic_write)
        except Exception as error:
            _telemetry_exception("pipeline.handled_exception", error)
            return blocked+[issue_row(e)|{"status":"error","detail":f"Visalaandhra session: {type(error).__name__}"} for e in editions]
    if publisher == "eenadu":
        if args.date != args.today:
            return blocked+[issue_row(e)|{"status":"guest_capture_today_only"} for e in editions]
        try:
            from eenadu import capture_editions
            return blocked+capture_editions(editions,day,directory,issue_row,issue_path,existing_pdf,atomic_write,args)
        except Exception as error:
            _telemetry_exception("pipeline.handled_exception", error)
            return blocked+[issue_row(e)|{"status":"error","detail":f"Eenadu capture: {type(error).__name__}"} for e in editions]
    if publisher == "sakshi" and args.sakshi_login:
        compatible=[e for e in editions if e.edition_id.isdecimal() and "/Home/FullPage" in e.source]
        other=[issue_row(e)|{"status":"catalog_link_only","detail":"Edition requires browser-based discovery/download"} for e in editions if e not in compatible]
        return blocked+other+(collect_sakshi(compatible,day,directory) if compatible else [])
    if publisher=="sakshi":
        compatible=[e for e in editions if e.edition_id.isdecimal() and "/Home/FullPage" in e.source]
        other=[e for e in editions if e not in compatible]
        if compatible:
            try:
                from sakshi import capture_saved_editions
                blocked+=capture_saved_editions(compatible,day,directory,args,issue_row,issue_path,existing_pdf,atomic_write)
            except Exception as error:
                _telemetry_exception("pipeline.handled_exception", error)
                blocked += [issue_row(e)|{"status":"error","detail":f"Saved-session capture: {type(error).__name__}"} for e in compatible]
        editions=other
        if not editions:return blocked
    if publisher not in PUBLIC_ADAPTERS:
        try:
            from publisher_browser import capture_editions
            return blocked+capture_editions(editions,day,directory,args,browser_entry(publisher),issue_row,issue_path,atomic_write)
        except Exception as error:
            _telemetry_exception("pipeline.handled_exception", error)
            return blocked+[issue_row(e)|{"status":"error","detail":f"Browser session: {type(error).__name__}"} for e in editions]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        direct=list(pool.map(lambda e:save_issue(e,day,directory,False),editions))
    # Every existing public adapter gets the same browser fallback, but not
    # on 429 / subscription denial retries. Actual browser authorization is
    # checked before opening an issue.
    fallback=[(i,e) for i,e in enumerate(editions) if direct[i]["status"] in {
        "error","incomplete_pdf","no_issue_for_date","access_restricted","login_required","human_verification_required","publisher_resource_missing"}]
    if fallback:
        try:
            from publisher_browser import capture_editions
            rows=capture_editions([e for _,e in fallback],day,directory,args,browser_entry(publisher),issue_row,issue_path,atomic_write)
            for (i,_),row in zip(fallback,rows):direct[i]=row
        except Exception as _phase1_error:
            _telemetry_exception("pipeline.handled_exception", _phase1_error)
            pass
    return blocked+direct


RECOVERABLE_AUTH={"login_required","human_verification_required","access_restricted","subscription_required"}


def row_identity(row):
    return (row.get("publisher"),row.get("kind"),row.get("edition"),
            row.get("edition_id"),row.get("section"),row.get("source"))


def merge_auth_retry(previous,retried):
    """Preserve completed editions and diagnostics across one authorized retry."""
    success={"downloaded","captured","already_saved","catalogued"}
    out=list(retried)
    indexes={row_identity(row):i for i,row in enumerate(out)}
    files={row["file"]:i for i,row in enumerate(out) if row.get("file")}
    # A first attempt's successfully acquired file is authoritative; a retry
    # may reasonably report already_saved but must not discard provenance.
    for old in previous:
        key=row_identity(old)
        idx=files.get(old.get("file")) if old.get("file") else indexes.get(key)
        if idx is None:idx=indexes.get(key)
        if old.get("status") not in success:
            if idx is None and (old.get("edition") or not any(r.get("edition") for r in retried)):
                out.append(old)
            continue
        if idx is None:
            out.append(old)
        elif out[idx].get("status") in {"already_saved"} or out[idx].get("status") not in success:
            out[idx]=old
    return out


def collect_with_auth(publisher,day,directory,args):
    results=collect(publisher,day,directory,args)
    gates=[r for r in results if r.get("status") in RECOVERABLE_AUTH]
    if not gates or getattr(args,"sakshi_login",False) or getattr(args,"catalog_only",False):return results
    from publisher_browser import login,interactive_terminal
    if getattr(args,"non_interactive",False) or not interactive_terminal():
        for r in gates:
            r.setdefault("auth_attempt","interactive_login_required")
            r["detail"]=r.get("detail","")+"; run python agent.py --login "+publisher+"; use --headful only if manual browser verification is required"
        return results
    trigger=next((r for r in gates if r["status"]=="login_required"),
                 next((r for r in gates if r["status"]=="human_verification_required"),gates[0]))
    print(f"  {publisher}: {trigger['status']} — checking for authorized sign-in.",flush=True)
    # At most one attempt per publisher, never retry a password in a loop.
    proceed=login(publisher,browser_entry(publisher),args,source=trigger.get("source"),
                  expected_gate=trigger["status"],explicit=False)
    if not proceed:
        for r in gates:r.setdefault("auth_attempt","skipped_or_unconfirmed")
        return results
    print(f"  {publisher}: retrying using the local browser session.",flush=True)
    retried=collect(publisher,day,directory,args)
    for r in retried:
        if r.get("status") in RECOVERABLE_AUTH:
            r["auth_attempt"]="still_restricted_after_one_retry"
    return merge_auth_retry(results,retried)


def collect_sakshi(editions, day, directory):
    try:
        from ad_review import ReviewUnavailable
        from sakshi import SakshiAccessError, capture_editions
    except ImportError:
        detail = "Install the requirements and make sure Python has desktop Tk support for Sakshi ad review."
    else:
        try:
            return capture_editions(editions, day, directory, issue_row, issue_path, existing_pdf, atomic_write)
        except (SakshiAccessError, ReviewUnavailable) as error:
            detail = str(error)
        except Exception:
            detail = "Sakshi capture could not start. Check the connection and run: python -m playwright install chromium"
    print(f"  {detail}", flush=True)
    return [issue_row(edition) | {"status": "error", "detail": detail} for edition in editions]


@_telemetry_instrument("acquisition.run")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    today = datetime.now(IST).date()
    parser.add_argument("--date", type=date.fromisoformat, default=today)
    parser.add_argument("--list-publishers", action="store_true", help="List the configured publications without network requests")
    parser.add_argument("--publisher", action="append", type=canonical_publisher, choices=SITES)
    parser.add_argument("--edition", help="Match part of the edition name")
    parser.add_argument("--kind", choices=("main", "district"))
    sakshi_mode=parser.add_mutually_exclusive_group()
    sakshi_mode.add_argument("--sakshi-login", action="store_true", help="Existing interactive Sakshi sign-in and printed-ad review")
    sakshi_mode.add_argument("--sakshi-saved-capture",action="store_true",help="Use saved authorized Sakshi reader session and retain original pages for downstream ad filtering")
    parser.add_argument("--login",type=canonical_publisher,choices=SITES,help="Prompt locally for publisher sign-in and reuse authenticated browser session")
    parser.add_argument("--non-interactive",action="store_true",help="Never prompt for login credentials or human verification")
    parser.add_argument("--profile-root",type=Path,help="Local private browser-profile directory")
    parser.add_argument("--headful",action="store_true",help="Show browser during new publisher access")
    parser.add_argument("--catalog-only", action="store_true", help="List editions without downloading PDFs")
    parser.add_argument("--diagnostics",action="store_true",help="Include bounded sanitized reader failure evidence in the collection report")
    parser.add_argument("--limit-per-publisher", type=int, help="Limit results per selected publisher")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--output", type=Path, default=Path("downloads"))
    args = parser.parse_args()
    args.today = today
    if args.list_publishers:
        for key, pub in PUBLICATIONS.items():
            print(f"{key:<24} {pub.language:<3} {pub.name}  {pub.reader or pub.site}")
        print(f"Total: {len(PUBLICATIONS)} publishers")
        return 0
    if args.sakshi_login and args.non_interactive:parser.error("--sakshi-login requires an interactive terminal")
    if args.login:
        if args.non_interactive:parser.error("--login requires an interactive terminal")
        from publisher_browser import login
        return 0 if login(args.login,browser_entry(args.login),args) else 1
    if args.limit_per_publisher is not None and args.limit_per_publisher < 1:
        parser.error("--limit-per-publisher must be positive")
    day = args.date.isoformat()
    directory = args.output / day
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    requested = list(dict.fromkeys(args.publisher or (["sakshi"] if args.sakshi_login else SITES)))
    completed = []
    run_at = datetime.now(IST)
    target = directory / f"report-{run_at.strftime('%H%M%S-%f')}.json"

    def save_report(run_complete):
        per_publisher={}
        for pub in requested:
            selected=[r for r in rows if r["publisher"]==pub]
            per_publisher[pub]={"records":len(selected),"statuses":dict(Counter(r["status"] for r in selected)),
                "verified_downloads":sum(r["status"] in {"downloaded","captured","already_saved"} for r in selected),
                "catalog_scope":"publisher-discovered; live completeness requires verification",
                "run_state":"completed" if pub in completed else "pending"}
        report = {"issue_date_ist": day, "run_at_ist": run_at.isoformat(),
                  "catalog_only":args.catalog_only,"summary":dict(Counter(r["status"] for r in rows)),
                  "publishers":per_publisher,"editions":rows,"run_complete":run_complete}
        atomic_write(target, lambda stream: stream.write(json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")))

    for publisher in requested:
        print(f"Checking {publisher} for {day}", flush=True)
        try:
            with _telemetry_span("acquisition.publisher", publisher=publisher):
                results = collect_with_auth(publisher, day, directory, args)
        except KeyboardInterrupt:
            print(f"Collection interrupted. Partial run report: {target}", flush=True)
            save_report(False)
            return 130
        except Exception as exc:
            _telemetry_exception("pipeline.handled_exception", exc)
            results=[{"publisher":publisher,"source":SITES[publisher],"status":"publisher_error",
                      "detail":f"Publisher session stopped ({type(exc).__name__}); continuing remaining publishers"}]
        if not results:
            results=[{"publisher":publisher,"source":SITES[publisher],"status":"no_catalog_results",
                      "detail":"No edition matched the requested filters"}]
        for row in results:
            if not args.catalog_only and row["status"] in {"downloaded","captured","already_saved"}:
                try:
                    write_manifest(row,day,atomic_write)
                except (QualityError,OSError,ValueError,KeyError) as exc:
                    row["status"]="metadata_error"
                    row["detail"]=f"PDF handoff verification/metadata failed ({type(exc).__name__})"
            print(f"  {row.get('edition', ''):<32} {row['status']}", flush=True)
            if row.get("detail"):
                print(f"    {row['detail']}", flush=True)
        for status, count in Counter(row["status"] for row in results).items():
            _telemetry_event("acquisition.editions", "result", publisher=publisher, result=status, count=count)
        rows.extend(results)
        completed.append(publisher)
        save_report(False)
    save_report(True)
    print(f"Report saved to {target}")
    successful={"catalogued","subscription_check","subscription_required"} if args.catalog_only else {"downloaded","captured","already_saved"}
    return int(not rows or any(row["status"] not in successful for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
