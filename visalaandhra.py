"""Visalaandhra's actual Summit gallery and full-page reader.

Discover only published main/district cards. Collect each selected page's
visible, dated original image from the publisher's observed CDN; never guess
asset names or capture surrounding site UI.
"""
from __future__ import annotations

from datetime import date
from dataclasses import replace
from io import BytesIO
import re
from urllib.parse import urlsplit, urlunsplit, parse_qs

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, EncodedStreamObject, NameObject, NumberObject
from acquisition import (MAX_PAGES, MAX_IMAGE_PIXELS, RASTER_PDF_DPI, QualityError,
                         append_lossless_image, normalized_image, image_metadata)
from page_capture import append_full_page, DEVICE_SCALE, MAX_IMAGE_BYTES
from publisher_browser import (browser_session, access_status, PublisherAccessError,
                               PublisherCatalogError, official_issue_download,
                               retain_partial, dismiss_site_promotions, date_present, safe_origin)

SITE="https://epaper.visalaandhra.com/"
CDN_HOST="vacdn.sitcdn.com"  # Actual visible #imgmain1 source, verified in reader.
TIMEOUT=30_000
CARD="#allOrgData [id^='OrgLocation'] .product-box"
PAGE_MENU="#ddl_Pages"
PAGE_IMAGE="#imgmain1"
# Read the publisher's original caption, not advertising annotations that
# append related-search/shopping text inside the same <p> node. Work on
# a detached clone only; do not alter the live publisher's DOM.
LABEL_JS=r"""(node)=>{
 if(!node)return '';
 const direct=Array.from(node.childNodes).filter(n=>n.nodeType===3)
     .map(n=>n.textContent||'').join('').trim();
 if(direct)return direct.replace(/\s+/g,' ').trim();
 const copy=node.cloneNode(true);
 copy.querySelectorAll('iframe,script,style,svg,i,ins.adsbygoogle,[id^="aswift_"],[class*="google-anno"],[class*="google-ads"],[class*="advertisement" i],[aria-label="Advertisement" i]').forEach(n=>n.remove());
 return (copy.textContent||'').replace(/\s+/g,' ').trim();
}"""
CARDS_JS=r"""() => {
 const labelOf = (""" + LABEL_JS + r""");
 const rows=[];
 for(const group of document.querySelectorAll('#allOrgData [id^="OrgLocation"]')){
   const heading=labelOf(group.previousElementSibling);
   for(const card of group.querySelectorAll('.product-box')){
     const img=card.querySelector('img[edid][eddate]');
     const label=labelOf(card.querySelector('p'));
     if(img&&label)rows.push({heading,label,id:img.getAttribute('edid'),date:img.getAttribute('eddate')});
   }
 }
 return rows;
}"""

PAGE_READY=r"""({eid,d,sid,n,previous,dayPath}) => {
 const u=new URL(location.href);
 const menu=document.querySelector('#ddl_Pages');
 const image=document.querySelector('#imgmain1');
 const src=image?.currentSrc||'';
 if(u.origin!=='https://epaper.visalaandhra.com'||u.searchParams.get('eid')!==eid||
    u.searchParams.get('edate')!==d||u.searchParams.get('pgid')!==sid||
    menu?.value!==sid||!image?.complete||!image.naturalWidth||!image.naturalHeight||
    !src||src===previous||src!==image.src||!image.getClientRects().length||
    getComputedStyle(image).visibility==='hidden')return false;
 const a=new URL(src);
 const m=a.pathname.match(/^\/VA\/(\d{4}\/\d{2}\/\d{2})\/[^/]+\/5_(\d+)\/[^/]+\.(?:jpe?g|png)$/i);
 if(a.protocol!=='https:'||a.hostname!=='vacdn.sitcdn.com'||!m||m[1]!==dayPath||Number(m[2])!==n)return false;
 // Actual district pages can be landscape. The independently checked
 // publisher ID/date, menu page ID and CDN asset still must all match.
 const ratio=image.naturalHeight/image.naturalWidth;
 if(image.naturalWidth<600||image.naturalHeight<700||ratio<0.5||ratio>=2.6)return false;
 return {source:src,width:image.naturalWidth,height:image.naturalHeight};
}"""


def require_access(page):
    status=access_status(page)
    if status:raise PublisherAccessError(status)


def clean(value):
    return " ".join(str(value or "").split())


def catalog_rows(rows,day,edition_factory):
    expected=date.fromisoformat(day).strftime("%d/%m/%Y")
    result={}
    for row in rows:
        heading=clean(row.get("heading")).upper()
        kind={"MAIN EDITIONS":"main","DISTRICT EDITIONS":"district"}.get(heading)
        label=clean(row.get("label"));eid=clean(row.get("id"))
        if not kind or not label or not eid.isascii() or not eid.isdecimal():
            continue
        if re.search(r"magazine|urdu|hindi|panchangam|calendar",label,re.I):continue
        status="" if row.get("date")==expected else "no_issue_for_date"
        key=(kind,eid)
        old=result.get(key)
        if old is None or old.status and not status:
            result[key]=edition_factory(publisher="visalaandhra",kind=kind,name=label,source=SITE,
                status=status,edition_id=eid,section=heading,route="visala_card",target_label=label)
    return list(result.values())


def wait_catalog(page):
    page.goto(SITE,wait_until="domcontentloaded",timeout=TIMEOUT)
    try:
        page.locator(CARD+" img[edid][eddate]").first.wait_for(state="attached",timeout=TIMEOUT)
        # Wait for actual grouped publisher cards, not just the page shell.
        page.wait_for_function("""()=>Array.from(document.querySelectorAll('#allOrgData [id^=OrgLocation]'))
            .some(g=>/MAIN EDITIONS|DISTRICT EDITIONS/i.test(g.previousElementSibling?.innerText||'')&&g.querySelector('.product-box img[edid][eddate]'))""",timeout=TIMEOUT)
    except Exception:
        require_access(page)
        raise PublisherCatalogError("catalog_error","Visalaandhra's dated edition cards were not loaded") from None
    if not safe_origin(page.url,SITE):
        raise PublisherAccessError("access_restricted")
    rows=page.evaluate(CARDS_JS)
    for _ in range(5):
        page.wait_for_timeout(500)
        new=page.evaluate(CARDS_JS)
        if new==rows and new:break
        rows=new
    return rows


def discover_editions(day,args,edition_factory):
    with browser_session("visalaandhra",args) as context:
        page=context.new_page()
        try:
            rows=catalog_rows(wait_catalog(page),day,edition_factory)
            if not rows:
                require_access(page)
                raise PublisherCatalogError("catalog_error","No actual main or district cards found")
            return rows
        finally:page.close()


def page_inventory(page):
    menu=page.locator(PAGE_MENU).filter(visible=True)
    if menu.count()!=1:
        raise QualityError("Missing publisher page selector")
    rows=menu.first.locator("option").evaluate_all(
        "(opts)=>opts.filter(o=>!o.disabled&&o.value).map(o=>({label:o.text.trim(),id:o.value}))")
    ids=[]
    for n,row in enumerate(rows,1):
        m=re.fullmatch(r"\s*(\d+)\s*:?\s*Page\s*",row["label"],re.I)
        if not m or int(m.group(1))!=n or not str(row["id"]).isascii() or not str(row["id"]).isdecimal():
            raise QualityError("Publisher page numbers are not a complete ordered list")
        ids.append(str(row["id"]))
    if not 1<=len(ids)<=MAX_PAGES or len(set(ids))!=len(ids):
        raise QualityError("Missing or repeated publisher page identifiers")
    return menu.first,ids


def dismiss_cookie(page):
    cookie=page.locator("#gdprContinue").filter(visible=True)
    if cookie.count()==1:
        cookie.first.click(timeout=5000)


def open_issue(page,edition,day):
    if edition.status=="no_issue_for_date":
        return False
    selected=date.fromisoformat(day).strftime("%d/%m/%Y")
    if not edition.edition_id.isascii() or not edition.edition_id.isdecimal():
        raise QualityError("Invalid published edition ID")
    rows=wait_catalog(page)
    # Names are display labels, not identifiers. A related-search ad may
    # change them between catalogue and capture; use the publisher's actual
    # edition ID, day and group to select the unique card.
    actual=[r for r in rows if clean(r.get("heading")).upper()==edition.section and
        r.get("id")==edition.edition_id and r.get("date")==selected]
    if len(actual)!=1:
        return False
    image=page.locator(f'img[edid="{edition.edition_id}"][eddate="{selected}"]')
    card=page.locator(CARD).filter(has=image).filter(visible=True)
    if card.count()!=1:
        raise QualityError("Edition card is ambiguous or unavailable")
    card.first.click(timeout=TIMEOUT)
    try:
        page.locator(PAGE_MENU).wait_for(state="visible",timeout=TIMEOUT)
        page.wait_for_function("""()=>Array.from(document.querySelector('#ddl_Pages')?.options||[]).some(o=>!o.disabled&&o.value)""",timeout=TIMEOUT)
    except Exception:
        require_access(page)
        raise QualityError("Edition reader did not expose its page selector") from None
    dismiss_cookie(page)
    require_access(page)
    return True


def validate_asset(source,day,n):
    p=urlsplit(source)
    d=date.fromisoformat(day).strftime("%Y/%m/%d")
    m=re.fullmatch(r"/VA/(\d{4}/\d{2}/\d{2})/[^/]+/5_(\d+)/[^/]+\.(?:jpe?g|png)",p.path,re.I)
    return bool(p.scheme=="https" and p.hostname==CDN_HOST and p.port in (None,443)
        and not p.username and not p.password and not p.query and not p.fragment
        and m and m.group(1)==d and int(m.group(2))==n)


def reader_identity(page,edition,day):
    """Match the actual edition ID and date, then read its canonical label."""
    if not safe_origin(page.url,SITE):
        raise QualityError("Reader origin differs from the publisher")
    q=parse_qs(urlsplit(page.url).query)
    expected=date.fromisoformat(day).strftime("%d/%m/%Y")
    if q.get("eid")!=[edition.edition_id] or q.get("edate")!=[expected]:
        raise QualityError("Reader edition ID/date does not match the selected card")
    label=clean(page.locator("#liEdition").evaluate(LABEL_JS))
    date_label=page.locator("#calendar_date").inner_text(timeout=5000)
    if not label or not date_present(date_label,day):
        raise QualityError("Reader publication date or edition label could not be verified")
    return label


def wait_page(page,edition,day,page_id,n,previous=None):
    require_access(page)
    d=date.fromisoformat(day)
    args={"eid":edition.edition_id,"d":d.strftime("%d/%m/%Y"),"sid":page_id,"n":n,
          "previous":previous or "","dayPath":d.strftime("%Y/%m/%d")}
    try:data=page.wait_for_function(PAGE_READY,arg=args,timeout=TIMEOUT).json_value()
    except Exception:
        require_access(page)
        raise QualityError(f"Page {n} did not render a verified dated image") from None
    require_access(page)
    if not validate_asset(data["source"],day,n):
        raise QualityError("Reader image source does not match the edition date/page")
    # PAGE_READY already verifies the actual edition, date, page ID and
    # image date/page number. Display-label advertisements must not undo
    # this authoritative identity check.
    reader_identity(page,edition,day)
    if int(data["width"])*int(data["height"])>MAX_IMAGE_PIXELS:
        raise QualityError("Source raster exceeds quality limit")
    return data


def fetch_native(page,source,day,n):
    # Only the exact actual visible, loaded original reader image; no
    # thumbnail URL transformations, guessed paths or private endpoints.
    if not validate_asset(source,day,n):
        raise QualityError("Unverified reader image source")
    require_access(page)
    try:
        p=urlsplit(page.url)
        referer=urlunsplit((p.scheme,p.netloc,p.path,"",""))
        response=page.request.get(source,timeout=TIMEOUT,max_redirects=0,
            headers={"Referer":referer})
        if response.status in (401,403):raise PublisherAccessError("access_restricted")
        if response.status==429:raise RuntimeError("Publisher rate limited")
        if response.status!=200:return None
        size=response.headers.get("content-length","")
        if size.isdecimal() and int(size)>MAX_IMAGE_BYTES:return None
        if not response.headers.get("content-type","").lower().startswith("image/"):return None
        data=response.body()
        return data if len(data)<=MAX_IMAGE_BYTES else None
    except (PermissionError,RuntimeError):raise
    except Exception:return None


def append_native(writer,data,state):
    # Reuse original JPEG compressed bytes, avoiding both re-encoding and
    # storage expansion. Native pixel dimensions are preserved in PDF.
    with Image.open(BytesIO(data)) as opened:
        if opened.size!=(int(state["width"]),int(state["height"])):
            raise QualityError("Original image differs from the reader raster")
        im=normalized_image(opened);info=image_metadata(im,allow_landscape=True)
        if opened.format!="JPEG" or opened.mode not in {"RGB","L"} or opened.getexif().get(274,1)!=1:
            return append_lossless_image(writer,im,allow_landscape=True)|{"method":"original_page_image"}
        w,h=opened.size;pw,ph=w*72/RASTER_PDF_DPI,h*72/RASTER_PDF_DPI
        x=EncodedStreamObject();x._data=data
        x.update({NameObject("/Type"):NameObject("/XObject"),NameObject("/Subtype"):NameObject("/Image"),
                  NameObject("/Width"):NumberObject(w),NameObject("/Height"):NumberObject(h),
                  NameObject("/ColorSpace"):NameObject("/DeviceGray" if opened.mode=="L" else "/DeviceRGB"),
                  NameObject("/BitsPerComponent"):NumberObject(8),NameObject("/Filter"):NameObject("/DCTDecode")})
        p=writer.add_blank_page(width=pw,height=ph)
        p[NameObject("/Resources")]=DictionaryObject({NameObject("/XObject"):DictionaryObject({NameObject("/Im0"):writer._add_object(x)})})
        stream=DecodedStreamObject();stream.set_data(f"q {pw:.8f} 0 0 {ph:.8f} 0 0 cm /Im0 Do Q\n".encode("ascii"))
        p[NameObject("/Contents")]=writer._add_object(stream)
        return info|{"method":"original_page_image","encoding":"original_jpeg"}


def capture_issue(page,edition,day,directory,issue_path,existing_pdf,atomic_write):
    writer=PdfWriter();methods=[];expected=None;destination=issue_path(edition,directory)
    canonical=edition.name
    try:
        if not open_issue(page,edition,day):
            return {"status":"no_issue_for_date","detail":"Requested date not published in the edition gallery"}
        page.wait_for_function("""()=>Boolean(document.querySelector('#liEdition')?.innerText.trim()&&
             document.querySelector('#calendar_date')?.innerText.trim())""",timeout=TIMEOUT)
        canonical=reader_identity(page,edition,day)
        # Canonical filename and report metadata come from the independently
        # verified reader, not a potentially ad-annotated gallery caption.
        edition=replace(edition,name=canonical)
        destination=issue_path(edition,directory)
        menu,ids=page_inventory(page);expected=len(ids)
        if existing_pdf(destination,expected):
            return {"status":"already_saved","file":str(destination),"pages":expected,
                    "edition":canonical,"page_count_source":"publisher_page_menu"}
        # Prefer an actual full-PDF download if the publisher adds one.
        original=official_issue_download(page,destination,atomic_write,expected)
        if original:return original|{"edition":canonical}
        current=menu.input_value()
        previous=None;seen=set()
        for n,pid in enumerate(ids,1):
            if current!=pid:
                menu.select_option(pid,timeout=TIMEOUT)
            state=wait_page(page,edition,day,pid,n,previous)
            source=state["source"]
            if source in seen:
                raise QualityError("Publisher repeated an earlier page image")
            # Use the publisher's original visible image. If that fetch
            # cannot provide valid bytes, retain only a verified surface
            # screenshot, not the whole page or site advertisements.
            data=fetch_native(page,source,day,n)
            if data:
                try:info=append_native(writer,data,state)
                except (OSError,ValueError):
                    data=None
            if not data:
                dismiss_site_promotions(page)
                info=append_full_page(writer,page.locator(PAGE_IMAGE),n,allow_landscape=True)
            require_access(page)
            info.update({"page":n,"source_url":source,"source_width_px":state["width"],"source_height_px":state["height"]})
            methods.append(info);seen.add(source);previous=source;current=pid
        if len(writer.pages)!=expected:raise QualityError("Incomplete PDF")
        destination.parent.mkdir(parents=True,exist_ok=True)
        atomic_write(destination,writer.write)
        kinds={m["method"] for m in methods}
        return {"status":"downloaded" if kinds=={"original_page_image"} else "captured",
                "file":str(destination),"pages":expected,"edition":canonical,"acquisition_method":next(iter(kinds)) if len(kinds)==1 else "mixed",
                "page_count_source":"publisher_page_menu","page_acquisition":methods}
    except PermissionError as exc:
        result={"status":getattr(exc,"status","access_restricted"),"detail":"Publisher access requires verification"}
    except RuntimeError as exc:
        result={"status":"publisher_rate_limited" if str(exc)=="Publisher rate limited" else "error",
                "detail":"Publisher resource unavailable or browser failure"}
    except Exception as exc:
        result={"status":"incomplete_pdf" if methods else "page_capture_unverified",
                "detail":str(exc) if isinstance(exc,QualityError) else f"Visalaandhra reader: {type(exc).__name__}"}
    result.update({"captured_pages":len(methods),"expected_pages":expected,"edition":canonical})
    try:
        partial=retain_partial(writer,destination,day,atomic_write)
        if partial:result["partial_file"]=partial
    except Exception:pass
    return result


def capture_editions(editions,day,directory,args,issue_row,issue_path,existing_pdf,atomic_write):
    results=[]
    if not editions:return results
    with browser_session("visalaandhra",args,scale=DEVICE_SCALE) as context:
        for i,e in enumerate(editions):
            if e.status=="no_issue_for_date":
                results.append(issue_row(e)|{"status":"no_issue_for_date"})
                continue
            page=context.new_page()
            try:
                results.append(issue_row(e)|capture_issue(page,e,day,directory,issue_path,existing_pdf,atomic_write))
            finally:page.close()
            if results[-1]["status"] in {"login_required","human_verification_required"}:
                gate=results[-1]["status"]
                results.extend(issue_row(r)|{"status":gate,"detail":"Pending publisher sign-in"} for r in editions[i+1:])
                break
    return results
