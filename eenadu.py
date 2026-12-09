"""Capture authorized Eenadu editions from their actual layered page reader."""
from datetime import date
from io import BytesIO
from urllib.parse import urlsplit, urlunsplit
import re

from PIL import Image
from pypdf import PdfWriter
from acquisition import MAX_PAGES, MAX_IMAGE_PIXELS, QualityError, append_lossless_image
from page_capture import DEVICE_SCALE, TIMEOUT, MAX_IMAGE_BYTES, append_full_page
from publisher_browser import (official_issue_download, browser_session, dismiss_site_promotions,
                               access_status, PublisherAccessError, retain_partial)

PAGE_MENU = "#myPageList"
PAGE_IMAGE = "#ImageContainer #imgmain1"
SKIP_REGISTRATION = re.compile(r"^Skip registration$", re.IGNORECASE)

# Match the selected page, browser URL and loaded newspaper image together.
# The URL and dropdown can update before the browser finishes decoding the image.
CDN_HOST="d66zsp32hue2v.cloudfront.net"  # Observed Eenadu reader image host.
PAGE_READY = r"""({editionId, issueDate, imageDate, pageId, previousImage}) => {
    const u=new URL(location.href), query=u.searchParams;
    const menu=document.querySelector('#myPageList');
    const image=document.querySelector('#ImageContainer #imgmain1');
    const overlay=document.querySelector('#ImageContainer #imgmain2');
    const expectedPage=pageId||menu?.value;
    const imageSource=image?.currentSrc||'';
    const overlayVisible=!!(overlay?.getClientRects().length&&getComputedStyle(overlay).visibility!=='hidden');
    if(u.origin!=='https://epaper.eenadu.net'||query.get('eid')!==editionId||
       query.get('date')!==issueDate||!expectedPage||menu?.value!==expectedPage||
       query.get('pid')!==expectedPage||!image?.complete||!image.naturalWidth||!image.naturalHeight||
       !imageSource.includes(imageDate)||imageSource===previousImage||imageSource!==image.src||
       !image.getClientRects().length||getComputedStyle(image).visibility!=='visible')return false;
    const baseStyle=getComputedStyle(image), baseRect=image.getBoundingClientRect();
    const layers=[{source:imageSource,width:image.naturalWidth,height:image.naturalHeight}];
    const normal=(s)=>s.opacity==='1'&&s.mixBlendMode==='normal'&&s.transform==='none'&&
        s.filter==='none'&&s.clipPath==='none';
    let compositionOK=normal(baseStyle);
    if(overlayVisible){
        const source=overlay.currentSrc||'', r=overlay.getBoundingClientRect(), os=getComputedStyle(overlay);
        if(!overlay.complete||!overlay.naturalWidth||!overlay.naturalHeight||source!==overlay.src||
           source.replace(/\.[^./]+$/,'')!==imageSource.replace(/\.[^./]+$/,''))return false;
        if(overlay.naturalWidth!==image.naturalWidth||overlay.naturalHeight!==image.naturalHeight)return false;
        // Actual layout: base then overlay inside #ImageContainer, matching
        // dimensions, normal source-over alpha compositing and no filters.
        compositionOK=compositionOK&&normal(os)&&overlay.parentElement===image.parentElement&&
          image.nextElementSibling===overlay&&
          baseStyle.zIndex===os.zIndex&&
          Math.abs(r.left-baseRect.left)<2&&Math.abs(r.top-baseRect.top)<2&&
          Math.abs(r.width-baseRect.width)<2&&Math.abs(r.height-baseRect.height)<2;
        layers.push({source,width:overlay.naturalWidth,height:overlay.naturalHeight});
    }
    return {layers,compositionOK,pageId:expectedPage};
}"""


def require_access(page):
    gate=access_status(page)
    if gate:raise PublisherAccessError(gate)


def valid_asset(source,day):
    p=urlsplit(source)
    dated=date.fromisoformat(day).strftime("%Y/%m/%d")
    # Use an actual selected/loaded image URL only, never derive a private
    # image name from a thumbnail or guess a CloudFront path.
    match=re.fullmatch(r"/Eenadu/(\d{4}/\d{2}/\d{2})/[^/]+/5_\d+/[^/]+\.(?:jpe?g|png|webp)",p.path,re.I)
    return bool(p.scheme=="https" and p.hostname==CDN_HOST and p.port in (None,443)
        and not p.username and not p.password and not p.query and not p.fragment
        and match and match.group(1)==dated)


def fetch_layer(page,source,day):
    if not valid_asset(source,day):
        return None
    require_access(page)
    try:
        p=urlsplit(page.url)
        response=page.request.get(source,timeout=TIMEOUT,max_redirects=0,
          headers={"Referer":urlunsplit((p.scheme,p.netloc,p.path,"",""))})
        if response.status in (401,403):
            raise PublisherAccessError("access_restricted")
        if response.status==429:raise RuntimeError("Publisher rate limited")
        if response.status!=200:return None
        size=response.headers.get("content-length","")
        if size.isdecimal() and int(size)>MAX_IMAGE_BYTES:return None
        if not response.headers.get("content-type","").casefold().startswith("image/"):return None
        data=response.body()
        return data if len(data)<=MAX_IMAGE_BYTES else None
    except (PermissionError,RuntimeError):raise
    except Exception:return None


def compose_original_layers(payloads,layers):
    """Flatten the exact original base and overlay, without resampling."""
    if len(payloads)!=len(layers) or len(layers) not in (1,2):
        raise QualityError("Incomplete newspaper image layers")
    images=[]
    for data,layer in zip(payloads,layers):
        with Image.open(BytesIO(data)) as im:
            expected=(int(layer["width"]),int(layer["height"]))
            if im.size!=expected or im.width*im.height>MAX_IMAGE_PIXELS:
                raise QualityError("Original image layer differs from reader dimensions")
            if im.getexif().get(274,1)!=1:
                raise QualityError("Unexpected native image orientation")
            im.load()
            images.append(im.convert("RGBA"))
    if len(images)==2:
        if images[0].size!=images[1].size:
            raise QualityError("Base and overlay dimensions differ")
        composed=Image.alpha_composite(images[0],images[1])
    else:composed=images[0]
    bg=Image.new("RGBA",composed.size,"white")
    return Image.alpha_composite(bg,composed).convert("RGB")


def capture_page_layers(page,writer,state,day,page_no):
    layers=state["layers"]
    if state["compositionOK"] and len(layers) in (1,2) and all(valid_asset(x["source"],day) for x in layers):
        if len(layers)==2:
            if urlsplit(layers[0]["source"]).path.rsplit(".",1)[0]!=urlsplit(layers[1]["source"]).path.rsplit(".",1)[0]:
                raise QualityError("Base and overlay refer to different newspaper pages")
        payloads=[fetch_layer(page,x["source"],day) for x in layers]
        if all(payloads):
            try:
                im=compose_original_layers(payloads,layers)
                info=append_lossless_image(writer,im)
                return info|{"method":"original_page_composite" if len(layers)==2 else "original_page_image",
                    "layer_count":len(layers),"source_width_px":im.width,"source_height_px":im.height,
                    "source_urls":[x["source"] for x in layers]}
            except (OSError,ValueError):
                pass
    # A missing/unreadable asset is not permission to bypass a restriction.
    # Only the known, verified visible newspaper surface is a fallback.
    require_access(page)
    dismiss_site_promotions(page)
    return append_full_page(writer,page.locator(PAGE_IMAGE),page_no)


def open_issue(page, edition, day):
    issue = date.fromisoformat(day)
    issue_date = issue.strftime("%d/%m/%Y")
    # A district can be offered under several parent state menus. Capture it
    # once by exact edition ID and try alternate observed parent paths only
    # if the first does not expose the requested dated card.
    parents=edition.parent_choices or ((edition.parent_id or edition.edition_id,edition.parent_name),)
    opened=False
    for parent_id,_name in parents:
        if not parent_id.isascii() or not parent_id.isdecimal():continue
        try:
            page.goto(edition.source,wait_until="domcontentloaded",timeout=TIMEOUT)
            main=page.locator("#ep_ed_list > li").filter(has=page.locator(f'.ep_ed_img[eid="{parent_id}"]'))
            main.locator(".ep_ed_img").first.wait_for(state="visible",timeout=10_000)
            if edition.kind=="district":
                main.locator(".show_more").click(timeout=10_000)
                card=page.locator(f'#ep_ed_pg_bx .ep_ed_img[eid="{edition.edition_id}"]')
            else:
                card=main.locator(f'.ep_ed_img[eid="{edition.edition_id}"]')
            card.wait_for(state="visible",timeout=10_000)
            if card.get_attribute("edate")!=issue_date:continue
            card.click(timeout=TIMEOUT)
            opened=True
            break
        except Exception:
            continue
    if not opened:raise ValueError("Eenadu did not expose the requested edition/date through any discovered parent menu")

    skip = page.get_by_text(SKIP_REGISTRATION)
    menu = page.locator(PAGE_MENU)
    skip.or_(menu).filter(visible=True).first.wait_for(state="visible", timeout=TIMEOUT)
    if skip.is_visible():
        skip.click(timeout=TIMEOUT)
    menu.wait_for(state="visible", timeout=TIMEOUT)
    return {
        "editionId": edition.edition_id,
        "issueDate": issue_date,
        "imageDate": issue.strftime("/%Y/%m/%d/"),
        "pageId": None,
        "previousImage": None,
    }


def wait_for_image(page, state):
    return page.wait_for_function(PAGE_READY, arg=state, timeout=TIMEOUT).json_value()


class EenaduCaptureFailure(QualityError):
    def __init__(self,detail,expected,captured,partial=None):
        super().__init__(detail)
        self.expected=expected
        self.captured=captured
        self.partial=partial


def capture_edition(page,edition,day,destination,existing_pdf,write_pdf):
    if not edition.edition_id.isascii() or not edition.edition_id.isdecimal():
        raise QualityError("Eenadu supplied an invalid edition ID")
    state=open_issue(page,edition,day)
    ready=wait_for_image(page,state)
    menu=page.locator(PAGE_MENU)
    options=menu.locator("option").evaluate_all(
        "(options)=>options.filter(o=>!o.disabled&&o.value).map(o=>o.value)")
    if not 1<=len(options)<=MAX_PAGES or len(set(options))!=len(options):
        raise QualityError("Eenadu returned a missing or duplicate page list")
    if existing_pdf(destination,len(options)):
        return "already_saved",len(options),{"page_count_source":"publisher_page_menu"}
    original=official_issue_download(page,destination,write_pdf,len(options))
    if original:
        return original["status"],original["pages"],{k:v for k,v in original.items() if k not in {"status","pages","file"}}
    ready=wait_for_image(page,state)
    writer=PdfWriter();methods=[];seen=set();seen_sources=set()
    selected=menu.input_value()
    try:
        for n,page_id in enumerate(options,1):
            require_access(page)
            if selected!=page_id:
                menu.select_option(page_id,timeout=TIMEOUT)
                state.update(pageId=page_id,previousImage=ready["layers"][0]["source"])
                ready=wait_for_image(page,state)
                selected=page_id
            if ready["pageId"]!=page_id:raise QualityError("Selected page identifier changed")
            base=ready["layers"][0]["source"]
            if base in seen_sources:raise QualityError("Reader repeated a page image")
            try:
                info=capture_page_layers(page,writer,ready,day,n)
            except QualityError as exc:
                raise QualityError(f"Page {n} (ID {page_id}): {exc}") from None
            if info["visual_sha256"] in seen:
                raise QualityError(f"Page {n}: repeated rendered newspaper page")
            seen.add(info["visual_sha256"]);seen_sources.add(base)
            info.update({"page":n,"publisher_page_id":page_id})
            methods.append(info)
            print(f"    Page {n}/{len(options)}: {info['method']}",flush=True)
        if len(writer.pages)!=len(options):raise QualityError("Incomplete issue PDF")
        require_access(page)
        destination.parent.mkdir(parents=True,exist_ok=True)
        write_pdf(destination,writer.write)
    except (PermissionError,RuntimeError):
        # Preserve the publisher's actual access/rate-limit status.
        try:retain_partial(writer,destination,day,write_pdf)
        except Exception:pass
        raise
    except Exception as exc:
        partial=None
        try:partial=retain_partial(writer,destination,day,write_pdf)
        except Exception:pass
        detail=str(exc) if isinstance(exc,QualityError) else f"Reader operation failed ({type(exc).__name__}) at page {len(methods)+1}"
        raise EenaduCaptureFailure(detail,len(options),len(methods),partial) from None
    kinds={x["method"] for x in methods}
    status="downloaded" if "screenshot" not in kinds else "captured"
    return status,len(options),{"page_acquisition":methods,"page_count_source":"publisher_page_menu",
       "acquisition_method":next(iter(kinds)) if len(kinds)==1 else "mixed"}



def capture_editions(editions, day, directory, issue_row, issue_path, existing_pdf, write_pdf, args=None):
    rows=[]
    with browser_session("eenadu",args,scale=DEVICE_SCALE) as context:
        for index,edition in enumerate(editions):
            print(f"  Capturing Eenadu {edition.name}", flush=True)
            row=issue_row(edition)
            page=context.new_page()
            try:
                destination=issue_path(edition,directory)
                status,count,extra=capture_edition(page,edition,day,destination,existing_pdf,write_pdf)
                rows.append(row|{"status":status,"pages":count,"file":str(destination)}|extra)
            except PermissionError as error:
                rows.append(row|{"status":getattr(error,"status",None) or access_status(page) or "access_restricted","detail":"Publisher access must be verified"})
            except EenaduCaptureFailure as error:
                failure={"status":"incomplete_pdf" if error.captured else "page_capture_unverified","detail":str(error),
                         "captured_pages":error.captured,"expected_pages":error.expected}
                if error.partial:failure["partial_file"]=error.partial
                rows.append(row|failure)
            except QualityError as error:
                rows.append(row|{"status":"page_capture_unverified","detail":str(error)})
            except RuntimeError as error:
                rows.append(row|{"status":"publisher_rate_limited" if str(error)=="Publisher rate limited" else "error","detail":"Publisher request could not complete"})
            except Exception as error:
                gate=access_status(page)
                rows.append(row|{"status":gate or "error","detail":"Publisher sign-in or verification required" if gate else f"Eenadu capture: {type(error).__name__}"})
            finally:
                page.close()
            if rows[-1]["status"] in {"login_required","human_verification_required"}:
                rows.extend(issue_row(rest)|{"status":rows[-1]["status"],"detail":"Pending publisher sign-in"} for rest in editions[index+1:])
                break
    return rows
