"""Sign into Sakshi's official reader and capture complete Andhra Pradesh editions."""
from datetime import date
from getpass import getpass
import re
import sys
from urllib.parse import parse_qs, urljoin, urlsplit

from playwright.sync_api import TimeoutError as BrowserTimeout
from playwright.sync_api import sync_playwright
from pypdf import PdfWriter

from ad_review import PrintedAdReview, ReviewCancelled
from page_capture import DEVICE_SCALE, TIMEOUT, VIEWPORT, append_full_page, snapshot_info
from acquisition import QualityError

SITE = "https://epaper.sakshi.com"
COOKIE_HEADING = re.compile(r"^This website is using cookies\.?$", re.IGNORECASE)
COOKIE_CONTAINER = (
    "xpath=ancestor::*[not(self::html or self::body)"
    " and .//*[normalize-space(.)='Continue' or @value='Continue']"
    " and .//*[contains(translate(normalize-space(.),"
    " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'cookie policy')]][1]"
)
ISSUE_MENU = "select#ddl_Pages, select#myPageList"
PREVIOUS = (
    "#Prev_Page, #prevPage, #btnPrevPage, .prev-page, .previous-page, "
    "[title='Previous Page' i], [title='Prev Page' i], [aria-label='Previous Page' i], "
    "[data-original-title='Previous Page' i], [data-original-title='Prev Page' i], "
    "[data-bs-original-title='Previous Page' i]"
)
NEXT = (
    "#Next_Page, #nextPage, #btnNextPage, .next-page, "
    "[title='Next Page' i], [aria-label='Next Page' i], "
    "[data-original-title='Next Page' i], [data-bs-original-title='Next Page' i]"
)
AD_STYLE = """
iframe[title*="advertisement" i], iframe[id^="google_ads"], ins.adsbygoogle,
[id^="google_ads_iframe_"], [id^="div-gpt-ad"], iframe[src*="doubleclick.net"] {
    visibility: hidden !important;
}
"""
LOGIN_FORM = "form#loginform"
CONCURRENT_SESSION = "#PromptUserforActiveSession"
MOBILE_PROMPT = "#Normal_login_contactno"
EXPIRED_PASSWORD = "#PromptUserforPwdExpire"

# Choose only a rendered portrait newspaper image for this issue/page.
# Gallery thumbnails and website ads cannot satisfy these conditions.
ISSUE_IMAGE = r"""({datePath, previousSource, editionId}) => {
    const currentUrl = new URL(location.href);
    if (currentUrl.origin !== 'https://epaper.sakshi.com'
        || currentUrl.searchParams.get('eid') !== editionId) {
        return false;
    }
    const pageFolder = /\/5_\d+\//;
    const candidates = Array.from(document.images).filter(image => {
        const box = image.getBoundingClientRect();
        if (!image.complete || image.naturalWidth < 700
            || image.naturalHeight < image.naturalWidth
            || box.width < 300 || box.height < 400
            || getComputedStyle(image).visibility === 'hidden'
            || Number(getComputedStyle(image).opacity) === 0) {
            return false;
        }
        let source;
        try { source = new URL(image.currentSrc || image.src, location.href); }
        catch (_) { return false; }
        return source.protocol === 'https:' && source.pathname.includes(datePath) && pageFolder.test(source.pathname)
            && source.href !== previousSource && !!image.currentSrc;
    });
    // Several readers paint duplicate/interactive layers at the same
    // location. Prefer the actual top image, not the hidden background.
    const exposed = e => {
        const r=e.getBoundingClientRect();
        let score=0;
        for(const x of [.15,.5,.85])for(const y of [.15,.5,.85]){
            const px=r.left+r.width*x,py=r.top+r.height*y;
            if(px>=0&&py>=0&&px<innerWidth&&py<innerHeight){
                const hit=document.elementFromPoint(px,py);
                if(hit===e||e.contains(hit))score++;
            }
        }
        return score;
    };
    candidates.sort((a, b) => exposed(b)-exposed(a) || b.clientWidth*b.clientHeight-a.clientWidth*a.clientHeight);
    return candidates[0] || false;
}"""


class SakshiAccessError(Exception):
    pass


def credentials():
    if not sys.stdin.isatty():
        raise SakshiAccessError("Run Sakshi capture in an interactive terminal to enter your credentials.")
    email = input("Sakshi email or username: ").strip()
    password = getpass("Sakshi password: ")
    if not email or not password:
        raise SakshiAccessError("Sakshi email or username and password are required.")
    return email, password


def login_is_blocked(page):
    return any(page.locator(selector).is_visible() for selector in
               (LOGIN_FORM, CONCURRENT_SESSION, MOBILE_PROMPT, EXPIRED_PASSWORD))


def dismiss_cookie_notice(page):
    for frame in page.frames:
        location = urlsplit(frame.url)
        if (location.scheme, location.netloc) != ("https", "epaper.sakshi.com"):
            continue
        heading = frame.get_by_text(COOKIE_HEADING).filter(visible=True).first
        if not heading.is_visible():
            continue
        banner = heading.locator(COOKIE_CONTAINER)
        button = banner.get_by_text("Continue", exact=True).or_(
            banner.locator("input[value='Continue']")
        ).filter(visible=True).first
        try:
            button.click(timeout=5000)
            heading.wait_for(state="hidden", timeout=5000)
        except BrowserTimeout:
            raise ValueError("Sakshi's cookie banner appeared, but its Continue control did not close it.") from None
        return True
    return False


def sign_in(page, email, password):
    page.goto(f"{SITE}/Login/LoginPage", wait_until="domcontentloaded", timeout=TIMEOUT)
    dismiss_cookie_notice(page)
    form = page.locator(LOGIN_FORM)
    form.wait_for(state="visible", timeout=TIMEOUT)
    action = urlsplit(urljoin(page.url, form.get_attribute("action") or ""))
    origin = urlsplit(page.url)
    if (origin.scheme, origin.netloc) != ("https", "epaper.sakshi.com") or (
            action.scheme, action.netloc, action.path.casefold()
    ) != ("https", "epaper.sakshi.com", "/login/loginpage"):
        raise SakshiAccessError("Sakshi's official sign-in form could not be verified.")
    form.locator("#txtNumber1").fill(email)
    form.locator("#txtPassword").fill(password)
    form.locator("#chkKeepSignIn").uncheck()
    dismiss_cookie_notice(page)
    form.get_by_role("button", name="Log In", exact=True).click(timeout=TIMEOUT)
    if page.locator(CONCURRENT_SESSION).is_visible():
        raise SakshiAccessError("Sakshi reports an active session on another device.")
    if login_is_blocked(page) or urlsplit(page.url).path.casefold().startswith("/login/"):
        raise SakshiAccessError("Sakshi sign-in did not complete. Check your credentials and account in Sakshi.")


def open_edition(page, edition, day):
    page.goto(edition.source, wait_until="domcontentloaded", timeout=TIMEOUT)
    dismiss_cookie_notice(page)
    if login_is_blocked(page):
        raise SakshiAccessError("Sakshi requires sign-in again or additional account verification.")
    issue = date.fromisoformat(day)
    issue_date = issue.strftime("%d/%m/%Y")
    try:
        page.wait_for_function(r"""({id, day}) => {
            const url = new URL(location.href);
            const reader = url.pathname.replace(/\/$/, '').toLowerCase() === '/home/fullpage'
                || url.searchParams.get('view') === '3';
            return url.origin === 'https://epaper.sakshi.com' && reader
                && url.searchParams.get('eid') === id && url.searchParams.get('edate') === day;
        }""", arg={"id": edition.edition_id, "day": issue_date}, timeout=TIMEOUT)
    except BrowserTimeout:
        location = urlsplit(page.url)
        safe_path = location.path if location.hostname == "epaper.sakshi.com" else "(external)"
        raise ValueError(f"Sakshi did not open the requested full-page issue. Reader path: {safe_path}") from None
    return issue.strftime("/%Y/%m/%d/")


def page_id(page):
    value = parse_qs(urlsplit(page.url).query).get("pgid", [""])[0]
    if not value.isascii() or not value.isdecimal() or int(value) == 0:
        return None
    return value


def wait_for_paper(page, edition, date_path, previous_source=None):
    try:
        js = f"(args) => {{const image = ({ISSUE_IMAGE})(args); return image && new URL(location.href).searchParams.get('pgid') ? image : false;}}"
        handle = page.wait_for_function(
            js, arg={"datePath": date_path, "editionId": edition.edition_id, "previousSource": previous_source},
            timeout=TIMEOUT,
        )
    except BrowserTimeout:
        raise ValueError("Sakshi did not load a new full newspaper page after navigation.") from None
    image = handle.as_element()
    if image is None:
        handle.dispose()
        raise ValueError("Sakshi did not render the full newspaper image.")
    return image


def arrow(page, selector):
    return page.locator(selector).filter(visible=True).first


def active(control):
    if not control.is_visible() or not control.is_enabled():
        return False
    return not control.evaluate("""(node) => Boolean(
        node.closest('[disabled], [aria-disabled="true"], .disabled')
        || getComputedStyle(node).pointerEvents === 'none'
    )""")


def move_page(page, control, edition, date_path, image):
    previous_id = page_id(page)
    previous_source = image.evaluate("(image) => image.currentSrc")
    dismiss_cookie_notice(page)
    try:
        control.click(timeout=TIMEOUT)
        page.wait_for_function("""(previous) => {
            const current = new URL(location.href).searchParams.get('pgid');
            return current && current !== previous;
        }""", arg=previous_id, timeout=TIMEOUT)
    except BrowserTimeout:
        raise ValueError(f"Sakshi's page arrow did not advance from page ID {previous_id}.") from None
    next_image = wait_for_paper(page, edition, date_path, previous_source)
    image.dispose()
    return next_image


def publisher_page_ids(page, current):
    # Page IDs are useful as a completeness check when the menu exposes them.
    # Printed page numbers can repeat or skip numbers across supplements.
    menu = page.locator(ISSUE_MENU).first
    values = menu.locator("option").evaluate_all(
        r"(options) => options.filter(o => !o.disabled && /^\d+$/.test(o.value) && o.value !== '0').map(o => o.value)"
    )
    return set(values) if current in values else set()


def verify_capture_identity(page,edition,day,date_path,image,expected_id):
    from publisher_browser import require_access, safe_origin
    require_access(page)
    q=parse_qs(urlsplit(page.url).query)
    if (not safe_origin(page.url,SITE) or page_id(page)!=expected_id or
        q.get("eid")!=[edition.edition_id] or
        q.get("edate")!=[date.fromisoformat(day).strftime("%d/%m/%Y")]):
        raise QualityError("Reader issue or page identity changed during capture")
    # Preserve the adapter's stronger original evidence: a rendered image
    # sourced from the requested day, not just a caller-supplied date query.
    # No inferred image URL or hidden resource is retrieved here.
    source=urlsplit(image.evaluate("(e)=>e.currentSrc"))
    if source.scheme!="https" or date_path not in source.path or not re.search(r"/5_\d+/",source.path):
        raise QualityError("Page image no longer identifies the requested issue")

def recover_visible_page(page,edition,day,date_path,image,expected_id):
    """Normal reader controls and viewport resize only; never alter the DOM.

    A resized viewport does not establish page access. Revalidate the issue,
    ID, visible image and clipping/occlusion on every attempt.
    """
    from publisher_browser import normal_page_view, require_access, dismiss_site_promotions
    require_access(page)
    normal_page_view(page,SITE)
    dismiss_site_promotions(page)
    require_access(page)
    if page_id(page)!=expected_id:raise QualityError("Reader fit changed page ID")
    replacement=wait_for_paper(page,edition,date_path)
    try:
        try:
            snapshot_info(replacement)
        except QualityError as e:
            if "clipped or obscured" not in str(e):raise
            rect=replacement.bounding_box()
            old=page.viewport_size or VIEWPORT
            if not rect:raise
            # Bounded resize, keeping device pixel ratio and original source.
            width=min(2400,max(old["width"],int(rect["width"])+240))
            height=min(3400,max(old["height"],int(rect["height"])+320))
            if width==old["width"] and height==old["height"]:raise
            page.set_viewport_size({"width":width,"height":height})
            page.wait_for_timeout(900)
            replacement.dispose()
            replacement=wait_for_paper(page,edition,date_path)
            require_access(page)
            snapshot_info(replacement)
        verify_capture_identity(page,edition,day,date_path,replacement,expected_id)
    except BaseException:
        replacement.dispose()
        raise
    image.dispose()
    return replacement


def capture_edition(page, edition, day, destination, existing_pdf, write_pdf, review, *, require_catalog=False):
    stage = "opening the full-page reader"
    image = None
    try:
        date_path = open_edition(page, edition, day)
        stage = "waiting for the first newspaper image"
        image = wait_for_paper(page, edition, date_path)
        stage = "identifying the page navigation controls"
        starting_id = page_id(page)
        expected_ids = publisher_page_ids(page, starting_id)
        if require_catalog and not expected_ids:
            raise ValueError("Saved-session capture requires a publisher-confirmed complete page list.")
        backwards = arrow(page, PREVIOUS)
        forwards = arrow(page, NEXT)
        seen = {starting_id}
        if not backwards.is_visible() and not forwards.is_visible() and expected_ids != {starting_id}:
            raise ValueError("Sakshi's previous and next arrows were not found.")
        stage = "navigating to the first page"
        while active(backwards):
            image = move_page(page, backwards, edition, date_path, image)
            current = page_id(page)
            if current in seen:
                raise ValueError("Sakshi repeated a page while locating the first page.")
            seen.add(current)

        if not expected_ids and (not backwards.is_visible() or active(backwards) or not forwards.is_visible()):
            raise ValueError("Cannot verify the first and last page boundaries.")
        if expected_ids and existing_pdf(destination, len(expected_ids)):
            return "already_saved", len(expected_ids), {"page_count_source":"publisher_page_menu"}
        if review is None:
            first_id=page_id(page)
            from publisher_browser import official_issue_download
            original=official_issue_download(page,destination,write_pdf,len(expected_ids) if expected_ids else None)
            if original:
                return original["status"],original["pages"],{k:v for k,v in original.items() if k not in {"status","pages","file"}}
            if page_id(page)!=first_id:
                raise ValueError("Download attempt changed Sakshi reader position")
        writer = PdfWriter()
        seen = set()
        methods=[];seen_visual=set()
        while True:
            current = page_id(page)
            if not current or current in seen:
                raise ValueError("Sakshi repeated or omitted a page identifier.")
            seen.add(current)
            number = len(seen)
            stage = f"capturing or reviewing page {number} (ID {current})"
            dismiss_cookie_notice(page)
            from publisher_browser import native_image_loader, dismiss_site_promotions
            dismiss_site_promotions(page)
            if review is None:
                verify_capture_identity(page,edition,day,date_path,image,current)
                try:
                    snapshot_info(image)
                except QualityError as error:
                    if "clipped or obscured" not in str(error):raise
                    image=recover_visible_page(page,edition,day,date_path,image,current)
            info=append_full_page(writer,image,number,style=AD_STYLE if review else None,
                review=(lambda captured: review(captured, f"Sakshi {edition.name} · Page {number}")) if review else None,
                native_loader=native_image_loader(page,SITE) if review is None else None)
            if review is None:
                verify_capture_identity(page,edition,day,date_path,image,current)
                if page_id(page)!=current:raise QualityError("Reader page changed during capture")
            if info["visual_sha256"] in seen_visual:raise ValueError("Sakshi returned a repeated rendered page")
            seen_visual.add(info["visual_sha256"]);methods.append(info)
            if len(seen)>240:raise ValueError("Page limit exceeded without verified edition end")
            if expected_ids and seen == expected_ids:
                break
            if not active(forwards):
                if expected_ids or not forwards.is_visible() or len(seen) == 1:
                    raise ValueError("Sakshi's next arrow stopped before the edition could be verified.")
                break
            stage = f"advancing from page {number} (ID {current})"
            image = move_page(page, forwards, edition, date_path, image)

        stage = "saving the reviewed PDF"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_pdf(destination, writer.write)
        kinds={x["method"] for x in methods}
        return "captured", len(seen), {"page_acquisition":methods,"page_count_source":"publisher_page_menu" if expected_ids else "verified_first_to_disabled_next",
            "acquisition_method":"printed_ad_review" if review else next(iter(kinds)) if len(kinds)==1 else "mixed"}
    except (ValueError, PermissionError, SakshiAccessError, ReviewCancelled):
        raise
    except Exception as error:
        # Preserve the failing step without exposing account data in a browser error.
        raise ValueError(f"Sakshi failed while {stage} ({type(error).__name__}).") from None
    finally:
        if image is not None:
            image.dispose()


def capture_editions(editions, day, directory, issue_row, issue_path, existing_pdf, write_pdf):
    rows = []
    with PrintedAdReview() as ad_review, sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
        page = context.new_page()
        try:
            sign_in(page, *credentials())
            for edition in editions:
                print(f"  Capturing Sakshi {edition.name}", flush=True)
                row = issue_row(edition)
                try:
                    destination = issue_path(edition, directory / "ad-reviewed")
                    status, count, extra = capture_edition(page, edition, day, destination, existing_pdf, write_pdf, ad_review.review)
                    rows.append(row | {"status": status, "pages": count, "file": str(destination)} | extra)
                except ReviewCancelled:
                    rows.append(row | {"status": "cancelled", "detail": "Printed-ad review was cancelled."})
                    break
                except SakshiAccessError as error:
                    rows.append(row | {"status": "access_restricted", "detail": str(error)})
                except ValueError as error:
                    rows.append(row | {"status": "error", "detail": str(error)})
                except Exception as error:
                    rows.append(row | {"status": "error",
                                       "detail": f"Sakshi could not finish edition processing ({type(error).__name__})."})
        finally:
            browser.close()
    return rows


def capture_saved_editions(editions, day, directory, args, issue_row, issue_path, existing_pdf, write_pdf):
    """Explicitly authorized unattended capture from a saved local browser
    session. Full original pages are retained for downstream ad detection.
    The existing interactive printed-ad review path remains unchanged.
    """
    from publisher_browser import browser_session, access_status
    from collection_diagnostics import error_evidence, reader_evidence
    rows=[]; diagnostic_samples=set()
    with browser_session("sakshi",args,scale=DEVICE_SCALE) as context:
        page=context.new_page()
        for index,edition in enumerate(editions):
            row=issue_row(edition)
            try:
                destination=issue_path(edition,directory)
                page.set_viewport_size(VIEWPORT)
                status,count,extra=capture_edition(page,edition,day,destination,existing_pdf,write_pdf,
                    None,require_catalog=False)
                rows.append(row|{"status":status,"pages":count,"file":str(destination),"ad_review":"downstream"}|extra)
            except SakshiAccessError:
                rows.append(row|{"status":access_status(page) or "login_required","detail":"Publisher sign-in or additional account verification required"})
            except PermissionError as error:
                rows.append(row|{"status":getattr(error,"status",None) or access_status(page) or "access_restricted","detail":"Publisher access must be verified"})
            except ValueError as error:
                gate=access_status(page)
                rows.append(row|{"status":gate or "incomplete_pdf","detail":"Publisher verification required" if gate else str(error)})
            except Exception as error:
                gate=access_status(page)
                evidence=error_evidence(error)
                rows.append(row|{"status":gate or "error","detail":"Publisher verification required" if gate else f"Sakshi capture: {type(error).__name__} ({evidence['category']})","failure_evidence":evidence})
            if getattr(args,"diagnostics",False):
                result=rows[-1];key=(result["status"],result.get("detail",""))
                if result["status"] not in {"downloaded","captured","already_saved"} and key not in diagnostic_samples and len(diagnostic_samples)<3:
                    result["reader_evidence"]=reader_evidence(page,SITE,edition,day)
                    diagnostic_samples.add(key)
            if rows[-1]["status"] in {"login_required","human_verification_required"}:
                gate=rows[-1]["status"]
                rows.extend(issue_row(rest)|{"status":gate,"detail":"Pending publisher sign-in"} for rest in editions[index+1:])
                break
    return rows
