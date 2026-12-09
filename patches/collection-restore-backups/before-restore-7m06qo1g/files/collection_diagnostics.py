"""Sanitized reader diagnostics. No page text, credentials, tokens, raw URLs,
screenshots, cookies or browser profile serialization. All evidence optional.
"""
import re
from pathlib import Path
from traceback import extract_tb

SAFE_MODULES={"agent.py","publisher_browser.py","publisher_auth.py","page_capture.py","sakshi.py","eenadu.py","visalaandhra.py","acquisition.py"}
ERROR_KINDS=(
    ("invalid_regex",r"invalid regular expression|invalid regex|invalid escape|invalid flags supplied to regexp"),
    ("strict_locator",r"strict mode violation"),
    ("invalid_selector",r"unexpected token.*selector|invalid selector|not a valid selector|unknown engine"),
    ("navigation_interrupted",r"navigation.*interrupt|execution context was destroyed|frame was detached"),
    ("target_closed",r"target.*closed|browser.*closed"),
    ("timeout",r"timeout|timed out"),
    ("not_visible_or_intercepted",r"not visible|intercepts pointer events|not stable|outside of the viewport"),
    ("download_failed",r"download.*failed|net::ERR_ABORTED"),
)
def error_evidence(exc):
    """Classify from the message, never serialize the message itself."""
    msg=str(exc)
    match=re.search(r"\bnet::(ERR_[A-Z0-9_]{2,60})\b",msg)
    kind=next((label for label,pat in ERROR_KINDS if re.search(pat,msg,re.I|re.S)),"unclassified_exception")
    frames=[{"module":Path(f.filename).name,"function":f.name,"line":f.lineno}
            for f in extract_tb(exc.__traceback__) if Path(f.filename).name in SAFE_MODULES][-8:]
    return {"exception_type":type(exc).__name__,"category":kind,
            "network_code":match.group(1) if match else None,"frames":frames}

SURFACE_COUNTS=r"""() => {
 const out={images:0,canvases:0,svg:0,portrait_surfaces:0,visible_page_sized:0,
    iframe:0,visible_dialog:0,large_image_candidates:[],page_controls:0, dated_issue_links:0, short_issue_links:0, explicitly_numbered_controls:0, page_count_metadata:0, selects:[]};
 const shown=e=>{const s=getComputedStyle(e);return e.getClientRects().length&&s.visibility==='visible'&&Number(s.opacity)>0};
 const limit=x=>Math.max(0,Math.min(50000,Math.round(x||0)));
 for(const e of document.querySelectorAll('img,canvas,svg,iframe,[role=dialog]')){
  if(!shown(e))continue;
  const tag=e.tagName.toLowerCase(),r=e.getBoundingClientRect();
  if(tag==='img')out.images++;
  if(tag==='canvas')out.canvases++;
  if(tag==='svg')out.svg++;
  if(tag==='iframe')out.iframe++;
  if(e.getAttribute('role')==='dialog')out.visible_dialog++;
  if(!['img','canvas','svg'].includes(tag)||r.width<150||r.height<200)continue;
  if(r.height>r.width&&r.height/r.width<3)out.portrait_surfaces++;
  if(r.width>=300&&r.height>=400)out.visible_page_sized++;
  if(out.large_image_candidates.length<15)out.large_image_candidates.push({
       tag,width:limit(r.width),height:limit(r.height),
       source_width:limit(e.naturalWidth||e.width),source_height:limit(e.naturalHeight||e.height),
       clipped_by_scroll_container:(()=>{for(let p=e.parentElement;p&&p!==document.body;p=p.parentElement){
         const st=getComputedStyle(p),b=p.getBoundingClientRect();
         if(/auto|scroll|hidden|clip/.test(st.overflowY)&&(r.top<b.top-2||r.bottom>b.bottom+2))return true;
       }return false;})()});
 }
 for(const e of document.querySelectorAll('button,a,[aria-label],[title],select,input')){
  if(!shown(e))continue;
  const label=[e.getAttribute('aria-label'),e.getAttribute('title'),e.getAttribute('data-original-title'),e.getAttribute('data-bs-original-title')].filter(Boolean).join(' ');
  if(/(?:page|edition|supplement|date|download)/i.test(label))out.page_controls++;
  if(/^(?:page\s+)?\d{1,3}$/i.test((label||e.innerText||'').trim()))out.explicitly_numbered_controls++;
  if(e.tagName==='SELECT'&&out.selects.length<15)out.selects.push({
    option_count:e.options.length, selected_index:e.selectedIndex,
    empty_values:[...e.options].filter(o=>!o.value).length,
    unique_values:new Set([...e.options].map(o=>o.value)).size,
    page_labelled:/page/i.test([e.id,e.name,label].join(' ')),
    numbered_page_options:[...e.options].filter(o=>/^Page\s+\d{1,3}$/i.test(o.text.trim())).length});
  if(e.tagName==='A'&&/^\/r\/\d+\/?$/.test(new URL(e.href,location.href).pathname))out.short_issue_links++;
  if(e.tagName==='A'&&/\/(?:reader\/)?\d+\/[^/]+\/\d{1,2}-\d{1,2}-\d{2,4}(?:\/page\/1\/1)?\/?$/.test(new URL(e.href,location.href).pathname))out.dated_issue_links++;
 }
 out.page_count_metadata=[...document.querySelectorAll("[data-page-count],[data-total-pages]")].filter(shown).length;
 return out;
}"""
def reader_evidence(page,site,edition=None,day=None):
    import publisher_browser as b
    result={"schema":"collection-reader-evidence-v1","frames":[], "same_origin":False}
    # No path/query content sent to the report. Only whether identity checks pass.
    try:
        result["same_origin"]=bool(b.safe_origin(page.url,site))
        result["total_frames"]=len(page.frames)
        if not result["same_origin"]:return result
        gate=b.access_status(page)
        result["access_gate"]=gate or "none_detected"
        if gate:return result
        for scope in b.reader_scopes(page):
            try:result["frames"].append(scope.evaluate(SURFACE_COUNTS))
            except Exception as exc:result["frames"].append({"error":error_evidence(exc)})
        # Explain the exact blocked raster surface. Only numeric/boolean
        # fields and standardized tag categories are returned, no URLs.
        from page_capture import SURFACE_INFO
        checks=[]
        for scope in b.reader_scopes(page):
            images=scope.locator("img,canvas,svg").filter(visible=True)
            for i in range(min(images.count(),100)):
                el=images.nth(i)
                try:
                    rect=el.bounding_box(timeout=1000)
                    if not rect or rect["width"]<300 or rect["height"]<400 or rect["height"]<=rect["width"]:continue
                    info=el.evaluate(SURFACE_INFO,timeout=2000)
                    checks.append({k:info[k] for k in ("w","h","clipped","occluded","blockers","width","height","tag")})
                    if len(checks)>=4:break
                except Exception:continue
            if len(checks)>=4:break
        result["surface_checks"]=checks
        for name,f in (
            ("page_position_votes",lambda:b.page_position(page,diagnostic=True)),
            ("page_position",lambda:b.page_position(page)),
            ("page_number",lambda:b.page_number(page)),
            ("date_present",lambda:b.issue_date_confirmed(page,day) if day else None),
            ("edition_confirmed",lambda:b.edition_confirmed(page,edition) if edition else None),
            ("full_download_control",lambda:b.control(page,b.FULL_DOWNLOAD) is not None),
            ("page_download_control",lambda:b.control(page,b.PAGE_DOWNLOAD) is not None),
            ("next_control",lambda:b.nav_control(page,b.NEXT_PAGE) is not None),
            ("previous_control",lambda:b.nav_control(page,b.PREV_PAGE) is not None),
        ):
            try:result[name]=f()
            except Exception as exc:result[name+"_error"]=error_evidence(exc)
    except Exception as exc:result["diagnostic_error"]=error_evidence(exc)
    return result
