"""Lossless capture of a verified single newspaper surface, not the whole site."""
from __future__ import annotations

from io import BytesIO
from urllib.parse import urlsplit

from PIL import Image
from acquisition import append_lossless_image, image_metadata, normalized_image, QualityError

VIEWPORT = {"width": 1600, "height": 1700}
DEVICE_SCALE = 2
TIMEOUT = 25_000
MAX_IMAGE_BYTES = 40_000_000

# A surface must be a single actual image/canvas/SVG page. Generic discovery
# is conservative and excludes thumbnail, gallery, ad and navigation regions.
SURFACES = r"""() => {
 const norm = s => String(s || '').toLowerCase();
 const desc = e => norm([e.id, typeof e.className === 'string' ? e.className : '',
   e.getAttribute('role'),e.getAttribute('aria-label'),e.getAttribute('title')].join(' '));
 const ban = /(?:^|[\s_-])(?:ad|ads|advert|advertisement|advertising|banner|promo|promotion|thumbnail|thumbnails|thumb|gallery|logo|icon|toolbar|sidebar|menu|carousel|preview)(?:[\s_-]|$)/;
 const reader = /newspaper|epaper|e-paper|page[-_ ]?(?:image|canvas|view|container)|paper[-_ ]?(?:image|view)|pdf[-_ ]?viewer|reader|imagecontainer|imgmain|fullpage|full-page|paperpage|pageimage/;
 const out = [];
 for (const e of document.querySelectorAll('img,canvas,svg')) {
   const r=e.getBoundingClientRect(), s=getComputedStyle(e);
   if (!e.getClientRects().length || s.visibility!=='visible' || Number(s.opacity)<0.99 ||
       r.width<300 || r.height<400 || r.height/r.width<=1.0 || r.height/r.width>=2.6) continue;
   let hint=false,bad=false;
   for(let n=e,j=0;n&&j<9;n=n.parentElement,j++){
     const d=desc(n); if(ban.test(d)||n.matches('nav,header,footer,[role=dialog]')){bad=true;break;}
     hint ||= reader.test(d)||n.hasAttribute('data-page-number')||n.hasAttribute('data-page-index');
   }
   if(bad) continue;
   const tag=e.tagName.toLowerCase();
   if(tag==='img' && (!e.complete||e.naturalWidth<600||e.naturalHeight<700))continue;
   if(tag==='canvas' && (e.width<600||e.height<700))continue;
   if(tag==='svg' && !hint)continue;
   // Distinguish a true page surface from a generic large site image.
   if(!hint && (tag!=='img'||e.naturalWidth<1100||e.naturalHeight<1400))continue;
   out.push({e,score:(hint?1e8:0)+r.width*r.height, hint});
 }
 out.sort((a,b)=>b.score-a.score);
 if(!out.length) return null;
 // Never pick arbitrarily among multiple distinct equally plausible pages.
 // The reader should first be switched to its normal single-page view.
 const first=out[0];
 for(const other of out.slice(1)){
   if(first.hint!==other.hint)continue;
   const a=first.e.getBoundingClientRect(), b=other.e.getBoundingClientRect();
   const overlap=Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left))*
                 Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
   if(overlap/Math.min(a.width*a.height,b.width*b.height)<.8) return null;
 }
 return first.e;
}"""

SURFACE_INFO = r"""(e) => {
 const r=e.getBoundingClientRect(), s=getComputedStyle(e), type=e.tagName.toLowerCase();
 const w=type==='img'?e.naturalWidth:type==='canvas'?e.width:null;
 const h=type==='img'?e.naturalHeight:type==='canvas'?e.height:null;
 let clipped=false;
 const clipping=/^(auto|scroll|hidden|clip)$/;
 for(let p=e.parentElement;p&&p!==document.body;p=p.parentElement){
   const st=getComputedStyle(p), b=p.getBoundingClientRect();
   const x=b.left+p.clientLeft,y=b.top+p.clientTop;
   if((clipping.test(st.overflowX)&&(r.left<x-2||r.right>x+p.clientWidth+2))||
      (clipping.test(st.overflowY)&&(r.top<y-2||r.bottom>y+p.clientHeight+2)))clipped=true;
 }
 let occluded=false;
 const blockers={};
 const record=k=>blockers[k]=(blockers[k]||0)+1;
 // Check multiple points on the actual page; do not dismiss auth/paywalls.
 for(const x of [.04,.25,.5,.75,.96]) for(const y of [.04,.25,.5,.75,.96]){
   const px=r.left+x*r.width,py=r.top+y*r.height;
   if(px<0||py<0||px>=innerWidth||py>=innerHeight)continue;
   const hit=document.elementFromPoint(px,py);
   if(hit&&hit!==e&&!e.contains(hit)&&!hit.contains(e)){
      // Newspaper readers often overlay transparent article-click targets.
      // These are allowed only when they paint nothing. An image overlay
      // representing the same verified page is handled by the adapter.
      const hs=getComputedStyle(hit), hr=hit.getBoundingClientRect();
      const sameEenaduLayer=e.id==='imgmain1'&&hit.id==='imgmain2'&&
        e.parentElement===hit.parentElement&&Math.abs(hr.width-r.width)<2&&Math.abs(hr.height-r.height)<2&&
        (hit.currentSrc||'').replace(/\.[^./]+$/,'')===(e.currentSrc||'').replace(/\.[^./]+$/,'');
      const transparent=(hs.backgroundColor==='rgba(0, 0, 0, 0)'||hs.backgroundColor==='transparent')&&
        hs.backgroundImage==='none'&&hs.boxShadow==='none'&&!hit.innerText?.trim()&&
        !hit.matches('img,canvas,svg,iframe,video,object,embed,button,input,[role=dialog]');
      // Equivalent opaque raster layers can represent the very same page
      // without blocking it. Require identical loaded source and geometry,
      // not just equal dimensions or a similar filename.
      const sameRaster=type==='img'&&hit.matches('img')&&hit.complete&&e.parentElement===hit.parentElement&&
        e.currentSrc&&hit.currentSrc===e.currentSrc&&hit.naturalWidth===w&&hit.naturalHeight===h&&
        Math.abs(hr.x-r.x)<1&&Math.abs(hr.y-r.y)<1&&Math.abs(hr.width-r.width)<1&&Math.abs(hr.height-r.height)<1&&
        hs.objectFit===s.objectFit&&hs.objectPosition===s.objectPosition&&hs.transform===s.transform&&
        Number(hs.opacity)===1&&hs.filter==='none'&&hs.clipPath==='none'&&
        hs.mixBlendMode==='normal'&&hs.maskImage==='none'&&hs.borderRadius===s.borderRadius&&hs.borderTopWidth==='0px'&&hs.borderBottomWidth==='0px'&&
        hs.borderLeftWidth==='0px'&&hs.borderRightWidth==='0px'&&
        hs.paddingTop==='0px'&&hs.paddingRight==='0px'&&hs.paddingBottom==='0px'&&hs.paddingLeft==='0px';
      if(!sameEenaduLayer&&!sameRaster&&!transparent){occluded=true;record(hit.matches('img')?(hit.currentSrc===e.currentSrc?'hit_same_source_image':'hit_distinct_source_image'):'hit_'+hit.tagName.toLowerCase());}
   }
 }
 // Also catch pointer-events:none site promotion overlays.
 for(const n of document.querySelectorAll('iframe,ins.adsbygoogle,[id^="div-gpt-ad"],[class*="advertisement" i],[class*="promotion" i],[role="dialog"]')){
   if(e.contains(n)||n.contains(e))continue;
   const b=n.getBoundingClientRect(),cs=getComputedStyle(n);
   if(!b.width||!b.height||cs.visibility!=='visible'||Number(cs.opacity)===0)continue;
   const overlap=Math.max(0,Math.min(r.right,b.right)-Math.max(r.left,b.left))*Math.max(0,Math.min(r.bottom,b.bottom)-Math.max(r.top,b.top));
   if(overlap>25){occluded=true;record('overlap_'+n.tagName.toLowerCase());}
 }
 return {w,h,clipped,occluded,blockers,width:r.width,height:r.height,tag:type,
         source:type==='img'?(e.currentSrc||e.src):'',scale:devicePixelRatio,
         fit:s.objectFit,padding:parseFloat(s.paddingLeft)+parseFloat(s.paddingRight)+parseFloat(s.paddingTop)+parseFloat(s.paddingBottom),
         border:parseFloat(s.borderLeftWidth)+parseFloat(s.borderRightWidth)+parseFloat(s.borderTopWidth)+parseFloat(s.borderBottomWidth),
         ready:type!=='img'||(e.complete&&w>0&&h>0)};
}"""


def find_surface(page, safe_origin, site):
    found = []
    for frame in page.frames:
        if not safe_origin(frame.url, site):
            continue
        try:
            handle = frame.evaluate_handle(SURFACES)
            element = handle.as_element()
            if element is None:
                handle.dispose()
            else:
                found.append(element)
        except Exception:
            continue
    if len(found) == 1:
        return found[0]
    for e in found:
        e.dispose()
    return None


def snapshot_info(image):
    image.scroll_into_view_if_needed(timeout=TIMEOUT)
    info = image.evaluate(SURFACE_INFO)
    if not info["ready"] or min(info["width"], info["height"]) < 300:
        raise QualityError("Paper surface not fully rendered")
    if info["clipped"] or info["occluded"]:
        raise QualityError("Paper clipped or obscured by the reader/website overlay")
    if info["padding"] > 1 or info["border"] > 2:
        raise QualityError("Paper surface includes unverified framing")
    if info["w"] and info["h"]:
        if abs((info["width"] / info["height"]) / (info["w"] / info["h"]) - 1) > .025:
            raise QualityError("Visible page aspect ratio differs from the original")
    return info


def capture_raster(image, *, review=None, style=None, native_loader=None, allow_landscape=False):
    info = snapshot_info(image)
    # Only reuse actual visible source URLs (same-origin, authorized, fully
    # loaded). Any failure reverts to the visible rendered surface.
    if native_loader and info["tag"] == "img" and not review:
        data = native_loader(info["source"])
        if data:
            try:
                with Image.open(BytesIO(data)) as source:
                    if source.size == (info["w"], info["h"]):
                        im = normalized_image(source)
                        result = image_metadata(im,allow_landscape=allow_landscape)
                        result["method"] = "original_page_image"
                        return im, result
            except (OSError, ValueError):
                pass
    shot = image.screenshot(type="png", scale="device", timeout=TIMEOUT, style=style)
    with Image.open(BytesIO(shot)) as captured:
        expected = info["scale"]
        if abs(captured.width - expected * info["width"]) > 5 or abs(captured.height - expected * info["height"]) > 5:
            raise QualityError("Page screenshot was clipped or resized")
        # A device-scale screenshot cannot create real detail beyond the
        # original image/canvas. Record source limits rather than claim 300 DPI.
        im = normalized_image(review(captured) if review else captured)
    result = image_metadata(im,allow_landscape=allow_landscape)
    if info["w"] and info["h"]:
        result.update({"source_width_px": info["w"], "source_height_px": info["h"]})
        result["resolution_warning"] |= info["w"] < 1800 or info["h"] < 2400
    result["method"] = "screenshot"
    return im, result


def append_full_page(writer, image, page_label, *, review=None, style=None, native_loader=None, allow_landscape=False):
    try:
        im, result = capture_raster(image, review=review, style=style, native_loader=native_loader,
                                    allow_landscape=allow_landscape)
        append_lossless_image(writer,im,allow_landscape=allow_landscape)
        return result
    except QualityError as exc:
        raise QualityError(f"Page {page_label}: {exc}") from None
