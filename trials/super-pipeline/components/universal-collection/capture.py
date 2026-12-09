"""Passive response reuse, original-pixel capture, and conservative fallback."""
from collections import deque
from hashlib import sha256
from io import BytesIO
from urllib.parse import urlsplit
from PIL import Image
from acquisition import normalized_image,image_metadata,QualityError,MAX_IMAGE_PIXELS
from page_capture import find_surface,capture_raster,snapshot_info

MAX_BYTES=40_000_000
# Generic page surfaces. Only actual currently visible reader images; no
# hidden resources, thumbnails, guessed CDN URLs, page IDs or request replay.
IMAGES=r"""() => {
 const shown=e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);return e.complete&&r.width>0&&r.height>0&&s.visibility==='visible'&&Number(s.opacity)===1};
 const hint=/newspaper|epaper|e-paper|page[-_ ]?(?:image|canvas|view|container)|paper[-_ ]?(?:image|view)|reader|fullpage|full-page|pageimage/i;
 const bad=/(?:^|[\s_-])(?:thumb|thumbnail|thumbnails|gallery|logo|icon|toolbar|nav|menu|banner|ad|ads|advertisement|promo|preview)(?:$|[\s_-])/i;
 const all=[...document.querySelectorAll('img')];const result=[];
 for(let i=0;i<all.length&&i<1000;i++){
   const e=all[i],r=e.getBoundingClientRect(),s=getComputedStyle(e);
   if(!shown(e)||r.width<300||r.height<400||e.naturalWidth<600||e.naturalHeight<700||r.height/r.width<=1||r.height/r.width>=2.6)continue;
   if(!e.currentSrc||Math.abs((r.width/r.height)/(e.naturalWidth/e.naturalHeight)-1)>.025)continue;
   if(s.clipPath!=='none'||s.filter!=='none'||s.maskImage!=='none'||s.mixBlendMode!=='normal')continue;
   let contextual=false,excluded=false;
   for(let p=e,j=0;p&&j<7;p=p.parentElement,j++){
     const d=[p.id,typeof p.className==='string'?p.className:'',p.getAttribute('role'),p.getAttribute('aria-label'),p.getAttribute('title')].filter(Boolean).join(' ');
     if(bad.test(d)||p.matches('nav,header,footer,[role=dialog]')){excluded=true;break;}
     contextual ||= hint.test(d)||p.hasAttribute('data-page-number')||p.hasAttribute('data-page-index');
   }
   if(excluded||!contextual&&(e.naturalWidth<1100||e.naturalHeight<1400))continue;
   result.push({index:i,src:e.currentSrc,w:e.naturalWidth,h:e.naturalHeight,rect:[r.x,r.y,r.width,r.height],hint:contextual});
 }
 return result;
}"""
# Viewport/scroll clipping is not a problem for source bytes. An obstructing
# painted layer is different: do not use hidden underlying assets to bypass
# restrictions. Only exact equivalent duplicate image layers or truly empty
# transparent click maps are allowed. Avoid publisher-specific overlay rules.
SAFE_SURFACE=r"""e => {
 const r=e.getBoundingClientRect(),s=getComputedStyle(e);
 if(!e.complete||!e.currentSrc||!e.getClientRects().length||s.visibility!=='visible'||Number(s.opacity)!==1)return {ok:false,reason:'not_visible'};
 const same=x=>{
   if(x===e||x.contains(e)||e.contains(x))return true;
   const t=getComputedStyle(x),b=x.getBoundingClientRect();
   if(x.matches('img')&&x.complete&&x.currentSrc===e.currentSrc&&x.naturalWidth===e.naturalWidth&&x.naturalHeight===e.naturalHeight&&
      [b.x-r.x,b.y-r.y,b.width-r.width,b.height-r.height].every(v=>Math.abs(v)<1)&&
      Number(t.opacity)===1&&t.clipPath==='none'&&t.filter==='none'&&t.maskImage==='none'&&t.mixBlendMode==='normal'&&t.objectFit===s.objectFit&&t.objectPosition===s.objectPosition)return true;
   return !x.matches('img,canvas,svg,iframe,video,object,embed,button,input,[role=dialog]')&&
     (t.backgroundColor==='rgba(0, 0, 0, 0)'||t.backgroundColor==='transparent')&&t.backgroundImage==='none'&&
     t.boxShadow==='none'&&!x.innerText?.trim()&&!x.querySelector('img,canvas,svg,iframe,video,object,embed');
 };
 let samples=0;
 for(const a of [.08,.25,.5,.75,.92])for(const b of [.08,.25,.5,.75,.92]){
   const x=r.left+a*r.width,y=r.top+b*r.height;
   if(x<0||y<0||x>=innerWidth||y>=innerHeight)continue;
   const hit=document.elementFromPoint(x,y);samples++;
   if(hit&&!same(hit))return {ok:false,reason:'painted_obstruction'};
 }
 if(samples<2)return {ok:false,reason:'insufficient_visible_surface'};
 // Modal and account/access surfaces may not accept pointer events.
 for(const n of document.querySelectorAll('[role=dialog],dialog[open],iframe,ins, [aria-modal=true]')){
   if(n.contains(e)||e.contains(n))continue;
   const b=n.getBoundingClientRect(),t=getComputedStyle(n);
   if(t.visibility==='visible'&&t.display!=='none'&&Number(t.opacity)>0&&
      Math.max(0,Math.min(r.right,b.right)-Math.max(r.left,b.left))*Math.max(0,Math.min(r.bottom,b.bottom)-Math.max(r.top,b.top))>25)
      return {ok:false,reason:'overlapping_dialog_or_frame'};
 }
 // Pointer-events:none layers are absent from hit testing. Hold visible
 // painted overlays that intersect the active source (not its ancestors).
 for(const n of document.querySelectorAll('div,span,section,aside,img,canvas,svg')){
   if(n===e||n.contains(e)||e.contains(n))continue;
   const t=getComputedStyle(n);if(t.pointerEvents!=='none'||t.visibility!=='visible'||t.display==='none'||Number(t.opacity)===0)continue;
   const b=n.getBoundingClientRect();
   if(Math.max(0,Math.min(r.right,b.right)-Math.max(r.left,b.left))*Math.max(0,Math.min(r.bottom,b.bottom)-Math.max(r.top,b.top))<25)continue;
   if(n.matches('img,canvas,svg')||t.backgroundImage!=='none'||(t.backgroundColor!=='rgba(0, 0, 0, 0)'&&t.backgroundColor!=='transparent')||n.innerText?.trim())return {ok:false,reason:'painted_noninteractive_obstruction'};
 }
 const nums=[];
 for(let n=e,j=0;n&&j<6;n=n.parentElement,j++){
   const raw=n.getAttribute('data-page-number');
   if(raw&&/^\d+$/.test(raw))nums.push(Number(raw));
 }
 return {ok:true,src:e.currentSrc,w:e.naturalWidth,h:e.naturalHeight,page_numbers:[...new Set(nums)]};
}"""

def safe_https(url):
    try:
        p=urlsplit(url)
        return p.scheme=="https" and bool(p.hostname) and not p.username and not p.password and p.port in (None,443)
    except ValueError:return False

class ResponseLedger:
    """Bounded response references; fetch body only for the active surface."""
    def __init__(self,page,limit=512):
        self.page=page;self.responses=deque(maxlen=limit)
        self.errors=deque(maxlen=32)
    def __enter__(self):
        self.page.on("response",self.record)
        return self
    def __exit__(self,*exc):
        self.page.remove_listener("response",self.record)
        self.responses.clear()
    def record(self,response):
        try:
            req=response.request
            if req.resource_type=="image" and safe_https(response.url):
                self.responses.append(response)
            elif response.status in (401,403,429) and req.resource_type=="document" and req.frame==self.page.main_frame:
                self.errors.append(response.status)
        except Exception:pass
    def body_for(self,url,frame):
        if not safe_https(url):return None
        for resp in reversed(self.responses):
            try:
                if resp.url!=url or resp.request.frame!=frame:continue
                if resp.status in (401,403):raise PermissionError("image_access_restricted")
                if resp.status==429:raise RuntimeError("publisher_rate_limited")
                if resp.status!=200:continue
                if not resp.headers.get("content-type","").lower().startswith("image/"):continue
                size=resp.headers.get("content-length","")
                if size.isdecimal() and int(size)>MAX_BYTES:continue
                data=resp.body()
                if 0<len(data)<=MAX_BYTES:return data
            except (PermissionError,RuntimeError):raise
            except Exception:continue
        return None

def compatible_rows(rows):
    # All plausible large surfaces must be unambiguous; identical source at
    # identical geometry can be redundant DOM layers, not two page images.
    if not rows:return None
    chosen=max(rows,key=lambda x:(x[1]["hint"],x[1]["w"]*x[1]["h"]))
    a=chosen[1]
    for scope,b in rows:
        if scope!=chosen[0] or b["src"]!=a["src"] or (b["w"],b["h"])!=(a["w"],a["h"]) or any(abs(x-y)>1 for x,y in zip(b["rect"],a["rect"])):
            return None
    return chosen

STACK_ORDER=r"""indices=>{
 const images=[...document.querySelectorAll('img')],layers=indices.map(i=>images[i]);
 if(layers.some(e=>!e||!e.complete||!e.currentSrc))return null;
 const first=layers[0];if(layers.some(e=>e.parentElement!==first.parentElement))return null;
 if(layers.some(e=>{const s=getComputedStyle(e);return s.transform!=='none'||s.filter!=='none'||s.clipPath!=='none'||
    s.maskImage!=='none'||s.mixBlendMode!=='normal'||Number(s.opacity)!==1||
    [s.paddingLeft,s.paddingRight,s.paddingTop,s.paddingBottom,s.borderLeftWidth,s.borderRightWidth,s.borderTopWidth,s.borderBottomWidth].some(v=>parseFloat(v)>0)
 }))return null;
 const r=first.getBoundingClientRect();let order=null,count=0;
 for(const a of [.1,.3,.5,.7,.9])for(const b of [.1,.3,.5,.7,.9]){
    const x=r.left+a*r.width,y=r.top+b*r.height;
    if(x<0||x>=innerWidth||y<0||y>=innerHeight)continue;
    const ids=document.elementsFromPoint(x,y).filter(e=>layers.includes(e)).map(e=>images.indexOf(e));
    if(ids.length!==layers.length)return null;
    if(order&&ids.join(',')!==order.join(','))return null;
    order=ids;count++;
 }
 return count>=2?order:null;
}"""

def composite_rgba(layers):
    # Inputs are top-to-bottom *observed painted* image layers. Read in
    # reverse order only when all dimensions match. No inferred crop/scale.
    if not 1<=len(layers)<=3:raise QualityError("layer_count_unverified")
    size=layers[0].size
    if any(x.size!=size for x in layers):raise QualityError("layer_dimensions_mismatch")
    top=layers[0].convert("RGBA")
    # An opaque top image alone is what the reader actually exposes.
    if top.getchannel("A").getextrema()==(255,255):return top.convert("RGB")
    if len(layers)<2:raise QualityError("unconfirmed_transparency")
    out=layers[-1].convert("RGBA")
    for layer in reversed(layers[:-1]):out=Image.alpha_composite(out,layer.convert("RGBA"))
    if out.getchannel("A").getextrema()!=(255,255):raise QualityError("unconfirmed_transparency")
    return out.convert("RGB")

def layered_surface(page,b,site,ledger,rows,previous,expected_page):
    # Actual visible aligned image layers only. No arbitrary response
    # aggregation. Reject different frames, dimensions, rectangles or
    # obscured reader. Layered iframe surfaces are held for a later trial.
    if not 2<=len(rows)<=3:return None
    scope,base=rows[0]
    if scope!=page:return None
    if any(s!=scope or (r["w"],r["h"])!=(base["w"],base["h"]) or
           any(abs(x-y)>1 for x,y in zip(r["rect"],base["rect"])) for s,r in rows):return None
    by_index={r["index"]:r for _,r in rows}
    e=scope.locator("img").nth(base["index"]);e.scroll_into_view_if_needed(timeout=5000)
    indices=list(by_index);order=scope.evaluate(STACK_ORDER,indices)
    if not order or set(order)!=set(indices):return None
    top=scope.locator("img").nth(order[0]);check=top.evaluate(SAFE_SURFACE)
    if not check.get("ok"):return None
    if expected_page is not None and any(n!=expected_page for n in check.get("page_numbers",[])):return None
    images=[];hashes=[]
    for i in order:
        b.require_access(page)
        r=by_index[i]
        if scope.locator("img").nth(i).evaluate("e=>e.currentSrc")!=r["src"]:return None
        data=ledger.body_for(r["src"],page.main_frame)
        if data is None and b.safe_origin(r["src"],site):data=b.native_image_loader(page,site)(r["src"])
        if not data:return None
        with Image.open(BytesIO(data)) as im:
            if im.size!=(r["w"],r["h"]) or im.width*im.height>MAX_IMAGE_PIXELS:return None
            images.append(im.convert("RGBA"))
        hashes.append(sha256(data).hexdigest())
        # A fully opaque top layer needs no hidden, lower resource.
        if len(images)==1 and images[0].getchannel("A").getextrema()==(255,255):break
    image=composite_rgba(images)
    b.require_access(page)
    if scope.evaluate(STACK_ORDER,indices)!=order or top.evaluate(SAFE_SURFACE)!=check:return None
    info=image_metadata(image)
    if info["visual_sha256"]==previous:raise QualityError("previous_page_repeated")
    return image,info|{"method":"observed_network_aligned_layers","resource_sha256s":hashes,"layer_count":len(images)}

def collect_surface(page,b,site,ledger,*,previous=None,expected_page=None):
    b.require_access(page)
    if not b.safe_origin(page.url,site):raise PermissionError("reader origin changed")
    rows=[]
    for scope in b.reader_scopes(page):
        if not b.safe_origin(scope.url,site):continue
        try:rows.extend((scope,r) for r in scope.evaluate(IMAGES))
        except Exception:continue
    chosen=compatible_rows(rows)
    if chosen:
        scope,row=chosen
        e=scope.locator("img").nth(row["index"])
        e.scroll_into_view_if_needed(timeout=5000)
        before=e.evaluate(SAFE_SURFACE,timeout=5000)
        if not before.get("ok"):raise QualityError(before.get("reason","unverified_surface"))
        if expected_page is not None and any(n!=expected_page for n in before.get("page_numbers",[])):raise QualityError("current_page_metadata_conflict")
        if before["src"]!=row["src"] or (before["w"],before["h"])!=(row["w"],row["h"]):raise QualityError("surface_changed")
        # Parent iframe must also be unobstructed. Existing safe_origin
        # filters frames; this checks actual visible containment.
        frame=page.main_frame if scope==page else scope
        if scope!=page:
            parent=scope
            while parent.parent_frame is not None:
                element=parent.frame_element()
                try:
                    ok=element.evaluate("""e=>{const r=e.getBoundingClientRect(),x=r.left+r.width/2,y=r.top+r.height/2;
                      if(x<0||y<0||x>=innerWidth||y>=innerHeight)return false;
                      const hit=document.elementFromPoint(x,y);return hit===e||e.contains(hit)}""")
                finally:element.dispose()
                if not ok:raise QualityError("iframe_obstructed")
                parent=parent.parent_frame
        data=ledger.body_for(before["src"],frame)
        method="observed_network_image"
        if data is None and b.safe_origin(before["src"],site):
            # Cached responses may not appear in this run. The installed
            # loader may request the exact visible same-origin URL only.
            data=b.native_image_loader(page,site)(before["src"]);method="visible_same_origin_image"
        if data:
            with Image.open(BytesIO(data)) as source:
                if source.size!=(before["w"],before["h"]):raise QualityError("response_dimensions_mismatch")
                if source.width*source.height>MAX_IMAGE_PIXELS:raise QualityError("image_pixel_limit")
                image=normalized_image(source)
            b.require_access(page)
            after=e.evaluate(SAFE_SURFACE,timeout=5000)
            if after!=before:raise QualityError("unstable_source_surface")
            meta=image_metadata(image)
            if meta["visual_sha256"]==previous:raise QualityError("previous_page_repeated")
            return image,meta|{"method":method,"resource_sha256":sha256(data).hexdigest(),
                               "resource_url_sha256":sha256(before["src"].encode()).hexdigest()}
    if rows and not chosen:
        composed=layered_surface(page,b,site,ledger,rows,previous,expected_page)
        if composed:return composed
        raise QualityError("competing_page_surfaces")
    # Existing strict rendered-single-page checks, not viewport screenshots.
    # Canvas-backed readers work here when their full surface is proven.
    surface=find_surface(page,b.safe_origin,site)
    if surface is None:
        from tile_capture import capture_tiles
        tiles=capture_tiles(page,b,site,ledger,expected_page,previous,SAFE_SURFACE)
        if tiles:return tiles
        raise QualityError("single_page_surface_missing")
    try:
        image,meta=capture_raster(surface,native_loader=b.native_image_loader(page,site))
        b.require_access(page)
        if meta["visual_sha256"]==previous:raise QualityError("previous_page_repeated")
        return image,meta
    finally:surface.dispose()
