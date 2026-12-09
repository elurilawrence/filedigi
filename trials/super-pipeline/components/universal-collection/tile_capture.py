"""Conservative visible, opaque, rectangular tile mosaics; never guess tiles."""
from PIL import Image
from io import BytesIO
from hashlib import sha256
from acquisition import QualityError,MAX_IMAGE_PIXELS,image_metadata

# Only an explicitly labelled page surface with direct image children,
# actual CSS geometry, no decorations/layers/links. Unrecognized canvas
# streams, clipped tile layers and hidden resources remain quarantined.
SCAN_TILES=r"""() => {
 const all=[...document.querySelectorAll('img')];const result=[];
 const roots=[...new Set(all.map(e=>e.parentElement))].filter(Boolean);
 for(const root of roots){
   const label=[root.id,root.className,root.getAttribute('aria-label')].join(' ');
   if(!root.hasAttribute('data-page-number')&&!/page[-_ ]?(?:view|image|container|surface)|\bpage\s+\d+\b/i.test(label))continue;
   const r=root.getBoundingClientRect(),s=getComputedStyle(root),children=[...root.children];
   if(r.width<300||r.height<400||r.height/r.width<=1||r.height/r.width>=2.6||children.length<2||children.length>64)continue;
   if(root.closest('[role=dialog],dialog,nav,header,footer')||root.innerText?.trim()||s.transform!=='none'||s.filter!=='none'||s.clipPath!=='none'||Number(s.opacity)!==1||s.visibility!=='visible')continue;
   if([s.paddingLeft,s.paddingRight,s.paddingTop,s.paddingBottom,s.borderLeftWidth,s.borderRightWidth,s.borderTopWidth,s.borderBottomWidth].some(x=>parseFloat(x)>0))continue;
   const entries=[];let valid=true;
   for(const e of children){
     const t=getComputedStyle(e),b=e.getBoundingClientRect();
     if(!e.matches('img')||!e.complete||!e.currentSrc||!e.naturalWidth||!e.naturalHeight||t.visibility!=='visible'||Number(t.opacity)!==1||b.width<=0||b.height<=0||
        t.transform!=='none'||t.filter!=='none'||t.clipPath!=='none'||t.maskImage!=='none'||t.mixBlendMode!=='normal'||
        [t.paddingLeft,t.paddingRight,t.paddingTop,t.paddingBottom,t.borderLeftWidth,t.borderRightWidth,t.borderTopWidth,t.borderBottomWidth].some(x=>parseFloat(x)>0)){valid=false;break;}
     entries.push({index:all.indexOf(e),src:e.currentSrc,w:e.naturalWidth,h:e.naturalHeight,x:b.left-r.left,y:b.top-r.top,dw:b.width,dh:b.height});
   }
   if(valid)result.push({width:r.width,height:r.height,page:root.getAttribute('data-page-number'),tiles:entries});
 }
 return result;
}"""
def geometry(group):
    rows=group["tiles"]
    if not 2<=len(rows)<=64:raise QualityError("tile_count_unverified")
    scale=rows[0]["w"]/rows[0]["dw"]
    w=round(group["width"]*scale);h=round(group["height"]*scale)
    if w<=0 or h<=0 or w*h>MAX_IMAGE_PIXELS:raise QualityError("tile_pixel_limit")
    rects=[];area=0
    for t in rows:
        dx,dy=t["x"]*scale,t["y"]*scale
        x,y=round(dx),round(dy)
        if abs(dx-x)>.12 or abs(dy-y)>.12 or abs(t["dw"]*scale-t["w"])>.12 or abs(t["dh"]*scale-t["h"])>.12:
            raise QualityError("tile_scale_or_alignment_unverified")
        r=(x,y,x+t["w"],y+t["h"])
        if not(0<=r[0]<r[2]<=w and 0<=r[1]<r[3]<=h):raise QualityError("tile_outside_page")
        for a in rects:
            if max(a[0],r[0])<min(a[2],r[2]) and max(a[1],r[1])<min(a[3],r[3]):raise QualityError("tile_overlap")
        rects.append(r);area+=t["w"]*t["h"]
    if area!=w*h:raise QualityError("tile_coverage_gap")
    return (w,h),rects
def compose(group,images):
    size,rects=geometry(group)
    if len(images)!=len(rects):raise QualityError("missing_tile")
    out=Image.new("RGB",size)
    for im,r in zip(images,rects):
        if im.size!=(r[2]-r[0],r[3]-r[1]) or im.convert("RGBA").getchannel("A").getextrema()!=(255,255):
            raise QualityError("tile_opacity_or_size_unverified")
        out.paste(im.convert("RGB"),r[:2])
    return out
def capture_tiles(page,b,site,ledger,expected_page,previous,safe_surface):
    # Restrict this challenger to the main reader surface for now. No
    # cross-frame tiling or network-only tile enumeration.
    b.require_access(page)
    if not b.safe_origin(page.url,site):raise PermissionError("reader origin changed")
    groups=page.evaluate(SCAN_TILES)
    if len(groups)!=1:return None
    g=groups[0]
    if g.get("page") not in (None,"",str(expected_page)):return None
    geometry(g);images=[];hashes=[]
    for t in g["tiles"]:
        b.require_access(page)
        el=page.locator("img").nth(t["index"]);el.scroll_into_view_if_needed(timeout=5000)
        before=el.evaluate(safe_surface)
        if not before.get("ok") or before.get("src")!=t["src"] or (before.get("w"),before.get("h"))!=(t["w"],t["h"]):
            raise QualityError("tile_source_unverified")
        # Never guess a tile URL or fetch a hidden resource. Body must have
        # arrived in the actual authorized reader session.
        data=ledger.body_for(t["src"],page.main_frame)
        if not data:raise QualityError("tile_response_unavailable")
        with Image.open(BytesIO(data)) as im:images.append(im.convert("RGBA"))
        if el.evaluate(safe_surface)!=before:raise QualityError("tile_changed")
        hashes.append(sha256(data).hexdigest())
    b.require_access(page)
    if page.evaluate(SCAN_TILES)!=groups:raise QualityError("tile_inventory_changed")
    image=compose(g,images);meta=image_metadata(image)
    if meta["visual_sha256"]==previous:raise QualityError("previous_page_repeated")
    return image,meta|{"method":"observed_visible_tile_grid","tile_count":len(images),"resource_sha256s":hashes}
