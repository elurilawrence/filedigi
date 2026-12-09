"""Reader-neutral, evidence-based page inventory. No guessed endpoints."""
from dataclasses import dataclass
from collections import defaultdict
import re
import time

MAX_PAGES=240
ACTION_SELECTOR="a,button,[role=button],[role=option],[role=link]"
# Generic semantic cues only. No publisher identities, fixed IDs, page counts.
SCAN=r"""() => {
 const shown=e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);return r.width>0&&r.height>0&&s.visibility==='visible'&&s.display!=='none'};
 const desc=e=>[e.id,typeof e.className==='string'?e.className:'',e.getAttribute('aria-label'),e.getAttribute('title'),e.getAttribute('role'),e.name].filter(Boolean).join(' ');
 const pageHint=/\bpage\b|pagination|page[-_ ]?(?:num|select|list|thumb|nav|menu|control)|pageselect|pagenum|pagecount|thumbnail/i;
 const bad=/login|sign.?in|subscribe|payment|account|edition|calendar|datepicker|archive/i;
 const label=e=>(e.getAttribute('aria-label')||e.getAttribute('title')||e.innerText||e.querySelector('img')?.alt||'').trim();
 const selected=e=>e.getAttribute('aria-current')==='page'||e.getAttribute('aria-selected')==='true'||e.getAttribute('data-selected')==='true'||e.classList.contains('active')||e.classList.contains('selected');
 const menus=[],buttons=[],totals=[];
 const selects=[...document.querySelectorAll('select')];
 for(let i=0;i<selects.length&&i<80;i++){
   const e=selects[i];if(!shown(e)||e.disabled)continue;
   let context=desc(e)+' '+(e.labels?[...e.labels].map(x=>x.innerText).join(' '):'');
   let p=e.parentElement;if(p)context+=' '+desc(p);
   if(bad.test(context)&&!pageHint.test(desc(e)))continue;
   menus.push({index:i,hint:pageHint.test(context),selected:e.selectedIndex,options:[...e.options].filter(o=>!o.disabled&&!o.hidden).map(o=>({index:o.index,value:o.value,text:o.text.trim()}))});
 }
 const actions=[...document.querySelectorAll('a,button,[role=button],[role=option],[role=link]')];
 const indices=new Map(actions.map((e,i)=>[e,i]));const roots=new Map();let rootId=0;
 for(let i=0;i<actions.length&&i<2500;i++){
   const e=actions[i];if(!shown(e)||e.matches(':disabled')||e.getAttribute('aria-disabled')==='true')continue;
   const l=label(e);const n=/^(?:page\s*[:#-]?\s*)?(\d{1,3})$/i.exec(l);
   if(!n)continue;
   let p=e.parentElement;
   for(let depth=0;p&&p!==document.body&&depth<4;depth++,p=p.parentElement){
     const ctx=desc(p);if(bad.test(ctx)&&!pageHint.test(ctx))break;
     const hint=pageHint.test(ctx)||/^page\s/i.test(l);
     if(!hint)continue;
     if(!roots.has(p))roots.set(p,++rootId);
     buttons.push({group:roots.get(p),index:i,number:Number(n[1]),current:selected(e),href:e.tagName==='A'?e.href:'',hint});
   }
 }
 for(const e of document.querySelectorAll('[data-page-count],[data-total-pages]')){
   if(shown(e)){const v=Number(e.getAttribute('data-page-count')||e.getAttribute('data-total-pages'));if(Number.isInteger(v)&&v>0&&v<=240)totals.push(v)}
 }
 return {menus,buttons,totals};
}"""

@dataclass
class Inventory:
    scope: object
    scope_no: int
    kind: str
    index: int
    entries: dict
    current: int|None
    evidence: str
    @property
    def total(self):return len(self.entries)

def page_label(value):
    m=re.fullmatch(r"(?:page\s*[:#-]?\s*)?(\d{1,3})",str(value).strip(),re.I)
    return int(m[1]) if m and 1<=int(m[1])<=MAX_PAGES else None

def select_inventory(data,scope=None,scope_no=0):
    options=data["options"]
    # Placeholder only if clearly so. Never drop an unknown page option.
    options=[o for o in options if not re.fullmatch(r"(?:select|choose)(?: a)?(?: page)?[. ]*",o["text"],re.I)]
    if not 1<=len(options)<=MAX_PAGES:return None
    vals=[o["value"] for o in options]
    labels=[page_label(o["text"]) for o in options]
    explicit=all(re.match(r"^page\s",o["text"],re.I) for o in options)
    if not (data["hint"] or explicit):return None
    # For page-labelled selectors whose displayed labels can be printed page
    # numbers or IDs, use actual option order only when every option label is
    # meaningful and unique, and only with a separate count corroboration.
    contiguous=labels==list(range(1,len(options)+1))
    if not contiguous:
        if not all(vals) or len(set(vals))!=len(vals):return None
        if not data["hint"] or any(not str(o["text"]).strip() for o in options):return None
        if len(set(o["text"] for o in options))!=len(options):return None
    current=next((n for n,o in enumerate(options,1) if o["index"]==data["selected"]),None)
    return Inventory(scope,scope_no,"select",data["index"],{n:o for n,o in enumerate(options,1)},current,
                     "numbered_page_options" if contiguous else "labelled_selector_order")

def inventories_from_scan(scan,scope=None,scope_no=0):
    result=[i for x in scan["menus"] if (i:=select_inventory(x,scope,scope_no))]
    groups=defaultdict(dict)
    for b in scan["buttons"]:
        groups[b["group"]][b["index"]]=b
    seen=set()
    for gid,g in groups.items():
        entries=sorted(g.values(),key=lambda b:b["number"])
        nums=[b["number"] for b in entries]
        if not 2<=len(nums)<=MAX_PAGES or nums!=list(range(1,len(nums)+1)):continue
        fingerprint=tuple(b["index"] for b in entries)
        if fingerprint in seen:continue
        seen.add(fingerprint)
        cur=[b["number"] for b in entries if b["current"]]
        result.append(Inventory(scope,scope_no,"buttons",gid,{b["number"]:b for b in entries},
                                cur[0] if len(cur)==1 else None,"contiguous_page_actions"))
    return result

def choose_inventory(inventories, totals=()):
    # Do not manufacture an expected page count from conflicting groups.
    credible=[i for i in inventories if i.evidence!="labelled_selector_order" or i.total in totals]
    counts=sorted(set(totals)|{i.total for i in credible})
    diagnostic={"count_votes":counts,"inventory_kinds":[{"scope":i.scope_no,"kind":i.kind,
                 "total":i.total,"current":i.current,"evidence":i.evidence} for i in inventories]}
    if len(counts)!=1:return None,diagnostic|{"reason":"conflicting_page_counts" if counts else "page_inventory_missing"}
    matching=[i for i in credible if i.total==counts[0]]
    if not matching:return None,diagnostic|{"reason":"page_actions_missing"}
    # Prefer explicit numbered menus over controls, but reject competing
    # current-page evidence. Duplicate responsive controls often agree.
    currents={i.current for i in matching if i.current is not None}
    if len(currents)>1:return None,diagnostic|{"reason":"conflicting_current_page"}
    pref={"numbered_page_options":0,"contiguous_page_actions":1,"labelled_selector_order":2}
    chosen=min(matching,key=lambda i:(pref[i.evidence],i.current is None,i.scope_no,i.index))
    return chosen,diagnostic|{"reason":"inventory_confirmed","expected":counts[0],"current":next(iter(currents),None)}

def discover(page,b,site):
    b.require_access(page)
    if not b.safe_origin(page.url,site):raise PermissionError("reader origin changed")
    inventories=[];totals=[]
    for sn,scope in enumerate(b.reader_scopes(page)):
        try:
            if not b.safe_origin(scope.url,site):continue
            scan=scope.evaluate(SCAN)
            inventories.extend(inventories_from_scan(scan,scope,sn));totals+=scan["totals"]
        except Exception:continue
    try:
        # Existing reader widget/body votes, including ambiguity, remain
        # evidence rather than blindly taking a single returned position.
        votes=b.page_position(page,diagnostic=True)
        for group in votes.values():
            for current,total in group:
                if 1<=current<=total<=MAX_PAGES:totals.append(total)
    except Exception:pass
    chosen,diag=choose_inventory(inventories,totals)
    return chosen,diag

def act(page,b,site,inventory,n):
    b.require_access(page)
    if n not in inventory.entries:raise ValueError("requested page absent from inventory")
    item=inventory.entries[n]
    if inventory.kind=="select":
        control=inventory.scope.locator("select").nth(inventory.index)
        check=control.evaluate("(e,i)=>({text:e.options[i]?.text.trim(),value:e.options[i]?.value})",item["index"])
        if check!={"text":item["text"],"value":item["value"]}:raise ValueError("page_inventory_changed")
        control.select_option(index=item["index"],timeout=8000)
    else:
        control=inventory.scope.locator(ACTION_SELECTOR).nth(item["index"])
        check=control.evaluate("""e=>({label:(e.getAttribute('aria-label')||e.getAttribute('title')||e.innerText||e.querySelector('img')?.alt||'').trim(),href:e.tagName==='A'?e.href:''})""")
        if page_label(check["label"])!=n or check["href"]!=item.get("href",""):raise ValueError("page_inventory_changed")
        if item.get("href") and not b.safe_origin(item["href"],site):raise PermissionError("external page action")
        control.click(timeout=8000)
    b.require_access(page)
    if not b.safe_origin(page.url,site):raise PermissionError("reader origin changed")

def confirm_position(page,b,site,n,total):
    inv,diag=discover(page,b,site)
    if not inv or inv.total!=total:return False,diag
    current=diag.get("current")
    try:
        observed=b.page_position(page)
    except Exception:observed=None
    if observed and observed!=(n,total):return False,diag|{"reason":"reader_position_conflict"}
    if current==n or observed==(n,total):return True,diag
    return False,diag|{"reason":"current_page_not_proven"}
