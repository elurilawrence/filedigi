"""Sanitized local failure evidence. No credentials, HTML text, headers or URLs."""
import json,os,re
from pathlib import Path
from hashlib import sha256

def atomic_json(path,data):
    import tempfile
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        except BaseException:tmp.unlink(missing_ok=True);raise
    tmp.replace(path)

def categorize(exc):
    msg=str(exc).casefold()
    if isinstance(exc,PermissionError):return "access_restricted"
    if "rate_limit" in msg or "429" in msg:return "publisher_rate_limited"
    if "timeout" in type(exc).__name__.casefold() or "timeout" in msg:return "timeout"
    for key,reason in (
        ("conflicting_page_counts","page_count_conflict"),("conflicting_current_page","navigation_conflict"),
        ("inventory","page_inventory_missing"),("current_page","navigation_unproven"),("previous_page","stale_or_repeated_page"),
        ("obstruct","surface_obstructed"),("surface","surface_unverified"),("date","date_unverified"),
        ("edition","edition_unverified"),("selector","selector_missing"),("rate limit","publisher_rate_limited")):
        if key in msg:return reason
    return "reader_exception"

def snapshot(page,b,site,edition,day,folder,stage,reason,nav=None,screenshots=False):
    result={"stage":stage,"reason":reason,"navigation":nav or {}}
    try:
        try:
            from collection_diagnostics import reader_evidence
        except ImportError:
            # Older installed collector has no diagnostics module. Save
            # structure/count evidence only, never DOM text or credentials.
            from navigation import discover
            _,inventory=discover(page,b,site)
            result["reader"]={"inventory":inventory,"same_origin_frames":len(b.reader_scopes(page)),
                              "access_status":b.access_status(page)}
        else:
            result["reader"]=reader_evidence(page,site,edition,day)
        gate=b.access_status(page)
        if screenshots and not gate and b.safe_origin(page.url,site):
            # Explicit opt-in, local-only, mask inputs/account chrome. Do
            # not save raw HTML, URLs, authenticated pages or form values.
            file=folder/"reader-screenshot.png"
            page.screenshot(path=str(file),type="png",full_page=False,timeout=5000,
               mask=[page.locator("input,textarea,header,nav,[role=dialog],[class*=account i],[class*=profile i],[class*=user i]")])
            os.chmod(file,0o600);result["screenshot"]=file.name
    except Exception as exc:result["evidence_error"]=type(exc).__name__
    atomic_json(folder/"failure-evidence.json",result)
    return result
