"""Opt-in collection recovery. Never writes to the production archive."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import date,datetime,timezone,timedelta
from hashlib import sha256
from types import SimpleNamespace
from urllib.parse import urlsplit,parse_qsl,urlencode,urlunsplit
import argparse,fcntl,json,os,re,sys,time,tempfile
from contextlib import contextmanager

from diagnostics import atomic_json,categorize,snapshot

VERIFIED={"downloaded","captured","already_saved"}
ACCESS={"login_required","human_verification_required","access_restricted","subscription_required","publisher_rate_limited"}
RECOVERABLE={"incomplete_pdf","page_capture_unverified","date_unverified","edition_unverified","catalog_link_only","error",
             "catalog_error","publisher_unreachable","no_catalog_results","publisher_error","metadata_error"}
IST=timezone(timedelta(hours=5,minutes=30))

def load_project(root):
    root=root.resolve()
    if not (root/"agent.py").is_file() or not (root/"publisher_browser.py").is_file():raise ValueError("Invalid Agent root")
    sys.path.insert(0,str(root));os.chdir(root)
    import agent as a,publisher_browser as b,acquisition as ac
    # Use the actual installed collector's scope, not a possibly stale
    # registry from an earlier release. The restored collector exposes SITES
    # and ENGLISH directly and has no publisher_registry dependency.
    sites=getattr(a,"SITES",None)
    browser_entry=getattr(a,"browser_entry",None)
    if isinstance(sites,dict) and sites and callable(browser_entry):
        pubs={name:SimpleNamespace(language="en" if name in getattr(a,"ENGLISH",()) else "te")
              for name in sites}
        # Preserve real metadata in newer releases when present, but never
        # expand the set of configured publishers.
        registry=getattr(a,"PUBLICATIONS",{})
        if isinstance(registry,dict):
            pubs.update({name:registry[name] for name in pubs if name in registry})
        canonical=getattr(a,"canonical_publisher",None)
        if not callable(canonical):
            canonical=lambda value: re.sub(r"[_\s]+","-",value.strip().casefold())
        return a,b,ac,pubs,browser_entry,canonical
    from publisher_registry import PUBLICATIONS,browser_entry,canonical_publisher
    return a,b,ac,PUBLICATIONS,browser_entry,canonical_publisher

def file_hash(path):
    h=sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def identity(row):
    return (row.get("publisher",""),row.get("kind",""),row.get("edition",""),str(row.get("edition_id") or ""),row.get("section",""))

def issue_key(row):
    return sha256(json.dumps(identity(row),ensure_ascii=False).encode()).hexdigest()[:24]

def eligible_rows(report,publishers,limit):
    groups=defaultdict(list);protected={identity(r) for r in report["editions"] if r.get("status") in VERIFIED}
    seen=set()
    for r in report["editions"]:
        if r.get("publisher") not in publishers or r.get("status") not in RECOVERABLE:continue
        key=identity(r)
        if key in protected or key in seen:continue
        seen.add(key);groups[r["publisher"]].append(r)
    out=[]
    for pub in publishers:
        rows=groups[pub]
        if limit:
            # Pilot includes main and district rather than two nearby main
            # editions, while preserving exact report identities.
            first=[]
            for kind in ("main","district"):
                first.extend([r for r in rows if r.get("kind")==kind][:1])
            rows=(first+[r for r in rows if r not in first])[:limit]
        out.extend(rows)
    return out

def public_source(url):
    try:
        p=urlsplit(url or "")
        if p.scheme!="https" or not p.hostname or p.username or p.password:return ""
        allowed={"eid","id","date","edate","section","edition","view","pgid","s"}
        return urlunsplit(("https",p.hostname,p.path,urlencode([(k,v) for k,v in parse_qsl(p.query) if k.casefold() in allowed]),""))
    except (TypeError,ValueError):return ""

def concise(row):
    return {k:row.get(k,"") for k in ("publisher","kind","edition","edition_id","section","status")}|{"source":public_source(row.get("source"))}

def prior_file(root,previous,row,ac,day):
    if not previous:return None
    try:
        if date.fromisoformat(previous["issue_date_ist"])>=date.fromisoformat(day):return None
        candidates=[r for r in previous["editions"] if identity(r)==identity(row) and r.get("status") in VERIFIED and r.get("file")]
        if len(candidates)!=1:return None
        r=candidates[0];p=(root/Path(r["file"])).resolve()
        if not p.is_relative_to(root/"downloads") or not p.is_file():return None
        if r.get("sha256") and file_hash(p)!=r["sha256"]:return None
        return p if ac.validate_pdf(p,r.get("pages")) else None
    except (ValueError,OSError,KeyError):return None

def make_edition(row,a,b,publication,site):
    if not row.get("edition") or row.get("kind") not in {"main","district"}:return None
    source=row.get("source","")
    if not b.safe_origin(source,site):return None
    route=row.get("catalog_route","link")
    if route!="link" or row.get("status") in {"catalog_link_only","edition_unverified"}:return None
    # The exact source was already discovered by the input report. Never
    # construct a publisher-specific date endpoint or guessed edition ID.
    return a.Edition(row["publisher"],row["kind"],row["edition"],source,
                     edition_id=str(row.get("edition_id") or ""),section=row.get("section") or "",route="link")

def resolve_editions(rows,a,b,pub,site,args):
    direct={issue_key(r):make_edition(r,a,b,pub,site) for r in rows}
    unresolved=[r for r in rows if direct[issue_key(r)] is None and r.get("edition")]
    if not unresolved:return direct
    # Actual catalogue actions must be rediscovered, not reconstructed from
    # sanitized reports missing selectors, values or hierarchy.
    try:
        live=b.discover(rows[0]["publisher"],site,pub.language,args,a.Edition,
                        expand_names=[r["edition"] for r in unresolved])
    except PermissionError:raise
    except Exception:return direct
    for r in unresolved:
        matches=[e for e in live if e.kind==r["kind"] and b.norm(e.name)==b.norm(r["edition"])
                 and (not r.get("edition_id") or str(e.edition_id)==str(r["edition_id"]))
                 and (not r.get("section") or not e.section or b.norm(e.section)==b.norm(r["section"]))
                 and e.status not in {"catalog_link_only","catalog_error"} and b.safe_origin(e.source,site)]
        if len(matches)==1:direct[issue_key(r)]=matches[0]
    return direct

@contextmanager
def exclusive(root):
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    f=(root/".recovery.lock").open("a")
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    except BlockingIOError:raise RuntimeError("Another universal collection trial is running")
    finally:f.close()

def write_pdf(folder,meta,ac):
    from PIL import Image
    from pypdf import PdfWriter
    if not meta:return None
    writer=PdfWriter()
    # Only the captured records, no synthetic missing pages.
    for item in meta:
        with Image.open(folder/item["raster"]) as im:ac.append_lossless_image(writer,im)
    dest=folder/"capture.pdf"
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
        tmp=Path(f.name)
        try:writer.write(f)
        except BaseException:tmp.unlink(missing_ok=True);raise
    try:
        ac.inspect_pdf(tmp,len(meta))
        tmp.replace(dest)
    finally:tmp.unlink(missing_ok=True)
    return dest

def wait_capture(page,b,site,ledger,n,total,previous,inventory_mode,seconds=18):
    from navigation import confirm_position
    from capture import collect_surface
    deadline=time.monotonic()+seconds;last="current_page_not_proven";diag={}
    while time.monotonic()<deadline:
        b.require_access(page)
        if 429 in ledger.errors:raise b.PublisherAccessError("publisher_rate_limited")
        if any(n in ledger.errors for n in (401,403)):raise b.PublisherAccessError("access_restricted")
        if not b.safe_origin(page.url,site):raise PermissionError("reader origin changed")
        if inventory_mode:
            ok,diag=confirm_position(page,b,site,n,total)
        else:
            ok=b.page_position(page)==(n,total)
        if ok:
            try:
                image,info=collect_surface(page,b,site,ledger,previous=previous,expected_page=n)
                # Compare again after pixels to catch a DOM change mid-read.
                if inventory_mode:
                    ok,diag=confirm_position(page,b,site,n,total)
                else:ok=b.page_position(page)==(n,total)
                if ok:return image,info,diag
            except (PermissionError,RuntimeError):raise
            except Exception as exc:last=str(exc) if type(exc).__name__=="QualityError" else categorize(exc)
        page.wait_for_timeout(500)
    raise ValueError(last)

def retry_date_control(page,b,site,edition,day):
    import inspect
    # Match the installed API without interpreting a runtime TypeError as
    # a signature mismatch or performing the same action twice.
    if "edition" in inspect.signature(b.pick_date).parameters:
        return b.pick_date(page,day,site,edition)
    return b.pick_date(page,day,site)

def capture_attempt(page,edition,row,day,site,folder,args,a,b,ac,previous):
    from navigation import discover,act,confirm_position
    from capture import ResponseLedger
    from verification import date_sources,masthead_dates,decide_date,pixel_digest,difference_hash,stale_check
    folder.mkdir(parents=True,exist_ok=False,mode=0o700)
    meta=[];expected=None;diag={};stage="open_edition";date_evidence=[];masthead={"status":"not_needed","dates":[]}
    result={"status":"quarantined","reasons":[],"attempt":str(folder),"captured_pages":0,
            "expected_pages":None,"source_identity":concise(row),"page_acquisition":meta}
    failure=None;ledger=ResponseLedger(page)
    try:
        with ledger:
            # Reuse installed open/auth/edition controls, but do not abort
            # an otherwise authorized reader for missing date evidence.
            try:status=b.open_edition(page,edition,day,site)
            except (getattr(b,"BrowserTimeout",TimeoutError),TimeoutError):
                # A timeout may have occurred after an authorized dated
                # reader opened. Only continue if actual edition identity
                # is still proven; date remains independently checked.
                b.require_access(page)
                if not b.safe_origin(page.url,site) or not b.edition_confirmed(page,edition):raise
                status="date_unverified"
            if 429 in ledger.errors:raise b.PublisherAccessError("publisher_rate_limited")
            if any(n in ledger.errors for n in (401,403)):raise b.PublisherAccessError("access_restricted")
            if status in ACCESS:raise b.PublisherAccessError(status)
            if status and status!="date_unverified":raise ValueError(status)
            b.require_access(page)
            if not b.safe_origin(page.url,site):raise PermissionError("reader origin changed")
            if not b.edition_confirmed(page,edition):raise ValueError("edition_unverified")
            if status=="date_unverified":
                stage="date_control_retry"
                # One ordinary control retry, never compose an archive URL.
                try:retry_date_control(page,b,site,edition,day)
                except Exception as exc:
                    if isinstance(exc,PermissionError):raise
                b.require_access(page)
                if not b.safe_origin(page.url,site) or not b.edition_confirmed(page,edition):raise ValueError("edition_unverified")
            stage="page_inventory"
            inv,diag=discover(page,b,site)
            inventory_mode=inv is not None
            if inv is None:
                # Reuse verified conventional arrow navigation if present.
                if diag.get("reason") in {"conflicting_page_counts","conflicting_current_page"}:raise ValueError(diag["reason"])
                pos=b.page_position(page)
                if not pos:raise ValueError("page_inventory_missing")
                expected=pos[1];b.reach_first(page,expected)
            else:expected=inv.total
            result["expected_pages"]=expected;result["navigation"]=diag
            if args.max_pages and expected>args.max_pages:
                result["reasons"].append("pilot_page_limit")
            seen=set();prev=None;total_png=0
            for n in range(1,min(expected,args.max_pages or expected)+1):
                stage="navigate_page"
                b.require_access(page)
                if inventory_mode:
                    inv,diag=discover(page,b,site)
                    if inv is None or inv.total!=expected:raise ValueError(diag.get("reason","page_inventory_changed"))
                    ok,_=confirm_position(page,b,site,n,expected)
                    if not ok:act(page,b,site,inv,n)
                elif b.page_position(page)!=(n,expected):
                    if not b.select_page(page,n,expected):
                        if n==1:raise ValueError("current_page_not_proven")
                        nxt=b.nav_control(page,b.NEXT_PAGE)
                        if not b.enabled(nxt):raise ValueError("selector_missing")
                        nxt.click(timeout=8000);b.wait_position(page,n,expected)
                stage="capture_page"
                image,info,diag=wait_capture(page,b,site,ledger,n,expected,prev,inventory_mode)
                if not b.edition_confirmed(page,edition):raise ValueError("edition_unverified")
                px=pixel_digest(image)
                if px in seen or info["visual_sha256"] in {r["visual_sha256"] for r in meta}:raise ValueError("previous_page_repeated")
                seen.add(px);prev=info["visual_sha256"]
                src=date_sources(page,b)
                if n==1:
                    confirmed,_=decide_date(day,src)
                    # Cross-check printed date when DOM evidence insufficient.
                    if not confirmed or args.always_masthead:
                        masthead=masthead_dates(image,b,args.ocr_languages)
                date_evidence.append({"page":n,"sources":src})
                file=folder/f"page-{n:04d}.png"
                with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
                    temp=Path(f.name)
                    try:image.save(f,format="PNG")
                    except BaseException:temp.unlink(missing_ok=True);raise
                temp.replace(file);total_png+=file.stat().st_size
                meta.append(info|{"page":n,"raster":file.name,"pixel_sha256":px,"dhash":difference_hash(image)})
                result["captured_pages"]=len(meta)
                atomic_json(folder/"capture-progress.json",result)
                print(f"      page {n}/{expected} {info.get('method')}",flush=True)
                if total_png>ac.MAX_FILE_BYTES:raise ValueError("capture_size_limit")
                page.wait_for_timeout(200)
    except KeyboardInterrupt:
        failure="interrupted";result["reasons"].append(failure)
        atomic_json(folder/"attempt.json",result)
        raise
    except Exception as exc:
        failure=getattr(exc,"status",None) or categorize(exc)
        if failure not in ACCESS and ledger.errors and 429 in ledger.errors:failure="publisher_rate_limited"
        result["reasons"].append(failure)
        snapshot(page,b,site,edition,day,folder,stage,failure,diag,args.diagnostic_screenshots)
    # Preserve actual page captures even when date or completeness fails.
    result["date_evidence"]=date_evidence;result["masthead"]=masthead
    if expected is None or len(meta)!=expected:result["reasons"].append("page_count_unproven_or_incomplete")
    if meta:
        try:
            merged={k:sorted({v for r in date_evidence for v in r["sources"][k]}) for k in ("url","reader_title","selected_control")}
            confirmed,reason=decide_date(day,merged,masthead["dates"])
            result["date_verification"]={"confirmed":confirmed,"reason":reason}
            if not confirmed:result["reasons"].append(reason)
            pdf=write_pdf(folder,meta,ac)
            if pdf:
                result["candidate_pdf"]=str(pdf);result["sha256"]=file_hash(pdf)
                result["structural_pdf_verified"]=True
                stale=stale_check(pdf,previous);result["stale_check"]=stale
                if stale["hold"]:result["reasons"].append("previous_issue_similarity")
        except Exception as exc:
            result["reasons"].append("pdf_validation_failed")
            result["pdf_error_type"]=type(exc).__name__
    if not result["reasons"] and result.get("structural_pdf_verified"):
        result["status"]="verified_candidate"
        # The trial directory is never a production input directory. No
        # automatic extraction or MySQL ingestion is performed.
    elif failure in ACCESS:result["status"]=failure
    result["reasons"]=list(dict.fromkeys(result["reasons"]))
    atomic_json(folder/"attempt.json",result)
    return result

def status_summary(rows):return dict(Counter(r.get("status","unknown") for r in rows))
def write_report(run,base,results,complete):
    data={"schema":"universal-collection-trial-v1","issue_date_ist":base["issue_date_ist"],
          "baseline_summary":base.get("summary",status_summary(base["editions"])),
          "summary":status_summary(results),"complete":complete,"production_changed":False,"editions":results}
    atomic_json(run/"recovery_report.json",data)
    # Explicit candidate input only. A caller must choose to run extraction;
    # no automatic database/index update. Keep quarantined rows out.
    eligible=[]
    for r in results:
        found=r.get("result",{})
        if found.get("status")=="verified_candidate":
            eligible.append({k:r.get(k,"") for k in ("publisher","kind","edition","edition_id","section","source")}|
                {"status":"captured","file":found["candidate_pdf"],"pages":found["captured_pages"],"sha256":found["sha256"],
                 "trial_candidate":True})
    atomic_json(run/"candidate_input_report.json",{"issue_date_ist":base["issue_date_ist"],"trial_only":True,"editions":eligible})
    return data

def run_recovery(args):
    root=args.target.resolve();report_path=args.report.resolve()
    base=json.loads(report_path.read_text(encoding="utf-8"));date.fromisoformat(base["issue_date_ist"])
    previous=json.loads(args.previous_report.resolve().read_text(encoding="utf-8")) if args.previous_report else None
    a,b,ac,pubs,browser_entry,canonical=load_project(root)
    day=base["issue_date_ist"]
    pubs_requested=list(dict.fromkeys(canonical(p) for p in args.publisher)) if args.publisher else list(dict.fromkeys(r.get("publisher") for r in base["editions"] if r.get("publisher") in pubs))
    if any(p not in pubs for p in pubs_requested):raise ValueError("Publisher not in installed registry")
    if args.plan_only:
        rows=eligible_rows(base,pubs_requested,args.limit_per_publisher)
        print(json.dumps({"baseline_records":len(base["editions"]),"protected_verified_records":sum(r.get("status") in VERIFIED for r in base["editions"]),
                          "selected_failed_records":len(rows),"by_publisher":dict(Counter(r["publisher"] for r in rows)),
                          "editions":[concise(r) for r in rows]},ensure_ascii=False,indent=2));return 0
    trial=root/"trials"/"universal-collection"/"runs"
    custom=getattr(args,"run_dir",None)
    if custom:
        custom=custom.resolve()
        unified=(root/"trials"/"super-pipeline"/"runs").resolve()
        if not custom.is_relative_to(unified) or custom==unified:raise ValueError("Custom recovery directory must be inside unified trial runs")
    args.non_interactive=True;args.diagnostics=True
    for name in ("profile_root",):
        if getattr(args,name,None):setattr(args,name,Path(getattr(args,name)).absolute())
    with exclusive(trial):
        selection={"report_sha256":file_hash(report_path),"publishers":pubs_requested,"limit":args.limit_per_publisher,
                   "max_pages":args.max_pages,"previous_report_sha256":file_hash(args.previous_report.resolve()) if args.previous_report else None,
                   "always_masthead":args.always_masthead,"ocr_languages":args.ocr_languages}
        if args.resume:
            run=args.resume.resolve()
            if (not run.is_relative_to(trial.resolve()) and run!=custom) or not (run/"settings.json").is_file():raise ValueError("Invalid resume directory")
            settings=json.loads((run/"settings.json").read_text())
            if settings!=selection:
                raise ValueError("Resume requires identical report and selection")
            old=json.loads((run/"recovery_report.json").read_text()) if (run/"recovery_report.json").is_file() else {"editions":[]}
            existing={r["key"]:r for r in old["editions"]}
        else:
            if custom:
                run=custom;run.mkdir(parents=True,exist_ok=False,mode=0o700)
            else:run=Path(tempfile.mkdtemp(prefix=day+"-",dir=trial))
            existing={}
            atomic_json(run/"settings.json",selection)
        print("Trial directory:",run,flush=True)
        rows=eligible_rows(base,pubs_requested,args.limit_per_publisher)
        results=[];reused=set()
        auto=getattr(args,"automatic_retry",False)
        blocked_pubs={r.get("publisher") for r in existing.values() if r.get("status") in ACCESS}
        transient={"timeout","surface_unverified","stale_or_repeated_page","navigation_unproven","reader_exception","date_evidence_insufficient"}
        for row in rows:
            old=existing.get(issue_key(row))
            if old and old.get("status")=="verified_candidate":
                r=old["result"];p=Path(r["candidate_pdf"]).resolve()
                if p.is_relative_to(run.resolve()) and p.is_file() and file_hash(p)==r["sha256"] and ac.validate_pdf(p,r["captured_pages"]):
                    results.append(old);reused.add(issue_key(row));continue
                if auto:
                    results.append(concise(row)|{"key":issue_key(row),"status":"candidate_integrity_failed"})
                    reused.add(issue_key(row));continue
            if auto:
                eligible=(old and old.get("status")=="quarantined" and
                          bool(set(old.get("result",{}).get("reasons",[]))&transient) and
                          not set(old.get("result",{}).get("reasons",[]))&{"date_conflict","page_count_conflict","navigation_conflict","previous_issue_similarity"} and
                          row["publisher"] not in blocked_pubs)
                if not eligible:
                    results.append(old or (concise(row)|{"key":issue_key(row),"status":"automatic_retry_not_eligible"}))
                    reused.add(issue_key(row))
        # Write a checkpoint before any browser opens, so a browser or
        # catalog error cannot cause the unified runner to lose the report.
        write_report(run,base,results if not args.resume else list(existing.values()),False)
        for pub in pubs_requested:
            group=[r for r in rows if r["publisher"]==pub and issue_key(r) not in reused]
            if not group:continue
            print("Recovering",pub,flush=True)
            site=browser_entry(pub);publication=pubs[pub]
            try:resolved=resolve_editions(group,a,b,publication,site,args)
            except PermissionError as exc:
                status=getattr(exc,"status","access_restricted")
                results.extend(concise(r)|{"key":issue_key(r),"baseline_status":r["status"],
                    "status":status,"reason":"Catalog access must be authorized"} for r in group)
                write_report(run,base,results,False);continue
            except Exception:resolved={}
            pending=[]
            for row in group:
                key=issue_key(row)
                if resolved.get(key) is None:
                    results.append(concise(row)|{"key":key,"baseline_status":row["status"],"status":"catalog_unresolved","reason":"No unique authorized edition route"})
                else:pending.append(row)
            if not pending:
                write_report(run,base,results,False);continue
            session_gate=None
            try:
                with b.browser_session(pub,args,scale=1) as context:
                    for row in pending:
                        key=issue_key(row);rowdir=run/"issues"/key;rowdir.mkdir(parents=True,exist_ok=True,mode=0o700)
                        entry=concise(row)|{"key":key,"baseline_status":row["status"],"attempts":[],"status":"pending"}
                        if session_gate:
                            results.append(entry|{"status":session_gate,"reason":"Publisher halted after access/rate-limit gate"});continue
                        for i in range(args.attempts):
                            page=context.new_page()
                            attempt=Path(tempfile.mkdtemp(prefix="attempt-",dir=rowdir))
                            attempt.rmdir() # capture_attempt creates fresh private directory
                            try:
                                result=capture_attempt(page,resolved[key],row,day,site,attempt,args,a,b,ac,prior_file(root,previous,row,ac,day))
                            finally:page.close()
                            entry["attempts"].append({"folder":str(attempt),"status":result["status"],"reasons":result["reasons"]})
                            entry["result"]=result;entry["status"]=result["status"]
                            print("  ",row.get("edition"),result["status"],result["reasons"],flush=True)
                            if result["status"]=="verified_candidate":break
                            if result["status"] in ACCESS:session_gate=result["status"];break
                            # Retry only transient navigation/surface errors.
                            if not set(result["reasons"])&{"timeout","surface_unverified","stale_or_repeated_page","navigation_unproven","reader_exception"}:break
                            if i+1<args.attempts:time.sleep(args.retry_delay)
                        results.append(entry)
                        write_report(run,base,results,False)
            except KeyboardInterrupt:
                write_report(run,base,results,False);print("Interrupted; saved local page evidence and partial report:",run,flush=True);return 130
            except Exception as exc:
                done={r["key"] for r in results}
                results.extend(concise(r)|{"key":issue_key(r),"baseline_status":r["status"],"status":"session_error","error_type":type(exc).__name__} for r in pending if issue_key(r) not in done)
            write_report(run,base,results,False)
        final=write_report(run,base,results,True)
        print("Report:",run/"recovery_report.json",flush=True)
        print(json.dumps(final["summary"],ensure_ascii=False),flush=True)
    return int(any(r["status"]!="verified_candidate" for r in results) or not results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--publisher",action="append",default=[]);p.add_argument("--limit-per-publisher",type=int,default=2,help="0 = all failed rows")
    p.add_argument("--plan-only",action="store_true",help="Show retry selection without network or writes")
    p.add_argument("--run-dir",type=Path,help="Explicit unified trial recovery folder")
    p.add_argument("--automatic-retry",action="store_true",help="Resume only previously transient failures; never reopen gated publishers")
    p.add_argument("--previous-report",type=Path);p.add_argument("--resume",type=Path);p.add_argument("--profile-root",type=Path)
    p.add_argument("--headful",action="store_true");p.add_argument("--diagnostic-screenshots",action="store_true")
    p.add_argument("--attempts",type=int,default=2);p.add_argument("--retry-delay",type=int,default=30)
    p.add_argument("--max-pages",type=int,default=0,help="Optional partial pilot cap; never considered complete")
    p.add_argument("--always-masthead",action="store_true");p.add_argument("--ocr-languages",default="tel+eng")
    a=p.parse_args()
    if a.automatic_retry and not a.resume:p.error("Automatic retry requires an existing run")
    if not 0<=a.limit_per_publisher<=300 or not 1<=a.attempts<=3 or not 5<=a.retry_delay<=900 or not 0<=a.max_pages<=240:p.error("Invalid bounded trial options")
    try:return run_recovery(a)
    except (OSError,ValueError,RuntimeError,KeyError,ImportError) as e:
        print("Recovery stopped:",type(e).__name__,str(e)[:200],file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
