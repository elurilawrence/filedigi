"""Shared safe local JSON, paths, and immutable trial process state."""
import json,os,hashlib,tempfile,fcntl
from pathlib import Path
from datetime import datetime,timezone,timedelta,date
from contextlib import contextmanager

IST=timezone(timedelta(hours=5,minutes=30))
SAVED=frozenset({"downloaded","captured","already_saved"})
def now():return datetime.now(IST).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
        except BaseException:tmp.unlink(missing_ok=True);raise
    tmp.replace(path)
def contained(path,parents):
    p=Path(path).resolve()
    if not any(p.is_relative_to(Path(parent).resolve()) for parent in parents):raise ValueError("File outside approved archive/trial location")
    return p
def report_day(report):
    if report.get("catalog_only"):raise ValueError("Catalogue-only reports are not collection inputs")
    day=date.fromisoformat(report["issue_date_ist"]).isoformat()
    if not isinstance(report["editions"],list):raise ValueError("Invalid report editions")
    return day
def identity(row):
    return tuple(str(row.get(k) or "").strip() for k in ("publisher","kind","edition","edition_id","section"))
def key(row):return hashlib.sha256(json.dumps(identity(row),ensure_ascii=False).encode()).hexdigest()[:24]
def public_source(value):
    from urllib.parse import urlsplit,parse_qsl,urlencode,urlunsplit
    try:
        p=urlsplit(str(value or ""))
        if p.scheme!="https" or not p.hostname or p.username or p.password:return ""
        allowed={"eid","id","date","edate","section","edition","view","pgid","s"}
        return urlunsplit(("https",p.hostname,p.path,urlencode([(k,v) for k,v in parse_qsl(p.query) if k.lower() in allowed]),""))
    except ValueError:return ""
def row_summary(row):return dict(zip(("publisher","kind","edition","edition_id","section"),identity(row)))|{"source":public_source(row.get("source"))}
@contextmanager
def lock(path):
    path=Path(path);path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with path.open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another unified pipeline run is active")
        yield


def prior_collection_root(root, report_path):
    """Recognize only a previous unified collector's actual dated report."""
    base=(Path(root)/"trials"/"super-pipeline"/"runs").resolve()
    report=Path(report_path).resolve()
    if not report.is_relative_to(base):return None
    parts=report.relative_to(base).parts
    if (len(parts)!=5 or not parts[1].startswith("collection-") or
        parts[2]!="collected" or not parts[4].startswith("report-") or
        not parts[4].endswith(".json")):return None
    if not report.is_file() or report_day(read(report))!=parts[3]:return None
    return report.parent.parent
