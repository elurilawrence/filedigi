"""Read-only existing archive ingestion and explicit versioned V15 publishing.

Never ALTER/DELETE the original newspaper_* tables. No implicit migration.
"""
from __future__ import annotations

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[2])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date,datetime
from hashlib import sha256
import getpass
import json
import os
from pathlib import Path
import re
from typing import Any

from rag_core import Doc,canonical,digest

TABLES=("newspaper_issues","newspaper_articles","newspaper_chunks")
PUB_TABLE="newspaper_rag_publications"
CHUNK_TABLE="newspaper_rag_published_chunks"
ACCEPTED=("accepted","ready","approved","validated","published","active","complete","article_ready","accepted_with_flag")
IDENT=re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
HEX=re.compile(r"^[a-f0-9]{64}$")


def ident(s:str)->str:
    if not isinstance(s,str) or not IDENT.fullmatch(s):raise ValueError("invalid SQL identifier")
    return "`"+s+"`"


def env(*names,default=None):
    return next((os.environ[n] for n in names if n in os.environ),default)


class DB:
    def __init__(self,connection,driver):self.connection=connection;self.driver=driver
    @contextmanager
    def cursor(self):
        cur=self.connection.cursor(dictionary=True) if self.driver=="connector" else self.connection.cursor()
        try:yield cur
        finally:cur.close()
    def query(self,sql,args=()):
        with self.cursor() as c:c.execute(sql,args);return c.fetchall()
    def execute(self,sql,args=()):
        with self.cursor() as c:c.execute(sql,args);return c.rowcount
    def many(self,sql,rows):
        with self.cursor() as c:c.executemany(sql,rows);return c.rowcount
    def close(self):self.connection.close()
    def commit(self):self.connection.commit()
    def rollback(self):self.connection.rollback()


@contextmanager
def connect():
    user=env("RAG_DB_USER","MYSQL_USER","DB_USER")
    if not user:raise ValueError("set RAG_DB_USER to the existing MySQL account")
    password=env("RAG_DB_PASSWORD","MYSQL_PASSWORD","DB_PASSWORD")
    if password is None:password=getpass.getpass("MySQL password: ")
    opts={"host":env("RAG_DB_HOST","MYSQL_HOST","DB_HOST",default="127.0.0.1"),
          "port":int(env("RAG_DB_PORT","MYSQL_PORT","DB_PORT",default="3306")),
          "user":user,"password":password,"database":env("RAG_DB_NAME","MYSQL_DATABASE","DB_NAME",default="newspaper_archive"),
          "charset":"utf8mb4","autocommit":False}
    try:
        import mysql.connector
    except ImportError:
        try:import pymysql
        except ImportError as e:raise RuntimeError("install mysql-connector-python in the project .venv") from e
        db=DB(pymysql.connect(**opts,cursorclass=pymysql.cursors.DictCursor,connect_timeout=10),"pymysql")
    else:
        db=DB(mysql.connector.connect(**opts,connection_timeout=10),"connector")
    try:yield db
    finally:db.rollback();db.close()


def schema(db:DB)->tuple[dict, list[dict]]:
    cols=db.query("SELECT TABLE_NAME AS tbl,COLUMN_NAME AS col,COLUMN_KEY AS col_key,DATA_TYPE AS dtype "
        "FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME IN (%s,%s,%s,%s,%s) ORDER BY ORDINAL_POSITION",
        (*TABLES,PUB_TABLE,CHUNK_TABLE))
    fks=db.query("SELECT TABLE_NAME AS tbl,COLUMN_NAME AS col,REFERENCED_TABLE_NAME AS target,REFERENCED_COLUMN_NAME AS target_col "
        "FROM INFORMATION_SCHEMA.KEY_COLUMN_USAGE WHERE TABLE_SCHEMA=DATABASE() AND REFERENCED_TABLE_NAME IS NOT NULL "
        "AND TABLE_NAME IN (%s,%s,%s)",TABLES)
    result=defaultdict(dict)
    for r in cols:result[r["tbl"]][r["col"]]=r
    return dict(result),fks


def pick(cols:dict,names:tuple[str,...],label:str,required=True)->str|None:
    # Explicit config override handles uncommon schema names. Never interpolate
    # identifiers from an LLM or question.
    override=os.environ.get("RAG_COL_"+label.upper())
    if override:
        if override not in cols:raise ValueError(f"configured {label} column does not exist")
        return override
    hits=[n for n in names if n in cols]
    if hits:return hits[0]
    if required:raise ValueError(f"archive schema missing {label}; available columns: {', '.join(cols)}")
    return None


def pk(cols:dict,names,label):
    keys=[n for n,row in cols.items() if row.get("col_key")=="PRI"]
    if len(keys)==1:return keys[0]
    if len(keys)>1:raise ValueError(f"{label}: composite key requires explicit adapter")
    return pick(cols,names,label)


def relationship(cols,fks,child,parent,fallback,target):
    rows=[r for r in fks if r["tbl"]==child and r["target"]==parent and r["target_col"]==target]
    if len(rows)==1:return rows[0]["col"]
    if len(rows)>1:raise ValueError("ambiguous archive foreign key")
    return pick(cols,fallback,child+"_fk")


def archive_query(columns:dict,fks:list[dict])->tuple[str,list]:
    for t in TABLES:
        if t not in columns:raise ValueError(f"archive table missing: {t}")
    i,a,c=[columns[t] for t in TABLES]
    ip=pk(i,("id","issue_id"),"issue_id");ap=pk(a,("id","article_id"),"article_id")
    cp=pk(c,("id","chunk_id"),"chunk_id")
    ai=relationship(a,fks,TABLES[1],TABLES[0],("issue_id","newspaper_issue_id"),ip)
    ca=relationship(c,fks,TABLES[2],TABLES[1],("article_id","newspaper_article_id"),ap)
    def field(alias,cols,names,label,req=True):
        col=pick(cols,names,label,req)
        return f"{alias}.{ident(col)} AS {ident(label)}" if col else f"NULL AS {ident(label)}"
    fields=[f"i.{ident(ip)} AS issue_id",f"a.{ident(ap)} AS article_id",f"c.{ident(cp)} AS chunk_id",
        field("i",i,("publisher","newspaper","publisher_name"),"publisher"),
        field("i",i,("edition","edition_name"),"edition"),
        field("i",i,("issue_date","publication_date","publish_date","date"),"issue_date"),
        field("i",i,("kind","edition_kind","edition_type","type"),"kind",False),
        field("i",i,("source_url","pdf_url","url"),"source_url",False),
        field("i",i,("pdf_sha256","source_sha256"),"pdf_sha256",False),
        field("a",a,("headline","title","heading"),"headline"),
        field("c",c,("text","chunk_text","content","body","body_text"),"text"),
        field("c",c,("subheading","subheadline","section_title"),"subheading",False),
        field("c",c,("position","chunk_number","chunk_index","chunk_order","chunk_no","sequence_no","sort_order","seq"),"position",False),
        field("c",c,("pages_json","pages","page_numbers","source_pages","source_pages_json","page_no","page_number","page"),"pages",False),
        field("c",c,("source_regions_json","source_regions","regions_json","provenance_json","source_refs_json"),"source_regions",False)]
    where=[];args=[]
    for alias,cols in (("a",a),("c",c)):
        # Existing importer separates accepted records from newspaper_review.
        # If a status column exists, exclude any unrecognized or held status.
        status=next((x for x in ("status","validation_status","review_status") if x in cols),None)
        if status:
            where.append(f"LOWER(CAST({alias}.{ident(status)} AS CHAR)) IN ("+",".join(["%s"]*len(ACCEPTED))+")")
            args.extend(ACCEPTED)
        approved=next((x for x in ("is_approved","is_accepted") if x in cols),None)
        if approved:where.append(f"{alias}.{ident(approved)}=1")
        deleted=next((x for x in ("deleted_at",) if x in cols),None)
        if deleted:where.append(f"{alias}.{ident(deleted)} IS NULL")
    sql="SELECT "+", ".join(fields)+f" FROM {ident(TABLES[2])} c JOIN {ident(TABLES[1])} a ON c.{ident(ca)}=a.{ident(ap)} JOIN {ident(TABLES[0])} i ON a.{ident(ai)}=i.{ident(ip)}"
    if where:sql+=" WHERE "+" AND ".join(where)
    sql+=f" ORDER BY i.{ident(ip)}, a.{ident(ap)}, c.{ident(cp)} LIMIT %s"
    return sql,args


def str_id(x)->str:
    if isinstance(x,(bytes,bytearray,memoryview)):
        try:return bytes(x).decode("utf-8")
        except UnicodeDecodeError:return bytes(x).hex()
    if x is None:raise ValueError("missing source ID")
    return str(x)


def parse_json(value,default):
    if value is None or value=="":return default
    if isinstance(value,(bytes,bytearray)):value=value.decode("utf-8")
    if isinstance(value,str):
        try:return json.loads(value)
        except json.JSONDecodeError:raise ValueError("non-JSON provenance field")
    return value


def pages_of(path,regions):
    p=parse_json(path,[])
    if isinstance(p,int):p=[p]
    if isinstance(p,str) and p.isdecimal():p=[int(p)]
    if not isinstance(p,list):raise ValueError("unsupported page metadata")
    result=set()
    for x in p:
        if isinstance(x,str) and x.isdecimal():x=int(x)
        if type(x) is not int or x<1:raise ValueError("invalid page number")
        result.add(x)
    refs={int(r["page"]) for r in regions if isinstance(r,dict) and str(r.get("page","")).isdecimal() and int(r["page"])>=1}
    if result and refs and not refs<=result:raise ValueError("archive chunk pages conflict with source regions")
    return tuple(sorted(result or refs))


def issue_key(publisher,kind,edition,day):return digest([publisher.casefold(),kind.casefold(),edition.casefold(),day])


def row_doc(r)->Doc:
    regs=parse_json(r.get("source_regions"),[])
    if not isinstance(regs,list) or any(not isinstance(x,dict) for x in regs):raise ValueError("unsupported source region JSON")
    day=r["issue_date"];day=day.date().isoformat() if isinstance(day,datetime) else str(day)
    pub=str_id(r["publisher"]);edition=str_id(r["edition"]);kind=str(r.get("kind") or "")
    article=str_id(r["article_id"]);chunk=str_id(r["chunk_id"]);issue=str_id(r["issue_id"])
    d=Doc(key=digest(["archive",issue,article,chunk]),source="mysql-archive",
      issue_key=issue_key(pub,kind,edition,day),publisher=pub,edition=edition,kind=kind,issue_date=day,
      article_id=article,chunk_id=chunk,headline=str_id(r["headline"]),text=str_id(r["text"]),
      position=int(r["position"]) if r["position"] is not None else None,
      pages=pages_of(r.get("pages"),regs),source_regions=regs,evidence_status="archive_accepted_not_human_verified",
      source_url=str(r.get("source_url") or ""),pdf_sha256=str(r.get("pdf_sha256") or ""),subheading=str(r.get("subheading") or ""))
    d.validate();return d


def inspect(db:DB)->dict:
    cols,fks=schema(db);counts={}
    for t in cols:counts[t]=db.query("SELECT COUNT(*) AS n FROM "+ident(t))[0]["n"]
    try:
        sql,args=archive_query(cols,fks)
        adapter={"compatible":True,"read_only_sql":sql,"status_filter_values":ACCEPTED}
    except ValueError as e:adapter={"compatible":False,"reason":str(e)}
    return {"database":db.query("SELECT DATABASE() AS name")[0]["name"],
            "counts":counts,"columns":{t:list(cs) for t,cs in cols.items()},"archive_adapter":adapter,
            "original_archive_unchanged":True}


@_telemetry_instrument("storage.read_corpus")
def read_corpus(db:DB,source="both",limit=100_000)->list[Doc]:
    if not 1<=limit<=500_000:raise ValueError("max chunks must be 1..500000")
    # MySQL consistent read snapshot; no write locks on source tables.
    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    db.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
    try:
        cols,fks=schema(db);published=[]
        if source in {"published","both"} and PUB_TABLE in cols and CHUNK_TABLE in cols:
            rows=db.query(f"SELECT c.payload FROM {ident(CHUNK_TABLE)} c JOIN {ident(PUB_TABLE)} p "
                    "ON p.issue_key=c.issue_key AND p.active_report_sha=c.report_sha ORDER BY c.issue_key,c.doc_key LIMIT %s",(limit+1,))
            published=[Doc.from_dict(parse_json(r["payload"],{})) for r in rows]
            if len(published)>limit:raise ValueError("published corpus exceeds max chunks")
        elif source=="published":raise ValueError("no V15 publications; publish a locked V15 output first")
        old=[]
        if source in {"archive","both"}:
            if not all(t in cols for t in TABLES):
                if source=="archive" or not published:raise ValueError("existing newspaper archive tables are missing")
            else:
                sql,args=archive_query(cols,fks)
                rows=db.query(sql,[*args,limit+1])
                if len(rows)>limit:raise ValueError("archive exceeds max chunks; increase limit intentionally")
                old=[row_doc(r) for r in rows]
        # Active version supersedes older archive rows for the same edition/date.
        # Ignore absent kind when comparing legacy metadata; never mix old/new.
        active={(d.publisher.casefold(),d.edition.casefold(),d.issue_date) for d in published}
        out=published+[d for d in old if (d.publisher.casefold(),d.edition.casefold(),d.issue_date) not in active]
        if len(out)>limit:raise ValueError("combined corpus exceeds max chunks")
        for d in out:d.validate()
        if len({d.key for d in out})!=len(out):raise ValueError("duplicate canonical chunk identity")
        return out
    finally:db.rollback()


def verified_file(path:Path,expected:str)->bytes:
    if not isinstance(expected,str) or not HEX.fullmatch(expected):raise ValueError("invalid locked SHA256")
    data=path.read_bytes()
    if sha256(data).hexdigest()!=expected:raise ValueError(f"locked output hash differs: {path.name}")
    return data


def locked_path(root:Path,entry:dict,kind:str,name:str)->Path:
    # The server's lock records absolute paths. Require the local directory
    # expected by the runner too; copied bundles can be explicitly relocated.
    p=(root/kind/name).resolve(strict=True)
    if root.resolve() not in p.parents:raise ValueError("locked file escapes output folder")
    return p


def load_v15(root:Path)->list[tuple[str,str,list[Doc],dict]]:
    root=root.resolve(strict=True)
    lock=json.loads((root/"outputs-lock.json").read_text(encoding="utf-8"))
    if lock.get("config",{}).get("version")!="15.0" or set(lock.get("outputs",{}))!={"main","district"}:
        raise ValueError("expected completed two-edition V15 output lock")
    # Verify the run report as well as both extraction/mapping/audit hashes.
    verified_file(root/"run-report.json",lock["run_report_sha256"])
    out=[]
    for kind,files in lock["outputs"].items():
        report=json.loads(verified_file(locked_path(root,files["extraction"],kind,"extraction-v15.json"),files["extraction"]["sha256"]))
        graph=json.loads(verified_file(locked_path(root,files["mapping"],kind,"mapping-v15.json"),files["mapping"]["sha256"]))
        verified_file(locked_path(root,files["audit"],kind,"ownership-audit.json"),files["audit"]["sha256"])
        rsha=files["extraction"]["sha256"];i=report["issue"]
        if (i.get("kind")!=kind or i.get("issue_date")!=lock["config"]["date"] or i.get("complete") is not True
                or i.get("source_pages")!=i.get("mapped_pages") or not HEX.fullmatch(i.get("pdf_sha256",""))
                or graph["pdf_sha256"]!=i["pdf_sha256"]):raise ValueError("V15 issue identity or completeness differs")
        pub,edition,day=i["publisher"],i["edition"],i["issue_date"]
        ik=issue_key(pub,kind,edition,day)
        held=set();order_holds=set()
        for rev in graph.get("review",[]):
            if rev.get("reason")=="multi_article_printed_line_claim":held.update(rev.get("candidate_ids",[]))
            if rev.get("reason")=="article_geometry_incomplete":held.add(rev.get("candidate_id"))
        for rev in report.get("review",[]):
            if rev.get("reason") in {"v15_source_proof_review","v15_duplicate_line_review"}:held.add(rev.get("article_id"))
            if rev.get("reason")=="v15_reading_order_review":order_holds.add(rev.get("article_id"))
        statuses={a["candidate_id"]:a["verification_status"] for a in graph["articles"]}
        ds=[];seen=set();skips=Counter()
        if len(report["articles"])!=report["summary"]["articles_ready"] or sum(len(a["chunks"]) for a in report["articles"])!=report["summary"]["chunks"]:
            raise ValueError("accepted output count mismatch")
        for a in report["articles"]:
            cid=a["candidate_id"]
            if cid in seen:raise ValueError("duplicate candidate identity")
            seen.add(cid)
            if cid in held:skips["ownership_or_source_conflict"]+=1;continue
            status=statuses.get(cid)
            if status not in {"exact_line_geometry","legacy_geometry_incomplete"}:skips["unverified_geometry"]+=1;continue
            if cid in order_holds:status="reading_order_review"
            if not a.get("headline_source") or not a.get("chunks"):raise ValueError("accepted article missing source evidence")
            for c in a["chunks"]:
                regs=c.get("source_regions")
                if not isinstance(regs,list) or not regs or any(not r.get("region_id") or not isinstance(r.get("page"),int) for r in regs):
                    raise ValueError("accepted chunk missing region provenance")
                pages=pages_of(c["pages"],regs)
                if not pages or set(pages)!={r["page"] for r in regs} or not set(pages)<=set(a["pages"]):raise ValueError("accepted chunk pages differ")
                d=Doc(key=digest(["published",ik,rsha,a["id"],c["id"]]),source="mysql-v15-publication",issue_key=ik,
                    publisher=pub,edition=edition,kind=kind,issue_date=day,article_id=a["id"],chunk_id=c["id"],
                    headline=a["headline"],text=c["text"],position=c["position"],pages=pages,source_regions=regs,
                    evidence_status=status,source_url=i.get("source_url",""),pdf_sha256=i["pdf_sha256"],report_sha256=rsha,
                    subheading=c.get("subheading") or "")
                d.validate();ds.append(d)
        if not ds:raise ValueError(f"{kind}: no eligible accepted chunks; previous publication untouched")
        if len({d.key for d in ds})!=len(ds):raise ValueError("duplicate chunk key")
        out.append((ik,rsha,ds,{"edition":edition,"date":day,"chunks":len(ds),"articles":len({d.article_id for d in ds}),"excluded_articles":dict(skips)}))
    return out


@_telemetry_instrument("storage.version_publish")
def publish(db:DB,root:Path)->dict:
    versions=load_v15(root) # All source checks before any database write.
    # Additive, isolated tables only. Existing archive schema is not touched.
    db.execute(f"""CREATE TABLE IF NOT EXISTS {ident(PUB_TABLE)} (
      issue_key CHAR(64) CHARACTER SET ascii PRIMARY KEY,
      active_report_sha CHAR(64) CHARACTER SET ascii NOT NULL,
      source_date DATE NOT NULL, published_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS {ident(CHUNK_TABLE)} (
      issue_key CHAR(64) CHARACTER SET ascii NOT NULL,
      report_sha CHAR(64) CHARACTER SET ascii NOT NULL,
      doc_key CHAR(64) CHARACTER SET ascii NOT NULL,
      payload LONGTEXT NOT NULL,
      PRIMARY KEY(issue_key,report_sha,doc_key)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""")
    db.commit()
    try:
        db.execute("START TRANSACTION")
        for ik,rsha,ds,meta in versions:
            # Serialize activation for the issue; older publication versions stay.
            db.many(f"INSERT INTO {ident(CHUNK_TABLE)} (issue_key,report_sha,doc_key,payload) VALUES (%s,%s,%s,%s) "
              "ON DUPLICATE KEY UPDATE payload=VALUES(payload)",[(ik,rsha,d.key,canonical(d.__dict__)) for d in ds])
            count=db.query(f"SELECT COUNT(*) AS n FROM {ident(CHUNK_TABLE)} WHERE issue_key=%s AND report_sha=%s",(ik,rsha))[0]["n"]
            if count!=len(ds):raise ValueError("published chunk count differs")
            db.execute(f"INSERT INTO {ident(PUB_TABLE)} (issue_key,active_report_sha,source_date) VALUES (%s,%s,%s) "
                       "ON DUPLICATE KEY UPDATE active_report_sha=VALUES(active_report_sha),source_date=VALUES(source_date)",(ik,rsha,meta["date"]))
        db.commit()
    except BaseException:db.rollback();raise
    return {"status":"published","original_archive_unchanged":True,"editions":[v[3] for v in versions]}
