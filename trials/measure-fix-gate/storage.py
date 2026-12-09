"""Read-only, exact MySQL reconciliation for complete existing extraction reports."""
from core import *
from collections import defaultdict
import sys
def expected(e):
 i=e["issue"];iid=i["id"]
 if not i.get("complete"):raise ValueError("Refusing incomplete extraction as stored-issue authority")
 o={"newspaper_issues":[[i["id"],i["publisher"],i["kind"],i["edition"],i["issue_date"],i.get("source_url"),i["source_pdf"],i["pdf_sha256"],i["mapping_path"],i["mapping_sha256"],i["source_pages"]]],"newspaper_articles":[],"newspaper_chunks":[],"newspaper_assets":[],"newspaper_review":[]}
 for a in e["articles"]:
  o["newspaper_articles"].append([a["id"],iid,a["candidate_id"],a["headline"],a["headline_source"],a["pages"]])
  for c in a["chunks"]:o["newspaper_chunks"].append([c["id"],a["id"],c["position"],c["subheading"],c["text"],c["pages"],c["source_regions"]])
  for x in a["assets"]:o["newspaper_assets"].append([a["id"],x["region_id"],x["file"],{k:v for k,v in x.items() if k not in {"file","caption"}},x["caption"] or None])
 for n,r in enumerate(e["review"],1):o["newspaper_review"].append([iid,n,r["type"],r["reason"],r])
 return o
SQL={
"newspaper_issues":("SELECT issue_id,publisher,edition_kind,edition,issue_date,source_url,source_pdf,pdf_sha256,mapping_path,mapping_sha256,source_pages FROM newspaper_issues WHERE issue_id=%s",()),
"newspaper_articles":("SELECT article_id,issue_id,candidate_id,headline,headline_source,pages FROM newspaper_articles WHERE issue_id=%s",(4,5)),
"newspaper_chunks":("SELECT c.chunk_id,c.article_id,c.chunk_number,c.subheading,c.chunk_text,c.pages,c.source_regions FROM newspaper_chunks c JOIN newspaper_articles a ON c.article_id=a.article_id WHERE a.issue_id=%s",(5,6)),
"newspaper_assets":("SELECT x.article_id,x.region_id,x.photo_path,x.photo_source,x.caption FROM newspaper_assets x JOIN newspaper_articles a ON x.article_id=a.article_id WHERE a.issue_id=%s",(3,4)),
"newspaper_review":("SELECT issue_id,item_number,item_type,reason,evidence FROM newspaper_review WHERE issue_id=%s",(4,))
}
def reconcile(want,actual):
 from collections import Counter
 checks={}
 for table,rows in want.items():
  a=Counter(digest(x) for x in rows);b=Counter(digest(x) for x in actual.get(table,[]))
  checks[table]={"expected":len(rows),"found":sum(b.values()),"exact":sum((a&b).values()),"missing_or_changed_hashes":list((a-b).elements()),"unexpected_or_changed_hashes":list((b-a).elements()),"verified":a==b}
 return checks
def audit(root,paths):
 sys.path.insert(0,str(root/"article-extractor/newspaper-extraction"));sys.path.insert(0,str(root))
 from mysql_store import connect
 results=[];seen=set()
 c=connect()
 try:
  with c.cursor() as cur:
   cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
   cur.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
   for p in paths:
    e=read(p);i=e["issue"];iid=i["id"]
    if iid in seen:raise ValueError("Duplicate issue input")
    seen.add(iid)
    verify_hash(within(i["source_pdf"],root),i["pdf_sha256"])
    verify_hash(within(i["mapping_path"],root),i["mapping_sha256"])
    w=expected(e);actual={}
    for n,(sql,js) in SQL.items():
     cur.execute(sql,(iid,));rows=[]
     for row in cur.fetchall():
      vals=list(row)
      for j in js:
       if vals[j] is not None and isinstance(vals[j],(str,bytes)):vals[j]=json.loads(vals[j])
      vals=[v.isoformat() if isinstance(v,date) else v for v in vals]
      rows.append(vals)
     actual[n]=rows
    checks=reconcile(w,actual)
    # These hashes audit exact persisted record content and provenance, NOT
    # whether the printed source was transcribed correctly.
    results.append({"issue_id":iid,"extraction_sha256":sha(p),"checks":checks,"verified":all(x["verified"] for x in checks.values()),"source_photo_files_missing":[x["file"] for a in e["articles"] for x in a["assets"] if not (root/Path(x["file"])).is_file()]})
 finally:c.rollback();c.close()
 return {"schema":"super-storage-audit-v1","read_only":True,"issues":results,"all_records_match":bool(results) and all(x["verified"] and not x["source_photo_files_missing"] for x in results),"note":"Exact stored rows only; independent source text and photo correctness requires human reference. No INSERT/UPDATE/DELETE executed."}
