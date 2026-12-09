"""Map the installed mapper/extractor to a source-preserving document graph."""
from pathlib import Path
from collections import Counter,defaultdict
from core import *
def issue_from_mapping(m):
 s=m["settings"];i=s["issue"]
 return {"publisher":str(i["publisher"]),"edition":str(i["edition"]),"kind":str(i["kind"]),"date":date.fromisoformat(i["issue_date"]).isoformat(),"pdf_sha256":s["pdf_sha256"]}
def issue_id(i):return digest([i[k] for k in ("publisher","kind","edition","date","pdf_sha256")])[:32]
def graph(mapping_path,extraction_path,pdf=None):
 m,e=read(mapping_path),read(extraction_path);mapping_hash=sha(mapping_path);i=issue_from_mapping(m);s=m["settings"];ex=e["issue"]
 if ex["pdf_sha256"]!=i["pdf_sha256"] or any(ex.get(k)!=i[k] for k in ("publisher","edition","kind")) or ex.get("issue_date")!=i["date"]:raise ValueError("Extraction/mapping identity mismatch")
 if ex.get("mapping_sha256")!=mapping_hash:raise ValueError("Extraction was not generated from this mapping")
 source=Path(pdf or m["source_pdf"]);verify_hash(source,i["pdf_sha256"])
 nodes={};by_page={};flags=[]
 for p in m["pages"]:
  n=int(p["number"]);size=p["size"]
  if n in by_page or n<1:raise ValueError("Duplicate/invalid page")
  by_page[n]=size
  for r in p["regions"]:
   rid=r["id"]
   if rid in nodes:raise ValueError("Repeated region")
   b=r.get("bbox_normalized") or [v/size[k%2] for k,v in enumerate(r["bbox"])]
   pp=rect(b);kind=KINDS.get(r.get("kind"),"other")
   if r.get("kind") in ROLES:kind=r["kind"]
   nodes[rid]={"id":rid,"page":n,"polygon":pp,"role":kind,"raw_text":r.get("text",""),"source_region":rid,"text_source":r.get("text_source"),"ocr_confidence":r.get("ocr_confidence"),"review_reason":r.get("review_reason"),"lines":r.get("ocr_lines",[]),"mapping_owner":r.get("article_id"),"evidence":{"pdf_sha256":i["pdf_sha256"],"mapping_sha256":mapping_hash,"region_id":rid}}
 articles=[];edges=[];owners=defaultdict(set)
 def bind(src,role,owner):
  rid=src["region_id"]
  if rid not in nodes:raise ValueError("Extraction source region missing: "+rid)
  nd=nodes[rid]
  if nd["page"]!=src["page"]:raise ValueError("Source page mismatch")
  if src.get("bbox_normalized") and max(abs(a-b) for a,b in zip(bounds(nd["polygon"]),src["bbox_normalized"]))>1e-5:raise ValueError("Source geometry mismatch")
  owners[rid].add(owner)
  ref={"node":rid,"role":role,"page":nd["page"],"polygon":nd["polygon"],"text":nd["raw_text"]}
  edges.append({"type":"belongs-to-article","source":rid,"target":owner,"evidence":"existing_extraction_region"})
  return ref
 for a in e["articles"]:
  aid=a["id"];refs=[];body=[];pairs=[];ownflags=[]
  head=bind(a["headline_source"],"headline",aid);head["text"]=a["headline"];refs.append(head)
  for c in sorted(a["chunks"],key=lambda c:c["position"]):
   for sr in c["source_regions"]:
    nd=nodes.get(sr["region_id"],{})
    role="subheading" if nd.get("role")=="headline" else "body"
    rf=bind(sr,role,aid)
    # existing source span is authoritative: do not fabricate transcription.
    text=c["text"];start,end=sr.get("start"),sr.get("end")
    if isinstance(start,int) and isinstance(end,int) and 0<=start<=end<=len(text):rf["text"]=text[start:end]
    elif len(c["source_regions"])==1:rf["text"]=text
    else:ownflags.append("missing_chunk_span");rf["text"]=nd.get("raw_text","")
    refs.append(rf);body.append(rf)
  for x in a.get("assets",[]):
   ph=bind(x,"photo",aid);refs.append(ph)
   cap=x.get("caption")
   if isinstance(cap,dict) and (cap.get("region_id") or isinstance(cap.get("source"),dict)):
    cs=cap.get("source",cap);cr=bind(cs,"caption",aid);cr["text"]=cap.get("text",cr["text"]);refs.append(cr)
    pairs.append([ph["node"],cr["node"]]);edges.append({"type":"caption-of","source":cr["node"],"target":ph["node"],"evidence":"existing_extraction"})
   elif cap:ownflags.append("caption_without_region_evidence")
  for l,r in zip(body,body[1:]):
   edges.append({"type":"reading-order","source":l["node"],"target":r["node"],"evidence":"existing_chunk_order"})
   if l["page"]!=r["page"]:edges.append({"type":"continues-on-page","source":l["node"],"target":r["node"],"evidence":"existing_chunk_order"})
  if not body:ownflags.append("no_body")
  if len({r["node"] for r in refs})!=len(refs):ownflags.append("duplicated_region")
  articles.append({"id":aid,"candidate_id":a["candidate_id"],"regions":refs,"order":[r["node"] for r in body],"photo_caption_pairs":pairs,"text":a["headline"]+"\n"+"\n".join((str(c["subheading"])+"\n" if c.get("subheading") else "")+c["text"] for c in sorted(a["chunks"],key=lambda c:c["position"])),"flags":ownflags,"status":"existing_accepted_not_ground_truth"})
 for rid,ids in owners.items():
  if len(ids)>1:
   flags.append({"region":rid,"reason":"competing_article_owners","articles":sorted(ids)})
   for a in articles:
    if a["id"] in ids:a["flags"].append("competing_article_owners")
 for n in nodes.values():
  if n.get("review_reason") or (n["role"] in NEWS_ROLES and n["id"] not in owners):
   flags.append({"region":n["id"],"reason":n.get("review_reason") or "unassigned_candidate"})
 return {"schema":"super-document-graph-v1","issue":i,"issue_id":issue_id(i),"source_pdf":str(source.resolve()),"source_pages":ex["source_pages"],"mapped_pages":sorted(by_page),"mapping_sha256":mapping_hash,"extraction_sha256":sha(extraction_path),"mapping":str(Path(mapping_path).resolve()),"extraction":str(Path(extraction_path).resolve()),"model":s.get("parameters",{}).get("model_sha256"),"nodes":list(nodes.values()),"edges":edges,"articles":articles,"review":flags,"source_review":e.get("review",[]),"production_changed":False}
def route(g,audit=None):
 # Risk classifier and correction suggestions only; raw text unchanged.
 amap=defaultdict(list)
 if audit:
  if audit.get("source",{}).get("pdf_sha256")!=g["issue"]["pdf_sha256"] or audit.get("source",{}).get("candidate_mapping_sha256")!=g["mapping_sha256"]:raise ValueError("OCR audit mapping/PDF mismatch")
  for x in audit.get("samples",[]):amap[x["region_id"]].append(x)
 rows=[]
 for n in g["nodes"]:
  if n["role"] not in TEXT_ROLES:continue
  t=n["raw_text"];risk=[];c=n.get("ocr_confidence")
  if nums(t):risk.append("numeric_span")
  if c is not None and c<75:risk.append("low_ocr_confidence")
  if n.get("review_reason"):risk.append("held_region")
  if "\ufffd" in t or (t and unicodedata.category(t[0]).startswith("M")):risk.append("invalid_or_uncertain_unicode")
  a=amap[n["id"]];disputed=[x for x in a if x.get("status") not in ("independent_agreement",)]
  if disputed:risk.append("independent_disagreement_or_proposal")
  decision="preserve_existing_unverified"
  if risk:decision="review_or_escalate"
  rows.append({"region":n["id"],"page":n["page"],"risk":risk,"reader_requests":["paddle_independent","numeric_crop"] if "numeric_span" in risk else ["paddle_independent"] if risk else [],"observed_audit":a,"decision":decision,"source":n["evidence"]})
 return {"schema":"super-risk-routing-v1","issue_id":g["issue_id"],"mapping_sha256":g["mapping_sha256"],"regions":rows,"summary":dict(Counter(x["decision"] for x in rows)),"automatic_corrections":0,"production_changed":False}
