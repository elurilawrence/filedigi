"""Verified archival sampling, source images, Label Studio tasks, frozen references."""
from core import *
from graph import issue_from_mapping,issue_id
from collections import Counter,defaultdict
from contextlib import closing
import sys
def render(pdf,n,dpi):
 import pypdfium2 as pd
 with pd.PdfDocument(str(pdf)) as d:
  if not 1<=n<=len(d):raise ValueError("Page out of range")
  with closing(d[n-1]) as p:
   with closing(p.render(scale=min(dpi/72,4400/max(p.get_size())))) as b:return b.to_pil().convert("RGB").copy()
def pages_in(pdf):
 import pypdfium2 as pd
 with pd.PdfDocument(str(pdf)) as d:return len(d)
def pixelhash(im):
 h=sha256(str(im.size).encode());h.update(im.tobytes());return h.hexdigest()
def dhash(im):
 from PIL import Image
 px=list(im.convert("L").resize((9,8),Image.Resampling.LANCZOS).getdata())
 return sum(int(px[y*9+x]>px[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
def reports(root,paths):
 # Use the exact existing acquisition integrity verifier, not status alone.
 sys.path.insert(0,str(Path(__file__).parent/"collection-pipeline"))
 sys.path.insert(0,str(root))
 from handoff import basic_validate
 from common import prior_collection_root
 from acquisition import inspect_pdf
 sources=[];held=[]
 for rp in paths:
  p=within(rp,root);d=read(p);day=date.fromisoformat(d["issue_date_ist"]).isoformat()
  if d.get("catalog_only"):raise ValueError("Catalogue-only input")
  allowed=[root/"downloads"];old=prior_collection_root(root,p)
  if old:allowed.append(old)
  for row in d["editions"]:
   try:
    if d.get("schema")=="super-pipeline-handoff-v1":
     # Handoff report already verified original/recovery manifests. Recheck
     # source hash, PDF structure and count. Explicitly require it to be a
     # genuine report under the unified trial run tree.
     within(p,root/"trials/super-pipeline/runs")
     pp=within(root/Path(row["file"]),root)
     if not any(pp.is_relative_to(x.resolve()) for x in [root/"downloads",root/"trials/super-pipeline/runs",root/"trials/universal-collection/runs"]):raise ValueError("Non-archive PDF")
     if row.get("origin") not in {"existing_verified_archive","recoverable_trial_candidate"}:raise ValueError("Unknown handoff origin")
     verify_hash(pp,row["sha256"])
     if len(inspect_pdf(pp,row["pages"]))!=row["pages"]:raise ValueError("Count mismatch")
     good=row
    else:good=basic_validate(row,root,allowed,day,inspect_pdf)
    i={"publisher":good["publisher"],"edition":good["edition"],"kind":good["kind"],"date":day,"pdf_sha256":good["sha256"]}
    sources.append({"source":good.get("source"),"issue":i,"issue_id":issue_id(i),"pdf":str((root/Path(good["file"])).resolve()),"pages":good["pages"],"acquisition":"verified_report","report":str(p),"report_sha256":sha(p)})
   except (KeyError,TypeError,ValueError,OSError) as ex:held.append({"publisher":row.get("publisher"),"edition":row.get("edition"),"date":day,"status":row.get("status"),"reason":type(ex).__name__+":"+str(ex)[:140]})
 return sources,held

def map_sources(root,mapping_paths):
 ms=[];src=[]
 for path in mapping_paths:
  p=within(path,root);m=read(p);i=issue_from_mapping(m);pdf=within(m["source_pdf"],root);verify_hash(pdf,i["pdf_sha256"])
  ms.append((p,m));src.append({"source":m["settings"]["issue"].get("source"),"issue":i,"issue_id":issue_id(i),"pdf":str(pdf),"pages":pages_in(pdf),"acquisition":"mapping_only_not_verified_acquisition","mapped":[x["number"] for x in m["pages"]],"mapping_sha256":sha(p)})
 return src,ms

def plan(sources,max_publishers,max_dates,max_pages):
 # One group per publisher/date, front/district/interior candidates.
 # Do NOT guess that an interior page really is classified or sports.
 g=defaultdict(list)
 for x in sources:g[x["issue"]["publisher"],x["issue"]["date"]].append(x)
 pubs=sorted({k[0] for k in g},key=lambda p:(-len({d for n,d in g if n==p}),digest(p)))[:max_publishers]
 result=[];used=set()
 for p in pubs:
  ds=sorted(d for n,d in g if n==p)[-max_dates:]
  for day in ds:
   rows=sorted(g[p,day],key=lambda r:digest(r["issue"]))
   for role in ("front","district","interior_candidate"):
    order=sorted(rows,key=lambda x:(0 if (x["issue"]["kind"]=="district")==(role=="district") else 1,digest(x["issue"])))
    for r in order:
     if role=="district" and r["issue"]["kind"]!="district":continue
     available=r.get("mapped",list(range(1,r["pages"]+1)))
     if role=="front":available=[1] if 1 in available else []
     elif role=="interior_candidate":available=[n for n in available if n>1];available=sorted(available,key=lambda n:digest([r["issue_id"],n]))
     for n in available:
      k=(r["issue_id"],n)
      if k not in used:
       used.add(k);result.append((r,n,role));break
     else:continue
     break
 return result[:max_pages]

def split_pages(records,holdout=()):
 # Co-group publisher/date, PDF, exact or near-duplicate pixels. Preserve
 # all issue provenance; no random crop leakage. Holdout overrides group.
 parent=list(range(len(records)))
 def find(a):
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  return a
 def join(i,j):parent[find(i)]=find(j)
 for i,a in enumerate(records):
  for j,b in enumerate(records[:i]):
   if ((a["issue"]["publisher"],a["issue"]["date"])==(b["issue"]["publisher"],b["issue"]["date"]) or a["issue"]["pdf_sha256"]==b["issue"]["pdf_sha256"] or a["pixel_sha256"]==b["pixel_sha256"] or (int(a["dhash"],16)^int(b["dhash"],16)).bit_count()<=4):join(i,j)
 groups=defaultdict(list)
 for i in range(len(records)):groups[find(i)].append(i)
 count=Counter();target={"train":.6*len(records),"dev":.2*len(records),"test":.2*len(records)}
 for inds in sorted(groups.values(),key=lambda v:(-len(v),digest(sorted(records[i]["id"] for i in v)))):
  hold=any(records[i]["issue"]["publisher"] in holdout for i in inds)
  split="test" if hold else max(target,key=lambda k:(target[k]-count[k],k=="train",k=="dev"))
  count[split]+=len(inds)
  group=digest(sorted(records[i]["id"] for i in inds))[:24]
  for i in inds:records[i].update(split=split,split_group=group)
 return dict(count)

PAGE_CONFIG='''<View><Header value="Mark every editorial block. Same article group key across pages of an issue. Pair key identical for matched photo and caption. Reading order is a positive unique integer per article; scope is complete or partial."/><Image name="image" value="$image" zoom="true"/><PolygonLabels name="role" toName="image">'''+''.join('<Label value="'+r+'"/>' for r in sorted(ROLES))+'''</PolygonLabels>
<TextArea name="article" toName="image" perRegion="true" rows="1" placeholder="article group key (editorial blocks)"/>
<TextArea name="order" toName="image" perRegion="true" rows="1" placeholder="reading order (text except caption)"/>
<TextArea name="transcription" toName="image" perRegion="true" rows="4" placeholder="printed text, not paraphrase"/>
<TextArea name="pair" toName="image" perRegion="true" rows="1" placeholder="matching photo/caption key; blank if no caption"/>
<TextArea name="scope" toName="image" perRegion="true" rows="1" placeholder="complete or partial (editorial blocks)"/>
<Choices name="page_type" toName="image" choice="single" required="true"><Choice value="front"/><Choice value="district"/><Choice value="classified"/><Choice value="sports"/><Choice value="other"/></Choices>
<Choices name="page_complete" toName="image" choice="single" required="true"><Choice value="all_editorial_annotated"/><Choice value="incomplete"/></Choices></View>'''
LINE_CONFIG='''<View><Image name="image" value="$image" zoom="true"/><TextArea name="transcription" toName="image" rows="3" required="true"/><Choices name="verified" toName="image" required="true" choice="single"><Choice value="verified"/><Choice value="unreadable"/></Choices></View>'''
def task(x,url):
 return {"data":{"mfg_id":x["id"],"image":url.rstrip("/")+"/"+x["image"],"image_sha256":x["image_sha256"],"split":x["split"]}}
def region_result(r,field,value):
 if field=="role":return {"id":r,"from_name":"role","to_name":"image","type":"polygonlabels","value":value}
 return {"id":r,"from_name":field,"to_name":"image","type":"textarea","value":{"text":[str(value)]}}
def prelabel(p,m):
 result=[]
 for r in m["regions"]:
  rid=r["id"];kind=KINDS.get(r["kind"],"other")
  b=r["bbox_normalized"] if "bbox_normalized" in r else [v/m["size"][k%2] for k,v in enumerate(r["bbox"])]
  result.append(region_result(rid,"role",{"points":[[x*100,y*100] for x,y in rect(b)],"polygonlabels":[kind]}))
  if r.get("text"):result.append(region_result(rid,"transcription",r["text"]))
  if r.get("article_id"):result.append(region_result(rid,"article",r["article_id"]))
 # Missing order, scope and pair must be supplied by human; not valid refs.
 return result

def build(root,folder,report_paths,mapping_paths,max_pages=60,max_lines=1000,max_publishers=10,max_dates=2,dpi=220,holdout=(),url="http://127.0.0.1:8791",explicit_pages=()):
 folder=newdir(folder,root/"trials/measure-fix-gate");(folder/"images").mkdir();(folder/"lines").mkdir()
 sources,held=reports(root,report_paths) if report_paths else ([],[])
 other,maps=map_sources(root,mapping_paths)
 # Prefer verified report metadata when both routes identify same issue.
 existing={x["issue_id"]:x for x in sources}
 for x in other:existing.setdefault(x["issue_id"],x)
 chosen=plan(list(existing.values()),max_publishers,max_dates,max_pages)
 for iid,n in explicit_pages:
  if iid not in existing:raise ValueError("Unknown explicit page issue")
  r=existing[iid]
  if not any(k["issue_id"]==iid and pn==n for k,pn,_ in chosen):chosen.append((r,n,"continuation_candidate"))
 if len(chosen)>240:raise ValueError("Too many selected pages including continuations")
 if not chosen:raise ValueError("No eligible PDF pages; see collection report and input verification")
 pages=[];mby={issue_id(issue_from_mapping(m)):m for _,m in maps}
 for r,n,role in chosen:
  pdf=Path(r["pdf"]);verify_hash(pdf,r["issue"]["pdf_sha256"])
  im=render(pdf,n,dpi);pid=digest([r["issue_id"],n])[:32];image="images/"+pid+".png";im.save(folder/image)
  pages.append({**r,"id":pid,"page":n,"page_type_candidate":role,"image":image,"image_sha256":sha(folder/image),"pixel_sha256":pixelhash(im),"dhash":f"{dhash(im):016x}","size":list(im.size)})
 splits=split_pages(pages,holdout)
 line_candidates=[]
 for p in pages:
  m=mby.get(p["issue_id"])
  if not m:continue
  mp=next((x for x in m["pages"] if x["number"]==p["page"]),None)
  if not mp:continue
  for r in mp["regions"]:
   for k,l in enumerate(r.get("ocr_lines",[])):
    b=[v/mp["size"][j%2] for j,v in enumerate(l["bbox"])]
    try:rect(b)
    except ValueError:continue
    lid=digest([p["pixel_sha256"],b])[:32]
    line_candidates.append({"id":lid,"page_id":p["id"],"split":p["split"],"split_group":p["split_group"],"issue_id":p["issue_id"],"bbox":b,"primary":l.get("text",""),"numeric":bool(nums(l.get("text",""))),"region_id":r["id"],"line":k})
 # Dedup exact crop geometry on identical page pixels; preserve a mixed
 # sample with half numeric enriched, rest deterministic general coverage.
 uniq={x["id"]:x for x in line_candidates};ordered=sorted(uniq.values(),key=lambda x:digest(x["id"]))
 numeric=[x for x in ordered if x["numeric"]][:max_lines//2]
 selected=(numeric+[x for x in ordered if x not in numeric])[:max_lines]
 from PIL import Image
 by={x["id"]:x for x in pages}
 for l in selected:
  p=by[l["page_id"]]
  with Image.open(folder/p["image"]) as im:
   w,h=im.size;x,y,X,Y=l["bbox"]
   crop=im.crop((math.floor(x*w),math.floor(y*h),math.ceil(X*w),math.ceil(Y*h)))
   l["image"]="lines/"+l["id"]+".png";crop.save(folder/l["image"])
  l["image_sha256"]=sha(folder/l["image"])
 manifest={"schema":"super-golden-dataset-v1","created_at":__import__("datetime").datetime.now().isoformat(),"target":{"pages":max_pages,"publishers":max_publishers,"dates_per_publisher":max_dates,"line_crops":max_lines},"dpi":dpi,"pages":pages,"lines":selected,"split_counts":splits,"holdout_publishers":list(holdout),"input_held":held,"production_changed":False,"note":"Page role candidates require human labels. Exact/near duplicate pages co-grouped. Mapping-only samples do not certify acquisition. No labels are verified."}
 write(folder/"dataset.json",manifest)
 (folder/"page_label_config.xml").write_text(PAGE_CONFIG);(folder/"line_label_config.xml").write_text(LINE_CONFIG)
 for split in ("train","dev","test"):
  tasks=[];lt=[]
  for p in pages:
   if p["split"]!=split:continue
   t=task(p,url);m=mby.get(p["issue_id"]);mp=next((x for x in m["pages"] if x["number"]==p["page"]),None) if m else None
   if split!="test" and mp:t["predictions"]=[{"model_version":"existing-mapping-draft","result":prelabel(p,mp)}]
   tasks.append(t)
  for l in selected:
   if l["split"]!=split:continue
   t=task(l,url)
   if split!="test":t["predictions"]=[{"model_version":"existing-ocr-draft","result":[region_result("line-text","transcription",l["primary"])]}]
   lt.append(t)
  write(folder/f"pages-{split}.json",tasks);write(folder/f"lines-{split}.json",lt)
 write(folder/"dataset_summary.json",{"pages":len(pages),"lines":len(selected),"publishers":len({p["issue"]["publisher"] for p in pages}),"dates":len({p["issue"]["date"] for p in pages}),"split_counts":splits,"label_status":"unannotated","publisher_date_groups":len({(p["issue"]["publisher"],p["issue"]["date"]) for p in pages}),"page_type_candidates":dict(Counter(p["page_type_candidate"] for p in pages)),"page_type_labels_verified":False,"target_shortfall":{"pages":max(0,max_pages-len(pages)),"line_crops":max(0,max_lines-len(selected))},"held_inputs":len(held),"production_eligible":False})
 return manifest
def load_dataset(folder):
 m=read(folder/"dataset.json")
 if m.get("schema")!="super-golden-dataset-v1":raise ValueError("Unknown dataset schema")
 for r in m["pages"]+m["lines"]:verify_hash(within(folder/r["image"],folder),r["image_sha256"])
 return m
def import_annotations(folder,exports,kind,split,reviewer,confirm_human):
 if not confirm_human or not reviewer.strip():raise ValueError("Explicit human review confirmation and reviewer required")
 m=load_dataset(folder);rows=m["pages" if kind=="pages" else "lines"];target={p["id"]:p for p in rows if p["split"]==split}
 if not target:raise ValueError("No tasks in requested split")
 results={}
 for path in exports:
  for t in read(path):
   ident=t.get("data",{}).get("mfg_id")
   if ident not in target:raise ValueError("Unknown or out-of-split annotation task")
   if ident in results:raise ValueError("Repeated annotation task")
   if t["data"].get("image_sha256")!=target[ident]["image_sha256"]:raise ValueError("Annotation image hash mismatch")
   if split=="test" and t.get("predictions"):raise ValueError("Test annotation must be blind (no predictions)")
   anns=[a for a in t.get("annotations",[]) if not a.get("was_cancelled") and a.get("result")]
   if len(anns)!=1:raise ValueError("Exactly one adjudicated human annotation per task required")
   rr=anns[0]["result"];data=defaultdict(dict);global_fields={}
   for r in rr:
    name=r.get("from_name");v=r.get("value",{})
    if name not in {"role","article","order","transcription","pair","scope","page_type","page_complete","verified"}:raise ValueError("Unknown control")
    if name in {"page_type","page_complete","verified"} or kind=="lines":
     if name in global_fields:raise ValueError("Duplicate global field")
     global_fields[name]=v
    else:
     rid=r.get("id")
     if not rid or name in data[rid]:raise ValueError("Missing or duplicate result id")
     data[rid][name]=v
   def choice(name):
    vals=global_fields.get(name,{}).get("choices",[])
    return vals[0] if len(vals)==1 else None
   def value(d,name):
    x=d.get(name,{}).get("text",[])
    return x[0].strip() if len(x)==1 and isinstance(x[0],str) else ""
   if kind=="lines":
    status=choice("verified")
    if status not in {"verified","unreadable"}:raise ValueError("Missing line review decision")
    txt=value(global_fields,"transcription")
    if status=="verified" and not txt:raise ValueError("Empty verified transcription")
    results[ident]={"id":ident,"status":status,"text":txt,"image_sha256":target[ident]["image_sha256"]}
    continue
   role=choice("page_type")
   if choice("page_complete")!="all_editorial_annotated" or role not in {"front","district","sports","classified","other"}:raise ValueError("Page annotation incomplete")
   reg=[]
   for rid,d in data.items():
    v=d.get("role",{});roles=v.get("polygonlabels",[])
    if len(roles)!=1 or roles[0] not in ROLES:raise ValueError("Invalid region role")
    r=roles[0];p=polygon([[x/100,y/100] for x,y in v["points"]])
    a=value(d,"article");txt=value(d,"transcription");scope=value(d,"scope");order=value(d,"order");pair=value(d,"pair")
    if r in NEWS_ROLES and (not a or scope not in {"complete","partial"}):raise ValueError("Editorial region lacks article key or scope")
    if r in TEXT_ROLES and not txt:raise ValueError("Text transcription required")
    if r in TEXT_ROLES-{"caption"} and (not order.isdecimal() or int(order)<1):raise ValueError("Positive integer reading order required")
    if r=="caption" and not pair:raise ValueError("Caption requires photo pair key")
    reg.append({"id":ident+":"+rid,"page":target[ident]["page"],"polygon":p,"role":r,"article":a,"text":txt,"order":int(order) if order.isdecimal() else None,"pair":pair,"scope":scope})
   results[ident]={"id":ident,"page_type":role,"page":target[ident]["page"],"issue_id":target[ident]["issue_id"],"image_sha256":target[ident]["image_sha256"],"regions":reg}
 missing=set(target)-set(results)
 if missing:raise ValueError(f"Missing {len(missing)} tasks; cannot freeze incomplete split")
 if kind=="pages":
  groups=defaultdict(list)
  for p in results.values():
   for b in p["regions"]:
    if b["role"] in NEWS_ROLES:groups[p["issue_id"],b["article"]].append(b)
  for (iid,k),rs in groups.items():
   scope={b["scope"] for b in rs}
   if len(scope)!=1:raise ValueError("Inconsistent scope across article")
   seq=[b["order"] for b in rs if b["role"] in TEXT_ROLES-{"caption"}]
   if len(seq)!=len(set(seq)) or sorted(seq)!=list(range(1,len(seq)+1)):raise ValueError("Reading order must be unique and contiguous")
   if scope=={"complete"} and (sum(b["role"]=="headline" for b in rs)!=1 or not any(b["role"] in {"body","continuation"} for b in rs)):raise ValueError("Complete article needs one headline and a body")
   pairs=defaultdict(list)
   for b in rs:
    if b["pair"]:pairs[b["pair"]].append(b["role"])
   if any(sorted(v)!=["caption","photo"] for v in pairs.values()):raise ValueError("Photo/caption pairing is not one-to-one")
 result={"schema":"super-human-reference-v1","dataset_sha256":sha(folder/"dataset.json"),"kind":kind,"split":split,"reviewer":reviewer,"human_attested":True,"blind":split=="test","records":list(results.values()),"exports":[{"path":str(x),"sha256":sha(x)} for x in exports]}
 dest=folder/f"references-{kind}-{split}.json"
 if dest.exists():raise ValueError("Frozen references already exist; create a new version of the dataset")
 write(dest,result)
 write(dest.with_suffix(".lock.json"),{"references_sha256":sha(dest),"dataset_sha256":result["dataset_sha256"]})
 return dest
def refs(folder,kind,split):
 p=folder/f"references-{kind}-{split}.json";lock=read(p.with_suffix(".lock.json"));verify_hash(p,lock["references_sha256"]);verify_hash(folder/"dataset.json",lock["dataset_sha256"])
 r=read(p)
 if r.get("schema")!="super-human-reference-v1" or r["kind"]!=kind or r["split"]!=split or not r.get("human_attested"):raise ValueError("Not a reviewed reference")
 return r
