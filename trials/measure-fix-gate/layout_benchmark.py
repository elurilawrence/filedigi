"""Publisher-neutral compare layout block proposals from Heron or other readers.

External engines supply normalized source polygons and role labels; no model
is selected based on publisher. Actual inference for external engines is
explicitly outside this adapter.
"""
from core import *
from dataset import load_dataset,refs
from collections import Counter,defaultdict
def baseline(folder,paths,split):
 m=load_dataset(folder);by={}
 from graph import graph as rebuild
 for path in paths:
  g=read(path)
  if rebuild(g["mapping"],g["extraction"],g["source_pdf"])!=g:raise ValueError("Graph evidence changed")
  if g["issue_id"] in by:raise ValueError("Duplicate graph")
  by[g["issue_id"]]=g
 result=[]
 for p in m["pages"]:
  if p["split"]!=split:continue
  g=by.get(p["issue_id"],{})
  rs=[{"id":x["id"],"role":x["role"],"polygon":x["polygon"]} for x in g.get("nodes",[]) if x["page"]==p["page"]]
  result.append({"id":p["id"],"image_sha256":p["image_sha256"],"regions":rs})
 return {"schema":"super-layout-predictions-v1","dataset_sha256":sha(folder/"dataset.json"),"split":split,"engine":"existing_heron_mapping","pages":result}
def score(folder,pred,split):
 m=load_dataset(folder);r=refs(folder,"pages",split);p=read(pred)
 if p.get("schema")!="super-layout-predictions-v1" or p["dataset_sha256"]!=sha(folder/"dataset.json") or p["split"]!=split:raise ValueError("Layout dataset/split mismatch")
 b={x["id"]:x for x in p["pages"]};a={x["id"]:x for x in r["records"]}
 if len(b)!=len(p["pages"]) or set(b)-set(a):raise ValueError("Duplicate/out-of-split layout page")
 count=defaultdict(Counter);rows=[]
 for page,x in a.items():
  y=b.get(page,{"regions":[],"image_sha256":x["image_sha256"]})
  if y["image_sha256"]!=x["image_sha256"]:raise ValueError("Layout image identity mismatch")
  for z in y["regions"]:
   polygon(z["polygon"])
   if z["role"] not in ROLES:raise ValueError("Invalid layout role")
  for role in ROLES:
   left={z["id"]:z for z in x["regions"] if z["role"]==role};right={z["id"]:z for z in y["regions"] if z["role"]==role}
   if len({z["id"] for z in y["regions"]})!=len(y["regions"]):raise ValueError("Duplicate predicted block ID")
   edges={i:[j for j in right if iou([left[i]["polygon"]],[right[j]["polygon"]])>=.5] for i in left}
   mat=matching(left,right,edges)
   for dst in (count[role],count["all"]):dst.update(reference=len(left),predicted=len(right),correct=len(mat))
   rows.append({"page":page,"role":role,"reference":len(left),"predicted":len(right),"correct":len(mat)})
 def mscore(c):return dict(c)|{"precision_pct":pct(c["correct"],c["predicted"]),"recall_pct":pct(c["correct"],c["reference"]),"f1_pct":pct(2*c["correct"],c["reference"]+c["predicted"])}
 return {"schema":"super-layout-score-v1","engine":p["engine"],"iou_threshold":.5,"dataset_sha256":p["dataset_sha256"],"reference_sha256":sha(folder/f"references-pages-{split}.json"),"split":split,"by_role":{k:mscore(v) for k,v in count.items()},"pages":rows,"production_eligible":False,"note":"Block-level layout score, not strict complete article F1."}
