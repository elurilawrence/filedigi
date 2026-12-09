"""Strict article F1, coverage, OCR and paired non-regression gates."""
from core import *
from dataset import load_dataset,refs
from collections import defaultdict,Counter

def reference_articles(ref):
 g=defaultdict(list)
 for p in ref["records"]:
  for b in p["regions"]:
   if b["role"] in NEWS_ROLES:g[p["issue_id"],b["article"]].append({**b,"node":b["id"]})
 out=defaultdict(list)
 for (iid,k),rs in g.items():
  order=sorted([b for b in rs if b["role"] in TEXT_ROLES-{"caption"}],key=lambda b:b["order"])
  pairs=defaultdict(dict)
  for b in rs:
   if b["pair"]:pairs[b["pair"]][b["role"]]=b["node"]
  out[iid].append({"id":k,"regions":rs,"order":[b["node"] for b in order if b["role"]!="headline"],"photo_caption_pairs":[[v["photo"],v["caption"]] for v in pairs.values()],"text":"\n".join(b["text"] for b in order),"scope":rs[0]["scope"]})
 return out

def compare(a,b,limits):
 # Exact page-space union boundary. Strict role and region matching for
 # ownership/order; split/merge mismatches remain failures (not guessed).
 u=page_iou(a["regions"],b["regions"])
 if u<limits["boundary_iou"]:return {"boundary_iou":u,"correct":False,"failures":["boundary"]}
 ar={r["node"]:r for r in a["regions"]};br={r["node"]:r for r in b["regions"]}
 edges={}
 # Per-region overlap threshold distinct from article boundary IoU.
 for r in ar:
  edges[r]=[q for q in br if ar[r]["role"]==br[q]["role"] and ar[r]["page"]==br[q]["page"] and iou([ar[r]["polygon"]],[br[q]["polygon"]])>=limits["region_iou"]]
 mat=matching(ar,br,edges);owned=len(mat)==len(ar)==len(br)
 order=owned and [mat.get(r) for r in a["order"]]==b["order"]
 pairs=owned and {tuple(mat.get(x) for x in v) for v in a["photo_caption_pairs"]}=={tuple(v) for v in b["photo_caption_pairs"]}
 scores=text_scores(a["text"],b["text"])
 # Numbers and text in captions matter separately; don't silently omit them.
 cap_ok=owned and all(norm(ar[r]["text"])==norm(br[q]["text"]) for r,q in mat.items() if ar[r]["role"]=="caption")
 failures=[]
 for label,ok in [("ownership",owned),("reading_order",order),("photo_caption",pairs and cap_ok),("text_cer",scores["cer"]<=limits["max_cer"]),("numbers",scores["numbers_exact"]),("source_graph",not b.get("flags")),("complete_article",a["scope"]=="complete" and not b.get("partial_scope"))]:
  if not ok:failures.append(label)
 return {"boundary_iou":u,"correct":not failures,"ownership":owned,"order":order,"photo_caption":pairs and cap_ok,"text":scores,"failures":failures}
def count_metrics(tp,ref,pred):
 return {"correct":tp,"reference":ref,"predicted":pred,"missed_or_incorrect":ref-tp,"false_or_incorrect":pred-tp,"precision_pct":pct(tp,pred),"recall_pct":pct(tp,ref),"article_f1_pct":pct(2*tp,ref+pred)}
def evaluate(folder,graph_paths,split="test"):
 m=load_dataset(folder);r=refs(folder,"pages",split)
 selected=defaultdict(set);pub={};page_type={}
 for p in m["pages"]:
  if p["split"]==split:selected[p["issue_id"]].add(p["page"]);pub[p["issue_id"]]=p["issue"]["publisher"]
 for p in r["records"]:page_type[p["issue_id"],p["page"]]=p["page_type"]
 reference=reference_articles(r);graphs={}
 for path in graph_paths:
  g=read(path);iid=g["issue_id"]
  if iid not in selected:raise ValueError("Prediction outside evaluated split")
  if iid in graphs:raise ValueError("Duplicate predicted issue graph")
  verify_hash(g["source_pdf"],g["issue"]["pdf_sha256"]);verify_hash(g["mapping"],g["mapping_sha256"]);verify_hash(g["extraction"],g["extraction_sha256"])
  # A graph cannot be edited independently of its original extraction.
  from graph import graph as rebuild
  if rebuild(g["mapping"],g["extraction"],g["source_pdf"])!=g:raise ValueError("Graph changed relative to mapping/extraction evidence")
  graphs[iid]=g
 limits={"boundary_iou":.9,"region_iou":.5,"max_cer":.02}
 groups=defaultdict(Counter);rows=[];counts=Counter();complete_pages=0;missing_pages=[]
 for iid,pages in selected.items():
  raw=graphs.get(iid,{});covered=set(raw.get("mapped_pages",[]))&pages;complete_pages+=len(covered)
  missing_pages.extend([{"issue":iid,"page":p} for p in pages-covered])
  a=reference.get(iid,[]);b=[]
  for article in raw.get("articles",[]):
   rr=[x for x in article["regions"] if x["page"] in pages]
   if not rr:continue
   partial=len(rr)!=len(article["regions"])
   # Preserve prediction whole text: cannot pass full correctness if only
   # partially inside source sample. All unsampled continuations held.
   b.append({**article,"regions":rr,"partial_scope":partial})
  edges=defaultdict(list);details={}
  for x in a:
   for y in b:
    if not {z["page"] for z in x["regions"]}&{z["page"] for z in y["regions"]}:continue
    z=compare(x,y,limits)
    details[x["id"],y["id"]]=z
    if z["correct"]:edges[x["id"]].append(y["id"])
  mat=matching([x["id"] for x in a],[x["id"] for x in b],edges)
  # Every partial reference remains in denominator; report separately so
  # full correctness is not manufactured from a cropped article.
  failures=[]
  for x in a:
   if x["id"] in mat:continue
   cand=[(y["id"],details[x["id"],y["id"]]) for y in b if (x["id"],y["id"]) in details]
   best=max(cand,key=lambda z:z[1]["boundary_iou"],default=(None,{"failures":["missing_prediction"]}))
   failures.append({"reference":x["id"],"candidate":best[0],"diagnostic":best[1]})
  row=count_metrics(len(mat),len(a),len(b))|{"issue_id":iid,"publisher":pub[iid],"partial_references":sum(x["scope"]!="complete" for x in a),"matched":mat,"failed_reference_diagnostics":failures,"unmatched_predictions":[x["id"] for x in b if x["id"] not in mat.values()],"pages_expected":len(pages),"pages_covered":len(covered)}
  rows.append(row)
  for dest in (counts,groups[pub[iid]]):
   for key in ("correct","reference","predicted","partial_references","pages_expected","pages_covered"):dest[key]+=row[key]
 total=count_metrics(counts["correct"],counts["reference"],counts["predicted"])
 return {"schema":"super-strict-article-score-v1","dataset_sha256":sha(folder/"dataset.json"),"references_sha256":sha(folder/f"references-pages-{split}.json"),"split":split,"limits":limits,"metrics":total,"page_coverage_pct":pct(complete_pages,sum(len(x) for x in selected.values())),"missing_pages":missing_pages,"partial_references":counts["partial_references"],"per_publisher":{p:count_metrics(v["correct"],v["reference"],v["predicted"])|{"page_coverage_pct":pct(v["pages_covered"],v["pages_expected"])} for p,v in groups.items()},"issues":rows,"graphs":[{"file":str(p),"sha256":sha(p)} for p in graph_paths],"production_eligible":False,"note":"Strict complete-article count; partial references counted as not fully correct. Evaluation is limited to frozen sampled pages. Imported human attestation is required; no claim of independent auditing of the reviewer."}

def line_score(folder,split,prediction=None):
 m=load_dataset(folder);r=refs(folder,"lines",split);ls={x["id"]:x for x in m["lines"] if x["split"]==split}
 pred=read(prediction) if prediction else None
 if pred and (pred.get("dataset_sha256")!=sha(folder/"dataset.json") or pred.get("split")!=split):raise ValueError("Line prediction dataset/split mismatch")
 totals=Counter();errors=[]
 for row in r["records"]:
  if row["status"]!="verified":totals["unreadable"]+=1;continue
  l=ls[row["id"]]
  if pred:
   v=pred["rows"].get(row["id"],{});ok=v.get("status")=="ok" and v.get("image_sha256")==l["image_sha256"];text=v.get("text","") if ok else ""
   if not ok:totals["failed_readings"]+=1
  else:text=l["primary"]
  t=text_scores(row["text"],text);totals["lines"]+=1;totals["exact"]+=norm(text)==norm(row["text"])
  for k in ("char_edits","chars","word_edits","words"):totals[k]+=t[k]
  if t["grapheme"]:
   totals["grapheme_edits"]+=t["grapheme"]["edits"];totals["grapheme_units"]+=t["grapheme"]["units"]
  if nums(row["text"]) or nums(text):totals["numeric_lines"]+=1;totals["numeric_exact"]+=t["numbers_exact"]
  if norm(text)!=norm(row["text"]):errors.append({"id":row["id"],"score":t})
 return {"schema":"super-line-score-v1","dataset_sha256":sha(folder/"dataset.json"),"reference_sha256":sha(folder/f"references-lines-{split}.json"),"split":split,"engine":pred.get("engine") if pred else "existing_mapped","counts":dict(totals),"cer_pct":pct(totals["char_edits"],totals["chars"]),"wer_pct":pct(totals["word_edits"],totals["words"]),"grapheme_error_pct":pct(totals["grapheme_edits"],totals["grapheme_units"]),"line_exact_pct":pct(totals["exact"],totals["lines"]),"numeric_exact_pct":pct(totals["numeric_exact"],totals["numeric_lines"]),"errors":errors,"note":"Selected mapped OCR crops; not page-wide coverage. Missing readings count as empty text."}

def gate(folder,baseline,candidate,target=90):
 m=load_dataset(folder);ref=refs(folder,"pages","test");base=read(baseline);cand=read(candidate)
 if any(x.get("dataset_sha256")!=sha(folder/"dataset.json") or x.get("references_sha256")!=sha(folder/"references-pages-test.json") or x.get("split")!="test" for x in (base,cand)):raise ValueError("Compare on the same frozen test dataset and labels")
 for score_obj in (base,cand):
  for item in score_obj["graphs"]:verify_hash(item["file"],item["sha256"])
  if evaluate(folder,[Path(item["file"]) for item in score_obj["graphs"]],"test")!=score_obj:raise ValueError("Score differs from recomputed source evidence")
 if base["limits"]!=cand["limits"] or base["metrics"]["reference"]!=cand["metrics"]["reference"]:raise ValueError("Incomparable benchmark")
 reasons=[];test=[p for p in m["pages"] if p["split"]=="test"]
 if len(m["pages"])<60 or len({p["issue"]["publisher"] for p in m["pages"]})<10 or len({p["issue"]["date"] for p in m["pages"]})<2:reasons.append("initial_dataset_coverage_not_met")
 bypub=defaultdict(set)
 for p in m["pages"]:bypub[p["issue"]["publisher"]].add(p["issue"]["date"])
 if sum(len(days)>=2 for days in bypub.values())<10:reasons.append("ten_publishers_two_dates_not_met")
 if not m["holdout_publishers"] or not set(m["holdout_publishers"])<={p["issue"]["publisher"] for p in test}:reasons.append("unseen_publisher_holdout_missing")
 if any(x.get("split")=="train" and x["issue"]["publisher"] in m["holdout_publishers"] for x in m["pages"]):reasons.append("holdout_leakage")
 if len(m["lines"])<1000:reasons.append("initial_line_dataset_coverage_not_met")
 if cand["partial_references"]:reasons.append("unresolved_partial_reference_articles")
 if cand["page_coverage_pct"]!=100:reasons.append("incomplete_prediction_coverage")
 for metric in ("article_f1_pct","precision_pct","recall_pct"):
  a,b=base["metrics"][metric],cand["metrics"][metric]
  if a is None or b is None or b<target or b<a:reasons.append("target_or_regression:"+metric)
 if set(base["per_publisher"])!=set(cand["per_publisher"]):reasons.append("publisher_set_changed")
 for pub,a in base["per_publisher"].items():
  b=cand["per_publisher"].get(pub,{})
  for k in ("article_f1_pct","precision_pct","recall_pct"):
   if a.get(k) is None or b.get(k) is None or b[k]<a[k]:reasons.append("publisher_regression:"+pub+":"+k)
 if (cand["metrics"]["article_f1_pct"] or 0)<=(base["metrics"]["article_f1_pct"] or 0):reasons.append("no_measured_f1_improvement")
 return {"schema":"super-measure-fix-gate-v1","reasons":reasons,"article_gate_passed":not reasons,"manual_approval_required":True,"production_eligible":False,"pending_other_gates":["independent OCR line metrics","live acquisition","latency/resource regression","database integrity","reviewer audit"],"baseline_sha256":sha(baseline),"candidate_sha256":sha(candidate),"note":"Never deploy automatically; 75% rule requires retaining incumbent unless independently better on agreed metrics."}

def numeric_score(folder,split,prediction):
 m=load_dataset(folder);r=refs(folder,"lines",split);pred=read(prediction)
 if pred.get("dataset_sha256")!=sha(folder/"dataset.json") or pred.get("split")!=split:raise ValueError("Numeric prediction dataset mismatch")
 ls={x["id"]:x for x in m["lines"] if x["split"]==split};n=ok=fail=0;issues=[]
 for row in r["records"]:
  if row["status"]!="verified":continue
  v=pred["rows"].get(row["id"],{});valid=v.get("status")=="ok" and v.get("image_sha256")==ls[row["id"]]["image_sha256"]
  refn=nums(row["text"]);predn=nums(v.get("text","")) if valid else []
  if not (refn or predn):continue
  n+=1;good=valid and refn==predn;ok+=good;fail+=not valid
  if not good:issues.append({"id":row["id"],"reference_numbers":refn,"observed_numbers":predn,"reader_ok":valid})
 return {"schema":"super-numeric-score-v1","dataset_sha256":sha(folder/"dataset.json"),"reference_sha256":sha(folder/f"references-lines-{split}.json"),"split":split,"engine":pred["engine"],"numeric_lines":n,"exact":ok,"exact_pct":pct(ok,n),"reader_failures":fail,"disagreements":issues,"production_eligible":False}
