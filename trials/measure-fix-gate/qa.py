"""Human-reviewed RAG benchmark, separate from extraction and storage."""
from core import *
from collections import Counter
def template(count=200):
 return {"schema":"super-qa-reference-v1","target_count":count,"questions":[{"id":f"q{i:03d}","language":lang,"question":"","expected_answer":"","expected_evidence":[],"unanswerable":False,"reviewed":False} for i,lang in enumerate((["te","roman-te","en","te"]*((count+3)//4))[:count],1)]}
def score(reference,review):
 r=read(reference);d=read(review)
 if d["reference_sha256"]!=sha(reference):raise ValueError("Q&A reference changed")
 qs={x["id"]:x for x in r["questions"]};judged={x["id"]:x for x in d["judgements"]}
 if len(qs)!=len(r["questions"]) or set(qs)!=set(judged) or len(judged)!=len(d["judgements"]):raise ValueError("Incomplete/duplicate question evaluation")
 by=defaultdict(Counter)
 for qid,q in qs.items():
  if not q["reviewed"] or not q["question"].strip() or (not q["unanswerable"] and (not q["expected_answer"].strip() or not q["expected_evidence"])):raise ValueError("Unverified Q&A reference")
  a=judged[qid]
  if not a.get("reviewer") or not isinstance(a.get("answer"),str) or any(type(a.get(k)) is not bool for k in ("answer_correct","evidence_correct","no_invented_claims")):raise ValueError("Human judgement required")
  latency=a.get("elapsed_seconds")
  if type(latency) not in (float,int) or not math.isfinite(latency) or latency<0:raise ValueError("Valid measured latency required")
  yes=all(a[k] for k in ("answer_correct","evidence_correct","no_invented_claims"))
  for c in (by["all"],by[q["language"]]):c.update(total=1,correct=int(yes))
 return {"schema":"super-qa-score-v1","human_reviewed":True,"reference_sha256":sha(reference),"by_language":{k:dict(v)|{"accuracy_pct":pct(v["correct"],v["total"])} for k,v in by.items()},"target_count_met":len(qs)>=r["target_count"],"production_eligible":False}
