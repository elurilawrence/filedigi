"""Cross-publisher measured-quality summary, never an automatic promotion."""
import argparse,math
from pathlib import Path
from collections import defaultdict
from common import read,write,sha,contained
METRICS=("article_recall_pct","complete_article_precision_pct","editorial_page_coverage_pct")
def evaluate(files,min_publishers=3,target=90):
    rows=[];groups=defaultdict(list);seen=set();issues=[]
    for file in files:
        d=read(file);issue=d["issue"];ident=(issue["publisher"],issue["edition"],issue["issue_date"],issue["pdf_sha256"])
        if ident in seen:raise ValueError("Repeated issue is not independent evidence")
        seen.add(ident);a=d.get("accuracy",{});b=d.get("comparison",{}).get("baseline_accuracy",{})
        row={"publisher":ident[0],"edition":ident[1],"date":ident[2],"pdf_sha256":ident[3],"quality_report":str(file),"sha256":sha(file)}
        if a.get("status")!=b.get("status") or a.get("status")!="measured":
            row["status"]="not_independently_measured";issues.append(row)
        else:
            valid=all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=100 for obj in (a,b) for v in [obj.get(k) for k in METRICS])
            if not valid:row["status"]="incomplete_metrics";issues.append(row)
            else:
                row.update(status="measured",baseline={k:b[k] for k in METRICS},candidate={k:a[k] for k in METRICS},
                           delta_percentage_points={k:round(a[k]-b[k],4) for k in METRICS},
                           meets_target=all(a[k]>=target for k in METRICS),non_regression=all(a[k]>=b[k] for k in METRICS))
                groups[ident[0]].append(row)
        rows.append(row)
    passed=(len(groups)>=min_publishers and not issues and all(x.get("meets_target") and x.get("non_regression") for x in rows))
    return {"schema":"super-cross-publisher-quality-gate-v1","measured_publishers":len(groups),"minimum_publishers":min_publishers,"target_pct":target,
             "evaluated_reports":len(rows),"measured_article_metric_gate":passed,
             "production_eligible":False,"status":"review_required" if passed else "gate_not_satisfied",
             "issues":rows,"note":"Only independent reviewed article metrics from the installed validator. Verify source labels, OCR CER/WER, held-out layouts and performance separately; this never promotes code or writes MySQL."}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=Path,required=True);p.add_argument("--quality-report",type=Path,action="append",required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--minimum-publishers",type=int,default=3);p.add_argument("--target-pct",type=float,default=90)
    a=p.parse_args();root=a.target.resolve();base=root/"trials/super-pipeline"
    out=contained(a.output,[base])
    if out.exists():raise ValueError("Use a new gate report path")
    if not 2<=a.minimum_publishers<=20 or not 75<=a.target_pct<=100:raise ValueError("Invalid promotion audit thresholds")
    result=evaluate(a.quality_report,a.minimum_publishers,a.target_pct);write(out,result)
    print("Quality gate:",result["status"],out);return int(not result["measured_article_metric_gate"])
if __name__=="__main__":raise SystemExit(main())
