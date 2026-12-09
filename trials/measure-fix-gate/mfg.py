#!/usr/bin/env python3
"""Project SUPER Measure → Fix → Gate; isolated, no production writes."""
import argparse,sys,subprocess,os,json,shutil
from pathlib import Path
from collections import defaultdict
from functools import partial
from core import *
import dataset,graph,evaluate,feedback,storage,readers,layout_benchmark,qa,supervision
HERE=Path(__file__).resolve().parent
def pth(x):return Path(x)
def cp(root,x):return within(x if Path(x).is_absolute() else root/x,root)
def resolve_many(root,x):return [cp(root,p) for p in x]
def output(root,x):
 p=outpath(root,cp(root,x))
 if p.exists():raise ValueError("Output already exists; use a new path")
 return p
def parser():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=pth,required=True)
 s=p.add_subparsers(dest="cmd",required=True)
 a=s.add_parser("dataset");a.add_argument("--report",type=pth,action="append",default=[]);a.add_argument("--mapping",type=pth,action="append",default=[]);a.add_argument("--mapping-report",type=pth);a.add_argument("--output",type=pth,required=True)
 a.add_argument("--max-pages",type=int,default=60);a.add_argument("--max-lines",type=int,default=1000);a.add_argument("--publishers",type=int,default=10);a.add_argument("--dates",type=int,default=2);a.add_argument("--dpi",type=int,default=220);a.add_argument("--holdout-publisher",action="append",default=[]);a.add_argument("--image-url",default="http://127.0.0.1:8791");a.add_argument("--page",action="append",default=[],help="issue_id:page extra continuation reference")
 a=s.add_parser("graph");a.add_argument("--mapping",type=pth,required=True);a.add_argument("--extraction",type=pth,required=True);a.add_argument("--ocr-audit",type=pth);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("serve");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--port",type=int,default=8791);a.add_argument("--cors-origin",default="http://127.0.0.1:8080")
 a=s.add_parser("import-labels");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--export",type=pth,action="append",required=True);a.add_argument("--kind",choices=["pages","lines"],required=True);a.add_argument("--split",choices=["train","dev","test"],required=True);a.add_argument("--reviewer",required=True);a.add_argument("--confirm-human",action="store_true")
 a=s.add_parser("score");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--graph",action="append",type=pth,default=[]);a.add_argument("--split",choices=["dev","test"],default="test");a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("read-lines");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--split",choices=["train","dev","test"],default="dev");a.add_argument("--engine",choices=["paddle","tesseract","tesseract-best","digits"],required=True);a.add_argument("--paddle-python",type=pth);a.add_argument("--paddle-model-dir",type=pth);a.add_argument("--best-dir",type=pth);a.add_argument("--languages",default="tel+eng");a.add_argument("--workers",type=int,default=4);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("score-lines");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--split",choices=["dev","test"],default="test");a.add_argument("--predictions",type=pth);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("score-numbers");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--split",choices=["dev","test"],default="dev");a.add_argument("--predictions",type=pth,required=True);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("gate");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--baseline",type=pth,required=True);a.add_argument("--candidate",type=pth,required=True);a.add_argument("--output",type=pth,required=True);a.add_argument("--target-pct",type=float,default=90)
 a=s.add_parser("feedback");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("storage-audit");a.add_argument("--extraction",type=pth,action="append",required=True);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("map-selected");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--output",type=pth,required=True);a.add_argument("--execute",action="store_true");a.add_argument("--workers",type=int,default=4);a.add_argument("--model-threads",type=int,default=2)
 a=s.add_parser("collection");source=a.add_mutually_exclusive_group(required=True);source.add_argument("--report",type=pth);source.add_argument("--today",action="store_true")
 a.add_argument("--recovery-limit",type=int,default=2);a.add_argument("--publisher",action="append",default=[]);a.add_argument("--plan-only",action="store_true")
 a=s.add_parser("adaptive");a.add_argument("--mapping",type=pth,action="append",required=True);a.add_argument("--max-lines",type=int,default=64);a.add_argument("--vision-model");a.add_argument("--paddle-model-dir",type=pth);a.add_argument("--secondary-python",type=pth);a.add_argument("--best-dir",type=pth);a.add_argument("--recover-held",action="store_true")
 a=s.add_parser("verify-layout");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--graph",type=pth,required=True);a.add_argument("--vision-model",required=True);a.add_argument("--max-pages",type=int,default=2);a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("layout-export");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--graph",type=pth,action="append",required=True);a.add_argument("--split",choices=["dev","test"],default="dev");a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("layout-score");a.add_argument("--dataset",type=pth,required=True);a.add_argument("--predictions",type=pth,required=True);a.add_argument("--split",choices=["dev","test"],default="dev");a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("qa-template");a.add_argument("--output",type=pth,required=True)
 a=s.add_parser("qa-score");a.add_argument("--reference",type=pth,required=True);a.add_argument("--review",type=pth,required=True);a.add_argument("--output",type=pth,required=True)
 return p
def mapper(root,folder,out,execute,workers,threads):
 m=dataset.load_dataset(folder);groups=defaultdict(list)
 for p in m["pages"]:groups[p["issue_id"]].append(p)
 jobs=[]
 for iid,ps in groups.items():
  p=ps[0];nums=sorted(x["page"] for x in ps);start=nums[0];end=nums[-1]
  jobs.append({"issue":p["issue"],"issue_id":iid,"pdf":p["pdf"],"source":p.get("source"),"selected_pages":nums,"mapping_range":[start,end],"pages_to_map":end-start+1})
 print(json.dumps({"jobs":len(jobs),"pages_to_map":sum(x["pages_to_map"] for x in jobs),"selected_pages":len(m["pages"]),"note":"Map contiguous range per issue to preserve continuation context."},indent=2))
 if not execute:return 0
 if not 1<=workers<=8 or not 1<=threads<=8:raise ValueError("Invalid worker count")
 out=newdir(out,root/"trials/measure-fix-gate");write(out/"jobs.json",jobs)
 ext=root/"article-extractor";py=ext/".venv/bin/python";records=[]
 for j in jobs:
  verify_hash(j["pdf"],j["issue"]["pdf_sha256"]);dest=out/j["issue_id"];dest.mkdir();i=j["issue"];r=dest/"input.json"
  if j["pages_to_map"]>240:raise ValueError("Mapping range too large")
  write(r,{"issue_date_ist":i["date"],"editions":[{"file":j["pdf"],"status":"captured","publisher":i["publisher"],"edition":i["edition"],"kind":i["kind"],"source":j.get("source")}]})
  cmd=[str(py),str(ext/"extract.py"),"--report",str(r),"--input-root",str(root),"--layout-mode","structure","--model",str(ext/"models/heron.onnx"),"--output",str(dest/"mapped"),"--start-page",str(j["mapping_range"][0]),"--max-pages",str(j["pages_to_map"]),"--workers",str(workers),"--model-threads",str(threads)]
  status=subprocess.run(cmd,cwd=ext).returncode
  maps=list((dest/"mapped").rglob("mapping.json"))
  if status or len(maps)!=1:records.append({"issue":j["issue_id"],"status":"mapping_failed","returncode":status})
  else:
   e=dest/"extraction.json";status=subprocess.run([str(py),str(ext/"newspaper-extraction/extract_articles.py"),str(maps[0]),"--output",str(e)],cwd=ext).returncode
   if status:records.append({"issue":j["issue_id"],"status":"assembly_failed","mapping":str(maps[0])})
   else:
    g=graph.graph(maps[0],e);write(dest/"document_graph.json",g);write(dest/"risk_routing.json",graph.route(g));write(dest/"ownership_proposals.json",supervision.grouping(g))
    records.append({"issue":j["issue_id"],"status":"completed","mapping":str(maps[0]),"extraction":str(e),"graph":str(dest/"document_graph.json")})
  write(out/"mapping_report.json",{"records":records,"production_changed":False})
 return int(any(x["status"]!="completed" for x in records))
def main():
 a=parser().parse_args();root=a.target.resolve()
 try:
  if not (root/"agent.py").is_file():raise ValueError("Invalid Agent root")
  if a.cmd=="dataset":
   if not 1<=a.max_pages<=200 or not 0<=a.max_lines<=5000 or not 1<=a.publishers<=30 or not 1<=a.dates<=10 or not 120<=a.dpi<=350:raise ValueError("Invalid dataset limits")
   extra=[]
   for x in a.page:
    k,n=x.rsplit(":",1);extra.append((k,int(n)))
   mappings=resolve_many(root,a.mapping)
   if a.mapping_report:
    rr=read(cp(root,a.mapping_report))
    mappings+=resolve_many(root,[Path(x["mapping"]) for x in rr["records"] if x["status"]=="completed"])
   o=output(root,a.output);dataset.build(root,o,resolve_many(root,a.report),mappings,a.max_pages,a.max_lines,a.publishers,a.dates,a.dpi,a.holdout_publisher,a.image_url,extra);print(json.dumps(read(o/"dataset_summary.json"),indent=2))
  elif a.cmd=="graph":
   m,e=cp(root,a.mapping),cp(root,a.extraction);g=graph.graph(m,e,cp(root,read(m)["source_pdf"]));o=newdir(output(root,a.output),root/"trials/measure-fix-gate")
   write(o/"document_graph.json",g);write(o/"risk_routing.json",graph.route(g,read(cp(root,a.ocr_audit)) if a.ocr_audit else None));write(o/"ownership_proposals.json",supervision.grouping(g));print(o,len(g["articles"]),"articles;",len(g["nodes"]),"nodes;",len(g["review"]),"review flags")
  elif a.cmd=="serve":
   from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
   folder=outpath(root,cp(root,a.dataset));dataset.load_dataset(folder)
   # Serve only task images, never source paths, manifests or sensitive files.
   class Images(SimpleHTTPRequestHandler):
    def do_GET(self):
     import re
     if not re.fullmatch(r"/(?:images|lines)/[a-f0-9]{32}\.png",self.path):self.send_error(404);return
     return super().do_GET()
    def do_HEAD(self):
     import re
     if not re.fullmatch(r"/(?:images|lines)/[a-f0-9]{32}\.png",self.path):self.send_error(404);return
     return super().do_HEAD()
    def end_headers(self):
     origin=self.headers.get("Origin")
     if origin==a.cors_origin:self.send_header("Access-Control-Allow-Origin",origin)
     self.send_header("Cache-Control","no-store");super().end_headers()
   print(f"Source images only: http://127.0.0.1:{a.port}",flush=True)
   with ThreadingHTTPServer(("127.0.0.1",a.port),partial(Images,directory=str(folder))) as srv:srv.serve_forever()
  elif a.cmd=="import-labels":
   print(dataset.import_annotations(outpath(root,cp(root,a.dataset)),resolve_many(root,a.export),a.kind,a.split,a.reviewer,a.confirm_human))
  elif a.cmd=="score":
   result=evaluate.evaluate(cp(root,a.dataset),resolve_many(root,a.graph),a.split);write(output(root,a.output),result);print(json.dumps(result["metrics"],indent=2))
  elif a.cmd=="verify-layout":
   if not 1<=a.max_pages<=10:raise ValueError("Bounded max pages = 1..10")
   g=read(cp(root,a.graph))
   if graph.graph(g["mapping"],g["extraction"],g["source_pdf"])!=g:raise ValueError("Graph evidence changed")
   write(output(root,a.output),supervision.page_verify(cp(root,a.dataset),g,a.vision_model,a.max_pages))
  elif a.cmd=="layout-export":
   write(output(root,a.output),layout_benchmark.baseline(cp(root,a.dataset),resolve_many(root,a.graph),a.split))
  elif a.cmd=="layout-score":
   write(output(root,a.output),layout_benchmark.score(cp(root,a.dataset),cp(root,a.predictions),a.split))
  elif a.cmd=="qa-template":write(output(root,a.output),qa.template())
  elif a.cmd=="qa-score":write(output(root,a.output),qa.score(cp(root,a.reference),cp(root,a.review)))
  elif a.cmd=="score-numbers":
   write(output(root,a.output),evaluate.numeric_score(cp(root,a.dataset),a.split,cp(root,a.predictions)))
  elif a.cmd=="score-lines":
   p=cp(root,a.predictions) if a.predictions else None
   if p and read(p).get("engine")=="digits":raise ValueError("Digit-only OCR cannot be scored as full-line transcription")
   result=evaluate.line_score(cp(root,a.dataset),a.split,p);write(output(root,a.output),result);print({k:v for k,v in result.items() if k not in {"errors"}})
  elif a.cmd=="read-lines":
   if not 1<=a.workers<=8:raise ValueError("Invalid worker count")
   o=newdir(output(root,a.output),root/"trials/measure-fix-gate");pp=a.paddle_python or root/"trials/ocr/.ocr-trial-venv/bin/python"
   pm=a.paddle_model_dir or Path.home()/".paddlex/official_models/te_PP-OCRv5_mobile_rec"
   result=readers.reads(cp(root,a.dataset),a.split,a.engine,o,pp,pm,a.best_dir,a.languages,a.workers);write(o/"readings.json",result);print(o/"readings.json")
  elif a.cmd=="gate":
   if not 75<=a.target_pct<=100:raise ValueError("Target must be 75-100")
   result=evaluate.gate(cp(root,a.dataset),cp(root,a.baseline),cp(root,a.candidate),a.target_pct);write(output(root,a.output),result);print(json.dumps(result,indent=2));return int(not result["article_gate_passed"])
  elif a.cmd=="feedback":
   print(feedback.export_training(cp(root,a.dataset),newdir(output(root,a.output),root/"trials/measure-fix-gate")))
  elif a.cmd=="storage-audit":
   result=storage.audit(root,resolve_many(root,a.extraction));write(output(root,a.output),result);print("All records match:",result["all_records_match"]);return int(not result["all_records_match"])
  elif a.cmd=="map-selected":
   return mapper(root,cp(root,a.dataset),output(root,a.output),a.execute,a.workers,a.model_threads)
  elif a.cmd=="collection":
   args=[str(root/".venv/bin/python"),str(HERE/"collection-pipeline/super_run.py"),"run","--target",str(root),"--collection-only","--no-inventory","--recovery-limit",str(a.recovery_limit)]
   args+=["--report",str(cp(root,a.report))] if a.report else ["--collect-today"]
   for pub in a.publisher:args+=["--recovery-publisher" if a.report else "--collect-publisher",pub]
   if a.plan_only:args+=["--plan-only"]
   return subprocess.run(args,cwd=root).returncode
  elif a.cmd=="adaptive":
   args=[str(root/"article-extractor/.venv/bin/python"),str(HERE/"collection-pipeline/components/adaptive-intelligence-v2/adaptive_document.py"),"run","--target",str(root),"--fresh-native","--fast-native-trial","--secondary","paddle","--secondary-python",str(a.secondary_python or root/"trials/ocr/.ocr-trial-venv/bin/python"),"--paddle-model-dir",str(a.paddle_model_dir or Path.home()/".paddlex/official_models/te_PP-OCRv5_mobile_rec"),"--best-dir",str(a.best_dir or root/"trials/ocr/tessdata_best"),"--max-lines",str(a.max_lines),"--numeric-lines","16","--paddle-batch","8","--best-workers","4","--preprocess-lines"]
   for x in a.mapping:args+=["--mapping",str(cp(root,x))]
   if a.vision_model:args+=["--vision-model",a.vision_model,"--max-vlm","4"]
   if a.recover_held:args+=["--recover-held"]
   return subprocess.run(args,cwd=root).returncode
  return 0
 except KeyboardInterrupt:print("Interrupted. Source files unchanged.");return 130
 except (ValueError,RuntimeError,OSError,KeyError,TypeError,AssertionError,subprocess.SubprocessError) as e:print("MFG stopped:",type(e).__name__,str(e)[:350],file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
