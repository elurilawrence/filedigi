"""Same-crop OCR benchmarks; no automatic text replacements."""
from core import *
from dataset import load_dataset
import subprocess,time,sys
from concurrent.futures import ThreadPoolExecutor
def reads(folder,split,engine,out,paddle_python=None,paddle_model_dir=None,best_dir=None,languages="tel+eng",workers=4):
 m=load_dataset(folder);lines=[x for x in m["lines"] if x["split"]==split]
 if not lines:raise ValueError("No selected line crops")
 started=time.monotonic();rows={}
 if engine=="paddle":
  comp=Path(__file__).parent/"collection-pipeline/components/adaptive-intelligence-v2"
  sys.path.insert(0,str(comp))
  from reader_runtime import probe_runtime,fingerprint_model,launch_path
  runtime=probe_runtime(paddle_python)
  modelhash=fingerprint_model(paddle_model_dir)
  request=out/"paddle_request.json";response=out/"paddle_response.json"
  write(request,{"items":[{"id":x["id"],"crop":str((folder/x["image"]).absolute()),"crop_sha256":x["image_sha256"]} for x in lines]})
  subprocess.run([str(launch_path(paddle_python)),str(comp/"reader_worker.py"),"--request",str(request),"--output",str(response),"--model-dir",str(paddle_model_dir),"--model-name","te_PP-OCRv5_mobile_rec","--batch-size","8"],check=True,timeout=7200)
  returned=read(response)["rows"]
  if set(returned)!={l["id"] for l in lines}:raise ValueError("Paddle response correspondence mismatch")
  for l in lines:rows[l["id"]]=returned[l["id"]]|{"image_sha256":l["image_sha256"]}
  provenance={"runtime":runtime,"model_sha256":modelhash,"model":"te_PP-OCRv5_mobile_rec"}
 else:
  args=["tesseract","--version"];version=subprocess.check_output(args,text=True).splitlines()[0]
  if engine=="tesseract" and best_dir:raise ValueError("Use tesseract-best when specifying model directory")
  if engine=="tesseract-best" and not best_dir:raise ValueError("--best-dir required")
  if best_dir and not Path(best_dir).is_dir():raise ValueError("Missing tessdata directory")
  def recognize(l):
   cmd=["tesseract",str(folder/l["image"]),"stdout","--psm","7","-l",languages]
   if best_dir:cmd+=["--tessdata-dir",str(best_dir)]
   if engine=="digits":
    cmd+=["-c","tessedit_char_whitelist=0123456789౦౧౨౩౪౫౬౭౮౯.,%:/+-−"]
   try:
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=30,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    return l["id"],{"image_sha256":l["image_sha256"],"status":"ok" if p.returncode==0 and p.stdout.strip() else "error","text":p.stdout.strip()}
   except (OSError,subprocess.SubprocessError):return l["id"],{"image_sha256":l["image_sha256"],"status":"error","text":""}
  with ThreadPoolExecutor(max_workers=workers) as ex:rows=dict(ex.map(recognize,lines))
  provenance={"version":version,"languages":languages,"same_family":"tesseract","numeric_only":engine=="digits","best_dir":str(best_dir) if best_dir else None}
 return {"schema":"super-line-readings-v1","dataset_sha256":sha(folder/"dataset.json"),"split":split,"engine":engine,"provenance":provenance,"rows":rows,"seconds":round(time.monotonic()-started,3),"note":"Digits-only readings advisory; do not score as full text or use to overwrite. No changes to existing OCR."}
