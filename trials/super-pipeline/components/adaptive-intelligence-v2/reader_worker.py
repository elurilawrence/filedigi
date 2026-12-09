"""Local independent line-recognition worker in the existing OCR trial venv."""
import argparse,json,os,sys
from pathlib import Path
from intelligence import digest,read,write
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--request",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--model-name",required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--batch-size",type=int,default=8);a=p.parse_args()
    if not 1<=a.batch_size<=32:raise SystemExit("Invalid batch size")
    if not a.model_dir.is_dir():raise SystemExit("Existing local Paddle model directory required; no new model downloaded")
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK","True")
    import paddle,paddleocr
    from paddleocr import TextRecognition
    model=TextRecognition(model_name=a.model_name,model_dir=str(a.model_dir),
                          device="cpu",cpu_threads=a.threads,enable_mkldnn=False)
    req=read(a.request);rows={}
    # A bounded batch amortizes model calls; associate results with crop
    # paths rather than guessing a positional order. Fall back to single
    # inference when a model/runtime cannot prove correspondence.
    items=req["items"]
    for item in items:
        if digest(item["crop"])!=item["crop_sha256"]:raise ValueError("Crop hash mismatch")
    def payload(result):
        if "rec_text" in result:return result
        r=result.json
        if isinstance(r,str):r=json.loads(r)
        return r.get("res",r)
    def reading(r):
        import math
        score=float(r["rec_score"])
        if not math.isfinite(score):raise ValueError("Nonfinite score")
        text=str(r["rec_text"])
        if not text.strip():return {"status":"error","error":"empty_reading"}
        return {"text":text,"confidence":score,"status":"ok"}
    for offset in range(0,len(items),a.batch_size):
        batch=items[offset:offset+a.batch_size]
        if len(batch)>1:
            try:
                paths=[str(Path(i["crop"]).absolute()) for i in batch]
                result=[payload(r) for r in model.predict(input=paths,batch_size=a.batch_size)]
                by_path={str(Path(r["input_path"]).absolute()):reading(r) for r in result}
                if len(result)!=len(batch) or set(by_path)!=set(paths):raise ValueError("Unverified batch correspondence")
                for i,path in zip(batch,paths):rows[i["id"]]=by_path[path]
                continue
            except Exception as exc:
                print("Batch fallback:",type(exc).__name__,flush=True)
        for item in batch:
            try:
                result=list(model.predict(input=str(item["crop"]),batch_size=1))
                if len(result)!=1:raise ValueError("expected one result")
                rows[item["id"]]=reading(payload(result[0]))
            except Exception as exc:rows[item["id"]]={"status":"error","error":type(exc).__name__}
    write(a.output,{"engine":"paddle","paddle":paddle.__version__,"paddleocr":paddleocr.__version__,"model":a.model_name,"rows":rows})
if __name__=="__main__":main()
