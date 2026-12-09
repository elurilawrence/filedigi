"""Local independent line-recognition worker in the existing OCR trial venv."""
import argparse,json,os,sys
from pathlib import Path
from intelligence import digest,read,write
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--request",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--model-name",required=True)
    p.add_argument("--threads",type=int,default=2);a=p.parse_args()
    if not a.model_dir.is_dir():raise SystemExit("Existing local Paddle model directory required; no new model downloaded")
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK","True")
    import paddle,paddleocr
    from paddleocr import TextRecognition
    model=TextRecognition(model_name=a.model_name,model_dir=str(a.model_dir),
                          device="cpu",cpu_threads=a.threads,enable_mkldnn=False)
    req=read(a.request);rows={}
    for item in req["items"]:
        path=Path(item["crop"])
        if digest(path)!=item["crop_sha256"]:raise ValueError("Crop hash mismatch")
        try:
            result=list(model.predict(input=str(path),batch_size=1))
            if len(result)!=1:raise ValueError("expected one result")
            r=result[0]
            if "rec_text" not in r:
                r=r.json
                if isinstance(r,str):r=json.loads(r)
                r=r.get("res",r)
            rows[item["id"]]={"text":str(r["rec_text"]),"confidence":float(r["rec_score"]),"status":"ok"}
        except Exception as exc:rows[item["id"]]={"status":"error","error":type(exc).__name__}
    write(a.output,{"engine":"paddle","paddle":paddle.__version__,"paddleocr":paddleocr.__version__,"model":a.model_name,"rows":rows})
if __name__=="__main__":main()
