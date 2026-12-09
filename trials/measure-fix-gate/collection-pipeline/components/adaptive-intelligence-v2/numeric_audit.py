"""Bounded multi-scale digit evidence only. Never changes text or verification."""
import os,subprocess
from pathlib import Path
from io import BytesIO
from intelligence import digest,numbers,write
from PIL import Image,ImageOps
from concurrent.futures import ThreadPoolExecutor

def read_line(row,languages):
    path=Path(row["crop"])
    if digest(path)!=row["crop_sha256"]:return {"id":row["id"],"status":"crop_hash_mismatch"}
    attempts=[]
    with Image.open(path) as image:
        gray=ImageOps.autocontrast(image.convert("L"))
        for scale in (1,2):
            if gray.width*gray.height*scale*scale>10_000_000:
                attempts.append({"scale":scale,"status":"pixel_budget"});continue
            im=gray.resize((gray.width*scale,gray.height*scale),Image.Resampling.LANCZOS)
            buffer=BytesIO();im.save(buffer,format="PNG")
            try:
                proc=subprocess.run(["tesseract","stdin","stdout","-l",languages,"--psm","7","-c",
                     "tessedit_char_whitelist=0123456789౦౧౨౩౪౫౬౭౮౯.,:%/-+"],
                     input=buffer.getvalue(),capture_output=True,timeout=30,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
                raw=proc.stdout.decode("utf-8",errors="replace").strip()
                attempts.append({"scale":scale,"status":"read" if proc.returncode==0 else "engine_error","text":raw,"numeric_tokens":numbers(raw)})
            except (OSError,subprocess.SubprocessError) as exc:attempts.append({"scale":scale,"status":type(exc).__name__})
    return {"id":row["id"],"page":row["page"],"region_id":row["region_id"],"primary_tokens":numbers(row["primary"]),
            "crop_sha256":row["crop_sha256"],"status":"review_only","attempts":attempts,
            "note":"Whitelist over a full line may confuse letters for digits. Same-family evidence only; no automatic numeric correction."}
def audit(rows,limit,folder,languages,workers=4):
    candidates=[r for r in rows if r.get("status")=="numeric_disagreement" or numbers(r["primary"])]
    candidates.sort(key=lambda r:(r.get("status")!="numeric_disagreement",r.get("page",0),r["id"]))
    picked=candidates[:limit]
    with ThreadPoolExecutor(max_workers=max(1,min(4,workers))) as pool:out=list(pool.map(lambda r:read_line(r,languages),picked))
    result={"schema":"numeric-audit-v1","eligible_audited_lines":len(candidates),"checked":len(out),"deferred":len(candidates)-len(out),
        "results":out,"automatic_replacements":0}
    write(folder/"numeric_audit.json",result);return {k:v for k,v in result.items() if k!="results"}
