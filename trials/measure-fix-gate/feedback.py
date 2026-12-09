"""Export human-confirmed train/dev only; no automatic retraining/promotion."""
from core import *
from dataset import load_dataset,refs
from collections import Counter
import shutil
def export_training(folder,out):
 m=load_dataset(folder)
 stats={};corpus=Counter();dataset_hash=sha(folder/"dataset.json")
 for split in ("train","dev"):
  path=folder/f"references-lines-{split}.json"
  if not path.is_file():continue
  ref=refs(folder,"lines",split);by={r["id"]:r for r in m["lines"] if r["split"]==split}
  labels=[];(out/split).mkdir()
  for r in ref["records"]:
   if r["status"]!="verified":continue
   l=by[r["id"]];text=r["text"].replace("\t"," ").replace("\n"," ")
   dest=out/split/(r["id"]+".png");shutil.copy2(folder/l["image"],dest)
   labels.append(split+"/"+dest.name+"\t"+text)
   if split=="train":
    t=norm(text);corpus.update(t[i:i+3] for i in range(max(0,len(t)-2)))
  (out/(split+".tsv")).write_text("\n".join(labels)+"\n",encoding="utf8");stats[split]=len(labels)
  # Train/dev block polygons and role/order metadata for later model adapters.
  pp=folder/f"references-pages-{split}.json"
  if pp.is_file():
   pr=refs(folder,"pages",split);write(out/f"layout-{split}.json",pr)
 if not stats.get("train"):raise ValueError("No human-verified training lines")
 write(out/"char_trigram_counts.json",{"schema":"super-trigram-advisory-v1","training_records":stats["train"],"counts":dict(corpus),"dataset_sha256":dataset_hash})
 write(out/"training_manifest.json",{"dataset_sha256":dataset_hash,"counts":stats,"frozen_test_included":False,"trained_model":False,"note":"Paddle recognition-style image/transcription TSV; actual model training requires an approved training environment and separate measured challenger."})
 return stats
