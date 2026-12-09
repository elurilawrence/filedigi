import unittest,tempfile,copy,json,sys
from pathlib import Path
from types import SimpleNamespace
from core import *
from dataset import split_pages,import_annotations,refs,region_result,task
from evaluate import compare,count_metrics,line_score,gate
from storage import reconcile
from graph import graph,route
import feedback,qa
class Geometry(unittest.TestCase):
 def test_rect_overlap(self):
  a=rect([0,0,.6,1]);b=rect([.4,0,1,1]);self.assertAlmostEqual(iou([a],[b]),.2)
 def test_polygon_not_bbox(self):
  a=polygon([[0,0],[1,0],[0,1]]);b=polygon([[1,1],[1,0],[0,1]])
  self.assertAlmostEqual(iou([a],[b]),0)
 def test_union_overlapping(self):
  self.assertAlmostEqual(union_area([rect([0,0,.8,.8]),rect([.2,.2,1,1])]),.92)
 def test_concave(self):
  p=polygon([[0,0],[1,0],[1,.4],[.4,.4],[.4,1],[0,1]])
  self.assertAlmostEqual(union_area([p]),.64)
 def test_self_cross_rejected(self):
  with self.assertRaises(ValueError):polygon([[0,0],[1,1],[0,1],[1,0]])
 def test_out_of_bounds(self):
  with self.assertRaises(ValueError):rect([0,0,2,1])
 def test_not_twice(self):
  self.assertEqual(len(matching(["a"],["b","c"],{"a":["b","c"]})),1)
 def test_reassign_match(self):
  self.assertEqual(len(matching(["a","b"],["x","y"],{"a":["x","y"],"b":["x"]})),2)
 def test_different_pages(self):
  x={"page":1,"polygon":rect([0,0,1,1])};self.assertEqual(page_iou([x],[x|{"page":2}]),0)
class StrictMetrics(unittest.TestCase):
 def story(self):
  rs=[{"node":"h","page":1,"polygon":rect([0,0,1,.1]),"role":"headline","text":"Headline"},
      {"node":"b","page":1,"polygon":rect([0,.1,1,.5]),"role":"body","text":"Total 100 people"},
      {"node":"b2","page":1,"polygon":rect([0,.5,1,.8]),"role":"body","text":"More details"}]
  return {"regions":rs,"order":["b","b2"],"photo_caption_pairs":[],"text":"Headline Total 100 people More details","scope":"complete"}
 def limits(self):return {"boundary_iou":.9,"region_iou":.5,"max_cer":.02}
 def test_exact(self):
  a=self.story();self.assertTrue(compare(a,a,self.limits())["correct"])
 def test_numeric_error(self):
  a=self.story();b=copy.deepcopy(a);b["text"]=b["text"].replace("100","101")
  self.assertIn("numbers",compare(a,b,self.limits())["failures"])
 def test_order_error(self):
  a=self.story();b=copy.deepcopy(a);b["order"].reverse()
  self.assertIn("reading_order",compare(a,b,self.limits())["failures"])
 def test_wrong_ownership(self):
  a=self.story();b=copy.deepcopy(a);b["regions"][1]["role"]="caption"
  self.assertIn("ownership",compare(a,b,self.limits())["failures"])
 def test_partial_not_complete(self):
  a=self.story();a["scope"]="partial"
  self.assertIn("complete_article",compare(a,a,self.limits())["failures"])
 def test_missing_counts(self):
  self.assertEqual(count_metrics(850,1000,950)["article_f1_pct"],87.179487)
 def test_normalization_preserves_joiners(self):
  self.assertNotEqual(norm("క\u200dక"),norm("కక"))
 def test_numeric_scripts_and_signs(self):
  self.assertEqual(nums("౧౦%"),nums("10%"));self.assertNotEqual(nums("-10%"),nums("10%"))
 def test_unicode_scores(self):
  self.assertEqual(text_scores("abcd","abce")["cer"],.25)
class Split(unittest.TestCase):
 def r(self,id,pub,d,pdf,hashval):
  return {"id":id,"issue":{"publisher":pub,"date":d,"pdf_sha256":pdf},"pixel_sha256":id,"dhash":hashval}
 def test_holdout_and_duplicates(self):
  a=self.r("a","a","2026-12-08","x","0000000000000000")
  b=self.r("b","b","2026-12-08","y","0000000000000001")
  c=self.r("c","b","2026-12-08","z","f0f0f0f0f0f0f0f0")
  rs=[a,b,c];split_pages(rs,["a"])
  self.assertEqual({x["split"] for x in rs},{"test"})
 def test_group_by_issue_and_date(self):
  rs=[self.r("a","a","2026-12-08","x","0000000000000000"),self.r("b","a","2026-12-08","y","f0f0f0f0f0f0f0f0")]
  split_pages(rs);self.assertEqual(rs[0]["split"],rs[1]["split"])
class Annotated(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
  from PIL import Image
  (self.root/"images").mkdir();(self.root/"lines").mkdir()
  img=self.root/"images"/"abc.png";Image.new("RGB",(100,100),"white").save(img)
  l=self.root/"lines"/"def.png";Image.new("RGB",(100,10),"white").save(l)
  self.p={"id":"abc","image":"images/abc.png","image_sha256":sha(img),"split":"test","issue_id":"i","page":1,"issue":{"publisher":"fixture","date":"2026-12-08"}}
  self.l={"id":"def","image":"lines/def.png","image_sha256":sha(l),"split":"test","primary":"10 people"}
  write(self.root/"dataset.json",{"schema":"super-golden-dataset-v1","pages":[self.p],"lines":[self.l],"holdout_publishers":[]})
  self.path=self.root/"export.json"
 def tearDown(self):self.tmp.cleanup()
 def choice(self,k,v):return {"id":k,"from_name":k,"value":{"choices":[v]}}
 def export_line(self,txt="10 people",prediction=False):
  t=task(self.l,"http://127.0.0.1:8791")
  t["annotations"]=[{"result":[region_result("x","transcription",txt),self.choice("verified","verified")]}]
  if prediction:t["predictions"]=[{}]
  write(self.path,[t])
 def test_import_freeze(self):
  self.export_line();import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True)
  self.assertEqual(line_score(self.root,"test")["cer_pct"],0)
  with self.assertRaises(ValueError):import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True)
 def test_no_unconfirmed_human(self):
  self.export_line()
  with self.assertRaises(ValueError):import_annotations(self.root,[self.path],"lines","test","",False)
 def test_blind_test_no_predictions(self):
  self.export_line(prediction=True)
  with self.assertRaises(ValueError):import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True)
 def test_source_image_tamper(self):
  self.export_line();(self.root/self.l["image"]).write_bytes(b"tampered")
  with self.assertRaises(ValueError):import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True)
 def test_missing_preds_count_as_error(self):
  self.export_line();import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True)
  q=self.root/"prediction.json";write(q,{"dataset_sha256":sha(self.root/"dataset.json"),"split":"test","rows":{},"engine":"fixture"})
  self.assertEqual(line_score(self.root,"test",q)["cer_pct"],100)
 def test_page_annotation_valid(self):
  results=[self.choice("page_type","front"),self.choice("page_complete","all_editorial_annotated")]
  for n,rol,box,txt in [(1,"headline",[0,0,1,.1],"Title"),(2,"body",[0,.1,1,.6],"Body text")]:
   rid=str(n);results.append(region_result(rid,"role",{"points":[[x*100,y*100] for x,y in rect(box)],"polygonlabels":[rol]}))
   for fld,val in [("transcription",txt),("article","a"),("order",n),("scope","complete")]:results.append(region_result(rid,fld,val))
  t=task(self.p,"http://127.0.0.1:8791");t["annotations"]=[{"result":results}];write(self.path,[t])
  p=import_annotations(self.root,[self.path],"pages","test","SYNTHETIC TEST",True)
  self.assertEqual(len(read(p)["records"][0]["regions"]),2)
  from evaluate import evaluate
  r=evaluate(self.root,[]);self.assertEqual(r["metrics"]["reference"],1);self.assertEqual(r["metrics"]["correct"],0)
  self.assertEqual(r["page_coverage_pct"],0)
 def test_strict_score_with_source_bound_graph(self):
  from pypdf import PdfWriter
  from graph import issue_id
  from evaluate import evaluate
  pdf=self.root/"source.pdf";w=PdfWriter();w.add_blank_page(width=100,height=100);w.write(pdf)
  issue={"publisher":"fixture","kind":"main","edition":"fixture","issue_date":"2026-12-08"}
  m={"settings":{"pdf_sha256":sha(pdf),"issue":issue},"source_pdf":str(pdf),"pages":[{"number":1,"size":[100,100],"regions":[{"id":"h","kind":"title","bbox_normalized":[0,0,1,.1],"text":"Title"},{"id":"b","kind":"text","bbox_normalized":[0,.1,1,.6],"text":"Body text"}]}]}
  mp=self.root/"mapping.json";write(mp,m)
  e={"issue":issue|{"pdf_sha256":sha(pdf),"mapping_sha256":sha(mp),"source_pages":1},"articles":[{"id":"story","candidate_id":"c","headline":"Title","headline_source":{"region_id":"h","page":1},"chunks":[{"position":1,"text":"Body text","source_regions":[{"region_id":"b","page":1}]}],"assets":[]}],"review":[]}
  ep=self.root/"extraction.json";write(ep,e);g=graph(mp,ep)
  self.p["issue_id"]=g["issue_id"];write(self.root/"dataset.json",{"schema":"super-golden-dataset-v1","pages":[self.p],"lines":[self.l],"holdout_publishers":[]})
  results=[self.choice("page_type","front"),self.choice("page_complete","all_editorial_annotated")]
  for n,rol,box,txt in [(1,"headline",[0,0,1,.1],"Title"),(2,"body",[0,.1,1,.6],"Body text")]:
   rid=str(n);results.append(region_result(rid,"role",{"points":[[x*100,y*100] for x,y in rect(box)],"polygonlabels":[rol]}))
   for fld,val in [("transcription",txt),("article","a"),("order",n),("scope","complete")]:results.append(region_result(rid,fld,val))
  t=task(self.p,"http://127.0.0.1:8791");t["annotations"]=[{"result":results}];write(self.path,[t])
  import_annotations(self.root,[self.path],"pages","test","SYNTHETIC TEST",True)
  gp=self.root/"graph.json";write(gp,g)
  r=evaluate(self.root,[gp]);self.assertEqual(r["metrics"]["article_f1_pct"],100)
  # Mutated graph must not silently bypass the underlying evidence.
  g["articles"][0]["text"]="fabricated";write(gp,g)
  with self.assertRaises(ValueError):evaluate(self.root,[gp])
 def test_frozen_tamper(self):
  self.export_line();p=import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True);p.write_text('{}')
  with self.assertRaises(ValueError):refs(self.root,"lines","test")
 def test_feedback_no_test_leak(self):
  self.export_line();import_annotations(self.root,[self.path],"lines","test","SYNTHETIC TEST",True)
  o=self.root/"out";o.mkdir()
  with self.assertRaises(ValueError):feedback.export_training(self.root,o)
class StorageAndQA(unittest.TestCase):
 def test_match(self):
  self.assertTrue(reconcile({"a":[["id",{"a":1}]]},{"a":[["id",{"a":1}]]})["a"]["verified"])
 def test_change_duplicate(self):
  w={"a":[["id","text"]]}
  self.assertFalse(reconcile(w,{"a":[["id","changed"]]})["a"]["verified"])
  self.assertFalse(reconcile(w,{"a":[["id","text"],["id","text"]]})["a"]["verified"])
 def test_qa_blank_not_accuracy(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"q.json";r=Path(d)/"r.json";write(p,qa.template(1));write(r,{"reference_sha256":sha(p),"judgements":[{"id":"q001"}]})
   with self.assertRaises(ValueError):qa.score(p,r)
if __name__=="__main__":unittest.main()
