import json,os,sqlite3,tempfile,unittest
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
from intelligence import *
from consensus import select_lines,decide,prepare_crops,supervise_local
from triage import inspect,native_fast_allowed
from preprocessing import variant
from adaptive_document import load_project,issue_run,feedback,apply_feedback,learn,validate_source
from PIL import Image,ImageDraw

class LogicTests(unittest.TestCase):
    def test_normalization_preserves_joiners_and_numbers(self):
        self.assertEqual(key("e\u0301"),key("é"))
        self.assertNotEqual(key("క్\u200cష"),key("క్ష"))
        self.assertNotEqual(numbers("10%"),numbers("౧౦%"))
        self.assertNotEqual(numbers("1.5"),numbers("15"))
    def test_unicode_plausibility_mixed_language(self):
        self.assertTrue(profile("Village గుంటూరు 2026")["native_plausible"])
        self.assertFalse(profile("abc\ufffd\ue000")["native_plausible"])
    def test_grapheme_metric_not_fake(self):
        g=graphemes("క్ష")
        if g is None:
            self.assertIsNone(compare("క్ష","క")["grapheme_error"])
        else:self.assertEqual(len(g),1)
    def test_character_and_word_metrics(self):
        v=compare("abc 100","abc 101");self.assertEqual(v["cer"]["edits"],1)
        self.assertFalse(v["numeric_exact"]);self.assertEqual(v["wer"]["edits"],1)
    def test_numeric_change_never_proposed(self):
        row={"primary":"Amount 100","native_raw":""}
        r=decide(row,{"status":"ok","text":"Amount 700"},{"status":"ok","text":"Amount 700"})
        self.assertEqual(r["status"],"numeric_disagreement");self.assertIsNone(r["proposed_text"])
    def test_same_family_not_independent(self):
        self.assertEqual(decide({"primary":"A story"},{"status":"error"},{"status":"ok","text":"A story"})["status"],"same_family_comparison_only")
    def test_independent_exact_agreement_preserves_raw(self):
        r=decide({"primary":"A story"},{"status":"ok","text":"A story"})
        self.assertEqual(r["status"],"independent_agreement");self.assertEqual(r["production_action"],"preserve_original")
    def test_constrained_proposal_never_production_write(self):
        r=decide({"primary":"Library opans"},{"status":"ok","text":"Library opens"},{"status":"ok","text":"Library opens"})
        self.assertEqual(r["proposed_text"],"Library opens");self.assertTrue(r["human_review_required"])
    def test_native_fast_needs_explicit_unicode_and_sample(self):
        d={"route":"native_candidate","all_fonts_explicit_unicode":True}
        self.assertTrue(native_fast_allowed(d,[{"agree":True}]*3))
        self.assertFalse(native_fast_allowed(d,[{"agree":True}]*2))
        self.assertFalse(native_fast_allowed({**d,"route":"mixed_candidate"},[{"agree":True}]*3))
        self.assertFalse(native_fast_allowed(d,[{"agree":True},{"agree":True},{"agree":False}]))
    def test_layout_competing_owner_not_valid_containment(self):
        a={"id":"a","kind":"text","bbox":[0,0,80,80],"article_id":"story-a"}
        b={"id":"b","kind":"text","bbox":[20,20,50,50],"article_id":"story-a"}
        page={"regions":[a,b],"size":[100,100]}
        self.assertFalse(any(f["reason"]=="crossing_text_boxes" for f in layout_audit(page)))
        b["article_id"]="story-b";self.assertTrue(any(f["reason"]=="competing_ownership" for f in layout_audit(page)))
    def test_selection_bounded_and_duplicate_geometry(self):
        regions=[{"id":f"r{i}","kind":"text","text":f"Amount {i}","ocr_lines":[{"text":f"Amount {i}","bbox":[0,10*i,60,10*i+8],"confidence":90}],"text_source":"tesseract"} for i in range(10)]
        regions.append({**regions[0],"id":"duplicate"})
        d={"settings":{"pdf_sha256":"0"*64},"pages":[{"number":1,"size":[100,120],"regions":regions}]}
        selected,c=select_lines(d,2,.5)
        self.assertEqual(c["eligible_lines"],10);self.assertEqual(len(selected),2);self.assertEqual(c["deferred_flagged_lines"],8)
        self.assertEqual(select_lines(d,0,.5)[0],[])
    def test_feedback_split_no_holdout_training(self):
        a={"split":"train","reference":"known word","primary":"known word"}
        b={"split":"holdout","reference":"unseen word","primary":"unseen word"}
        result=train_feedback([a,b]);self.assertEqual(result["training_records"],1)
        self.assertNotIn("unseen",result["words"])
    def test_preprocessing_preserves_source_and_geometry(self):
        im=Image.new("L",(200,50),170);ImageDraw.Draw(im).text((10,8),"Sample line",fill=90)
        before=im.tobytes();cleaned,meta=variant(im)
        self.assertEqual(im.tobytes(),before);self.assertTrue(meta["original_geometry_preserved"])
        self.assertGreater(cleaned.width,0)

class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(os.environ.get("SUPER_AGENT_ROOT",str(Path(__file__).resolve().parents[2])))
        if not (cls.root/"article-extractor/mapping.py").is_file():raise unittest.SkipTest("Installed Agent project required")
        cls.root,cls.ext,cls.mapper,assembled=load_project(cls.root)
        cls.assemble=staticmethod(assembled)
    def setUp(self):
        import fitz
        self.temp=tempfile.TemporaryDirectory();self.work=Path(self.temp.name)
        self.pdf=self.work/"source.pdf";doc=fitz.open();p=doc.new_page(width=600,height=800)
        for pos,text,size in [((30,50),"Library opens today",18),((30,80),"Students attended the opening of the new library.",12),
                              ((30,100),"Books and materials were donated to the library.",12)]:
            p.insert_text(pos,text,fontsize=size)
        doc.save(self.pdf);doc.close()
    def tearDown(self):self.temp.cleanup()
    def test_pdf_triage_real_native_and_scan(self):
        import fitz,io
        native=inspect(self.pdf);self.assertEqual(native["pages"][0]["route"],"native_candidate")
        im=Image.new("RGB",(300,400),"white");ImageDraw.Draw(im).text((10,20),"Printed line",fill="black")
        buffer=io.BytesIO();im.save(buffer,format="PNG")
        p=self.work/"scan.pdf";doc=fitz.open();page=doc.new_page(width=300,height=400)
        page.insert_image(page.rect,stream=buffer.getvalue());doc.save(p);doc.close()
        self.assertEqual(inspect(p)["pages"][0]["route"],"raster_required")
    def make_mapping(self):
        # Synthetic deliberately noisy title, original crop shows Library.
        from copy import deepcopy
        texts=["Libary opens today","Students attended the opening of the new library.\nBooks and materials were donated to the library."]
        regs=[]
        for i,(box,text,kind,lines) in enumerate([
            ([25,25,260,55],texts[0],"title",[(texts[0],[28,30,220,53])]),
            ([25,60,400,110],texts[1],"text",[(texts[1].splitlines()[0],[28,65,380,84]),(texts[1].splitlines()[1],[28,85,380,104])])]):
            regs.append({"id":f"r{i}","page":1,"kind":kind,"bbox":box,"bbox_normalized":self.mapper.source_box(600,800,box),
                         "text_source":"tesseract","layout_score":.9,"text":text,"ocr_confidence":85,
                         "ocr_lines":[{"text":t,"bbox":b,"confidence":85} for t,b in lines],"article_id":"a-r0"})
        article={"id":"a-r0","page":1,"headline_region_id":"r0","headline":texts[0],"block_ids":["r1"],"photo_ids":[],
                 "status":"candidate","continuation_pages":[]}
        self.mapper.write_article_content(article,[regs[1]])
        path=self.work/"mapping.json"
        write(path,{"settings":{"structure_layout_version":3,"pdf_sha256":digest(self.pdf),
                              "parameters":{"layout_mode":"structure","dpi":72,"languages":"eng","overlays":False},
                              "issue":{"publisher":"synthetic","edition":"Synthetic test","kind":"main","issue_date":"2026-12-08"}},
                       "source_pdf":str(self.pdf),"summary":{"source_pages":1,"pages_mapped":1},"pages":[
                           {"number":1,"size":[600,800],"regions":regs,"articles":[article],"review_region_ids":[]}]})
        return path
    def args(self):
        return SimpleNamespace(fresh_native=False,fast_native_trial=False,recover_held=False,max_regions=2,
                  model=None,model_threads=1,dpi=72,languages="eng",corpus=None,gazetteer=None,max_lines=3,
                  escalation_rate=1,preprocess_lines=True,secondary="none",best_dir=None,vision_model=None)
    def test_end_to_end_review_feedback_and_candidate(self):
        source=self.make_mapping();original_hash=digest(source)
        folder=self.work/"runs";folder.mkdir()
        result=issue_run(self.args(),self.root,self.ext,self.mapper,self.assemble,folder,self.work/"cache",source,self.pdf,{})
        self.assertEqual(result["status"],"completed")
        issue=Path(result["folder"]);data=read(issue/"ocr_audit.json")
        self.assertTrue((issue/"article_graph.json").is_file());self.assertTrue((issue/"article-validation/inventory.template.json").is_file())
        self.assertEqual(digest(source),original_hash);self.assertFalse(result["summary"]["production_eligible"])
        with sqlite3.connect(issue/"audit.sqlite") as db:self.assertEqual(db.execute("SELECT COUNT(*) FROM readings").fetchone()[0],3)
        template=read(issue/"review_template.json");template["reviewer"]="SYNTHETIC TEST ONLY"
        row=next(r for r in data["samples"] if r["region_id"]=="r0")
        ref=next(r for r in template["references"] if r["id"]==row["id"])
        ref.update(verified=True,text="Library opens today")
        reference=self.work/"references.json";write(reference,template)
        reviewed=self.work/"feedback.json"
        feedback(SimpleNamespace(issue=issue,reference=reference,output=reviewed))
        learn(SimpleNamespace(feedback=[reviewed],output=self.work/"learned"))
        corrected=self.work/"corrected"
        apply_feedback(SimpleNamespace(target=self.root,issue=issue,feedback=reviewed,output=corrected))
        d=read(corrected/"mapping.json")
        h=d["pages"][0]["regions"][0]
        self.assertEqual(h["text"],"Library opens today");self.assertEqual(h["ocr_original_text"],"Libary opens today")
        self.assertEqual(digest(source),original_hash)
    def test_source_hash_mismatch(self):
        src=self.make_mapping();d=read(src);d["settings"]["pdf_sha256"]="a"*64;write(src,d)
        with self.assertRaises(ValueError):validate_source(src,self.pdf)
    def test_fresh_mapper_uses_installed_generic_layout_and_ocr_hooks(self):
        import pypdfium2 as pdfium
        from adaptive_mapper import map_candidate_page
        src=self.make_mapping();d=read(src)
        regions=[{"kind":r["kind"],"bbox":r["bbox"],"layout_score":.9} for r in d["pages"][0]["regions"]]
        def recognize(im,r,languages,line_boxes):
            region=d["pages"][0]["regions"][int(r["id"].split("-r")[-1])-1]
            line_boxes.extend(region["ocr_lines"])
            return region["text"],85,False
        dest=self.work/"fresh";dest.mkdir()
        meta=inspect(self.pdf)["pages"][0]
        params={"dpi":72,"threshold":.35,"languages":"eng","overlays":False,"adaptive_fast_native":False}
        with patch.object(self.mapper,"detect",return_value=deepcopy(regions)),patch.object(self.mapper,"recover_regions",side_effect=lambda im,rs,t:rs),patch.object(self.mapper,"recognize",side_effect=recognize):
            with pdfium.PdfDocument(self.pdf) as doc:result=map_candidate_page(self.mapper,doc,1,dest,params,meta)
        self.assertEqual(len(result["regions"]),2);self.assertTrue(result["adaptive_layout"]["secondary_tiled_pass"])
        self.assertTrue(all("adaptive_native_raw" in r for r in result["regions"]))

if __name__=="__main__":unittest.main()
