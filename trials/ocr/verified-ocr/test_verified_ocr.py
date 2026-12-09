"""Standalone correctness checks for V6 review and validation-only replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import base64
import contextlib
import copy
import io
import json
import os
import shutil
import sys
import unittest

import ocr_challenger as o
import ocr_shadow_audit as shadow
import verified_ocr as v

HERE=Path(__file__).resolve().parent
PNG=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/bXcAAAAASUVORK5CYII=")

def reading(text, score=.99):
    return {"status":"ok","text":text,"engine_confidence":score,"seconds":0.01}

def record(i, mapped, paddle, best=None):
    row={"id":f"{i:020x}","page":1,"region_id":"r1","line_index":i,
        "bbox":[1,i*10+1,200,i*10+10],"page_size":[1000,1000],"region_bbox":[0,0,300,999],
        "category":"numeric" if o.numbers(mapped) else "body","mapped_text":mapped,"mapped_confidence":92.0,
        "pdf_sha256":"a"*64,"publisher":"test","edition":"sample"}
    p=reading(paddle)
    b=reading(best) if best is not None else {"status":"not_needed","text":None,"seconds":0}
    return {**row,"paddle_v5":p,"tesseract_best":b,**shadow.classify(row,p,b),"article_ids":["a-r1"]}

def fake_audit(root):
    root.mkdir()
    images=root/"lines/images";images.mkdir(parents=True)
    lines=[record(0,"Value 80","Value 50","Value 50"),record(1,"A typo","A type","A type"),
           *[record(i,"Ordinary line","Ordinary line") for i in range(2,12)]]
    samples=[]
    for r in lines:
        f=images/(r["id"]+".png");f.write_bytes(PNG)
        r.update(image="images/"+f.name,image_sha256=o.digest(f),crop_bbox=r["bbox"],render_scale=2.0)
        omit={"paddle_v5","tesseract_best","status","numeric_disagreement","proposal","requires_review","note","article_ids"}
        samples.append({k:x for k,x in r.items() if k not in omit})
    src={"pdf_sha256":"a"*64,"mapping_sha256":"b"*64,"publisher":"test","edition":"sample","issue_date":"2026-12-07","kind":"main"}
    o.write(root/"lines/samples.json",{"schema":"super-ocr-line-pilot-v1","sources":[src],"samples":samples})
    report={"schema":v.AUDIT,"source_mapping":"/test/mapping.json","mapping_sha256":"b"*64,"extraction_sha256":"c"*64,
            "summary":{"lines_examined":len(lines),"numeric_disagreement_lines":1,"review_lines":2},"lines":lines}
    path=root/"ocr_shadow_audit.json";o.write(path,report)
    return path

class VerifiedReview(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.audit=fake_audit(self.root/"audit")

    def prepare(self,n=3):
        with contextlib.redirect_stdout(io.StringIO()):
            data=v.prepare([self.audit],self.root/"review",n)
        return data,self.root/"review"

    def labels(self,data,path,decisions):
        p=path/"refs.json"
        o.write(p,{"schema":v.LABELS,"dataset_sha256":o.digest(path/"review_dataset.json"),"labels":decisions})
        return p

    def test_prioritized_all_disagreements_and_random_agreements(self):
        data,path=self.prepare()
        self.assertEqual(len(data["rows"]),5)
        self.assertEqual([r["stratum"] for r in data["rows"]][:2],["numeric_disagreement","other_disagreement"])
        self.assertEqual(len(list((path/"images").glob("*.png"))),5)
        source=data["sources"][0]
        self.assertEqual(source["population_lines"],12)
        self.assertEqual(source["selected_by_stratum"]["agreement_sample"],3)
        audit=o.read(self.audit)
        self.assertEqual([r["id"] for r in v.selected_rows(audit["lines"],3,"super-ocr-v6")],[r["id"] for r in data["rows"]])
        self.assertEqual(len(v.selected_rows(audit["lines"],None,"any")),12)
        self.assertIn("Export verified references",(path/"review.html").read_text())

    def test_stale_image_rejected_on_prepare(self):
        (self.audit.parent/"lines/images"/(f"{0:020x}.png")).write_bytes(b"changed")
        with self.assertRaises(ValueError):self.prepare()

    def test_stale_image_rejected_on_score(self):
        _,path=self.prepare()
        next((path/"images").glob("*.png")).write_bytes(b"changed")
        with self.assertRaises(ValueError):v.load_review(path)

    def test_tampered_audit_flags_refused(self):
        a=o.read(self.audit);a["lines"][0]["numeric_disagreement"]=False
        o.write(self.audit,a)
        with self.assertRaisesRegex(ValueError,"audit outcomes"):self.prepare()

    def test_tampered_line_geometry_refused(self):
        a=o.read(self.audit);a["lines"][0]["bbox"]=[2,3,4,5]
        o.write(self.audit,a)
        with self.assertRaisesRegex(ValueError,"source metadata"):self.prepare()

    def test_duplicate_audit_pdf_refused(self):
        duplicate=self.root/"duplicate";shutil.copytree(self.audit.parent,duplicate)
        with self.assertRaisesRegex(ValueError,"duplicate source PDFs"):
            v.prepare([self.audit,duplicate/self.audit.name],self.root/"review",3)

    def test_multi_publisher_review_same_rules(self):
        second=fake_audit(self.root/"second")
        a=o.read(second);ds=o.read(second.parent/"lines/samples.json")
        ds["sources"][0].update(pdf_sha256="d"*64,publisher="second-paper")
        for row in ds["samples"]:
            row.update(pdf_sha256="d"*64,publisher="second-paper")
        for row in a["lines"]:
            row.update(pdf_sha256="d"*64,publisher="second-paper")
        o.write(second.parent/"lines/samples.json",ds);o.write(second,a)
        with contextlib.redirect_stdout(io.StringIO()):
            data=v.prepare([self.audit,second],self.root/"combined",3)
        self.assertEqual(len(data["sources"]),2)
        self.assertEqual({x["publisher"] for x in data["sources"]},{"test","second-paper"})
        self.assertEqual(len(data["rows"]),10)
        self.assertEqual(len({x["review_id"] for x in data["rows"]}),10)

    def test_agreement_sample_can_detect_shared_ocr_error(self):
        data,_=self.prepare()
        row=next(r for r in data["rows"] if r["stratum"]=="agreement_sample")
        refs={row["review_id"]:{"status":"verified","confirmed":True,"assisted":False,"text":"Ordinary lime"}}
        m=v.score(data,refs)
        self.assertEqual(m["verified_lines_differing_from_mapping"],1)
        self.assertEqual(m["blind"]["engines"]["mapped"]["character_errors"],1)
        self.assertEqual(m["blind"]["engines"]["paddle_v5"]["character_errors"],1)

    def test_safe_path_rejects_escape(self):
        with self.assertRaises(ValueError):v.safe_child(self.root,"../data")
        with self.assertRaises(ValueError):v.safe_child(self.root,"/tmp/data")

    def test_no_reference_has_no_accuracy_claim(self):
        data,_=self.prepare()
        r=v.score(data,{})
        self.assertEqual(r["verified_references"],0)
        self.assertIsNone(r["blind"]["engines"]["mapped"]["cer"])
        self.assertTrue(r["promotion_status"].startswith("NOT_PROMOTED"))

    def test_blind_assisted_and_fair_pair_metrics(self):
        data,path=self.prepare()
        rows=data["rows"]
        dec={rows[0]["review_id"]:{"status":"verified","confirmed":True,"assisted":False,"text":"Value 50"},
            rows[1]["review_id"]:{"status":"verified","confirmed":True,"assisted":True,"text":"A type"},
            rows[2]["review_id"]:{"status":"verified","confirmed":True,"assisted":False,"text":"Ordinary line"},
            rows[3]["review_id"]:{"status":"unreadable","assisted":False,"reason":"clipped"}}
        refs=self.labels(data,path,dec)
        loaded,d=v.load_review(path)
        labels=v.load_labels(refs,loaded,d)
        r=v.score(loaded,labels)
        self.assertEqual((r["blind_references"],r["assisted_references"],r["unreadable"]),(2,1,1))
        m=r["blind"]["engines"]["mapped"]
        self.assertEqual(m["character_errors"],1)
        self.assertEqual(m["numeric_exact_lines"],0)
        self.assertEqual(r["blind"]["engines"]["paddle_v5"]["numeric_exact_rate"],1.0)
        self.assertEqual(r["blind"]["engines"]["tesseract_best"]["missing_predictions"],1)
        self.assertEqual(r["blind"]["paired_comparisons"]["mapped_vs_tesseract_best"]["common_lines"],1)
        self.assertEqual(r["verified_lines_differing_from_mapping"],2)
        self.assertEqual(r["by_stratum"]["agreement_sample"]["blind"]["verified_reference_lines"],1)

    def test_invalid_reference_identity_and_unconfirmed_rejected(self):
        data,path=self.prepare()
        sid=data["rows"][0]["review_id"]
        refs=self.labels(data,path,{sid:{"status":"verified","assisted":False,"text":"Value 50"}})
        d=o.digest(path/"review_dataset.json")
        with self.assertRaisesRegex(ValueError,"not explicitly confirmed"):v.load_labels(refs,data,d)
        r=o.read(refs);r["dataset_sha256"]="wrong";o.write(refs,r)
        with self.assertRaisesRegex(ValueError,"different dataset"):v.load_labels(refs,data,d)

    def test_unknown_review_id_refused(self):
        data,path=self.prepare()
        refs=self.labels(data,path,{"foreign":{"status":"verified","confirmed":True,"assisted":False,"text":"x"}})
        with self.assertRaisesRegex(ValueError,"unknown review line"):v.load_labels(refs,data,o.digest(path/"review_dataset.json"))

    def test_control_multiline_and_empty_refused(self):
        for text in ("", "x\ny", "hello\tworld", "\u200d","x"*2001):
            with self.subTest(text=text[:10]),self.assertRaises(ValueError):v.clean_reference(text)

    def test_score_artifact_never_overwrites(self):
        data,path=self.prepare()
        refs=self.labels(data,path,{})
        out=self.root/"score.json";out.write_text("original")
        with self.assertRaises(ValueError):v.write_score(path,refs,out)
        self.assertEqual(out.read_text(),"original")

    def test_body_span_loss_is_rejected(self):
        sample={"articles":[{"headline_source":{"region_id":"h"},"headline":"Headline","assets":[],
                 "chunks":[{"text":"First","source_regions":[{"region_id":"b","start":0,"end":5}]}]}]}
        regions={"h":{"text":"Headline"},"b":{"text":"First Second"}}
        with self.assertRaisesRegex(ValueError,"suffix omitted"):v.verify_article_spans(sample,regions)

    def test_prepare_refuses_existing_output(self):
        out=self.root/"review";out.mkdir();(out/"keep").write_text("keep")
        with self.assertRaises(ValueError):v.prepare([self.audit],out)
        self.assertTrue((out/"keep").exists())


@unittest.skipUnless(os.getenv("SUPER_AGENT_ROOT"), "Set SUPER_AGENT_ROOT and use extractor virtualenv for replay integration")
class ReplayIntegration(unittest.TestCase):
    """Actual existing assembly + PDF crop, synthetic reference/predictions only."""
    def test_source_preserved_and_replayed_correction(self):
        target=Path(os.environ["SUPER_AGENT_ROOT"]).resolve()
        extractor=target/"article-extractor"
        sys.path[:0]=[str(extractor/"newspaper-extraction"),str(extractor),str(target)]
        import mapping as mapper
        from assemble import assemble
        with TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
            root=Path(td)
            source=root/"source";source.mkdir()
            pdf=source/"fixture.pdf";shutil.copyfile(HERE/"fixtures/fixture.pdf",pdf)
            mapping=o.read(HERE/"fixtures/mapping.json")
            mapping["source_pdf"]=str(pdf)
            mapping["settings"]["pdf_sha256"]=o.digest(pdf)
            region=next(r for r in mapping["pages"][0]["regions"] if r["id"]=="b1")
            idx=next(i for i,l in enumerate(region["ocr_lines"]) if l["text"]=="Books were donated.")
            region["ocr_lines"][idx]["text"]="Books were donat3d."
            region["text"]="\n".join(l["text"] for l in region["ocr_lines"])
            for page in mapping["pages"]:
                byid={r["id"]:r for r in page["regions"]}
                for a in page["articles"]:
                    mapper.write_article_content(a,[byid[rid] for rid in a["block_ids"]])
            mp=source/"mapping.json";o.write(mp,mapping)
            ep=source/"extraction.json";o.write(ep,assemble(mp))
            mh,eh=o.digest(mp),o.digest(ep)
            def scripted_reader(p):
                data=o.read(p.parent.parent/"samples.json")
                r=next(r for r in data["samples"] if r["image"]==str(p.relative_to(p.parent.parent)))
                return {"text":r["mapped_text"].replace("donat3d","donated"),"engine_confidence":.99}
            folder=root/"audit"
            a=shadow.audit_issue(mp,folder,scripted_reader,scripted_reader,{"test":"synthetic"},0,2)
            self.assertEqual(a["numeric_disagreement_lines"],1)
            review=root/"review";data=v.prepare([folder/"ocr_shadow_audit.json"],review,40)
            labels={"schema":v.LABELS,"dataset_sha256":o.digest(review/"review_dataset.json"),
                    "labels":{r["review_id"]:{"status":"verified","confirmed":True,"assisted":False,
                            "text":r["mapped_text"].replace("donat3d","donated")} for r in data["rows"]}}
            refs=review/"verified_references.json";o.write(refs,labels)
            out=root/"replay";r=v.replay(review,refs,"issue-001",target,out)
            self.assertEqual(r["corrected_lines"],1)
            self.assertFalse(r["database_changed"])
            self.assertEqual(o.digest(mp),mh);self.assertEqual(o.digest(ep),eh)
            extraction=o.read(out/"extraction.json")
            self.assertIn("Books were donated.",extraction["articles"][0]["chunks"][0]["text"])
            self.assertEqual(assemble(out/"mapping.json")["articles"],extraction["articles"])
            shadow.accepted_sources(out/"mapping.json")
            # Tampered input cannot produce a corrected output.
            mp.write_text(mp.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"source file hash mismatch"):
                v.replay(review,refs,"issue-001",target,root/"rejected")
            self.assertFalse((root/"rejected").exists())


if __name__=="__main__":unittest.main()
