"""Fresh runner regressions: independent page selection, locking and scoring."""
from __future__ import annotations
import sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from datetime import date
from copy import deepcopy
from zipfile import ZipFile
from unittest.mock import patch
import pymupdf

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run_andhra_fresh_v13 import (sample_pages,refinement_pages,verify_issue,freeze_plan,
    review_bundle,freeze_outputs,score_frozen,baseline,stage_final,DEVELOPMENT_PDF_HASHES,EDITIONS)
from benchmark_layout import read_json,write_json,fingerprint


class FreshTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.primary=self.root/"tessdata";self.primary.mkdir()
        for lang in ("tel","eng"):(self.primary/f"{lang}.traineddata").write_bytes(lang.encode())
        self.best=self.root/"best.traineddata";self.best.write_bytes(b"best")
        self.args=SimpleNamespace(output=self.root/"run",date=date(2026,12,3),scope="sample",best_tel=self.best)
        self.items=[]
        for kind,edition in EDITIONS.items():
            pdf=self.root/edition[1];pdf.write_bytes(kind.encode())
            mp=self.root/f"{kind}-map.json";write_json(mp,{"fixture":kind})
            fp=self.root/f"{kind}-final.json";write_json(fp,{"fixture":kind})
            issue={"publisher":"andhra-prabha","edition":edition[0],"kind":kind,
                "issue_date":"2026-12-03","source_pages":5,"mapped_pages":5,"complete":True}
            self.items.append({"kind":kind,"pdf":pdf,"digest":fingerprint(pdf),"mapping_path":mp,"final_path":fp,
                "final":{"issue":issue},"evaluation_pages":[1,3,5],"selected":[3,5]})

    def test_page_selection_fixed_before_predictions(self):
        self.assertEqual(sample_pages(10),[1,5,10])
        self.assertEqual(sample_pages(21),[1,11,21])
        self.assertEqual(refinement_pages(5,"sample"),[3,5])
        self.assertEqual(refinement_pages(5,"all"),[2,3,4,5])

    def test_small_invalid_issue(self):
        with self.assertRaises(ValueError):sample_pages(2)

    def test_issue_identity_and_full_coverage(self):
        report=self.items[0]["final"]
        self.assertEqual(verify_issue(report,"main",self.args.date),report["issue"])
        with self.assertRaises(ValueError):verify_issue(report,"district",self.args.date)
        with self.assertRaises(ValueError):verify_issue(report,"main",date(2026,12,4))
        bad=deepcopy(report);bad["issue"]["complete"]=False
        with self.assertRaises(ValueError):verify_issue(bad,"main",self.args.date)

    def test_plan_initializes_unlabelled_templates(self):
        plan,digest=freeze_plan(self.items,self.args,self.primary)
        self.assertEqual(digest,fingerprint(self.args.output/"plan.json"))
        for kind in EDITIONS:
            r=read_json(self.args.output/"references"/f"{kind}.json")
            self.assertEqual([p["page"] for p in r["pages"]],[1,3,5])
            self.assertTrue(all(not p["reviewed"] and p["articles"]==[] for p in r["pages"]))
        # Resume cannot alter the predeclared page scope.
        freeze_plan(self.items,self.args,self.primary)
        self.args.scope="all"
        with self.assertRaisesRegex(ValueError,"different sources or scope"):freeze_plan(self.items,self.args,self.primary)

    def test_same_pdf_for_both_editions_rejected(self):
        self.items[1]["digest"]=self.items[0]["digest"]
        with self.assertRaisesRegex(ValueError,"identical PDFs"):freeze_plan(self.items,self.args,self.primary)

    def test_review_bundle_has_no_predictions(self):
        plan,_=freeze_plan(self.items,self.args,self.primary)
        with ZipFile(review_bundle(self.args.output,plan)) as z:
            self.assertEqual(set(z.namelist()),{"manifest.json","main-ananthapuram-main.pdf",
                   "district-guntur.pdf","references/main.json","references/district.json"})
            self.assertIsNone(z.testzip())

    def test_output_fingerprint_lock(self):
        _,digest=freeze_plan(self.items,self.args,self.primary)
        paths={i["kind"]:{"v13":i["final_path"]} for i in self.items}
        freeze_outputs(self.args.output,digest,paths)
        freeze_outputs(self.args.output,digest,paths)
        write_json(self.items[0]["final_path"],{"mutated":True})
        with self.assertRaisesRegex(ValueError,"Frozen machine outputs changed"):
            freeze_outputs(self.args.output,digest,paths)

    def test_scoring_requires_reviewed_references(self):
        _,digest=freeze_plan(self.items,self.args,self.primary)
        paths={i["kind"]:{"v13":i["final_path"]} for i in self.items}
        freeze_outputs(self.args.output,digest,paths)
        with self.assertRaisesRegex(ValueError,"reviewed full-page annotations"):score_frozen(self.args.output)

    def test_scoring_without_rerunning_inference(self):
        plan,digest=freeze_plan(self.items,self.args,self.primary)
        paths={}
        for i in self.items:
            k=i["kind"];e=plan["editions"][k]
            refs=[];articles=[]
            for n in e["evaluation_pages"]:
                title="A complete verified headline "+str(n)
                text="first verified paragraph alpha. second verified section beta. final verified conclusion gamma."
                refs.append({"page":n,"reviewed":True,"articles":[{"id":f"{k}-{n}","headline":title,"body":text,
                    "ordered_anchors":["first verified paragraph alpha","second verified section beta","final verified conclusion gamma"],
                    "critical_terms":[]}]})
                articles.append({"candidate_id":f"candidate-{n}","headline":title,"pages":[n],
                                 "headline_source":{"page":n},"chunks":[{"text":text}]})
            write_json(self.args.output/"references"/f"{k}.json",{"edition":e["edition"],"pdf_sha256":e["pdf_sha256"],"pages":refs})
            write_json(i["final_path"],{"issue":{**i["final"]["issue"],"pdf_sha256":e["pdf_sha256"]},"articles":articles})
            paths[k]={"v13":i["final_path"]}
        freeze_outputs(self.args.output,digest,paths)
        score_frozen(self.args.output)
        report=read_json(self.args.output/"fresh-score.json")
        self.assertTrue(report["v13_combined_pass"])
        self.assertEqual(report["stages"]["v13"]["complete_articles"],6)
        self.assertEqual(report["stages"]["v13"]["complete_story_recall"],1.0)
        self.assertTrue((self.args.output/"reference-lock.json").is_file())

    def test_fresh_downloader_path_and_cached_baseline(self):
        kind="main";args=self.args;args.pdf_dir=None
        dest=args.output/"v9"/kind
        pdf=self.root/"actual.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):doc.new_page()
            doc.save(pdf)
        issue={"publisher":"andhra-prabha","kind":kind,"edition":EDITIONS[kind][0],
               "issue_date":"2026-12-03","complete":True,"source_pages":3,"mapped_pages":3,
               "source_pdf":str(pdf),"pdf_sha256":fingerprint(pdf)}
        mapping={"settings":{"pdf_sha256":issue["pdf_sha256"],"andhra_prabha_layout_version":9,
                    "issue":{k:issue[k] for k in ("publisher","kind","edition","issue_date")}},
                 "source_pdf":str(pdf),"summary":{"source_pages":3},
                 "pages":[{"number":n,"size":[10,20],"regions":[],"articles":[]} for n in (1,2,3)]}
        def fake(name,*argv,env=None):
            if name=="validate_edition.py":
                self.assertEqual(env["ARTICLE_ANDHRA_STORY_V9"],"1")
                self.assertIn("--date",argv);self.assertIn("2026-12-03",argv)
                self.assertIn(EDITIONS[kind][0],argv);self.assertNotIn("--pdf",argv)
                mpath=dest/"mapped"/"fixture"/"mapping.json";write_json(mpath,mapping)
                issue.update(mapping_path=str(mpath),mapping_sha256=fingerprint(mpath))
                write_json(dest/"extraction.json",{"issue":issue,"articles":[],"summary":{}})
            else:
                self.assertEqual(name,"extract_andhra_v9.py")
                write_json(dest/"extraction-v9.json",{"issue":issue,"articles":[],"summary":{}})
        with patch("run_andhra_fresh_v13.run_python",side_effect=fake) as runner:
            result=baseline(kind,args)
            self.assertEqual(result["selected"],[2,3])
            self.assertEqual(runner.call_count,2)
            baseline(kind,args)
            self.assertEqual(runner.call_count,2)

    def test_stage_resume_rejects_wrong_mapping_fingerprint(self):
        item=self.items[0]
        dest=self.root/"stage"
        mapping={"settings":{"pdf_sha256":item["digest"],"issue":item["final"]["issue"]},
                 "summary":{"source_pages":5},"pages":[{"number":n,"regions":[],"articles":[]} for n in range(1,6)]}
        mpath=dest/"mapping.json";write_json(mpath,mapping)
        raw={"issue":{**item["final"]["issue"],"pdf_sha256":item["digest"],"mapping_sha256":"wrong"},"articles":[]}
        write_json(dest/"extraction-v12.json",raw)
        with self.assertRaisesRegex(ValueError,"mapping SHA-256 mismatch"):
            stage_final(item,mapping,mpath,dest,"v12")


if __name__=="__main__":unittest.main()
