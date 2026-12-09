import os,sys,tempfile,unittest,json,shutil,subprocess
from pathlib import Path
from datetime import datetime
from unittest.mock import patch
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SUPER_AGENT_ROOT",HERE.parents[1])).resolve()
from common import sha,write,read,IST
from handoff import merge
from retry_tick import due_slot
from super_run import config,report_summary
from page_inventory import inventory
from PIL import Image,ImageDraw
from pypdf import PdfWriter
sys.path.insert(0,str(ROOT))
from acquisition import append_lossless_image,inspect_pdf
DAY="2026-12-08"

def fixture(root,name="a",pub="one",edition="main"):
    d=root/"downloads"/DAY/pub;d.mkdir(parents=True,exist_ok=True)
    p=d/(name+".pdf");writer=PdfWriter()
    im=Image.new("RGB",(720,1080),"white");draw=ImageDraw.Draw(im)
    for n in range(20):draw.rectangle((35+(n%2)*300,20+(n//2)*100,270+(n%2)*300,50+(n//2)*100),fill="black")
    append_lossless_image(writer,im);writer.write(p)
    row={"publisher":pub,"edition":edition,"kind":"main","edition_id":name,"section":"","status":"downloaded","file":str(p),"pages":1,"sha256":sha(p),"manifest":str(p.with_suffix(".json"))}
    write(row["manifest"],{"publisher":pub,"edition":edition,"edition_type":"main","edition_id":name,"section":"","publication_date":DAY,
                           "sha256":row["sha256"],"page_count":1,"pdf":p.name,"verification_status":"verified_basic","pages":[{}]})
    return row

class Gates(unittest.TestCase):
    def test_manifest_and_pdf_gates(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);good=fixture(root);bad=fixture(root,"b",edition="other")
            mf=read(bad["manifest"]);mf["publication_date"]="2026-12-07";write(bad["manifest"],mf)
            failed={**good,"edition":"failed","status":"date_unverified"}
            original={"issue_date_ist":DAY,"editions":[good,bad,failed]}
            eligible,held=merge(root,original,None,None,[root/"downloads"],inspect_pdf)
            self.assertEqual(len(eligible["editions"]),1);self.assertEqual(len(held),2)
            self.assertEqual(eligible["editions"][0]["sha256"],good["sha256"])
    def test_persistent_recovery_evidence_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);good=fixture(root);source={**good,"status":"date_unverified"}
            run=root/"trial";attempt=run/"attempt";attempt.mkdir(parents=True);candidate=attempt/"capture.pdf";shutil.copy2(good["file"],candidate)
            r={"status":"verified_candidate","reasons":[],"structural_pdf_verified":True,"expected_pages":1,"captured_pages":1,
                "source_identity":source,"date_verification":{"confirmed":True},"stale_check":{"hold":False},"page_acquisition":[{"page":1}],
                "candidate_pdf":str(candidate),"sha256":sha(candidate),"attempt":str(attempt)}
            entry={**source,"status":"verified_candidate","result":r};report={"issue_date_ist":DAY,"editions":[entry]}
            write(attempt/"attempt.json",r)
            original={"issue_date_ist":DAY,"editions":[source]}
            ok,held=merge(root,original,report,run,[root/"downloads"],inspect_pdf)
            self.assertEqual(len(ok["editions"]),1);self.assertFalse(held)
            r["date_verification"]["confirmed"]=False
            fail,_=merge(root,original,report,run,[root/"downloads"],inspect_pdf);self.assertFalse(fail["editions"])
    def test_baseline_not_replaced_by_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);good=fixture(root)
            fake={**good,"status":"verified_candidate","result":{}}
            report={"issue_date_ist":DAY,"editions":[good]}
            ok,_=merge(root,report,{"issue_date_ist":DAY,"editions":[fake]},root/"trial",[root/"downloads"],inspect_pdf)
            self.assertEqual(ok["editions"][0]["origin"],"existing_verified_archive")
    def test_duplicate_same_pdf_provenance_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=fixture(root,"a","one","A");b=fixture(root,"b","two","B")
            report={"issue_date_ist":DAY,"editions":[a,b]}
            ok,_=merge(root,report,None,None,[root/"downloads"],inspect_pdf)
            self.assertEqual(len(ok["editions"]),2)
            try:import pypdfium2
            except ImportError:self.skipTest("pypdfium2 unavailable in collector runtime")
            out=inventory(ok);self.assertEqual(out["counted_pages"],2);self.assertEqual(out["duplicate_occurrences"],1)
    def test_hash_change_never_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=fixture(root);Path(a["file"]).write_bytes(b"changed")
            ok,held=merge(root,{"issue_date_ist":DAY,"editions":[a]},None,None,[root/"downloads"],inspect_pdf)
            self.assertFalse(ok["editions"]);self.assertEqual(len(held),1)
    def test_different_day_recovery_rejected(self):
        with self.assertRaises(ValueError):merge(Path("/tmp"),{"issue_date_ist":DAY,"editions":[]},{"issue_date_ist":"2026-12-07","editions":[]},None,[],inspect_pdf)
    def test_measured_quality_gate_requires_multiple_publishers_and_no_regression(self):
        from quality_gate import evaluate,METRICS
        with tempfile.TemporaryDirectory() as d:
            files=[]
            for i in range(3):
                p=Path(d)/f"{i}.json"
                write(p,{"issue":{"publisher":str(i),"edition":"main","issue_date":DAY,"pdf_sha256":str(i)},
                    "accuracy":{"status":"measured",**{k:92 for k in METRICS}},
                    "comparison":{"baseline_accuracy":{"status":"measured",**{k:90 for k in METRICS}}}})
                files.append(p)
            self.assertFalse(evaluate(files[:1])["measured_article_metric_gate"])
            result=evaluate(files);self.assertTrue(result["measured_article_metric_gate"]);self.assertFalse(result["production_eligible"])
            broken=read(files[0]);broken["accuracy"][METRICS[0]]=89;write(files[0],broken)
            self.assertFalse(evaluate(files)["measured_article_metric_gate"])
    def test_schedule_same_day_budget(self):
        moment=datetime(2026,12,8,10,5,tzinfo=IST)
        self.assertEqual(due_slot(DAY,["10:00","12:00"],{},moment),"10:00")
        self.assertIsNone(due_slot(DAY,["10:00"],{"10:00":{}},moment))
        self.assertIsNone(due_slot("2026-12-07",["10:00"],{},moment))
    def test_no_eligible_inputs_stops_before_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"article-extractor/newspaper-extraction").mkdir(parents=True)
            for f in ("agent.py","article-extractor/mapping.py","article-extractor/newspaper-extraction/assemble.py"):(root/f).write_text("")
            for f in ("acquisition.py","newspaper_observability.py","publisher_registry.py"):
                if (ROOT/f).is_file():shutil.copy2(ROOT/f,root/f)
            report=root/"report.json";write(report,{"issue_date_ist":DAY,"editions":[{"publisher":"fixture","edition":"A","kind":"main","status":"date_unverified"}]})
            cmd=[sys.executable,str(HERE/"super_run.py"),"run","--target",str(root),"--report",str(report),"--skip-recovery","--no-inventory",
                 "--collector-python",sys.executable,"--extractor-python",sys.executable,"--secondary","none"]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,2,p.stdout+p.stderr)
            runs=list((root/"trials/super-pipeline/runs").glob("2026-*"));state=read(runs[0]/"pipeline_report.json")
            self.assertEqual(state["status"],"blocked_no_verified_inputs");self.assertNotIn("adaptive_extraction",state["stages"])
    def test_real_subprocess_handoff_inventory_and_resume(self):
        try:import pypdfium2
        except ImportError:self.skipTest("pypdfium2 unavailable")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"article-extractor/newspaper-extraction").mkdir(parents=True)
            for f in ("agent.py","article-extractor/mapping.py","article-extractor/newspaper-extraction/assemble.py"):(root/f).write_text("")
            for f in ("acquisition.py","newspaper_observability.py","publisher_registry.py"):
                if (ROOT/f).is_file():shutil.copy2(ROOT/f,root/f)
            a=fixture(root);report=root/"report.json";write(report,{"issue_date_ist":DAY,"editions":[a]})
            cmd=[sys.executable,str(HERE/"super_run.py"),"run","--target",str(root),"--report",str(report),"--skip-recovery","--collection-only",
                 "--collector-python",sys.executable,"--extractor-python",sys.executable]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            runs=list((root/"trials/super-pipeline/runs").glob("2026-*"));run=runs[0];state=read(run/"pipeline_report.json")
            self.assertEqual(state["status"],"collection_trial_complete")
            self.assertEqual(state["counts"]["eligible_issues"],1)
            self.assertEqual(state["counts"]["rendered_pages"],1)
            self.assertEqual(sha(a["file"]),a["sha256"])
            p=subprocess.run([sys.executable,str(HERE/"super_run.py"),"resume","--target",str(root),"--run",str(run)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            self.assertEqual(len(list(run.glob("cycle-*"))),1)
if __name__=="__main__":unittest.main()
