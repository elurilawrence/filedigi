import os,sys,tempfile,unittest,subprocess,venv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from copy import deepcopy
from intelligence import digest,read,write
from reader_runtime import launch_path,probe_runtime
from quality_guard import protection,compare_contents
from consensus import select_lines,decide,best_rows,paddle_rows,prepare_variants
from adaptive_document import sample_report,issue_run
from adaptive_mapper import map_pdf

class OptimizationTests(unittest.TestCase):
    def test_actual_venv_symlink_launch_path_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            # No package downloads: create minimal probe fixtures for the
            # runtime discovery check. Using a real venv proves the bug fix.
            root=Path(d)/"venv";venv.EnvBuilder(with_pip=False,symlinks=True).create(root)
            py=root/"bin/python"
            site=Path(subprocess.check_output([str(py),"-c","import site; print(site.getsitepackages()[0])"],text=True).strip())
            for dist,module in (("paddleocr","paddleocr"),("paddlepaddle_gpu","paddle")):
                (site/(module+".py")).write_text("")
                meta=site/(dist+"-1.0.dist-info");meta.mkdir()
                (meta/"METADATA").write_text(f"Name: {dist.replace('_','-')}\nVersion: 1.0\n")
            self.assertEqual(launch_path(py),py)
            result=probe_runtime(py)
            self.assertEqual(Path(result["prefix"]),root)
            self.assertIn("paddlepaddle-gpu",result["packages"])
            self.assertNotEqual(py.resolve(),py)
    def test_preflight_refuses_missing_environment(self):
        with self.assertRaises(ValueError):launch_path("/no/such/python")
    def test_exact_content_renumbered_distinguished_from_changes(self):
        a={"candidate_id":"a1","headline":"News","pages":[1],"chunks":[{"position":1,"text":"Amount 10","pages":[1]}],"assets":[]}
        b={**deepcopy(a),"candidate_id":"a9"}
        self.assertEqual(compare_contents({"articles":[a]},{"articles":[b]})["rekeyed_exact_content_matches"],1)
        b["chunks"][0]["text"]="Amount 100"
        self.assertEqual(compare_contents({"articles":[a]},{"articles":[b]})["exact_content_1to1"],0)
    def test_duplicate_matches_are_not_claimed(self):
        a={"candidate_id":"a1","headline":"News","pages":[1],"chunks":[],"assets":[]}
        result=compare_contents({"articles":[a]},{"articles":[{**a,"candidate_id":"a2"},{**a,"candidate_id":"a3"}]})
        self.assertEqual(result["exact_content_1to1"],0)
        self.assertTrue(result["ambiguous_duplicate_content"])
    def test_photo_changed_blocks_exact_match(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a";q=Path(d)/"b";p.write_bytes(b"one");q.write_bytes(b"two")
            a={"candidate_id":"x","headline":"News","pages":[1],"chunks":[],"assets":[{"file":str(p),"page":1,"bbox":[0,0,1,1]}]}
            b=deepcopy(a);b["assets"][0]["file"]=str(q)
            self.assertEqual(compare_contents({"articles":[a]},{"articles":[b]})["exact_content_1to1"],0)
    def test_protected_export_baseline_always(self):
        b={"articles":[{"candidate_id":"a","headline":"Original","pages":[1],"chunks":[],"assets":[]}],"review":[]}
        c={"articles":[],"review":[{}]}
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            gate=protection(folder,b,c,{"exact_preserved":0,"missing_or_changed":["a"]})
            self.assertEqual(read(folder/"protected_extraction.json"),b)
            self.assertFalse(gate["production_eligible"])
    def test_conflicting_crop_is_not_silently_dropped(self):
        lines=[{"text":"Value 10","bbox":[0,0,50,10],"confidence":90},
               {"text":"Value 100","bbox":[0,0,50,10],"confidence":90}]
        d={"settings":{"pdf_sha256":"a"*64},"pages":[{"number":1,"size":[100,100],"regions":[
            {"kind":"text","id":"r","text":"Value","ocr_lines":lines}]}]}
        selected,stats=select_lines(d,5,1)
        self.assertEqual(stats["eligible_lines"],1)
        self.assertIn("conflicting_same_box",selected[0]["reasons"])
        row=decide(selected[0],{"status":"ok","text":selected[0]["primary"]})
        self.assertEqual(row["status"],"numeric_disagreement")
    def test_audit_spreads_across_pages_and_regions(self):
        pages=[]
        for page in (1,2,3):
            r={"kind":"text","id":f"r{page}","text":"Value","ocr_lines":[{"text":f"Value {i}","bbox":[0,i*10,50,i*10+8],"confidence":40} for i in range(12)]}
            pages.append({"number":page,"size":[100,130],"regions":[r]})
        d={"settings":{"pdf_sha256":"a"*64},"pages":pages}
        rows,stats=select_lines(d,3,1)
        self.assertEqual({r["page"] for r in rows},{1,2,3})
        self.assertEqual(stats["selected_lines"],3)
    def test_raster_only_mapping_returns_original_without_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"mapping.json";write(p,{"pages":[{"number":1}]})
            result=map_pdf(None,None,None,root,{},{"pages":[{"route":"raster_required"}]},root/"missing.onnx",1,baseline_path=p)
            self.assertEqual(result,p)
    def test_report_sampling_prioritizes_publisher_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for pub in ("x","y","z"):
                for kind in ("main","district"):
                    pdf=root/(pub+kind+".pdf");pdf.write_bytes((pub+kind).encode())
                    rows.append({"publisher":pub,"kind":kind,"status":"downloaded","file":str(pdf)})
            report=root/"report.json";write(report,{"issue_date_ist":"2026-12-08","editions":rows})
            result,_=sample_report(report,root,3,1)
            self.assertEqual(len({r["publisher"] for r in result["editions"]}),3)
    def test_paddle_subprocess_retains_launch_path_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);crop=root/"line.png";crop.write_bytes(b"crop")
            a=SimpleNamespace(paddle_runtime={"launch_path":"/trial/bin/python","model_dir":"/model","model_sha256":"m","runtime":{"prefix":"/trial"}},
                    paddle_model_name="local",secondary_threads=2,secondary_timeout=10,paddle_batch=8)
            row={"id":"line","crop":str(crop),"crop_sha256":digest(crop)}
            def worker(cmd,**kwargs):
                self.assertEqual(cmd[0],"/trial/bin/python")
                write(Path(cmd[cmd.index("--output")+1]),{"rows":{"line":{"text":"test","status":"ok"}}})
                return SimpleNamespace(returncode=0)
            with patch("consensus.subprocess.run",side_effect=worker) as proc:
                result,meta=paddle_rows(a,[row],root,root/"cache")
                self.assertEqual(result["line"]["text"],"test")
                self.assertEqual(meta["nonempty_successes"],1)
                result,meta=paddle_rows(a,[row],root,root/"cache")
                self.assertEqual(meta["cache_hits"],1)
                self.assertEqual(proc.call_count,1)
    def test_best_reader_parallel_deterministic_cache(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);(base/"eng.traineddata").write_bytes(b"model");rows=[]
            for i in range(4):
                p=base/f"{i}.png";p.write_bytes(str(i).encode());rows.append({"id":str(i),"crop":str(p),"crop_sha256":digest(p)})
            a=SimpleNamespace(best_dir=base,best_workers=4)
            def worker(cmd,**kwargs):
                return SimpleNamespace(stdout="tesseract test\n" if cmd[1]=="--version" else Path(cmd[1]).stem)
            with patch("consensus.subprocess.run",side_effect=worker) as proc:
                result,meta=best_rows(a,rows,base,base/"cache","eng")
                self.assertEqual([result[str(i)]["text"] for i in range(4)],["0","1","2","3"])
                self.assertEqual(meta["workers"],4)
                result,meta=best_rows(a,rows,base,base/"cache","eng")
                self.assertEqual(meta["cache_hits"],4)
                self.assertEqual(proc.call_count,6)
    def test_worker_reordered_batch_preserves_crop_correspondence(self):
        import types
        from reader_worker import main
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            items=[]
            for i in range(2):
                crop=root/f"{i}.png";crop.write_bytes(str(i).encode())
                items.append({"id":str(i),"crop":str(crop),"crop_sha256":digest(crop)})
            request=root/"req.json";output=root/"result.json"
            write(request,{"items":items})
            class Fake:
                def __init__(self,**kwargs):pass
                def predict(self,input,batch_size):
                    paths=input if isinstance(input,list) else [input]
                    return [{"input_path":p,"rec_text":Path(p).stem,"rec_score":.99} for p in reversed(paths)]
            module=types.ModuleType("paddleocr");module.TextRecognition=Fake;module.__version__="fixture"
            paddle=types.ModuleType("paddle");paddle.__version__="fixture"
            argv=["reader_worker.py","--request",str(request),"--output",str(output),"--model-dir",str(root),
                  "--model-name","fixture","--batch-size","2"]
            with patch.dict(sys.modules,{"paddleocr":module,"paddle":paddle}),patch.object(sys,"argv",argv):
                main()
            self.assertEqual({k:r["text"] for k,r in read(output)["rows"].items()},{"0":"0","1":"1"})
    def test_collection_audit_keeps_unverified_records_out(self):
        from collection_audit import summarize
        result=summarize({"editions":[{"publisher":"a","status":"downloaded","file":"x"},
                  {"publisher":"a","status":"incomplete_pdf","file":"y"},
                  {"publisher":"b","status":"downloaded"}]})
        self.assertEqual(result["verified_status_with_file_reference"],1)
        self.assertEqual(result["not_eligible_records"],2)
if __name__=="__main__":unittest.main()
