"""End-to-end V13.1 frozen artifacts -> V14 using the installed V13 validator gate."""
from __future__ import annotations
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,unittest,json
import pymupdf
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from andhra_reconstruction_v14 import EvidenceOnly, LocalOllama
from run_andhra_reconstruction_v14 import atomic,read,fingerprint,run,load_maps,validated_proposals
from andhra_validation_v13 import assemble_continuation
from test_andhra_reconstruction_v14 import region,src,article,TITLE,BODY,LAST


class Integration(unittest.TestCase):
    def fixture(self,root: Path):
        editions={};outputs={}
        for kind in ("main","district"):
            d=root/kind;d.mkdir()
            pdf=d/"source.pdf"
            with pymupdf.open() as source:
                for page in range(5):
                    p=source.new_page(width=400,height=600)
                    p.insert_text((20,20),f"Fixture {kind} {page+1}")
                source.save(pdf)
            digest=fingerprint(pdf)
            issue={"id":"issue-"+kind,"publisher":"andhra-prabha","kind":kind,"edition":kind,"issue_date":"2026-12-03",
                   "source_pdf":str(pdf),"pdf_sha256":digest,"source_pages":5,"mapped_pages":5,"complete":True}
            old_h=region("p004-r1",4,[.1,.1,.6,.15],TITLE,"title")
            old_b=region("p004-r2",4,[.1,.2,.6,.6],BODY)
            old=article("a-p004-r1",old_h,[old_b])
            h=region("p001-z1",1,[.1,.1,.6,.15],"విద్యార్థులకు మరిన్ని సదుపాయాలు","title")
            th=region("p004-z1",4,[.1,.1,.6,.15],TITLE,"title")
            tb=region("p004-z2",4,[.1,.2,.6,.6],BODY+" "+LAST)
            # Geometry represents same printed continuation panel; old region omitted final sentence.
            h["ocr_confidence"]=90.;tb["article_id"]="a-p004-z1";th["article_id"]="a-p004-z1"
            target=article("a-p004-z1",th,[tb])
            candidate={"id":"a-p004-z1","page":4,"headline_region_id":th["id"],"block_ids":[tb["id"]]}
            link={"source":{"id":"a-p001-z1","page":1,"anchor":h["id"],"body":False},
                  "target":{"id":candidate["id"],"page":4,"anchor":th["id"],"body":True},
                  "marker":{"value":4,"pixel_votes":[4,4]},"raw_similarity":1.}
            def mapping(rows,articles,params,**extra):
                return {"settings":{"pdf_sha256":digest,"issue":{k:issue[k] for k in ("publisher","kind","edition","issue_date")},
                                    "parameters":params,**extra},
                        "source_pdf":str(pdf),"summary":{"source_pages":5},
                        "pages":[{"number":p,"regions":[r for r in rows if r["page"]==p],
                                  "articles":[a for a in articles if a["page"]==p]} for p in range(1,6)]}
            base=mapping([old_h,old_b],[],{})
            rec=mapping([h,th,tb],[candidate],{"andhra_recovery_v13":1},recovery_layout_version=13)
            rec["v13_links"]=[link];rec["v13_standalone"]=[]
            bp=d/"baseline"/"mapping.json";rp=d/"retry"/"mapping.json";cp=d/"recovery"/"mapping.json"
            for p,m in ((bp,base),(rp,base),(cp,rec)):atomic(p,m)
            manifest={"baseline_mapping":str(bp),"baseline_mapping_sha256":fingerprint(bp),
                      "ocr_retry_mapping":str(rp),"ocr_retry_mapping_sha256":fingerprint(rp),
                      "recovery_mapping":str(cp),"recovery_mapping_sha256":fingerprint(cp)}
            raw={"issue":{**issue,"complete":False,"mapping_sha256":fingerprint(cp)},
                 "articles":[target],"review":[]}
            atomic(cp.parent/"extraction.json",raw)
            result,reason=assemble_continuation(link,{candidate["id"]:target},
                       {candidate["id"]:candidate},{r["id"]:r for r in (h,th,tb)},issue)
            self.assertIsNotNone(result,reason)
            result["v13_recovery_provenance"]=manifest
            final={"issue":{**issue,"mapping_sha256":fingerprint(bp),"v13_provenance_manifest":manifest},
                    "articles":[old],"review":[{"reason":"v13_conflicting_existing_story","article_id":h["id"].replace("p001","a-p001",1),
                                              "validated_fragment":result}],
                    "summary":{"articles_ready":1,"chunks":1,"photos":0,"review_items":1},"diagnostics":{}}
            fp=d/"extraction-v13.json";atomic(fp,final)
            editions[kind]={"edition":kind,"pdf":str(pdf),"pdf_sha256":digest,"source_pages":5,"evaluation_pages":[1,3,5]}
            outputs[kind]={"v13":{"path":str(fp),"sha256":fingerprint(fp)}}
        plan={"version":"fresh-v13.1","issue_date":"2026-12-03","refinement_scope":"sample","editions":editions}
        atomic(root/"plan.json",plan)
        atomic(root/"outputs-lock.json",{"plan_sha256":fingerprint(root/"plan.json"),"outputs":outputs})
        return plan

    def test_full_run_and_exact_resume(self):
        with TemporaryDirectory() as d:
            root=Path(d)/"v13";root.mkdir();out=Path(d)/"v14"
            self.fixture(root);lock=fingerprint(root/"outputs-lock.json")
            data=run(root,out,date(2026,12,3),EvidenceOnly())
            self.assertEqual(data["scope"],"development_replay")
            self.assertEqual(data["editions"]["main"]["resolved_ownership_conflicts"],1)
            self.assertEqual(data["editions"]["district"]["resolved_ownership_conflicts"],1)
            self.assertEqual(fingerprint(root/"outputs-lock.json"),lock)
            self.assertEqual(run(root,out,date(2026,12,3),EvidenceOnly()),data)
            self.assertEqual(read(out/"main"/"extraction-v14.json")["articles"][0]["pages"],[1,4])
            # Recreate final lock from verified completed edition checkpoints.
            (out/"outputs-lock.json").unlink()
            self.assertEqual(run(root,out,date(2026,12,3),EvidenceOnly()),data)

    def test_preflight_failure_does_not_process_or_freeze(self):
        with TemporaryDirectory() as d:
            root=Path(d)/"v13";root.mkdir();out=Path(d)/"v14"
            self.fixture(root)
            def reply(self,path,payload):
                if path=="/api/tags":
                    return {"models":[{"name":"fixture:local","size":100000001,"digest":"fixture-digest"}]}
                return {"done":True,"done_reason":"length","message":{"content":"","thinking":"only thinking"}}
            with patch.object(LocalOllama,"_request",reply):
                with self.assertRaisesRegex(ValueError,"JSON preflight failed"):
                    run(root,out,date(2026,12,3),LocalOllama("fixture:local"))
            self.assertFalse(read(out/"model-preflight.json")["passed"])
            self.assertFalse((out/"outputs-lock.json").exists())
            self.assertFalse((out/"main").exists())

    def test_preflight_and_valid_local_model_decisions(self):
        with TemporaryDirectory() as d:
            root=Path(d)/"v13";root.mkdir();out=Path(d)/"v14"
            self.fixture(root)
            def reply(api,path,payload):
                if path=="/api/tags":
                    return {"models":[{"name":"fixture:local","size":100000001,"digest":"fixture-digest"}]}
                self.assertFalse(payload["think"])
                data=json.loads(payload["messages"][1]["content"])
                if "probe_id" in data:
                    result={"probe_id":data["probe_id"],"ok":True}
                else:
                    result={"decision":"same_story","old_id":data["old_id"],"new_id":data["new_id"]}
                return {"done":True,"done_reason":"stop","message":{"content":json.dumps(result)}}
            with patch.object(LocalOllama,"_request",reply):
                result=run(root,out,date(2026,12,3),LocalOllama("fixture:local"))
            self.assertTrue(result["model_preflight"]["passed"])
            for kind in ("main","district"):
                self.assertEqual(result["editions"][kind]["llm_valid_json_responses"],1)
                self.assertEqual(result["editions"][kind]["resolved_ownership_conflicts"],1)
                self.assertEqual(result["editions"][kind]["semantic_status"],"responses_received")

    def test_held_text_cannot_be_invented(self):
        with TemporaryDirectory() as d:
            root=Path(d);plan=self.fixture(root)
            report=read(root/"main"/"extraction-v13.json")
            report["review"][0]["validated_fragment"]["chunks"][0]["text"]="fake"
            maps,raw,manifest=load_maps(report,plan["editions"]["main"])
            proposals,audit=validated_proposals(report,raw["recovery"],manifest)
            self.assertEqual(proposals,[])
            self.assertEqual(audit["verification"][0]["reason"],"held_record_differs_from_replayed_validation")


if __name__=="__main__": unittest.main()
