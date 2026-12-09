import contextlib
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"article-extractor/newspaper_search"))
import agent
from rag_core import Doc, Filters, search, sync_index
from rag_structured import structured_call, PROBE_SCHEMA
import newspaper_observability as obs


class FoundationIntegration(unittest.TestCase):
    def test_agent_report_equivalence(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            publisher=next(iter(agent.SITES))
            rows=[{"publisher":publisher,"edition":"Sample","status":"catalogued"}]
            payloads=[]
            for enabled in (False,True):
                directory=root/("on" if enabled else "off")
                env={obs.DIR_ENV:str(root/"telemetry") if enabled else "",obs.RUN_ENV:"integration"}
                with patch.dict(os.environ,env), patch.object(agent,"collect_with_auth",return_value=rows), \
                     patch.object(sys,"argv",["agent.py","--publisher",publisher,"--date","2026-01-01","--catalog-only","--output",str(directory)]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(agent.main(),0)
                data=json.loads(next(directory.rglob("report-*.json")).read_text())
                data.pop("run_at_ist")
                payloads.append(data)
            self.assertEqual(payloads[0],payloads[1])
            self.assertTrue(list((root/"telemetry/integration").glob("events-*.jsonl")))

    def test_lexical_search_and_filters_unchanged(self):
        d=Doc(key="k1",source="test",issue_key="i1",publisher="sample-source",
              edition="Example",kind="main",issue_date="2026-01-01",article_id="a1",chunk_id="c1",
              headline="River project",text="River project construction begins.",
              position=1,pages=(1,),source_regions=[],evidence_status="accepted")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/"index.sqlite"
            with contextlib.redirect_stdout(io.StringIO()):
                with patch.dict(os.environ,{obs.DIR_ENV:""}):
                    sync_index(path,[d],model=None)
                    s1,r1=search(path,"River project",Filters(),semantic=False)
                with patch.dict(os.environ,{obs.DIR_ENV:str(root/"telemetry"),obs.RUN_ENV:"test"}):
                    s2,r2=search(path,"River project",Filters(),semantic=False)
                    _,empty=search(path,"River project",Filters(publisher="another-source"),semantic=False)
            self.assertEqual(s1,s2)
            self.assertEqual(r1,r2)
            self.assertEqual([x["doc"].key for x in r2],["k1"])
            self.assertEqual(empty,[])

    def test_structured_model_retry_and_metrics_no_payload(self):
        class Fake:
            def __init__(self):self.events=[];self.n=0
            def request(self,path,payload):
                self.n+=1
                return {"done":self.n>1,"done_reason":"stop","message":{"content":'{"probe":"newspaper-rag-v1.2","ok":true}'}}
        with tempfile.TemporaryDirectory() as td:
            env={obs.DIR_ENV:str(Path(td)/"telemetry"),obs.RUN_ENV:"fake"}
            with patch.dict(os.environ,env):
                fake=Fake()
                value=structured_call(fake,"fake-model","do not disclose",{"secret":"SECRET_TEST_VALUE"},PROBE_SCHEMA)
            self.assertEqual(value,{"probe":"newspaper-rag-v1.2","ok":True})
            self.assertEqual(fake.n,2)
            data="".join(f.read_text() for f in (Path(td)/"telemetry/fake").glob("events-*"))
            self.assertNotIn("SECRET_TEST_VALUE",data)
            self.assertNotIn("do not disclose",data)
            self.assertIn("rag.structured_attempt",data)

if __name__=="__main__":
    unittest.main()
