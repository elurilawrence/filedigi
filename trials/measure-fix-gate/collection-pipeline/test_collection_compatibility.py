"""Regression checks for old installed collector, prior archive and navigation."""
import json,os,sys,tempfile,subprocess,unittest
from pathlib import Path
from unittest.mock import MagicMock
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["SUPER_AGENT_ROOT"]).resolve()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE/"components/universal-collection"))
from recovery import load_project,retry_date_control
from verification import dates
from navigation import select_inventory,choose_inventory,Inventory,discover,confirm_position
from common import prior_collection_root,write,read,sha
from retry_catalogs import select_publishers
from test_super_pipeline import fixture,DAY
import publisher_browser as b

class Compatibility(unittest.TestCase):
    def test_installed_scope_and_legacy_api(self):
        import agent
        saved=Path.cwd()
        try:
            a,_,_,pubs,entry,canonical=load_project(ROOT)
            self.assertEqual(set(pubs),set(a.SITES))
            self.assertEqual(canonical("Sakshi"),"sakshi")
            self.assertTrue(all(entry(p).startswith("https://") for p in pubs))
            self.assertEqual({p for p,v in pubs.items() if v.language=="en"},set(a.ENGLISH))
        finally:os.chdir(saved)
    def test_old_date_signature_and_parse(self):
        from types import SimpleNamespace
        calls=[]
        old=SimpleNamespace(pick_date=lambda page,day,site:calls.append((page,day,site)))
        retry_date_control("page",old,"site","edition",DAY)
        self.assertEqual(calls,[("page",DAY,"site")])
        self.assertEqual(dates("08/12/2026",old),{DAY})
        self.assertEqual(dates("7 December 2026",old),{"2026-12-07"})
    def test_new_date_signature(self):
        from types import SimpleNamespace
        calls=[]
        new=SimpleNamespace(pick_date=lambda page,day,site,edition=None:calls.append(edition))
        retry_date_control("page",new,"site","edition",DAY)
        self.assertEqual(calls,["edition"])
    def test_repeated_printed_labels_need_independent_total(self):
        d={"index":0,"hint":True,"selected":2,"options":[{"index":i,"value":str(i+20),"text":f"Page {n}"} for i,n in enumerate([1,2,1])]}
        menu=select_inventory(d)
        self.assertIsNotNone(menu)
        self.assertIsNone(choose_inventory([menu])[0])
        self.assertEqual(choose_inventory([menu],[3])[0].current,3)
        self.assertIsNone(choose_inventory([menu],[4])[0])
    def test_short_thumbnail_strip_not_complete_count(self):
        menu=Inventory(None,0,"select",0,{i:{} for i in range(1,9)},1,"numbered_page_options")
        short=Inventory(None,0,"buttons",1,{i:{} for i in range(1,5)},1,"contiguous_page_actions")
        long=Inventory(None,0,"buttons",2,{i:{} for i in range(1,14)},1,"contiguous_page_actions")
        self.assertEqual(choose_inventory([menu,short],[8])[0].total,8)
        self.assertIsNone(choose_inventory([menu,long],[8])[0])
        self.assertIsNone(choose_inventory([menu,short])[0])
    def test_current_counter_conflict(self):
        menu=Inventory(None,0,"select",0,{i:{} for i in range(1,9)},2,"numbered_page_options")
        self.assertIsNone(choose_inventory([menu],positions=[(1,8)])[0])
    def test_legacy_iframe_inventory(self):
        from types import SimpleNamespace
        page=MagicMock();page.url="https://reader.test/"
        frame=MagicMock();frame.url=page.url
        page.evaluate.return_value={"menus":[],"buttons":[],"totals":[]}
        frame.evaluate.return_value={"menus":[{"index":0,"hint":True,"selected":0,
            "options":[{"index":i,"value":str(i+10),"text":str(i+1)} for i in range(8)]}],
            "buttons":[],"totals":[8],"positions":[(1,8)]}
        reader=SimpleNamespace(require_access=lambda page:None,safe_origin=lambda url,site:True,
            reader_scopes=lambda page:[page,frame],page_position=lambda page:None)
        inv,diag=discover(page,reader,page.url)
        self.assertEqual(inv.scope_no,1);self.assertEqual(inv.total,8)
        self.assertTrue(confirm_position(page,reader,page.url,1,8)[0])
        self.assertFalse(confirm_position(page,reader,page.url,2,8)[0])
    def test_catalog_retry_never_repeats_success(self):
        r={"editions":[{"publisher":"a","status":"catalog_error"},
          {"publisher":"b","status":"catalog_error"},{"publisher":"b","edition":"known","status":"downloaded"},
          {"publisher":"c","edition":"known","status":"page_capture_unverified"},{"publisher":"d","status":"login_required"}]}
        self.assertEqual(select_publishers(r),["a"])
    def test_prior_archive_exact_path_and_handoff(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for f in ("acquisition.py","newspaper_observability.py"):
                shutil.copy2(ROOT/f,root/f)
            old=root/"trials/super-pipeline/runs/old/collection-first/collected"
            row=fixture(old);report=old/DAY/"report-fixture.json"
            write(report,{"issue_date_ist":DAY,"editions":[row]})
            self.assertEqual(prior_collection_root(root,report),old)
            wrong=old/DAY/"other.json";shutil.copy2(report,wrong)
            self.assertIsNone(prior_collection_root(root,wrong))
            cyc=root/"trials/super-pipeline/runs/new/cycle-1";cyc.mkdir(parents=True)
            snap=cyc.parent/"baseline_report.json";shutil.copy2(report,snap)
            cmd=[sys.executable,str(HERE/"handoff.py"),"--target",str(root),"--report",str(snap),
                 "--run",str(cyc),"--collected-root",str(old),"--baseline-source",str(report)]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            self.assertEqual(len(read(cyc/"verified_input_report.json")["editions"]),1)
            self.assertEqual(sha(row["file"]),row["sha256"])
            # Alter snapshot; the same previous archive is no longer authorized.
            write(snap,{"issue_date_ist":DAY,"editions":[]})
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)

if __name__=="__main__":unittest.main()
