"""Offline fixtures, including real Chromium network/DOM integration."""
import os,sys,tempfile,unittest,json
from pathlib import Path
from types import SimpleNamespace
from io import BytesIO
from PIL import Image,ImageDraw
from unittest.mock import patch

ROOT=Path(os.environ.get("SUPER_AGENT_ROOT",Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0,str(ROOT))
import agent as a,publisher_browser as b,acquisition as ac
from navigation import select_inventory,choose_inventory,inventories_from_scan,discover,act,confirm_position
from capture import ResponseLedger,collect_surface
from verification import dates,decide_date,pixel_digest,difference_hash
from recovery import eligible_rows,capture_attempt,write_report

DAY="2026-12-08";SITE="https://reader.test/"
def options(n,explicit=True):
    return {"index":0,"hint":True,"selected":0,"options":[{"index":i,"value":str(100+i),"text":f"Page {i+1}" if explicit else f"Leaf {i+1}"} for i in range(n)]}
def raster(n):
    im=Image.new("RGB",(900,1350),"white");d=ImageDraw.Draw(im)
    d.rectangle((60,60,840,190),fill="black")
    for i in range(15):
        x=50+(i%3)*280;y=260+(i//3)*180
        d.rectangle((x,y,x+220,y+100),fill=(30+n*30,30,30))
        d.line((x,y+110,x+200,y+110),fill="black",width=4)
    d.rectangle((n*30,1250,n*30+80,1300),fill="black")
    return im
def png(n):
    f=BytesIO();raster(n).save(f,format="PNG");return f.getvalue()

class LogicTests(unittest.TestCase):
    def test_page_options_index_and_count(self):
        inv=select_inventory(options(8));self.assertEqual(inv.total,8);self.assertEqual(inv.entries[1]["value"],"100")
    def test_non_numeric_menu_requires_count(self):
        inv=select_inventory(options(21,False))
        self.assertIsNone(choose_inventory([inv])[0])
        self.assertEqual(choose_inventory([inv],[21])[0].total,21)
    def test_competing_counts_not_guessed(self):
        inv,diag=choose_inventory([select_inventory(options(8)),select_inventory(options(13))])
        self.assertIsNone(inv);self.assertEqual(diag["reason"],"conflicting_page_counts")
    def test_count_conflict_with_widget(self):
        inv,diag=choose_inventory([select_inventory(options(8))],[13]);self.assertIsNone(inv)
    def test_unlabelled_number_menu_not_page(self):
        d=options(8);d["hint"]=False
        for i,o in enumerate(d["options"]):o["text"]=str(i+1)
        self.assertIsNone(select_inventory(d))
    def test_duplicate_printed_labels_not_ordered(self):
        d=options(3,False);d["options"][2]["text"]=d["options"][1]["text"]
        self.assertIsNone(select_inventory(d))
    def test_query_only_not_date_confirmation(self):
        self.assertFalse(decide_date(DAY,{"url":[DAY],"reader_title":[],"selected_control":[DAY]})[0])
    def test_masthead_can_resolve(self):
        self.assertTrue(decide_date(DAY,{"url":[DAY],"reader_title":[],"selected_control":[]},[DAY])[0])
        self.assertFalse(decide_date(DAY,{"url":[DAY],"reader_title":[],"selected_control":[]},["2026-12-07"])[0])
    def test_telugu_digits_month(self):
        self.assertIn(DAY,dates("౮ డిసెంబర్ ౨౦౨౬",b))
        self.assertIn(DAY,dates("08/12/2026",b))
    def test_aligned_alpha_layers_do_not_lose_printed_pixels(self):
        from capture import composite_rgba
        base=Image.new("RGBA",(20,20),"white")
        top=Image.new("RGBA",(20,20),(0,0,0,0));top.putpixel((5,5),(0,0,0,255))
        result=composite_rgba([top,base])
        self.assertEqual(result.getpixel((5,5)),(0,0,0))
        self.assertEqual(result.getpixel((0,0)),(255,255,255))
        with self.assertRaises(ac.QualityError):composite_rgba([top])
    def test_exact_pixel_diff(self):
        self.assertEqual(pixel_digest(raster(1)),pixel_digest(raster(1)))
        self.assertNotEqual(pixel_digest(raster(1)),pixel_digest(raster(2)))
    def test_successful_editions_not_retried(self):
        good={"publisher":"x","kind":"main","edition":"A","status":"downloaded"}
        failed={**good,"status":"error"}
        other={**failed,"edition":"B"}
        self.assertEqual(eligible_rows({"editions":[good,failed,other]},["x"],0),[other])
    def test_quarantine_never_enters_candidate_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            write_report(root,{"issue_date_ist":DAY,"editions":[]},[{"status":"quarantined","result":{"status":"quarantined","candidate_pdf":"x"}}],True)
            self.assertEqual(json.loads((root/"candidate_input_report.json").read_text())["editions"],[])

class WorkflowTests(unittest.TestCase):
    def make_reader(self, title=True, repeat=False, gate=False, limit=0):
        from unittest.mock import MagicMock
        from navigation import Inventory
        from acquisition import image_metadata
        page=MagicMock();page.url=SITE+"issue?date="+DAY
        reader=MagicMock();reader.safe_origin.return_value=True
        reader.edition_confirmed.return_value=True
        reader.open_edition.return_value="login_required" if gate else "" if title else "date_unverified"
        reader.PublisherAccessError=b.PublisherAccessError
        reader.BrowserTimeout=TimeoutError
        state={"number":1}
        inv=Inventory(page,0,"select",0,{n:{"index":n-1} for n in (1,2,3)},1,"numbered_page_options")
        def discovered(*args):
            inv.current=state["number"]
            return inv,{"reason":"inventory_confirmed","current":state["number"],"expected":3}
        def confirmed(page,b,site,n,total):return state["number"]==n,{}
        def action(page,b,site,inv,n):state["number"]=n
        def captured(page,b,site,ledger,n,total,previous,mode):
            im=raster(1 if repeat else n)
            return im,image_metadata(im)|{"method":"fixture"},{}
        row={"publisher":"fixture","kind":"district","edition":"Fixture District","status":"date_unverified"}
        edition=a.Edition("fixture","district","Fixture District",page.url)
        config=SimpleNamespace(max_pages=limit,always_masthead=False,ocr_languages="eng",diagnostic_screenshots=False)
        return page,reader,row,edition,config,discovered,confirmed,action,captured
    def test_complete_pdf_workflow_and_unverified_date_retained(self):
        for title in (True,False):
            with self.subTest(title=title),tempfile.TemporaryDirectory() as d:
                page,reader,row,edition,cfg,discover_fn,confirm_fn,action_fn,capture_fn=self.make_reader(title=title)
                date_data={"url":[DAY],"reader_title":[DAY] if title else [],"selected_control":[]}
                with patch("navigation.discover",side_effect=discover_fn),patch("navigation.confirm_position",side_effect=confirm_fn),patch("navigation.act",side_effect=action_fn),patch("recovery.wait_capture",side_effect=capture_fn),patch("verification.date_sources",return_value=date_data),patch("verification.masthead_dates",return_value={"status":"read","dates":[]}):
                    result=capture_attempt(page,edition,row,DAY,SITE,Path(d)/"attempt",cfg,a,reader,ac,None)
                self.assertEqual(result["captured_pages"],3,result)
                self.assertEqual(result["status"],"verified_candidate" if title else "quarantined",result)
                self.assertTrue(ac.validate_pdf(Path(result["candidate_pdf"]),3))
    def test_repeat_and_partial_cap_never_verified(self):
        for repeat,limit in ((True,0),(False,1)):
            with self.subTest(repeat=repeat,limit=limit),tempfile.TemporaryDirectory() as d:
                page,reader,row,edition,cfg,discover_fn,confirm_fn,action_fn,capture_fn=self.make_reader(repeat=repeat,limit=limit)
                with patch("navigation.discover",side_effect=discover_fn),patch("navigation.confirm_position",side_effect=confirm_fn),patch("navigation.act",side_effect=action_fn),patch("recovery.wait_capture",side_effect=capture_fn),patch("verification.date_sources",return_value={"url":[DAY],"reader_title":[DAY],"selected_control":[]}),patch("recovery.snapshot"):
                    result=capture_attempt(page,edition,row,DAY,SITE,Path(d)/"attempt",cfg,a,reader,ac,None)
                self.assertEqual(result["status"],"quarantined",result)
                self.assertEqual(result["captured_pages"],1)
                self.assertTrue(Path(result["candidate_pdf"]).is_file())
    def test_access_gate_never_reads_network(self):
        with tempfile.TemporaryDirectory() as d:
            page,reader,row,edition,cfg,*_=self.make_reader(gate=True)
            with patch("recovery.wait_capture") as wait,patch("recovery.snapshot"):
                result=capture_attempt(page,edition,row,DAY,SITE,Path(d)/"attempt",cfg,a,reader,ac,None)
                wait.assert_not_called()
            self.assertEqual(result["status"],"login_required")
            self.assertEqual(result["captured_pages"],0)
    def test_exact_response_binding_no_arbitrary_resource(self):
        from unittest.mock import MagicMock
        page=MagicMock();frame=object();other=object()
        ledger=ResponseLedger(page)
        def resp(url,frm,status=200):
            r=MagicMock();r.url=url;r.status=status;r.headers={"content-type":"image/png"}
            r.request.resource_type="image";r.request.frame=frm;r.body.return_value=png(1);return r
        good=resp("https://cdn.example/page.png",frame)
        wrong=resp(good.url,other);unrelated=resp("https://cdn.example/unrelated.png",frame)
        for r in (good,wrong,unrelated):ledger.record(r)
        self.assertEqual(ledger.body_for(good.url,frame),png(1))
        wrong.body.assert_not_called();unrelated.body.assert_not_called()
        self.assertIsNone(ledger.body_for("https://cdn.example/guessed.png",frame))
        forbidden=resp(good.url,frame,403);ledger.record(forbidden)
        with self.assertRaises(PermissionError):ledger.body_for(good.url,frame)
        forbidden.body.assert_not_called()
    def test_exact_render_inventory_preserves_edition_provenance(self):
        from pypdf import PdfWriter
        try:import pypdfium2
        except ImportError:self.skipTest("Optional extractor dependency pypdfium2 unavailable")
        from dedup_inventory import inventory
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"downloads").mkdir()
            records=[]
            for name,n in [("a",1),("b",1),("c",2)]:
                writer=PdfWriter();ac.append_lossless_image(writer,raster(n))
                path=root/"downloads"/(name+".pdf");writer.write(path)
                records.append({"publisher":name,"edition":name,"status":"downloaded","file":str(path),"pages":1})
            result=inventory(root,{"editions":records})
            self.assertEqual(result["eligible_pages_counted"],3,result)
            self.assertEqual(result["duplicate_page_occurrences"],1)
            self.assertEqual({x["publisher"] for x in result["duplicate_groups"][0]["pages"]},{"a","b"})

class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        import shutil
        cls.pw=sync_playwright().start()
        exe=os.environ.get("NEWSPAPER_BROWSER_EXECUTABLE") or shutil.which("chromium") or shutil.which("google-chrome")
        try:cls.browser=cls.pw.chromium.launch(headless=True,**({"executable_path":exe} if exe else {}),args=["--no-sandbox"])
        except Exception as exc:
            cls.pw.stop()
            raise unittest.SkipTest("Chromium unavailable: "+type(exc).__name__)
    @classmethod
    def tearDownClass(cls):
        cls.browser.close();cls.pw.stop()
    def setUp(self):
        self.context=self.browser.new_context(viewport={"width":1200,"height":800})
        self.page=self.context.new_page()
        self.images={f"/p{i}.png":png(i) for i in range(1,5)}
        self.html=""
        def route(route):
            from urllib.parse import urlsplit
            p=urlsplit(route.request.url).path
            if p in self.images:route.fulfill(status=200,content_type="image/png",body=self.images[p])
            else:route.fulfill(status=200,content_type="text/html",body=self.html)
        self.context.route("https://reader.test/**",route)
    def tearDown(self):self.context.close()
    def setup_reader(self,*,conflict=False,duplicate=False,obstruct=False,stale=False,date_title=True):
        title="Fixture District "+(DAY if date_title else "")
        choices="".join(f'<option value="{100+i}">Page {i}</option>' for i in (1,2,3))
        # Unrelated numeric actions must not become a second inventory.
        unrelated="".join(f'<button>{i}</button>' for i in range(1,14))
        conflict_html='<div class="page-navigation">'+''.join(f'<button>Page {i}</button>' for i in range(1,5))+'</div>' if conflict else ''
        extra='<img src="/p1.png" style="position:absolute;left:0;top:0;width:600px;height:900px">' if duplicate else ''
        overlay='<div role="dialog" style="position:absolute;background:#222;width:600px;height:900px;top:0;left:0">Blocked</div>' if obstruct else ''
        self.html=f"""<!doctype html><title>{title}</title><body><h1>Fixture District</h1>
          <div class="page-navigation"><select aria-label="Page" id="pages">{choices}</select></div>
          <div class="other-controls">{unrelated}</div>{conflict_html}
          <div class="page-view" style="width:600px;height:500px;overflow:auto;position:relative">
          <img id="paper" src="/p1.png" style="display:block;width:600px;height:900px">{extra}{overlay}</div>
          <script>document.getElementById('pages').onchange=e=>{{
            if(!{str(stale).lower()})document.getElementById('paper').src='/p'+(e.target.selectedIndex+1)+'.png';
          }}</script></body>"""
    def test_numbered_select_ignores_unrelated_numbers(self):
        self.setup_reader()
        self.page.goto(SITE+"issue?date="+DAY)
        inv,diag=discover(self.page,b,SITE);self.assertIsNotNone(inv,diag);self.assertEqual(inv.total,3)
        act(self.page,b,SITE,inv,2);self.page.wait_for_timeout(100)
        self.assertTrue(confirm_position(self.page,b,SITE,2,3)[0])
    def test_conflicting_reader_inventory(self):
        self.setup_reader(conflict=True);self.page.goto(SITE+"issue?date="+DAY)
        inv,diag=discover(self.page,b,SITE);self.assertIsNone(inv);self.assertEqual(diag["reason"],"conflicting_page_counts")
    def test_network_original_works_with_scroll_clip(self):
        self.setup_reader()
        with ResponseLedger(self.page) as ledger:
            self.page.goto(SITE+"issue?date="+DAY,wait_until="networkidle")
            im,info=collect_surface(self.page,b,SITE,ledger)
            self.assertEqual(im.size,(900,1350));self.assertEqual(info["method"],"observed_network_image")
    def test_exact_duplicate_visible_layers(self):
        self.setup_reader(duplicate=True)
        with ResponseLedger(self.page) as ledger:
            self.page.goto(SITE+"issue?date="+DAY,wait_until="networkidle")
            _,info=collect_surface(self.page,b,SITE,ledger)
            self.assertEqual(info["method"],"observed_network_image")
    def test_unknown_overlay_is_not_bypassed(self):
        self.setup_reader(obstruct=True)
        with ResponseLedger(self.page) as ledger:
            self.page.goto(SITE+"issue?date="+DAY,wait_until="networkidle")
            with self.assertRaises(ac.QualityError):collect_surface(self.page,b,SITE,ledger)
    def test_stale_page_rejected_after_control_change(self):
        self.setup_reader(stale=True)
        with ResponseLedger(self.page) as ledger:
            self.page.goto(SITE+"issue?date="+DAY,wait_until="networkidle")
            _,info=collect_surface(self.page,b,SITE,ledger)
            inv,_=discover(self.page,b,SITE);act(self.page,b,SITE,inv,2)
            with self.assertRaises(ac.QualityError):collect_surface(self.page,b,SITE,ledger,previous=info["visual_sha256"])
    def test_complete_issue_trial_and_date_quarantine(self):
        row={"publisher":"fixture","kind":"district","edition":"Fixture District","status":"date_unverified"}
        edition=a.Edition("fixture","district","Fixture District",SITE+"issue?date="+DAY)
        cfg=SimpleNamespace(max_pages=0,always_masthead=False,ocr_languages="eng",diagnostic_screenshots=False)
        with tempfile.TemporaryDirectory() as d:
            self.setup_reader()
            result=capture_attempt(self.page,edition,row,DAY,SITE,Path(d)/"pass",cfg,a,b,ac,None)
            self.assertEqual(result["status"],"verified_candidate",result)
            self.assertEqual(result["captured_pages"],3)
            self.assertTrue(ac.validate_pdf(Path(result["candidate_pdf"]),3))
            self.setup_reader(date_title=False)
            with patch("verification.masthead_dates",return_value={"status":"read","dates":[]}):
                result=capture_attempt(self.page,edition,row,DAY,SITE,Path(d)/"held",cfg,a,b,ac,None)
            self.assertEqual(result["status"],"quarantined",result)
            self.assertEqual(result["captured_pages"],3)
            self.assertIn("date_evidence_insufficient",result["reasons"])
            self.assertTrue(Path(result["candidate_pdf"]).is_file())
if __name__=="__main__":unittest.main()
