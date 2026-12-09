import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import publisher_browser as b
from page_capture import SURFACE_INFO

SITE="https://paper.test"
DAY="2026-12-08"
ARCHIVE=SITE+"/t/123"
EDITION=SimpleNamespace(source=ARCHIVE,name="ADILABAD",route="link",edition_id="")
def row(path,label="Dec 08, 2026",visible=True):
    return {"href":SITE+path,"label":label,"visible":visible}
def menu(values,selected_index=0,labels=None):
    return {"label":"page selector","selected_index":selected_index,
            "selected":values[selected_index],"options":[{"index":i,"text":t,"value":v}
            for i,(t,v) in enumerate(zip(labels or [f"Page {i+1}" for i in range(len(values))],values))]}

class RecoveryV4(unittest.TestCase):
    def test_short_issue_date_is_label_not_url(self):
        a=row("/r/12345");self.assertEqual(b.short_issue_link([a],DAY,SITE),a["href"])
        self.assertIsNone(b.short_issue_link([row("/r/12345","Dec 07, 2026")],DAY,SITE))
        self.assertIsNone(b.short_issue_link([row("/r/12345","Dec 08, 2026 Dec 07, 2026")],DAY,SITE))
    def test_short_issue_only_same_origin_visible_unambiguous(self):
        rows=[row("/r/12345"),row("/r/12345/"),row("/r/456","Dec 07, 2026"),
              row("/r/987",visible=False),{"href":"https://other.test/r/42","label":"Dec 08, 2026","visible":True}]
        self.assertEqual(b.short_issue_link(rows,DAY,SITE),SITE+"/r/12345")
        self.assertIsNone(b.short_issue_link(rows+[row("/r/21")],DAY,SITE))
    def test_archive_heading_can_match_generic_type_suffix_not_siblings(self):
        self.assertTrue(b.archive_title_match("Adilabad Tabloid","ADILABAD"))
        self.assertFalse(b.archive_title_match("Adilabad East Tabloid","ADILABAD"))
        self.assertFalse(b.archive_title_match("పాల","పల"))
    def test_short_arrival_validates_source_id_date_exact_heading(self):
        page=MagicMock()
        page.url=SITE+"/reader/42/Adilabad-Tabloid/08-12-2026/page/1/1"
        with patch.object(b,"issue_date_confirmed",return_value=True):
            self.assertTrue(b.short_issue_arrival(page,SITE+"/r/42","Adilabad Tabloid",EDITION,DAY,SITE))
            self.assertFalse(b.short_issue_arrival(page,SITE+"/r/43","Adilabad Tabloid",EDITION,DAY,SITE))
            page.url=SITE+"/reader/42/Adilabad-East-Tabloid/08-12-2026/page/1/1"
            self.assertFalse(b.short_issue_arrival(page,SITE+"/r/42","Adilabad Tabloid",EDITION,DAY,SITE))
            page.url=SITE+"/reader/42/Adilabad-Tabloid/07-12-2026/page/1/1"
            self.assertFalse(b.short_issue_arrival(page,SITE+"/r/42","Adilabad Tabloid",EDITION,DAY,SITE))
    def test_short_link_requires_actual_selected_archive_heading(self):
        page=MagicMock();page.url=ARCHIVE;page.frames=[]
        page.locator.return_value.evaluate_all.return_value=[row("/r/42")]
        with patch.object(b,"edition_confirmed",return_value=True),patch.object(b,"archive_heading",return_value=None):
            self.assertIsNone(b.exact_date_link(page,DAY,SITE,EDITION))
        with patch.object(b,"edition_confirmed",return_value=True),patch.object(b,"archive_heading",return_value="Adilabad Tabloid"):
            self.assertEqual(b.exact_date_link(page,DAY,SITE,EDITION),SITE+"/r/42")
    def test_competing_direct_and_short_ids_held(self):
        page=MagicMock();page.url=ARCHIVE;page.frames=[]
        page.locator.return_value.evaluate_all.return_value=[row("/r/43"),row("/reader/42/Adilabad-Tabloid/08-12-2026/page/1/1")]
        with patch.object(b,"edition_confirmed",return_value=True),patch.object(b,"archive_heading",return_value="Adilabad Tabloid"):
            self.assertIsNone(b.exact_date_link(page,DAY,SITE,EDITION))
    def test_short_redirect_mismatch_stops_before_capture(self):
        page=MagicMock();page.url=ARCHIVE
        with patch.object(b,"exact_date_link",return_value=SITE+"/r/42"),patch.object(b,"archive_heading",return_value="Adilabad Tabloid"),patch.object(b,"open_page"),patch.object(b,"access_status",return_value=""),patch.object(b,"short_issue_arrival",return_value=False):
            with self.assertRaises(b.PublisherAccessError) as ctx:b.pick_date(page,DAY,SITE,EDITION)
            self.assertEqual(ctx.exception.status,"edition_unverified")
    def test_short_redirect_gate_does_not_try_to_verify_blocked_page(self):
        page=MagicMock();page.url=ARCHIVE
        with patch.object(b,"exact_date_link",return_value=SITE+"/r/42"),patch.object(b,"archive_heading",return_value="Adilabad Tabloid"),patch.object(b,"open_page"),patch.object(b,"access_status",return_value="login_required"),patch.object(b,"short_issue_arrival") as check:
            self.assertTrue(b.pick_date(page,DAY,SITE,EDITION));check.assert_not_called()
    def test_blank_duplicate_page_ids_use_exact_index_sequence(self):
        self.assertEqual(b.page_menu_options(menu([""]*8)),(list(range(8)),0))
        self.assertEqual(b.page_menu_options(menu(["same"]*8,3)),(list(range(8)),3))
    def test_noncontiguous_numbered_pages_still_fail(self):
        self.assertIsNone(b.page_menu_options(menu(["a","b"],0,["Page 1","Page 3"])))
    def test_selected_dom_index_not_assumed_page_number(self):
        data=menu(["","same","same"],1)
        data["options"]=[{"index":i+1,"text":f"Page {i+1}","value":"same"} for i in range(3)]
        data["selected_index"]=2
        self.assertEqual(b.page_menu_options(data),([1,2,3],2))
    def test_page_selection_uses_index_not_value(self):
        page=MagicMock();page.url=SITE+"/reader";sel=MagicMock()
        with patch.object(b,"page_menu",return_value=(sel,[0,1,2],0)),patch.object(b,"wait_position") as wait:
            self.assertTrue(b.select_page(page,2,3))
            sel.select_option.assert_called_once_with(index=1,timeout=b.TIMEOUT)
            wait.assert_called_once_with(page,2,3)
    def test_page_count_conflicts_not_overridden(self):
        page=MagicMock();page.url=SITE+"/reader";page.frames=[];page.evaluate.return_value=[]
        with patch.object(b,"body_text",return_value="Page 1 of 9"),patch.object(b,"page_menu",return_value=(MagicMock(),list(range(8)),0)):
            self.assertIsNone(b.page_position(page))
            self.assertEqual(b.page_position(page,diagnostic=True)["menu"],[(1,8)])
    def test_subscription_invitation_is_not_date_failure(self):
        page=MagicMock();page.url=ARCHIVE
        with patch.object(b,"body_text",return_value="Already subscribed? - Login to read"):
            self.assertEqual(b.access_status(page),"login_required")

class BrowserFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        import os,shutil
        cls.pw=sync_playwright().start()
        try:
            executable=os.getenv("NEWSPAPER_BROWSER_EXECUTABLE")
            if not executable and not Path(cls.pw.chromium.executable_path).is_file():
                executable=shutil.which("chromium") or shutil.which("google-chrome")
            cls.browser=cls.pw.chromium.launch(executable_path=executable,headless=True)
        except Exception as exc:
            cls.pw.stop();raise unittest.SkipTest("Chromium unavailable: "+type(exc).__name__)
    @classmethod
    def tearDownClass(cls):cls.browser.close();cls.pw.stop()
    def test_real_page_menu_duplicate_values(self):
        page=self.browser.new_page()
        try:
            page.set_content("<select id='page'>"+ "".join(f"<option value='same'>Page {i}</option>" for i in range(1,9))+"</select>")
            self.assertEqual(b.page_position(page),(1,8))
            self.assertTrue(b.select_page(page,3,8))
            self.assertEqual(b.page_position(page),(3,8))
        finally:page.close()
    def test_same_raster_keeps_check_and_distinct_overlay_rejected(self):
        page=self.browser.new_page(viewport={"width":800,"height":900})
        try:
            pixel="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='400' height='600'%3E%3Crect width='400' height='600' fill='white'/%3E%3C/svg%3E"
            page.set_content(f"<div style='position:relative;width:400px;height:600px'><img id='a' src=\"{pixel}\" style='position:absolute;inset:0'><img id='b' src=\"{pixel}\" style='position:absolute;inset:0'></div>")
            page.locator("#b").evaluate("e=>e.decode()")
            result=page.locator("#a").evaluate(SURFACE_INFO)
            self.assertFalse(result["occluded"])
            page.locator("#b").evaluate("e=>{e.style.filter='brightness(.1)'}")
            result=page.locator("#a").evaluate(SURFACE_INFO)
            self.assertTrue(result["occluded"])
        finally:page.close()

if __name__=="__main__":unittest.main()
