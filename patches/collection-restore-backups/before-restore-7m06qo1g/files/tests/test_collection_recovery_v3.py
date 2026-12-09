import re,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import publisher_browser as b
import sakshi
from acquisition import QualityError
from collection_diagnostics import error_evidence

SITE="https://paper.test"
ARCHIVE=SITE+"/t/123"
DAY="2026-12-08"
EDITION="Adilabad"
def link(path,label="",visible=True):
    return {"href":SITE+path,"label":label,"visible":visible}
def resolve(*rows):
    return b.reader_issue_links(rows,ARCHIVE,DAY,SITE,EDITION)

class RecoveryV3(unittest.TestCase):
    def test_literal_regex_escapes_only_metacharacters(self):
        for value in ("08 December 2026","08-Dec-2026","Dec 08, 2026","A+B (Main)", "08/12/2026"):
            p=b.literal_control_pattern(value)
            self.assertIsNotNone(p.fullmatch(value.lower()))
            self.assertNotIn(r"\ ",p.pattern)
            self.assertNotIn(r"\-",p.pattern)
            self.assertIsNone(p.fullmatch(value+" extra"))
    def test_date_link_only_observed_visible_exact_edition_and_date(self):
        valid=link("/reader/42/ADILABAD/08-12-2026/page/1/1")
        wrong=[link("/reader/43/ADILABAD/07-12-2026"),
               link("/reader/43/ADILABAD-East/08-12-2026"),
               link("/article/42/ADILABAD/08-12-2026"),
               link("/reader/43/ADILABAD/08-12-2026",visible=False),
               {"href":"https://other.test/reader/42/ADILABAD/08-12-2026","visible":True}]
        self.assertEqual(resolve(valid,*wrong),valid["href"])
        self.assertIsNone(resolve(*wrong))
    def test_aliases_dedup_not_competing_issues(self):
        a=link("/42/Adilabad/08-12-2026")
        b1=link("/reader/42/Adilabad/08-12-2026/page/1/1")
        self.assertEqual(resolve(a,b1),b1["href"])
        self.assertIsNone(resolve(a,link("/43/Adilabad/08-12-2026")))
    def test_conflicting_card_date_and_unknown_query(self):
        self.assertIsNone(resolve(link("/42/Adilabad/08-12-2026","07 December 2026")))
        self.assertIsNone(resolve(link("/42/Adilabad/08-12-2026?edition=other")))
    def test_textual_date_and_unicode_title(self):
        self.assertEqual(resolve(link("/42/Adilabad/08-Dec-2026")),SITE+"/42/Adilabad/08-Dec-2026")
        row=link("/42/పాల/08-12-2026")
        self.assertIsNone(b.reader_issue_links([row],ARCHIVE,DAY,SITE,"పల"))
    def test_title_archive_never_clicks_arbitrary_date_text(self):
        page=MagicMock();page.url=ARCHIVE
        with patch.object(b,"exact_date_link",return_value=None),patch.object(b,"open_menu") as menu,patch.object(b,"control") as ctl:
            self.assertFalse(b.pick_date(page,DAY,SITE,SimpleNamespace(name=EDITION)))
            menu.assert_not_called();ctl.assert_not_called()
    def test_archive_link_requires_verified_title(self):
        page=MagicMock();page.url=ARCHIVE
        page.frames=[]
        page.locator.return_value.evaluate_all.return_value=[link("/42/Adilabad/08-12-2026")]
        with patch.object(b,"edition_confirmed",return_value=False):
            self.assertIsNone(b.exact_date_link(page,DAY,SITE,SimpleNamespace(name=EDITION)))
    def test_regex_error_is_sanitized(self):
        v=error_evidence(RuntimeError("Invalid regular expression: sensitive=secret"))
        self.assertEqual(v["category"],"invalid_regex")
        self.assertNotIn("secret",str(v))
    def test_opaque_selector_recognized_from_numbered_options(self):
        page=MagicMock();page.frames=[]
        menu=page.locator.return_value.filter.return_value
        menu.count.return_value=1
        sel=menu.nth.return_value
        sel.evaluate.return_value={"label":"xyz","selected":"p2","options":[{"value":"p1","text":"Page 1"},{"value":"p2","text":"Page 2"}]}
        self.assertEqual(b.page_menu(page),(sel,["p1","p2"],"p2"))
        sel.evaluate.return_value["options"][0]["text"]="Page 3"
        self.assertIsNone(b.page_menu(page))
    def test_sakshi_fit_then_resize_keeps_access_and_identity(self):
        page=MagicMock();page.viewport_size={"width":1600,"height":1700}
        old=MagicMock();first=MagicMock();second=MagicMock()
        first.bounding_box.return_value={"width":1200,"height":2015}
        edition=SimpleNamespace(edition_id="99")
        with patch.object(b,"require_access") as gate,patch.object(b,"normal_page_view"),patch.object(b,"dismiss_site_promotions"),patch.object(sakshi,"page_id",return_value="1"),patch.object(sakshi,"wait_for_paper",side_effect=[first,second]),patch.object(sakshi,"snapshot_info",side_effect=[QualityError("Paper clipped or obscured"),{}]),patch.object(sakshi,"verify_capture_identity") as check:
            actual=sakshi.recover_visible_page(page,edition,DAY,"/2026/12/08/",old,"1")
            self.assertIs(actual,second)
            self.assertGreaterEqual(gate.call_count,3)
            page.set_viewport_size.assert_called_once_with({"width":1600,"height":2335})
            check.assert_called_once()
            old.dispose.assert_called_once()
            first.dispose.assert_called_once()
    def test_sakshi_gate_stops_before_viewport_change(self):
        page=MagicMock();old=MagicMock();edition=SimpleNamespace(edition_id="99")
        with patch.object(b,"require_access",side_effect=b.PublisherAccessError("subscription_required")),patch.object(b,"normal_page_view") as action:
            with self.assertRaises(b.PublisherAccessError):
                sakshi.recover_visible_page(page,edition,DAY,"/2026/12/08/",old,"1")
            action.assert_not_called();page.set_viewport_size.assert_not_called()
    def test_sakshi_unresolved_occlusion_still_fails(self):
        page=MagicMock();page.viewport_size={"width":1600,"height":1700}
        old=MagicMock();first=MagicMock();second=MagicMock()
        first.bounding_box.return_value={"width":1200,"height":2015}
        edition=SimpleNamespace(edition_id="99")
        with patch.object(b,"require_access"),patch.object(b,"normal_page_view"),patch.object(b,"dismiss_site_promotions"),patch.object(sakshi,"page_id",return_value="1"),patch.object(sakshi,"wait_for_paper",side_effect=[first,second]),patch.object(sakshi,"snapshot_info",side_effect=QualityError("Paper clipped or obscured")):
            with self.assertRaises(QualityError):
                sakshi.recover_visible_page(page,edition,DAY,"/2026/12/08/",old,"1")
            old.dispose.assert_not_called()
    def test_sakshi_source_identity_rejects_wrong_page(self):
        page=MagicMock();page.url="https://epaper.sakshi.com/Home/FullPage?eid=99&edate=08%2F12%2F2026&pgid=1"
        edition=SimpleNamespace(edition_id="99")
        image=MagicMock();image.evaluate.return_value="https://epaper.sakshi.com/2026/12/07/5_55/p.png"
        with patch.object(b,"require_access"):
            with self.assertRaises(QualityError):
                sakshi.verify_capture_identity(page,edition,DAY,"/2026/12/08/",image,"1")
            image.evaluate.return_value="https://epaper.sakshi.com/2026/12/08/5_55/p.png"
            sakshi.verify_capture_identity(page,edition,DAY,"/2026/12/08/",image,"1")

class BrowserFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        import os,shutil
        cls.pw=sync_playwright().start()
        try:
            exe=os.getenv("NEWSPAPER_BROWSER_EXECUTABLE")
            if not exe and not Path(cls.pw.chromium.executable_path).is_file():
                exe=shutil.which("chromium") or shutil.which("google-chrome")
            cls.browser=cls.pw.chromium.launch(executable_path=exe,headless=True)
        except Exception as exc:
            cls.pw.stop()
            raise unittest.SkipTest("Chromium unavailable: "+type(exc).__name__)
    @classmethod
    def tearDownClass(cls):cls.browser.close();cls.pw.stop()
    def setUp(self):self.page=self.browser.new_page()
    def tearDown(self):self.page.close()
    def load(self,html,path="/t/123"):
        self.page.route("**/*",lambda route:route.fulfill(status=200,content_type="text/html",body=html))
        self.page.goto(SITE+path)
    def test_archive_resolves_only_exact_dated_issue(self):
        self.load("""<title>Adilabad</title><h1>Adilabad</h1>
          <a href="/reader/100/Adilabad/07-12-2026">Yesterday</a>
          <a href="/reader/101/Other/08-12-2026">Other</a>
          <a href="/reader/102/Adilabad/08-12-2026/page/1/1">Read edition</a>
          <a style="display:none" href="/reader/103/Adilabad/08-12-2026">Hidden</a>""")
        edition=SimpleNamespace(name="Adilabad",source=ARCHIVE,route="link",edition_id="")
        self.assertEqual(b.exact_date_link(self.page,DAY,SITE,edition),SITE+"/reader/102/Adilabad/08-12-2026/page/1/1")
    def test_page_metadata_requires_selected_page_and_consistent_total(self):
        self.load("""<div data-total-pages="3"><button data-page-number="2" aria-current="page">2</button></div>""","/reader")
        self.assertEqual(b.page_position(self.page),(2,3))
        self.page.locator("button").evaluate("e=>e.removeAttribute('aria-current')")
        self.assertIsNone(b.page_position(self.page))
    def test_date_label_control_regex(self):
        self.load("<button>08 December 2026</button>","/reader")
        self.assertIsNotNone(b.control(self.page,b.literal_control_pattern("08 December 2026")))

if __name__=="__main__":unittest.main()
