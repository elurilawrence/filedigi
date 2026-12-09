import json,re,sys,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import publisher_browser as b
from collection_diagnostics import error_evidence,reader_evidence
from playwright.sync_api import sync_playwright

def link(label,path,**kw):
    return {"text":label,"href":"https://paper.test"+path,"group":"District editions","localGroup":"Edition list",
            "visible":True,"actionable":True,**kw}
class CatalogueRecovery(unittest.TestCase):
    def test_title_alias_same_key_case_punctuation_preserve_distinct_ids(self):
        rows=[link("City -Main","/t/123/latest?s=City+-Main"),
              link("CITY MAIN","/t/123"),link("City MAIN","/t/124/latest")]
        found=b.select_catalog_rows(rows,"disha","https://paper.test","te")
        self.assertEqual(len(found),2)
        self.assertEqual({x["kind"] for x in found},{"main"})
        self.assertTrue(any("/t/123/latest" in x["source"] for x in found))
    def test_unknown_query_and_distinct_labels_do_not_merge(self):
        rows=[link("City Main","/t/123/latest?edition=1"),link("City Main","/t/123/latest?edition=2"),
              link("Different Main","/t/123/latest?edition=3")]
        self.assertEqual(len(b.select_catalog_rows(rows,"disha","https://paper.test","te")),3)
    def test_click_alias_suppressed_by_exact_public_link(self):
        rows=[link("City -Main","/t/123/latest"),
              {"text":"CITY MAIN","href":"","group":"Main editions","localGroup":"Main editions","actionable":True,"visible":True}]
        self.assertEqual(len(b.select_catalog_rows(rows,"disha","https://paper.test","te")),1)
    def test_unscoped_ad_and_generic_control_are_excluded(self):
        rows=[{"text":"All Editions","href":"", "group":"Main Editions","localGroup":"Main Editions","visible":True,"actionable":True},
              {"text":"షాపింగ్ యాంకర్‌ను మూసివేయండి","href":"", "group":"Main Editions","localGroup":"","visible":True,"actionable":True},
              link("Good Main","/t/123/latest")]
        result=b.select_catalog_rows(rows,"disha","https://paper.test","te")
        self.assertEqual([r["name"] for r in result],["Good Main"])
    def test_unicode_vowel_marks_never_collapsed(self):
        self.assertNotEqual(b.label_key("పాల"),b.label_key("పల"))
    def test_error_evidence_contains_no_raw_credentials_or_urls(self):
        secret="secret-password-ABC"
        try:raise RuntimeError("strict mode violation at https://paper.test/?token="+secret)
        except RuntimeError as e:d=error_evidence(e)
        self.assertEqual(d["category"],"strict_locator")
        self.assertNotIn(secret,json.dumps(d));self.assertNotIn("https",json.dumps(d))
    def test_network_error_classification(self):
        v=error_evidence(RuntimeError("Page.goto: net::ERR_NAME_NOT_RESOLVED at https://bad.test"))
        self.assertEqual(v["network_code"],"ERR_NAME_NOT_RESOLVED")
    def test_optional_diagnostic_does_not_read_external_or_blocked_page(self):
        page=MagicMock();page.url="https://other.test";page.frames=[]
        e=reader_evidence(page,"https://paper.test")
        self.assertFalse(e["same_origin"]);page.evaluate.assert_not_called()
        page.url="https://paper.test"
        with patch.object(b,"access_status",return_value="subscription_required"):
            e=reader_evidence(page,"https://paper.test")
        self.assertEqual(e["access_gate"],"subscription_required")
        page.evaluate.assert_not_called()

class BrowserFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os,shutil
        cls.pw=sync_playwright().start()
        try:
            exe=os.getenv("NEWSPAPER_BROWSER_EXECUTABLE")
            if not exe and not Path(cls.pw.chromium.executable_path).is_file():
                exe=shutil.which("chromium") or shutil.which("google-chrome")
            cls.browser=cls.pw.chromium.launch(executable_path=exe,headless=True)
        except Exception as e:
            cls.pw.stop()
            raise unittest.SkipTest("Browser executable unavailable: "+type(e).__name__)
    @classmethod
    def tearDownClass(cls):cls.browser.close();cls.pw.stop()
    def setUp(self):
        self.page=self.browser.new_page()
        self.page.route("**/*",lambda r:r.fulfill(status=200,content_type="text/html",body=self.html))
    def tearDown(self):self.page.close()
    def load(self,html):
        self.html=html;self.page.goto("https://paper.test/reader")
    def test_slash_count_with_page_input(self):
        self.load('<div>Page <input id="pageNum" value="1"> / 12</div>')
        self.assertEqual(b.page_position(self.page),(1,12))
    def test_bootstrap_title_control_and_exact_aria_count(self):
        self.load('<button data-bs-original-title="Next Page">›</button><div aria-label="Page 1 of 12"></div>')
        self.assertEqual(b.page_position(self.page),(1,12))
        self.assertIsNotNone(b.nav_control(self.page,b.NEXT_PAGE))
    def test_conflicting_independent_counts_remain_unverified(self):
        self.load('<div>Page 1 of 8</div><button aria-label="Page 1 of 12">Reader</button>')
        self.assertIsNone(b.page_position(self.page))
    def test_login_if_catalog_absent_and_signin_available(self):
        self.load('<button>LOGIN</button>')
        with self.assertRaises(b.PublisherAccessError) as e:b.catalog(self.page,"hans-india","https://paper.test","en")
        self.assertEqual(e.exception.status,"login_required")
    def test_normal_view_uses_visible_publisher_controls(self):
        self.load('<button onclick="this.textContent=\'Fitted\'">Fit Page</button>')
        self.assertTrue(b.normal_page_view(self.page,"https://paper.test"))
        self.assertEqual(self.page.locator("button").inner_text(),"Fitted")
if __name__=="__main__":unittest.main()
