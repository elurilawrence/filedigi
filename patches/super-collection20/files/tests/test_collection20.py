"""Offline regression fixtures for the 20-publisher acquisition patch.

All browser requests are intercepted locally. No live accounts or publisher
content are used. The tests distinguish catalogue recognition from actual
successful publication download.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import agent
import publisher_browser as pb
import publisher_auth as auth
from publisher_registry import PUBLICATIONS, canonical_publisher, publisher_language

class RegistryAndCollection(unittest.TestCase):
    def test_all_twenty_unique_and_english_language(self):
        self.assertEqual(len(PUBLICATIONS),20)
        self.assertEqual(len(agent.SITES),20)
        self.assertTrue({"disha","jyothi","times-of-india","new-indian-express","hans-india"}<=set(PUBLICATIONS))
        self.assertEqual(len(agent.ENGLISH),6)
        self.assertEqual(publisher_language("the-times-of-india"),"en")
        self.assertEqual(publisher_language("jyothi"),"te")
        self.assertEqual(canonical_publisher("Suryaa"),"surya")
        self.assertEqual(canonical_publisher("Velugu"),"v6-velugu")
        self.assertNotEqual(canonical_publisher("Andhra Jyothy"),canonical_publisher("Jyothi"))

    def test_list_publishers_and_all_default(self):
        with patch.object(sys,"argv",["agent.py","--list-publishers"]),redirect_stdout(StringIO()) as out:
            self.assertEqual(agent.main(),0)
            self.assertIn("Total: 20 publishers",out.getvalue())
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            def fake(pub,*a):
                return [{"publisher":pub,"status":"catalogued","edition":"Example"}]
            with patch.object(sys,"argv",["agent.py","--catalog-only","--output",td]),patch.object(agent,"collect_with_auth",side_effect=fake):
                self.assertEqual(agent.main(),0)
            report=json.loads(next(Path(td).rglob("report-*.json")).read_text())
            self.assertTrue(report["run_complete"])
            self.assertEqual(set(report["publishers"]),set(PUBLICATIONS))
            self.assertEqual(len(report["editions"]),20)

    def test_interrupted_run_retains_previous_publishers(self):
        with tempfile.TemporaryDirectory() as td,redirect_stdout(StringIO()):
            with patch.object(sys,"argv",["agent.py","--catalog-only","--output",td]),patch.object(agent,"collect_with_auth",side_effect=[[{"publisher":"eenadu","status":"catalogued"}],KeyboardInterrupt]):
                self.assertEqual(agent.main(),130)
            r=json.loads(next(Path(td).rglob("report-*.json")).read_text())
            self.assertFalse(r["run_complete"])
            self.assertEqual(r["publishers"]["eenadu"]["run_state"],"completed")
            self.assertEqual(r["publishers"]["sakshi"]["run_state"],"pending")

    def test_ordinary_login_once_and_retry(self):
        args=SimpleNamespace(non_interactive=False,catalog_only=False,sakshi_login=False)
        denied=[{"publisher":"sakshi","edition":"District","status":"login_required"}]
        done=[{"publisher":"sakshi","edition":"District","status":"downloaded","file":"district.pdf"}]
        with redirect_stdout(StringIO()),patch.object(agent,"collect",side_effect=[denied,done]) as collect,patch.object(pb,"login",return_value=True) as login,patch.object(pb,"interactive_terminal",return_value=True):
            result=agent.collect_with_auth("sakshi","2026-12-07",Path("."),args)
        self.assertEqual(result,done)
        self.assertEqual(collect.call_count,2)
        login.assert_called_once()

    def test_noninteractive_does_not_prompt(self):
        args=SimpleNamespace(non_interactive=True,catalog_only=False,sakshi_login=False)
        with patch.object(agent,"collect",return_value=[{"publisher":"disha","status":"login_required"}]),patch.object(pb,"login") as login:
            r=agent.collect_with_auth("disha","2026-12-07",Path("."),args)
        login.assert_not_called()
        self.assertEqual(r[0]["auth_attempt"],"interactive_login_required")

    def test_browser_login_uses_headless_by_default_except_explicit_headful(self):
        from contextlib import contextmanager
        calls=[]
        @contextmanager
        def mock_session(pub,args,headful=False):
            calls.append(headful)
            page=SimpleNamespace(url=agent.browser_entry(pub),goto=lambda *a,**k:None,wait_for_timeout=lambda *a:None)
            yield SimpleNamespace(pages=[page])
        with patch.object(pb,"browser_session",side_effect=mock_session),patch.object(pb,"terminal_sign_in",return_value=True) as terminal,patch.object(pb,"interactive_sign_in",return_value=True) as manual,patch.object(pb,"interactive_terminal",return_value=True):
            self.assertTrue(pb.login("sakshi",agent.browser_entry("sakshi"),SimpleNamespace(non_interactive=False)))
            self.assertTrue(pb.login("sakshi",agent.browser_entry("sakshi"),SimpleNamespace(non_interactive=False,headful=True)))
        self.assertEqual(calls,[False,True])
        terminal.assert_called_once()
        manual.assert_called_once()

    def test_login_form_validation_rejects_get_and_external_post(self):
        from unittest.mock import MagicMock
        form=MagicMock()
        for method, action, expected in [
                ("GET","https://publisher.test/login",False),
                ("POST","https://outside.test/login",False),
                ("POST","https://publisher.test/checkout",False),
                ("POST","https://publisher.test/login",True)]:
            form.evaluate.return_value={"action":action,"method":method,"explicit":True,"target":""}
            self.assertEqual(auth._safe_form(form,"https://publisher.test/login","https://publisher.test",pb.safe_origin),expected)

    def test_terminal_refuses_unverified_password_form_without_credentials(self):
        page=SimpleNamespace(url="https://publisher.test/login")
        with patch.object(auth,"interactive_terminal",return_value=True),patch.object(auth,"human_check_visible",return_value=False),patch.object(auth,"verified_login_form",return_value=None),patch.object(auth,"password_field_visible",return_value=True),patch.object(auth,"read_credentials") as read,redirect_stdout(StringIO()):
            self.assertFalse(auth.terminal_sign_in(page,"fixture",page.url,pb.safe_origin,lambda p:"login_required",lambda *a:None))
        read.assert_not_called()

    def test_terminal_refuses_external_and_human_challenge(self):
        for url,challenge in [("https://outside.test",False),("https://publisher.test",True)]:
            page=SimpleNamespace(url=url)
            with patch.object(auth,"interactive_terminal",return_value=True),patch.object(auth,"human_check_visible",return_value=challenge),patch.object(auth,"read_credentials") as read,redirect_stdout(StringIO()):
                self.assertFalse(auth.terminal_sign_in(page,"fixture","https://publisher.test",pb.safe_origin,lambda p:"login_required",lambda *a:None))
            read.assert_not_called()

    def test_subscription_retry_always_rechecks_and_never_retries_password(self):
        args=SimpleNamespace(non_interactive=False,catalog_only=False,sakshi_login=False)
        blocked=[{"publisher":"disha","edition":"Sample","status":"subscription_required"}]
        with patch.object(agent,"collect",side_effect=[blocked,[dict(blocked[0])]]) as collect,patch.object(pb,"interactive_terminal",return_value=True),patch.object(pb,"login",return_value=True) as login,redirect_stdout(StringIO()):
            result=agent.collect_with_auth("disha","2026-12-07",Path("."),args)
        self.assertEqual(collect.call_count,2)
        login.assert_called_once()
        self.assertEqual(result[0]["status"],"subscription_required")
        self.assertEqual(result[0]["auth_attempt"],"still_restricted_after_one_retry")

    def test_date_formats_and_conflicts(self):
        d="2026-12-07"
        for text in ("07-December-26","07-Dec-2026","7 December, 2026","Dec 7, 2026","2026/12/07","07/12/2026"):
            self.assertTrue(pb.date_present(text,d),text)
            self.assertEqual(pb.observed_dates(text),{d},text)
        for title, url, selected, result in (
            ("Sample","https://example.test/reader?edate=07-12-2026","",False),
            ("Sample 06-Dec-2026","https://example.test/reader","07-Dec-2026",False),
            ("Sample","https://example.test/reader/07-12-2026","",True),
            ("Sample","https://example.test/reader/06-12-2026","07-Dec-2026",False)):
            page=SimpleNamespace(title=lambda:title,url=url)
            with patch.object(pb,"selected_dates",return_value=selected):
                self.assertEqual(pb.issue_date_confirmed(page,d),result)

    def test_shared_portal_route_excludes_other_publications(self):
        base="https://epaper.indiatimes.com"
        def row(label,href):
            return {"text":label,"href":base+href,"visible":True,"actionable":True,"group":"Newspaper editions"}
        rows=[row("Delhi","/timesepaper/publication-the-times-of-india,city-delhi.cms"),
              row("Mumbai","/timesepaper/publication-the-times-of-india,city-mumbai.cms"),
              row("Delhi","/timesepaper/publication-economic-times,city-delhi.cms")]
        found=pb.select_catalog_rows(rows,"times-of-india",base,"en")
        self.assertEqual({r["name"] for r in found},{"Delhi","Mumbai"})
        self.assertEqual(len(found),2)

    def test_readwhere_title_links_and_tabloid_classification(self):
        base="https://epaper.dishadaily.com"
        rows=[{"text":"City Main","href":base+"/t/1234/latest","visible":True,"actionable":True,"group":"Editions"},
              {"text":"District Tabloid","href":base+"/t/4321","visible":True,"actionable":True,"group":"Editions"},
              {"text":"Other","href":"https://other.test/t/5432","visible":True,"actionable":True,"group":"Editions"},
              {"text":"Login to read","href":base+"/t/1234/login","visible":True,"actionable":True,"group":"Editions"}]
        found=pb.select_catalog_rows(rows,"disha",base,"te")
        self.assertEqual({r["name"]:r["kind"] for r in found},{"City Main":"main","District Tabloid":"district"})

class BrowserFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        cls.pw=sync_playwright().start()
        try:
            exe=os.getenv("NEWSPAPER_BROWSER_EXECUTABLE")
            if not exe and not Path(cls.pw.chromium.executable_path).is_file():
                exe=shutil.which("chromium") or shutil.which("google-chrome")
            cls.browser=cls.pw.chromium.launch(executable_path=exe,headless=True)
        except Exception as e:
            cls.pw.stop()
            raise unittest.SkipTest("Browser launch unavailable: "+type(e).__name__)
    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
    def setUp(self):
        self.context=self.browser.new_context()
        self.page=self.context.new_page()
        self.base="https://publisher.test"
        self.requests=[]
    def tearDown(self):
        self.context.close()
    def fixture(self,html,after="<title>Reader</title><button>Log out</button>"):
        def fulfil(route):
            # Intercept all requests, including external malicious-form fixture.
            self.requests.append((route.request.url,route.request.method))
            route.fulfill(status=200,content_type="text/html",body=after if route.request.method=="POST" else html)
        self.page.route("**/*",fulfil)
        self.page.goto(self.base+"/login")
    def test_terminal_login_valid_same_origin_post(self):
        self.fixture('<form method="post" action="/login"><input type="email" name="email"><input type="password" name="password"><button type="submit">Log In</button></form>')
        with patch.object(auth,"interactive_terminal",return_value=True),patch.object(auth,"read_credentials",return_value=("fixture@example.test","fake-test-only")) as read,redirect_stdout(StringIO()):
            self.assertTrue(auth.terminal_sign_in(self.page,"fixture",self.base,pb.safe_origin,pb.access_status,pb.control))
        read.assert_called_once_with("fixture")
        self.assertEqual(sum(method=="POST" for _,method in self.requests),1)

    def test_cross_origin_form_never_prompts(self):
        self.fixture('<form method="post" action="https://other.test/login"><input type="email"><input type="password"><button type="submit">Login</button></form>')
        with patch.object(auth,"interactive_terminal",return_value=True),patch.object(auth,"read_credentials") as read,redirect_stdout(StringIO()):
            # A submit button should not be clicked as a navigation entry if
            # its form has already failed validation.
            result=auth.terminal_sign_in(self.page,"fixture",self.base,pb.safe_origin,pb.access_status,pb.control)
        self.assertFalse(result)
        read.assert_not_called()
        self.assertFalse(any(method=="POST" for _,method in self.requests))

    def test_human_verification_never_prompts(self):
        self.fixture('<p>Enter your OTP</p><form method="POST" action="/login"><input type="email"><input type="password"><button>Login</button></form>')
        with patch.object(auth,"interactive_terminal",return_value=True),patch.object(auth,"read_credentials") as read,redirect_stdout(StringIO()):
            self.assertFalse(auth.terminal_sign_in(self.page,"fixture",self.base,pb.safe_origin,pb.access_status,pb.control))
        read.assert_not_called()
        self.assertFalse(any(method=="POST" for _,method in self.requests))

    def test_subscription_only_does_not_submit(self):
        self.fixture('<p>Subscription required</p><button>Subscribe now</button>')
        with patch.object(auth,"interactive_terminal",return_value=True),patch.object(auth,"read_credentials") as read,redirect_stdout(StringIO()):
            self.assertFalse(auth.terminal_sign_in(self.page,"fixture",self.base,pb.safe_origin,pb.access_status,pb.control,expected_gate="subscription_required"))
        read.assert_not_called()
        self.assertFalse(any(method=="POST" for _,method in self.requests))

    def test_catalog_card_uses_local_heading_and_real_link(self):
        self.fixture('<section><h2>Sample North</h2><p>07 December 2026 • 16 pages</p><a href="/reader/view-north">Read edition</a></section><a href="/payment">Subscribe Now</a>')
        rows=self.page.evaluate(pb.CATALOG_JS)
        found=pb.select_catalog_rows(rows,"jyothi",self.base,"te")
        self.assertEqual([r["name"] for r in found],["Sample North"])
        self.assertEqual(found[0]["source"],self.base+"/reader/view-north")

    def test_page_widget_accepts_independent_count(self):
        self.fixture('<div><label for="pageNo">Page</label><input id="pageNo" value="1"> of 12</div>')
        self.assertEqual(pb.page_position(self.page),(1,12))

if __name__=="__main__":
    unittest.main()
