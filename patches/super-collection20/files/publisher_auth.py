"""Interactive publisher sign-in. No credential files, LLM or CAPTCHA automation."""
from __future__ import annotations

from getpass import getpass, GetPassWarning
import re
import sys
import warnings
from urllib.parse import urlsplit, urljoin

LOGIN_BUTTON = re.compile(r"^(?:log\s*in|sign\s*in|login|sign-in|లాగిన్|లాగ్\s*ఇన్)$", re.I)
LOGIN_ENTRY = re.compile(
    r"^(?:log\s*in|sign\s*in|login|sign-in|(?:log\s*in|sign\s*in|login) to (?:read|access|view|continue)|"
    r"already subscribed[?]?\s*[-–:]?\s*(?:log\s*in|sign\s*in|login)(?: to read)?|లాగిన్|లాగ్\s*ఇన్)$", re.I)

USERNAME = (
    'input[autocomplete="username" i],input[autocomplete="email" i],'
    'input[type=email],input[type=tel],input[name*="user" i],'
    'input[id*="user" i],input[name*="email" i],input[id*="email" i],'
    'input[name*="phone" i],input[id*="phone" i],input[name*="mobile" i],'
    'input[id*="mobile" i],input[id="txtNumber1"]'
)
USERNAME = ",".join(x+':not([type="password"]):not([type="hidden"])' for x in USERNAME.split(","))
# Ignore invisible badge/token frames. Observe only actual visible human
# verification controls, never interrogate or interact with their contents.
CHALLENGE = (
    'iframe[src*="recaptcha/api2/anchor"]:not([src*="size=invisible"]),'
    'iframe[src*="recaptcha/enterprise/anchor"]:not([src*="size=invisible"]),'
    'iframe[title*="recaptcha challenge" i],'
    'iframe[title*="captcha" i][title*="checkbox" i],'
    'iframe[title*="hcaptcha security challenge" i],'
    'iframe[title*="turnstile" i],'
    'iframe[src*="challenges.cloudflare.com"][title*="challenge" i],'
    '[role="checkbox"][aria-label*="not a robot" i],'
    'input[autocomplete="one-time-code"]'
)
AUTH_TEXT = re.compile(
    r"verify (?:that )?you are human|verify you.re human|prove you are human|"
    r"captcha required|complete the captcha|i.m not a robot|"
    r"enter (?:the |your )?(?:otp|one.time (?:code|password))|"
    r"security verification required|checking your browser", re.I
)
TERMS = re.compile(r"agree to|accept (?:the )?terms|by (?:logging|signing) in|consent to", re.I)


def interactive_terminal():
    return sys.stdin.isatty() and sys.stderr.isatty()


def human_check_visible(page):
    """Observe only ordinary visible challenge signals; no solution attempts."""
    try:
        if page.locator(CHALLENGE).filter(visible=True).count():
            return True
        return bool(AUTH_TEXT.search(page.locator("body").inner_text(timeout=3000)[:20000]))
    except Exception:
        return False


def password_field_visible(page):
    try:
        return bool(page.locator('input[type="password"]').filter(visible=True).count())
    except Exception:
        return False


def _safe_form(form, scope_url, site, safe_origin):
    try:
        details=form.evaluate("""f=>({action:f.action,method:f.method.toUpperCase(),
             target:f.target||'',explicit:!!f.getAttribute('method')})""")
    except Exception:
        return False
    # Explicit POST and a publisher-owned HTTPS destination. Never populate
    # an ambiguous form, a GET form, a registration form, or an external SSO.
    if not details.get("explicit") or details.get("method")!="POST":
        return False
    target=details.get("action","")
    if not target or not safe_origin(scope_url,site) or not safe_origin(target,site):
        return False
    if details.get("target","").lower() not in {"","_self"}:
        return False
    if re.search(r"/(?:register|signup|sign-up|create-account|reset|forgot|change-password|purchase|payment|checkout|subscription|subscribe)(?:/|$)",urlsplit(target).path,re.I):
        return False
    return True


def verified_login_form(page,site,safe_origin):
    if not safe_origin(page.url,site):
        return None
    found=[]
    for scope in [page]+[f for f in getattr(page,"frames",[])
                         if f!=getattr(page,"main_frame",None) and safe_origin(f.url,site)]:
        scope_url=scope.url
        forms=scope.locator("form").filter(visible=True)
        for n in range(min(forms.count(),20)):
            form=forms.nth(n)
            pw=form.locator('input[type="password"]').filter(visible=True)
            if pw.count()!=1 or not _safe_form(form,scope_url,site,safe_origin):
                continue
            # A login form must have one unambiguous account field.
            user=form.locator(USERNAME).filter(visible=True)
            if user.count()!=1:
                fallback=form.locator('input[type=text],input:not([type])').filter(visible=True)
                if fallback.count()!=1:
                    continue
                user=fallback
            # Require a genuine, explicit login action. Never infer from
            # "Submit" or "Continue" alone; manual browser entry is safer.
            buttons=form.locator('button[type=submit],button:not([type]),input[type=submit]').filter(visible=True)
            matches=[]
            for i in range(min(buttons.count(),12)):
                button=buttons.nth(i)
                label=button.evaluate("""b=>(b.getAttribute('aria-label')||b.innerText||b.value||b.title||'').trim()""")
                if LOGIN_BUTTON.fullmatch(label):
                    matches.append(button)
            if len(matches)==1 and user.first.is_editable() and pw.first.is_editable():
                found.append((scope,form,user.first,pw.first,matches[0]))
    return found[0] if len(found)==1 else None


def _safe_submit(scope,form,button,site,safe_origin):
    if not _safe_form(form,scope.url,site,safe_origin):
        return False
    data=button.evaluate("""b=>({action:b.getAttribute('formaction')||'',method:b.getAttribute('formmethod')||'',
        target:b.getAttribute('formtarget')||'',label:(b.getAttribute('aria-label')||b.innerText||b.value||b.title||'').trim()})""")
    if not LOGIN_BUTTON.fullmatch(data.get("label","")):
        return False
    if data.get("action"):
        action=urljoin(scope.url,data["action"])
        if not safe_origin(action,site) or re.search(r"/(?:register|signup|sign-up|create-account|reset|forgot|change-password|purchase|payment|checkout|subscription|subscribe)(?:/|$)",urlsplit(action).path,re.I):
            return False
    if data.get("method") and data["method"].upper()!="POST":
        return False
    if data.get("target","").lower() not in {"","_self"}:
        return False
    return True


def read_credentials(publisher):
    if not interactive_terminal():
        return None
    username=input(f"{publisher} username/email (Enter to skip): ").strip()
    if not username:
        return None
    # Abort rather than fall back to a password echoed into the terminal.
    with warnings.catch_warnings():
        warnings.simplefilter("error",GetPassWarning)
        password=getpass(f"{publisher} password: ")
    return (username,password) if password else None


def interactive_sign_in(page,publisher,site,safe_origin,access_status,control,*,explicit=False,expected_gate=""):
    """User-authorized sign-in, followed by one normal collection retry.

    If a web challenge is present, pause for the human. Never click CAPTCHA,
    read its iframe, set challenge tokens, alter its scripts, or auto-enter OTP.
    """
    if not interactive_terminal():
        print(f"  {publisher}: interactive terminal required; no credentials requested.",flush=True)
        return False
    status=access_status(page)
    if status=="subscription_required" and not explicit:
        # Existing subscribers may authenticate only through an actual
        # login affordance. No purchase, trial registration, or paywall bypass.
        if control(page,LOGIN_ENTRY) is None and not password_field_visible(page):
            print(f"  {publisher}: subscription required; no existing-account sign-in control found.",flush=True)
            return False
    # Use normal published login controls on the verified publisher site.
    if (explicit or status in {"login_required","human_verification_required","subscription_required"} or expected_gate in {"login_required","subscription_required","access_restricted"}) and safe_origin(page.url,site) and not password_field_visible(page) and not human_check_visible(page):
        try:
            link=control(page,LOGIN_ENTRY)
            if link is not None:
                link.click(timeout=8000)
                page.wait_for_timeout(1200)
        except Exception:
            pass
    # For SSO/external pages and unfamiliar forms, keep all credential
    # entry inside the user's browser. Do not ask for terminal secrets.
    try:
        form=verified_login_form(page,site,safe_origin)
        if form and not _safe_submit(form[0],form[1],form[4],site,safe_origin):
            form=None
    except Exception:
        form=None
    if form is not None:
        try:
            creds=read_credentials(publisher)
        except (GetPassWarning,EOFError,KeyboardInterrupt):
            print("  Secure terminal input unavailable or cancelled; no credentials submitted.",flush=True)
            return False
        if creds is None:
            print(f"  {publisher}: login skipped.",flush=True)
            return False
        username,password=creds
        del creds
        try:
            # Re-check after the user has finished typing. Page navigation
            # while waiting for input must not redirect credentials.
            form=verified_login_form(page,site,safe_origin)
            if not form or not _safe_submit(form[0],form[1],form[4],site,safe_origin):
                print("  Login form changed. Please enter credentials manually in the browser.",flush=True)
            else:
                scope,container,user,pw,button=form
                user.fill(username,timeout=5000)
                if not _safe_form(container,scope.url,site,safe_origin) or not password_field_visible(page) and scope is page:
                    print("  Login form changed before password entry; finish in browser.",flush=True)
                else:
                    pw.fill(password,timeout=5000)
                    # Only auto-submit an unambiguous, unchanged publisher
                    # login with no CAPTCHA, OTP or consent requirement.
                    if (not human_check_visible(page) and not human_check_visible(scope)
                            and not TERMS.search(container.inner_text(timeout=3000))
                            and _safe_submit(scope,container,button,site,safe_origin)
                            and button.is_enabled()):
                        button.click(timeout=8000)
                        page.wait_for_timeout(1500)
                    else:
                        print("  Credentials entered. Complete any human verification/OTP and click Log in in the browser.",flush=True)
        except Exception:
            # Browser error messages can include field data. Never print them.
            print("  Automatic form entry did not finish. Complete sign-in in the visible browser.",flush=True)
        finally:
            del username,password
    else:
        gate=access_status(page)
        if not explicit and expected_gate=="human_verification_required" and not gate and safe_origin(page.url,site):
            print(f"  {publisher}: verification prompt no longer visible; retrying normal access.",flush=True)
            return True
        if not explicit and gate not in {"login_required","human_verification_required"} and not status in {"login_required","human_verification_required"}:
            print(f"  {publisher}: no verified login form or human-verification prompt; no terminal credentials requested.",flush=True)
            return False
        print(f"  {publisher}: complete the publisher's official sign-in in the opened browser (SSO or unrecognized form).",flush=True)
    if human_check_visible(page):
        print("  Human verification detected. Check 'I am not a robot' yourself and complete any displayed challenge.",flush=True)
    print("  Do not save passwords in the browser or share credentials/cookies in chat.",flush=True)
    try:
        answer=input("After sign-in is complete and the newspaper is accessible, press Enter to retry; type s to skip: ").strip().casefold()
    except (EOFError,KeyboardInterrupt):
        return False
    if answer:
        return False
    # Do not assert that a button click was a successful login. The normal
    # download/catalogue retry rechecks actual publisher access.
    print(f"  {publisher}: local browser session will be reused; verifying access on retry.",flush=True)
    return True


def terminal_sign_in(page,publisher,site,safe_origin,access_status,control,*,explicit=False,expected_gate=""):
    """Publisher-independent headless login via a verified, ordinary POST form.

    Never infer JS authentication endpoints or collect an OTP. A human must
    use the official visible browser for SSO, challenges, consent or
    ambiguous forms. Any success is provisional until reader access is checked.
    """
    def manual():
        print(f"  {publisher}: manual browser sign-in/verification required. Run python agent.py --login {publisher} --headful in a graphical session.",flush=True)
        return False

    def verified():
        f=verified_login_form(page,site,safe_origin)
        if not f or not _safe_submit(f[0],f[1],f[4],site,safe_origin):
            return None
        if human_check_visible(page) or human_check_visible(f[0]):
            return None
        if TERMS.search(f[1].inner_text(timeout=3000)):
            return None
        # Refuse login combined with mandatory consent, registration, or
        # unrecognized required inputs beyond the username and password.
        if f[1].locator('input[type=checkbox][required],input[type=radio][required]').filter(visible=True).count():
            return None
        return f

    if not interactive_terminal():
        return False
    try:
        if not safe_origin(page.url,site) or human_check_visible(page):
            return manual()
        initial_gate=access_status(page)
        if control(page,SIGN_OUT) is not None:
            if initial_gate:
                print(f"  {publisher}: account already signed in but access remains restricted ({initial_gate}). No password retry or purchase.",flush=True)
                return False
            print(f"  {publisher}: existing authenticated browser session detected.",flush=True)
            return True
        form=verified()
        if not form:
            # A visible but unverified password form must not be submitted,
            # even empty, as a way to search for a login page.
            if password_field_visible(page):return manual()
            entry=control(page,LOGIN_ENTRY)
            if entry is not None:
                if entry.evaluate("(e)=>!!e.closest('form') && ((e.tagName==='BUTTON' && e.type==='submit')||(e.tagName==='INPUT' && e.type==='submit'))"):
                    return manual()
                entry.click(timeout=8000)
                # Public UI can open a modal or navigate to a sign-in page.
                for _ in range(10):
                    page.wait_for_timeout(400)
                    if not safe_origin(page.url,site) or human_check_visible(page):
                        return manual()
                    form=verified()
                    if form:break
        if not form:
            if initial_gate=="subscription_required" or expected_gate=="subscription_required":
                if not password_field_visible(page) and control(page,LOGIN_ENTRY) is None and not human_check_visible(page):
                    print(f"  {publisher}: existing subscription required; no verified sign-in form. No credentials requested.",flush=True)
                    return False
            return manual()
        print(f"  {publisher}: verified publisher login form. Use your existing account.",flush=True)
        creds=read_credentials(publisher)
        if not creds:
            print(f"  {publisher}: login skipped.",flush=True)
            return False
    except (GetPassWarning,EOFError,KeyboardInterrupt):
        print("  Secure terminal input unavailable or cancelled; no credentials submitted.",flush=True)
        return False
    except Exception:
        print(f"  {publisher}: verified login form could not be prepared; no credentials requested.",flush=True)
        return False

    username,password=creds
    del creds
    submitted=False
    try:
        form=verified()
        if not form:return manual()
        form[2].fill(username,timeout=5000)
        form=verified()
        if not form:return manual()
        form[3].fill(password,timeout=5000)
        form=verified()
        if not form or not form[4].is_enabled():return manual()
        submitted=True
        # Do not retry submission after an ambiguous response.
        try:form[4].click(timeout=10000)
        except Exception:pass
    except Exception:
        print(f"  {publisher}: secure login form could not be submitted.",flush=True)
        return False
    finally:
        del username,password

    if submitted:
        # Positive account signals are preferred. On a normal successful
        # redirect without a sign-in form, verify entitlement in collection.
        # No success claim is made on the basis of the click itself.
        try:
            for _ in range(24):
                page.wait_for_timeout(500)
                if not safe_origin(page.url,site) or human_check_visible(page):
                    return manual()
                gate=access_status(page)
                if re.search(r"invalid (?:username|email|password|credentials)|incorrect password|login failed|wrong password|active session on another device",
                             page.locator("body").inner_text(timeout=2000)[:12000],re.I):
                    print(f"  {publisher}: sign-in rejected or another session is active. Check the official account.",flush=True)
                    return False
                if gate not in {"login_required","human_verification_required","access_restricted"} and not password_field_visible(page):
                    if control(page,SIGN_OUT) is not None or not re.search(r"/(?:login|sign-in|signin)(?:/|$)",urlsplit(page.url).path,re.I):
                        print(f"  {publisher}: sign-in submitted; reusing profile to verify actual newspaper access.",flush=True)
                        return True
        except Exception:
            pass
    print(f"  {publisher}: sign-in could not be confirmed; no automatic password retry.",flush=True)
    return False


# Eenadu's public website currently lands on Register by default. Its
# separate Login tab has form#signinform, email/password and a normal POST
# to /Login/ValidateLogin. These selectors were observed on the live reader.
EENADU_HOME = "https://epaper.eenadu.net/"
EENADU_LOGIN = "https://epaper.eenadu.net/login/login"
EENADU_INVALID = re.compile(
    r"invalid (?:email|password|user(?:name)?|login|credentials)|"
    r"incorrect (?:email|password|user(?:name)?|credentials)|"
    r"(?:email|password|credentials).{0,40}(?:incorrect|invalid|not match)|"
    r"wrong password|user not found|not registered|authentication failed|"
    r"login failed|account (?:disabled|locked)",re.I
)
SIGN_OUT = re.compile(r"^(?:log\s*out|sign\s*out|logout|signout|లాగ్\s*అవుట్)$",re.I)


def _eenadu_visible_form(page):
    try:return page.locator("form#signinform").filter(visible=True).count()==1
    except Exception:return False


def _eenadu_navigation_blocked(page,safe_origin):
    if not safe_origin(page.url,EENADU_HOME):return True
    if human_check_visible(page):return True
    try:
        text=page.locator("body").inner_text(timeout=2000)[:10000]
        return bool(re.search(r"access denied|forbidden|automated (?:traffic|requests).*blocked|"
                              r"verify (?:that )?you are human",text,re.I))
    except Exception:return False


def _wait_eenadu_controls(page, *, include_account, timeout=15000):
    # Summit renders portions of this page asynchronously, so count() right
    # after DOMContentLoaded is not a reliable visibility test.
    selector="form#signinform,#register-tab"
    if include_account:selector+=",#spn_user"
    try:
        page.wait_for_function("""selector=>Array.from(document.querySelectorAll(selector)).some(e=>{
            const s=getComputedStyle(e),r=e.getBoundingClientRect();
            return r.width>0&&r.height>0&&s.visibility!=='hidden'&&s.display!=='none';
        })""",arg=selector,timeout=timeout)
    except Exception:pass


def _activate_eenadu_form(page,safe_origin):
    if _eenadu_navigation_blocked(page,safe_origin):return False
    if _eenadu_visible_form(page):return True
    # Verified publisher markup: the existing-account Login tab is
    # a#register-tab (despite its misleading identifier). Its text is Login.
    tab=page.locator("#register-tab").filter(visible=True)
    if tab.count()==1:
        if tab.first.inner_text(timeout=3000).strip().casefold()!="login":return False
    else:
        tab=page.get_by_role("tab",name="Login",exact=True).filter(visible=True)
        if tab.count()!=1:return False
    tab.first.click(timeout=8000)
    try:page.locator("form#signinform").wait_for(state="visible",timeout=15000)
    except Exception:return False
    return _eenadu_visible_form(page)


def prepare_eenadu_login(page,safe_origin):
    # First accept an already rendered official Login form. If it isn't
    # available, wait for the verified tab before trying the normal public
    # homepage's account icon. Never guess a private login endpoint or
    # navigate around access denial / human verification.
    if _eenadu_navigation_blocked(page,safe_origin):return False
    path=urlsplit(page.url).path.rstrip("/").casefold()
    _wait_eenadu_controls(page,include_account=path!="/login/login")
    if _eenadu_navigation_blocked(page,safe_origin):return False
    if _activate_eenadu_form(page,safe_origin):return True
    if _eenadu_navigation_blocked(page,safe_origin):return False

    # The other observed route is Home -> #spn_user -> Login. Reuse this
    # navigation particularly when a guest session redirects /login/login.
    if urlsplit(page.url).path.rstrip("/")!="":
        try:
            page.goto(EENADU_HOME,wait_until="domcontentloaded",timeout=30000)
        except Exception:return False
        _wait_eenadu_controls(page,include_account=True)
    if _eenadu_navigation_blocked(page,safe_origin):return False
    if _activate_eenadu_form(page,safe_origin):return True
    account=page.locator("#spn_user").filter(visible=True)
    if account.count()!=1:return False
    try:account.first.click(timeout=10000)
    except Exception:return False
    _wait_eenadu_controls(page,include_account=False)
    return _activate_eenadu_form(page,safe_origin)


def eenadu_login_diagnostic(page,safe_origin):
    """Safe status only; no URL query, credentials, cookies or page content."""
    try:
        if not safe_origin(page.url,EENADU_HOME):
            return "publisher_origin=unexpected"
        path=urlsplit(page.url).path.rstrip("/").casefold()
        kind="home" if not path else "login" if path=="/login/login" else "other"
        count=lambda selector:page.locator(selector).filter(visible=True).count()
        return (f"page={kind}; login_form={count('form#signinform')}; "
                f"login_tab={count('#register-tab')}; account_icon={count('#spn_user')}; "
                f"human_verification={'yes' if human_check_visible(page) else 'no'}")
    except Exception:return "reader_state=unavailable"



def eenadu_login_fields(page,safe_origin):
    if not safe_origin(page.url,EENADU_HOME) or urlsplit(page.url).path.rstrip("/").casefold()!="/login/login":
        return None
    form=page.locator("form#signinform").filter(visible=True)
    if form.count()!=1 or not _safe_form(form.first,page.url,EENADU_HOME,safe_origin):
        return None
    form=form.first
    action=form.evaluate("f=>f.action")
    parsed=urlsplit(action)
    if not safe_origin(action,EENADU_HOME) or parsed.path.rstrip("/").casefold()!="/login/validatelogin":
        return None
    # Match the actual visible publisher controls instead of a generic
    # register/social-account form. Never read or log field values.
    username=form.locator('input#txtNumber1[name="Email"][type="email"]').filter(visible=True)
    password=form.locator('input#txtPassword[name="Password"][type="password"]').filter(visible=True)
    submit=form.get_by_role("button",name="Login",exact=True).filter(visible=True)
    if username.count()!=1 or password.count()!=1 or submit.count()!=1:
        return None
    username,password,submit=username.first,password.first,submit.first
    if not username.is_editable() or not password.is_editable():
        return None
    if not _safe_submit(page,form,submit,EENADU_HOME,safe_origin):
        return None
    override=submit.get_attribute("formaction")
    if override:
        dest=urljoin(page.url,override)
        if not safe_origin(dest,EENADU_HOME) or urlsplit(dest).path.rstrip("/").casefold()!="/login/validatelogin":
            return None
    return form,username,password,submit


def eenadu_account_signal(page,email,safe_origin):
    """Do not confuse an accessible guest newspaper with successful login."""
    if not safe_origin(page.url,EENADU_HOME):
        return False
    try:
        if human_check_visible(page) or password_field_visible(page):
            return False
        # Logout is a positive authenticated-account action. Do not click it.
        for role in ("link","button","menuitem"):
            if page.get_by_role(role,name=SIGN_OUT).filter(visible=True).count():
                return True
        if page.get_by_text(SIGN_OUT,exact=True).filter(visible=True).count():
            return True
        # Some account menus expose an icon/anchor with a logout title
        # rather than an accessible text label.
        links=page.locator("a[href],[title],[aria-label]").filter(visible=True).evaluate_all(
            "(els)=>els.map(e=>({href:e.getAttribute('href')||'',label:e.getAttribute('aria-label')||e.getAttribute('title')||''}))")
        for link in links:
            if SIGN_OUT.fullmatch(link.get("label","").strip()):
                return True
            href=link.get("href","")
            if href:
                target=urljoin(page.url,href)
                if safe_origin(target,EENADU_HOME) and re.fullmatch(r"/(?:login|account|user)?/?(?:log\s*out|sign\s*out)/?",urlsplit(target).path,re.I):
                    return True
        # A fresh account UI explicitly displaying the submitted email is
        # also evidence. Never print it and never use prefilled login inputs.
        if email and "@" in email:
            path=urlsplit(page.url).path.casefold()
            if re.search(r"/(?:profile|userprofile|myaccount|accountdetails)(?:/|$)",path):
                body=page.locator("body").inner_text(timeout=3000)
                if email.casefold() in body.casefold() and not EENADU_INVALID.search(body):
                    return True
            # The account email can also appear in a visible account menu.
            menus=page.locator("[role=menu],.user-profile,.account-menu,.profile-menu").filter(visible=True)
            for text in menus.all_inner_texts():
                if email.casefold() in text.casefold() and not EENADU_INVALID.search(text):
                    return True
    except Exception:
        return False
    return False


def verify_eenadu_session(context,page,email,safe_origin):
    """Check a fresh publisher page in the same persistent browser context."""
    if eenadu_account_signal(page,email,safe_origin):
        return True
    check=None
    try:
        check=context.new_page()
        check.goto(EENADU_HOME,wait_until="domcontentloaded",timeout=30000)
        check.wait_for_timeout(1200)
        if eenadu_account_signal(check,email,safe_origin):
            return True
        # The observed public account icon leads guests to Register/Login.
        # For an authenticated reader, look for a real account/logout UI.
        account=check.locator("#spn_user").filter(visible=True)
        if account.count()==1 and safe_origin(check.url,EENADU_HOME) and not human_check_visible(check):
            account.first.click(timeout=5000)
            check.wait_for_timeout(900)
            return eenadu_account_signal(check,email,safe_origin)
    except Exception:
        return False
    finally:
        if check is not None:
            try:check.close()
            except Exception:pass
    return False


def eenadu_terminal_sign_in(context,page,safe_origin):
    """Headless username/password login for the verified Eenadu form."""
    if not interactive_terminal():
        print("  eenadu: an interactive terminal is required.",flush=True)
        return False
    if human_check_visible(page):
        print("  Eenadu requires human verification. Use --login eenadu --headful in a graphical Ubuntu session.",flush=True)
        return False
    try:
        # An already-authenticated profile need not send another password.
        if eenadu_account_signal(page,"",safe_origin):
            print("  Eenadu login verified: existing authenticated session.",flush=True)
            return True
        if not prepare_eenadu_login(page,safe_origin):
            if human_check_visible(page):
                print("  Eenadu requires human verification. Use --login eenadu --headful in a graphical Ubuntu session.",flush=True)
                return False
            if _eenadu_navigation_blocked(page,safe_origin):
                print("  Eenadu access is restricted or the login origin changed. No credentials requested.",flush=True)
                return False
            if verify_eenadu_session(context,page,"",safe_origin):
                print("  Eenadu login verified: existing authenticated session.",flush=True)
                return True
            print("  Eenadu Login tab could not be verified. No credentials requested.",flush=True)
            print("  Diagnostic: "+eenadu_login_diagnostic(page,safe_origin),flush=True)
            return False
        if human_check_visible(page):
            print("  Eenadu requires human verification. Use --login eenadu --headful in a graphical Ubuntu session.",flush=True)
            return False
        if not eenadu_login_fields(page,safe_origin):
            print("  Eenadu login form could not be verified. No credentials requested.",flush=True)
            print("  Diagnostic: "+eenadu_login_diagnostic(page,safe_origin),flush=True)
            return False
        print("  Eenadu: login using your existing email and password.",flush=True)
        creds=read_credentials("eenadu")
    except (EOFError,KeyboardInterrupt,GetPassWarning):
        print("  Secure terminal input unavailable or cancelled. No credentials submitted.",flush=True)
        return False
    except Exception:
        print("  Eenadu login page could not be prepared. No credentials submitted.",flush=True)
        return False
    if not creds:
        print("  Eenadu login skipped.",flush=True)
        return False
    email,password=creds
    del creds
    submitted=False
    try:
        # Revalidate once more after waiting for terminal input, so a
        # navigation or changed form cannot receive these credentials.
        fields=eenadu_login_fields(page,safe_origin)
        if not fields or human_check_visible(page):
            print("  Eenadu login form changed or requires human verification. No credentials submitted.",flush=True)
            return False
        form,user,pw,button=fields
        if TERMS.search(form.inner_text(timeout=3000)):
            print("  Eenadu requires additional consent. Use the official visible login page.",flush=True)
            return False
        user.fill(email,timeout=5000)
        fields=eenadu_login_fields(page,safe_origin)
        if not fields or human_check_visible(page):
            print("  Eenadu sign-in changed before password entry; stopping.",flush=True)
            return False
        form,user,pw,button=fields
        pw.fill(password,timeout=5000)
        # The normal Keep me signed in option is already checked by the
        # publisher. Do not modify CAPTCHA/OTP, consent or browser-password
        # saving controls.
        fields=eenadu_login_fields(page,safe_origin)
        if not fields or human_check_visible(page):
            print("  Eenadu requires additional verification. Use --login eenadu --headful.",flush=True)
            return False
        form,user,pw,button=fields
        if not button.is_enabled():
            print("  Eenadu sign-in action is unavailable.",flush=True)
            return False
        print("  Verifying credentials with Eenadu...",flush=True)
        # Never resubmit a password automatically after an ambiguous
        # navigation/timeout. Check whether the first click succeeded.
        submitted=True
        try:button.click(timeout=10000)
        except Exception:pass
    except Exception:
        print("  Eenadu login could not complete the verified form.",flush=True)
        return False
    finally:
        del password
    if not submitted:
        return False

    try:
        for _ in range(15):
            page.wait_for_timeout(1000)
            if not safe_origin(page.url,EENADU_HOME):
                print("  Eenadu redirected to another sign-in origin. Use --headful.",flush=True)
                return False
            if human_check_visible(page):
                print("  Eenadu requires human verification or OTP. Use --login eenadu --headful in a graphical Ubuntu session.",flush=True)
                return False
            if eenadu_account_signal(page,email,safe_origin):
                print("  Eenadu login successful. Authenticated session verified.",flush=True)
                return True
            form_visible=page.locator("form#signinform").filter(visible=True).count()
            if form_visible:
                text=page.locator("body").inner_text(timeout=3000)
                if EENADU_INVALID.search(text):
                    print("  Eenadu rejected the credentials or account access. Check your email and password.",flush=True)
                    return False
            else:
                break
        # Fresh same-profile verification, rather than assuming a redirect
        # or an HTTP 200 response proves an authenticated account.
        if verify_eenadu_session(context,page,email,safe_origin):
            print("  Eenadu login successful. Authenticated session verified.",flush=True)
            return True
        print("  Eenadu sign-in was submitted, but authenticated account access could not be verified. No success claimed.",flush=True)
        return False
    except Exception:
        print("  Eenadu sign-in result could not be verified.",flush=True)
        return False
    finally:
        del email
