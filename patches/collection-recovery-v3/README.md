# Project SUPER Collection Recovery V3

Requires Collection Recovery V2 installed. Based on the 2026-12-08 five-publisher
collection report, not live production verification.

- Readwhere-style title archives: only visible, same-origin, actual dated issue
  links matching the edition are eligible. Conflicting dates or distinct issue IDs
  stay unverified. No guessing IDs or date URLs. Avoid clicking arbitrary archive
  date text. Use ECMAScript-compatible literal locator patterns.
- Saved-session Sakshi: prefer actually exposed rendered image layers. If page
  capture is clipped or obscured, try normal reader fit controls and a bounded
  viewport resize. Never remove blocking overlays or relax clipping/occlusion.
  Revalidate access and edition/date/page identity. Legacy manual-review path
  retains its existing screenshot options.
- Generic reader page controls: recognize explicitly numbered Page N selectors,
  including same-origin frames and independently declared page counts/current
  markers. Missing or contradictory evidence still fails closed.
- Diagnostics now classify invalid regex errors and report bounded numeric
  control, date-link and clipping metadata, never raw error text or credentials.
- Hans India requires a valid authorized session; no login bypass included.
- No extraction/OCR/search/MySQL code or existing downloaded files changed.

## Install (inside Agent)

Stop the running collection job before installing. Upload this ZIP to
/home/amvt/Agent/ and run:

    cd /home/amvt/Agent
    mkdir -p patches/collection-recovery-v3
    unzip -n Project_SUPER_Collection_Recovery_V3.zip -d patches/collection-recovery-v3
    python3 patches/collection-recovery-v3/apply_collection_recovery.py --target "$PWD" &&
    python3 patches/collection-recovery-v3/apply_collection_recovery.py --target "$PWD" --apply

Exact source hash verification and original file backups inside Agent.
If a local source differs, the installer stops without modifying it.

## Validate

    ./.venv/bin/python -m unittest discover -s tests -p 'test_collection*.py' -v

    ./.venv/bin/python agent.py --publisher sakshi --publisher disha --publisher vaartha --publisher new-indian-express --limit-per-publisher 1 --diagnostics --workers 2 --output var/collection-probe-v3

    find var/collection-probe-v3 -type f -name 'report-*.json' | sort | tail -1

Use the normal authorized sign-in workflow separately for Hans India:

    ./.venv/bin/python agent.py --login hans-india --publisher hans-india --limit-per-publisher 1 --diagnostics --output var/collection-probe-hans

If access is still restricted, check the actual publisher subscription/account
or complete human verification using the normal browser. Do not retry passwords
automatically or share credentials.

After successful live probe and manual inspection (date, full first and last
pages, page count, no clipped/repeated pages), collect daily:

    ./.venv/bin/python agent.py --workers 2 --diagnostics

## Test status

92 offline regression tests passed; three browser fixture classes skipped
because Chromium could not launch in the build environment. Tests for the browser
fixtures are included and should run on the user's server. Publisher live results
remain unconfirmed; no claim of 20-publisher collection success is made.
