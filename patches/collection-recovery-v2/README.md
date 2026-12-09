# Collection Recovery V2 — targeted reader fixes and safe diagnostics

Apply only over the corresponding installed 20 Publisher Collection patch.
All files and diagnostics stay inside /home/amvt/Agent.

The December 7 run reused 193 verified PDFs from six publishers. Other 252
result records include failures and duplicates. Generic Browser adapter:
Error currently suppresses the cause in 110 records. This patch makes
concrete generic improvements without relaxing date, edition, page identity
or access checks:
- Recognize equivalent public title links and normalize punctuation/case
  for duplicate menu options, retaining distinct IDs and unknown parameters.
- Ignore unscoped UI controls and generic "All Editions"/"Read Now" labels.
- Use explicit edition label over broad group headings.
- Bootstrap tooltip navigation labels and slash-formatted page count input.
- Try the reader's own visible single-page/fit-page controls after a
  failed surface capture; never hide paywalls or authentication overlays.
- Sakshi accepts actual responsive currentSrc after existing date/page
  identity and geometry checks; no guessed assets or credential changes.
- If no catalogue and a normal login control exists, attempt the existing
  verified login flow once, without claiming successful account access.
- Classify browser failures and optionally collect limited DOM counts,
  page-control availability and identity-check status. No raw exception
  strings, account details, page screenshots, cookies or URLs in the new
  diagnostics fields. Existing report public source metadata remains.

## Installation

    cd /home/amvt/Agent
    mkdir -p patches/collection-recovery-v2
    unzip -n Project_SUPER_Collection_Recovery_V2.zip -d patches/collection-recovery-v2
    python3 patches/collection-recovery-v2/apply_collection_recovery.py --target "$PWD" &&
    python3 patches/collection-recovery-v2/apply_collection_recovery.py --target "$PWD" --apply

Stop any running collector before applying. The installer checks exact old
and new file SHA-256 hashes, defaults to dry-run, saves verified originals
inside patches/collection-recovery-backups, and refuses local conflicts.
No extraction, OCR, DB or saved newspaper files are touched.

    ./.venv/bin/python -m unittest discover -s tests -p 'test_collection*.py' -v

## First targeted real-reader run

    ./.venv/bin/python agent.py --publisher sakshi --publisher disha       --publisher vaartha --publisher new-indian-express --publisher hans-india       --limit-per-publisher 1 --diagnostics --workers 2       --output var/collection-probe

This trial does not replace the full daily downloads report. Any successful
trial PDFs are in var/collection-probe. Authentication is interactive via
existing verified forms; human checks and subscriptions remain enforced.

    find var/collection-probe -name 'report-*.json' | sort | tail -1

Share that JSON report, not account credentials or browser profile data.
It provides useful actual-reader evidence even where new fixes do not work.
Then retry other unresolved publishers and ultimately the regular full run.

## Validation
79 offline regression tests passed; two real-browser fixture classes skipped
because local Chromium executable missing. Synthetic browser tests are
included for the working server Chromium. Actual publisher layouts and
login access were not tested from this environment. This is not a claim
that all 20 publishers are now downloadable.
