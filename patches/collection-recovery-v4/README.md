# Project SUPER Collection Recovery V4

Requires V3 installed. Based on 2026-12-08 live diagnostic report and public
title-archive link observation.

- Same-origin title archive short links (/r/issue-id) are accepted only from
  observed visible anchors with exactly the requested date and verified archive
  heading. Redirected reader ID, exact canonical edition and publication date
  are reconfirmed. No inferred link IDs or fallback to yesterday's issue.
- Explicit Page 1...Page N selectors use real option index, including empty
  or repeated option values. All page-render verification remains mandatory.
- Exact identical already-visible image layers may be equivalent; different
  sources, actual obstructions and clipping still fail. Numeric diagnostics
  report precise blocker categories and page-position sources.
- A title-level subscription sign-in invitation is recorded as login_required.
  No external-domain credential submission or subscription bypass.
- No extraction, OCR, MySQL or RAG changes; no existing downloads touched.

## Install on Agent (stop active collector first)

    cd /home/amvt/Agent
    mkdir -p patches/collection-recovery-v4
    unzip -n Project_SUPER_Collection_Recovery_V4.zip -d patches/collection-recovery-v4
    python3 patches/collection-recovery-v4/apply_collection_recovery.py --target "$PWD" &&
    python3 patches/collection-recovery-v4/apply_collection_recovery.py --target "$PWD" --apply

The installer checks exact source hashes, backs up originals and stops if the
local revision differs. Backups stay inside Agent.

    ./.venv/bin/python -m unittest discover -s tests -p 'test_collection*.py' -v

    ./.venv/bin/python agent.py --date 2026-12-08 --publisher vaartha --publisher disha --publisher sakshi --limit-per-publisher 1 --workers 2 --diagnostics --output var/collection-probe-v4

    find var/collection-probe-v4 -type f -name 'report-*.json' | sort | tail -1

TNIE requires the normal publisher/Readwhere authorized sign-in workflow. The
same-origin terminal login is not guaranteed to support its delegated login.
Never share credentials or use a bypass.

Use actual date, edition, first/last pages, page count and absence of duplicate/
obscured pages to manually validate any trial PDF before production.

## Test report
106 offline tests passed, including 14 added tests; four browser fixture
classes were skipped here (Chromium unavailable). The real publisher reader
capture results remain unverified. This is not a claim of live success.
