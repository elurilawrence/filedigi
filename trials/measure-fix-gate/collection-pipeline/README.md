# Project SUPER — Unified Pipeline V2 — collection compatibility repair

One isolated command connects the existing collection agent, generic failed
edition recovery, strict PDF handoff, exact rendered-page inventory, adaptive
extraction V2, numeric and geometry review, and measured-quality audit.
It never switches the production pipeline and never writes MySQL/RAG.
Working downloads, original Python environments and login profiles are not
overwritten. The new collection mode writes only to its private run archive.

## Immediate repair for the 8 December 2026 run

The supplied terminal log stops on `ModuleNotFoundError: publisher_registry`
after the original collector saved its report. V2 uses the installed collector
scope and APIs, including versions with SITES/ENGLISH but no registry module.
It also supplies a local generic date parser and failure-evidence fallback;
detects same-origin iframe page menus, explicit page counters, and repeated
printed labels only with corroborating counts; and permits a strictly verified
handoff from a previous unified run's actual dated collection report.

Install the new folder alongside V1, NOT on top of it. The old run's code
digest prevents resuming it using different code. Start a new run against its
original report instead. The original collector, session profiles, PDFs,
extraction and MySQL remain unchanged.

    cd /home/amvt/Agent
    mkdir -p trials
    unzip -n Project_SUPER_Collection_Recovery_V2.zip -d trials
    REPORT="$PWD/trials/super-pipeline/runs/2026-12-08-c_jmujl1/collection-r7woughi/collected/2026-12-08/report-160452-070127.json"
    RUNNER=trials/super-pipeline-v2/super_run.py
    test -f "$REPORT"

Show the exact failed-only retry list without launching a browser:

    ./.venv/bin/python trials/super-pipeline-v2/components/universal-collection/recovery.py \
      --target "$PWD" --report "$REPORT" --limit-per-publisher 0 --plan-only

Pilot: two failures per selected publisher (main/district where present),
no extraction or inventory rendering. Existing successes are revalidated in
the handoff, never downloaded again.

    ./.venv/bin/python "$RUNNER" run --target "$PWD" --report "$REPORT" \
      --recovery-publisher vaartha --recovery-publisher sakshi \
      --recovery-publisher andhra-jyothy --recovery-publisher v6-velugu \
      --recovery-publisher mana-telangana --recovery-limit 2 \
      --collection-only --no-inventory

When pilot candidates and original PDFs have been visually checked, start
a new full failed-only run against the ORIGINAL report with --recovery-limit 0.
It will reconsider the pilot issues (pilot output is retained separately).
Do not allow concurrent collectors on the same saved browser profiles.

    ./.venv/bin/python "$RUNNER" run --target "$PWD" --report "$REPORT" \
      --recovery-limit 0 --collection-only --no-inventory

For publishers where no edition was ever discovered (e.g. catalog_error),
the failed-edition recovery does not guess a route. The following separate
helper retries only those publishers through the existing catalog/authorized
login workflow. It creates an independent report and archive, not a merge
into the old report. Use its reported exact path with a new V2 --report run.

    ./.venv/bin/python trials/super-pipeline-v2/retry_catalogs.py \
      --target "$PWD" --report "$REPORT" --plan-only
    ./.venv/bin/python trials/super-pipeline-v2/retry_catalogs.py \
      --target "$PWD" --report "$REPORT"

Ordinary collector login remains untouched. Recovery uses saved sessions;
if a session is expired, use the installed `./.venv/bin/python agent.py
--login <publisher>` (replace the placeholder with a configured publisher).
Recover only authorized editions; any unresolved subscription, human challenge,
conflicting date/page counts, unsuitable surface, or unavailable portal stays
held. No claim of live download recovery until verified on your server.

**Current source scope:** the restored agent contains 15 configured publishers,
not the previous 20. V2 does not add or remove any publishers.

## Files and location

Place the supplied `super-pipeline-v2` folder under:

    /home/amvt/Agent/trials/super-pipeline-v2/

Keep exactly this layout (component folders included):
- super_run.py: main run/resume/status entry point; local stage dashboard.
- common.py, handoff.py, page_inventory.py: immutable inputs, verification, exact page index.
- retry_tick.py: optional, bounded same-day retry windows; no cron/service installed.
- quality_gate.py: multi-publisher human-reviewed quality report aggregator.
- components/universal-collection/: recovery, navigation, original image,
  aligned layer and strict visible tile grid capture, date/diagnostics.
- components/adaptive-intelligence-v2/: adaptive OCR, layout/recovery,
  geometry fingerprints and numeric review. Prior trial code preserved.

## Commands (from Agent root)

    cd /home/amvt/Agent
    REPORT="$PWD/trials/super-pipeline/runs/2026-12-08-c_jmujl1/collection-r7woughi/collected/2026-12-08/report-160452-070127.json"
    RUNNER=trials/super-pipeline-v2/super_run.py

Dry run (reads actual report, no browser/network; checks installed Python paths):

    ./.venv/bin/python "$RUNNER" run --target "$PWD" --report "$REPORT" --plan-only

Offline tests plus real Chromium fixtures where Chromium is installed:

    SUPER_AGENT_ROOT="$PWD" ./.venv/bin/python -m unittest discover -s trials/super-pipeline-v2 -p 'test_*.py' -v
    SUPER_AGENT_ROOT="$PWD" ./.venv/bin/python -m unittest discover -s trials/super-pipeline-v2/components/universal-collection -p 'test_*.py' -v
    SUPER_AGENT_ROOT="$PWD" ./article-extractor/.venv/bin/python -m unittest discover -s trials/super-pipeline-v2/components/adaptive-intelligence-v2 -p 'test_*.py' -v

Connected pilot: reuse the supplied report, recover two failed editions per
selected publisher, validate all available baseline and recovered PDFs, render
an exact inventory, then run cross-publisher adaptive extraction on a bounded
sample (six representative issues and two pages each by default):

    ./.venv/bin/python "$RUNNER" run --target "$PWD" --report "$REPORT" \
      --recovery-publisher vaartha --recovery-publisher sakshi \
      --recovery-publisher andhra-jyothy --recovery-limit 2 \
      --max-issues 6 --max-pages 2

The default independent reader is the existing local Telugu Paddle model:
`trials/ocr/.ocr-trial-venv/bin/python` and
`~/.paddlex/official_models/te_PP-OCRv5_mobile_rec`.
Tesseract Best uses the existing `trials/ocr/tessdata_best` if present.
Override with --secondary-python, --paddle-model, --best-dir, --model.
No packages or models automatically downloaded. A failed reader preflight
blocks independent OCR; it does not silently claim success. For an explicit
baseline-only audit, add --secondary none on a new run. That is not independent
verification. Existing V1/V2 isolated regex dependency is reused if present.

Fresh-day unified run, all publishers in installed collector registry:

    ./.venv/bin/python "$RUNNER" run --target "$PWD" --collect-today

The ordinary existing collector runs with interactive login available unless
--non-interactive is explicitly set; all current output is contained in the
new run's collected archive. Registry untouched. Existing session profiles
are reused. Do not run the production collector concurrently. Recovery itself
is noninteractive; if gate appears, it stops the publisher. Use existing
authorized agent login locally, then manually resume.

Collection-only pipeline (no extraction model inference):

    ./.venv/bin/python "$RUNNER" run --target "$PWD" --report "$REPORT" \
      --collection-only --recovery-limit 2

No-inventory option: --no-inventory. It skips informational rendering only;
the strict PDF handoff still runs before extraction. Default full inventory
can take considerable time for 1,594 pages. Exact render identity is recorded
without deleting any page/edition; actual primary page OCR cache reuse is not
enabled. Existing crop-reader caches remain content/model/settings keyed.

After live pilot validation, --recovery-limit 0 selects all eligible failed
rows in the report, not undiscovered editions. --max-pages 0 maps all pages
of each selected issue; extraction still samples --per-kind per publisher,
up to 20 per kind. --max-issues 0 removes the global sample cap, not per-kind
scope. Do not interpret samples or OCR agreement as overall accuracy.

## Run state and artifacts

The console prints the exact `Pipeline run:` directory. Set RUN to that
directory. Inside Agent, normally:

    RUN=$(find trials/super-pipeline/runs -mindepth 2 -maxdepth 2 -type f -name pipeline_report.json -printf '%T@ %h\n' | sort -nr | head -n1 | cut -d' ' -f2-)
    printf '%s\n' "$RUN"

Confirm it is the intended run before resuming; multiple runs have distinct
folders. Resume interrupted stage workflow:

    ./.venv/bin/python "$RUNNER" resume --target "$PWD" --run "$RUN"

Explicit manual recovery retry (e.g. after renewing a legitimate session):

    ./.venv/bin/python "$RUNNER" resume --target "$PWD" --run "$RUN" --retry-recovery

For completed runs normal resume is a no-op; explicit retry revalidates
handoff and generates a new cycle, preserving previous cycles. Same config
and code digests required. A run interrupted inside extraction may redo
that issue, with existing model/crop caches; verified recovery candidates
revalidated and reused. No destructive cleanup.

    ./.venv/bin/python "$RUNNER" status --target "$PWD" --run "$RUN"

Outputs:
- RUN/pipeline_report.json and RUN/dashboard.html: consolidated status.
- RUN/baseline_report.json: source report snapshot.
- RUN/recovery/recovery_report.json: new recovery evidence (actual location
  recorded in state; if a prior interrupted folder was incomplete, new cycle).
- RUN/cycle-*/verified_input_report.json + quarantine_report.json.
- RUN/cycle-*/page_inventory.json: exact image+geometry with provenance.
- RUN/cycle-*/adaptive/adaptive_report.json and issue folders, audit.sqlite,
  ocr_audit.json, protected_extraction.json, geometry_review.json,
  numeric_audit.json, article-validation templates.
- RUN/cycle-*/adaptive/selection_skipped.json: exact PDF aliases and other
  deferred records; full verified report retains every distinct issue.
- RUN/cycle-*/adaptive/mapping_stage.json, stage timing and actual sample counts.
- All pipeline cache entries under trials/super-pipeline/cache.

## Optional bounded automatic recovery trigger

Configure your actual local scheduler separately if needed. Example retry
windows below are operator-selected, NOT measured publisher publish times:

    ./.venv/bin/python trials/super-pipeline-v2/retry_tick.py --target "$PWD" \
      --run "$RUN" --windows 07:00,10:00,12:00

Add --execute to run a due unused window. Maximum three windows for the same
issue day IST; no automatic access-gate or count/date-conflict retry, no
network request on a plan, no repeated reserved slots. Never triggers a new
day's collection or installs a system service. An OS-level periodic invocation
is an operator choice after a successful pilot. Repeated manual retries are
distinct from bounded scheduled retries.

## Quality and live validation

Use per-issue article-validation templates and independent printed source
reading, not generated OCR as ground truth. The bundled adaptive script's
validate-articles command uses the installed validator; it creates
quality-report.json with measured baseline/candidate article metrics.
quality_gate.py accepts repeated --quality-report arguments, --target,
--output under this trial folder, --minimum-publishers, --target-pct.
The gate requires independently labelled non-regressing article metrics;
even passing it does not authorize production promotion or establish OCR
CER/WER. Existing reviewer-feedback / corpus-learning commands retained.
Numeric review only obtains bounded same-family multi-scale evidence
(2 scales) on selected line crops, never rewrites numbers. Geometry proposal
and exact content/geometry fingerprints diagnose renumbering, never merge or
change database IDs. Complete golden references, source-based OCR scoring,
live publisher regression tests, performance validation and explicit approval
are required before production integration.

Generic tile support only composes actual visible, opaque, non-overlapping
image tiles at proven uniform scale and complete rectangular coverage; never
discovers guessed URLs, bypasses access, or claims arbitrary tile protocols.
Real browser behavior and live Paddle inference are unverified in this build.

## Validation results

10 unified tests, 35 adaptive tests, 22 collection/tile tests passed in the
build workspace. Seven Chromium fixture tests were skipped because the local
Chromium executable was missing. Existing 44 structure and 14 phase-one
regressions passed for the previous version; no production file edited.
Synthetic PDF gate/inventory subprocess test passed. Real saved 2-page
Visakhapatnam replay preserved 27/27 existing article records, audited 32
lines including 2 two-scale numeric checks; no independent Paddle inference.
Original source hashes unchanged. Actual December 8 report dry-run: 346
records / 201 reported downloads / 1,594 pages, no network. Full production
data and live server runtime are not available in this workspace.
