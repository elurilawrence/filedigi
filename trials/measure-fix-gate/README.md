# Project SUPER — Measure → Fix → Gate V1

Isolated implementation of the agreed engineering strategy. Do not replace
the production collector, mapper, OCR, database writer or RAG. Every new output
belongs under /home/amvt/Agent/trials; no publisher-specific extraction logic
added. Copy of the tested Collection Recovery V2 and Adaptive Intelligence V2
is included under collection-pipeline; no separate download required.

## Status (read first)

Implemented and tested offline: verified report selection, deterministic golden
dataset sampling, source pixel hashes, exact/near-duplicate grouping, blind test
tasks, Label Studio task/config import/export adapter, human-attested reference
freeze, source-bound Document Graph, advisory ownership proposals, risk routing,
strict complete-article precision/recall/F1, line CER/WER and optional grapheme
metric, numeric disagreement score, common layout benchmark schema, read-only
MySQL reconciliation, train/dev recognition export and trigram counts, Q&A
template and human-scored evaluation, paired non-regression article gate.
Existing authorized collector/recovery and adaptive Paddle/crop-VLM pipeline
are reused. New optional page-level local Ollama vision verifier is advisory.

Not yet proven: full 60-page/1,000-human-line dataset (requires actual PDFs and
human annotation), live collection recovery, live Label Studio UI/import,
new Surya/DocLayout-YOLO or VLM inference, fine-tuned recognition/layout/GNN
models, live MySQL audit, 200 reviewed Q&A answers. No production promotion.
GNN, model-specific training and RAG call optimizations remain subsequent
measured steps. External detector benchmark consumes normalized block
polygons; it does not claim to run those models. Character/ngram and gazetteer
signals are advisory (existing adaptive code), not automatic text correction.
No model will be replaced solely because a development test passes.

## 1. Install and test (all commands from Agent root)

Upload Project_SUPER_Measure_Fix_Gate_V1.zip to /home/amvt/Agent/

    cd /home/amvt/Agent
    mkdir -p trials
    unzip -n Project_SUPER_Measure_Fix_Gate_V1.zip -d trials
    MFG=trials/measure-fix-gate/mfg.py
    PY=./article-extractor/.venv/bin/python
    "$PY" -m unittest discover -s trials/measure-fix-gate -p 'test_mfg.py' -v

Expected: 32 passed. Uses the existing extractor environment (Pillow,
pypdfium2, pypdf, optional regex). Do not reinstall dependencies globally.

## 2. First pilot with already mapped paper — no model inference

    MAP="$PWD/article-extractor/validation/structure-replay-v3-e9dxwydq/mapping.json"
    EX="$PWD/article-extractor/validation/structure-replay-v3-e9dxwydq/extraction.json"
    "$PY" "$MFG" --target "$PWD" graph --mapping "$MAP" --extraction "$EX" \
      --output trials/measure-fix-gate/graph-pilot
    "$PY" "$MFG" --target "$PWD" dataset --mapping "$MAP" \
      --output trials/measure-fix-gate/golden-pilot --max-pages 2 --max-lines 32 \
      --holdout-publisher visalaandhra

If the exact saved mapping was moved, use the matching mapping/extraction
paths; their hashes must agree and source PDF must exist within Agent.
Expect 27 accepted articles/216 regions for the supplied Structure V3 mapping
if it is unchanged; counts are preservation/coverage, not accuracy.
Pilot has one publisher, one issue, two pages; all test by explicit holdout.
No true accuracy until annotation. Output directory must be new.

Graph artifacts:
- document_graph.json: raw nodes, source evidence, article ownership, order,
  caption links and actual continuation edges.
- risk_routing.json: suspicious region requests (not a corrected extraction).
- ownership_proposals.json: spatial and text features, ranked advisory edges.
  Original text and all existing article IDs are preserved.

## 3. Collection repair before broad benchmark

Use existing saved report, not a new download of successful editions:

    REPORT="$PWD/trials/super-pipeline/runs/2026-12-08-c_jmujl1/collection-r7woughi/collected/2026-12-08/report-160452-070127.json"
    "$PY" "$MFG" --target "$PWD" collection --report "$REPORT" --plan-only
    "$PY" "$MFG" --target "$PWD" collection --report "$REPORT" \
      --recovery-limit 2

After verifying pilot pages, a new full failed-only run can use
--recovery-limit 0. It will repeat pilot failures only, not original successes.
Recovery is noninteractive and uses saved sessions. Original collector's
login flow remains unchanged. Do not run both simultaneously on the same
browser profiles. Reuse original `agent.py --login <configured-publisher>`
if a session needs authorized renewal. Missing catalog cases can use:

    ./.venv/bin/python trials/measure-fix-gate/collection-pipeline/retry_catalogs.py \
      --target "$PWD" --report "$REPORT"

New-day collection trial:

    "$PY" "$MFG" --target "$PWD" collection --today --recovery-limit 2

It runs the preserved collector in a separate collection archive, then strict
failed-only recovery/handoff. No DB ingestion. Its exact run/report paths
are printed under trials/super-pipeline/runs (shared existing trial path).

## 4. Broader golden dataset: 10 publishers × 3 page types × 2 dates

Find actual dated reports (select from >=2 dates, with authorized verified PDFs):

    find downloads trials/super-pipeline/runs -type f \( -name 'report-*.json' -o -name 'verified_input_report.json' \) | sort

Use one or more verified original/strict handoff reports. Example single-report
pilot (add additional --report flags for the second date and new publishers):

    "$PY" "$MFG" --target "$PWD" dataset --report "$REPORT" \
      --output trials/measure-fix-gate/golden-plan --max-pages 60 --max-lines 1000

Report-only dataset initially has no OCR line crops. Front/district/interior
are selection candidates; reviewer must identify actual sports/classified
pages. A single source date or 6 successfully downloaded publishers cannot
satisfy target; inspect dataset_summary.json. No synthetic filling of shortages.

Build original mapping baseline on exactly selected issue ranges. First
show how many pages are needed (some intervening pages retained for context):

    "$PY" "$MFG" --target "$PWD" map-selected \
      --dataset trials/measure-fix-gate/golden-plan \
      --output trials/measure-fix-gate/baseline-maps

Run same command with --execute when ready (requires existing Heron ONNX,
Tesseract tel+eng, may use significant time/disk). No --write-db. Existing
mapping/assembly is invoked with --layout-mode structure. On failure a
mapping_report.json entry records failure; no missing page is silently good.

Then create final new version before annotation, reuse same report selection
and verified map outputs:

    "$PY" "$MFG" --target "$PWD" dataset --report "$REPORT" \
      --mapping-report trials/measure-fix-gate/baseline-maps/mapping_report.json \
      --output trials/measure-fix-gate/golden-v1 --max-pages 60 --max-lines 1000

For true unseen-publisher holdout, set --holdout-publisher to chosen actual
publisher(s) from the start of dataset design. Use identical flag/report
selection in both builds. File names in golden-v1 are immutable. Co-grouped
same publisher/date, same physical PDF, exact page hash and near-duplicate
dHash pairs prevent cross-split reuse. Near duplicate precaution may overgroup;
review split balance. The initial 60/20/20 is a target, not guaranteed exact
when issue groups are indivisible. Include missing continuation pages via
--page ISSUE_ID:PAGE (only from discovered issues; printed page number is not
assumed to equal PDF page index). Never rebuild frozen test labels after
seeing the score. New version with independently reviewed unseen data instead.

## 5. Label Studio annotation

Optional Label Studio installation uses a SEPARATE virtual environment
under trials/measure-fix-gate/.label-venv; do not mix with OCR dependencies.
See official docs https://labelstud.io/guide/install and
https://labelstud.io/guide/export. Import JSON tasks and use the supplied XML
label configuration. Do not expose servers to public internet.

Start the dataset image-only server in a separate terminal:

    "$PY" "$MFG" --target "$PWD" serve \
      --dataset trials/measure-fix-gate/golden-pilot

Default image server http://127.0.0.1:8791 (only dataset PNG images, no raw
manifest or filesystem paths). Default CORS allows http://127.0.0.1:8080,
override --cors-origin for your loopback Label Studio origin.
Use SSH local forwarding from your computer for remote loopback services.

Two separate Label Studio projects (or one each per split):
- page_label_config.xml + pages-test.json (blind). For TRAIN/DEV,
  pages-train.json/pages-dev.json has draft polygons/text when mapped.
- line_label_config.xml + lines-test.json (blind); train/dev have draft text.
- Mark all editorial blocks, roles and polygons, text transcribed from pixels.
  Same article group key across pages of same issue; order integer starts at
  1 and contiguous for every text block except caption. Mark scope complete
  only if every continuation is included and correctly linked; otherwise
  partial. Pair photo/caption with same pair key, or empty for no caption.
  Noneditorial roles need no article key. Page type and all-editorial-annotated
  completion must be explicitly selected. Use true per-region transcription,
  not summary. For frozen test do not import or display predictions.
- Export **JSON**, not JSON_MIN or COCO. Adjudicate to one annotation per task.
  Save exports inside the Agent folder, copy to the golden dataset folder.
- Only use --confirm-human AFTER inspecting/correcting the source image.
  It attests human review; code can't verify human identity. Label Studio
  UI version and end-to-end manual annotation not tested in build environment.

Example after exporting from page and line projects:

    DATA=trials/measure-fix-gate/golden-pilot
    "$PY" "$MFG" --target "$PWD" import-labels --dataset "$DATA" \
      --kind pages --split test --export "$DATA/page-export.json" \
      --reviewer "$USER" --confirm-human
    "$PY" "$MFG" --target "$PWD" import-labels --dataset "$DATA" \
      --kind lines --split test --export "$DATA/line-export.json" \
      --reviewer "$USER" --confirm-human

The immutable references and lock hashes are written only if every task in
that split has a complete reviewed result. Unreadable line status is retained.

## 6. Independent scoring and gate

    "$PY" "$MFG" --target "$PWD" score --dataset "$DATA" \
      --graph trials/measure-fix-gate/graph-pilot/document_graph.json \
      --output trials/measure-fix-gate/baseline-score.json
    "$PY" "$MFG" --target "$PWD" score-lines --dataset "$DATA" \
      --output trials/measure-fix-gate/mapped-ocr-score.json

Strict article F1 counts only one-to-one matched correct articles: union
polygon IoU >= .90, each role-specific block matched at IoU >= .50, exact
ownership/order/photo-caption evidence, CER <= .02, numeric signature exact,
no source graph flags, complete scope. This is deliberately stricter than
acceptance count. Partial reference stories remain failures in full-article
metric; add continuation pages before freezing a representative set.
Unmapped pages and wrong, extra, duplicate stories reduce score. Layout
block split/merge is conservative (one-to-one); report separately and refine
with new independently validated metrics rather than lowering this gate.
OCR line scores use NFC + whitespace normalization, no removal of joiners or
meaningful signs. Digits are script-normalized only for numeric signature.
If regex not importable, grapheme score is null rather than fake.

Same crops with other readers:

    "$PY" "$MFG" --target "$PWD" read-lines --dataset "$DATA" --split test \
      --engine paddle --output trials/measure-fix-gate/paddle-readings
    "$PY" "$MFG" --target "$PWD" score-lines --dataset "$DATA" \
      --predictions trials/measure-fix-gate/paddle-readings/readings.json \
      --output trials/measure-fix-gate/paddle-score.json

Engines: tesseract (same current family), tesseract-best (requires --best-dir
trials/ocr/tessdata_best or absolute path), paddle (existing independent V5
venv and cached local model), digits (Tesseract whitelist, same family).
Digits output requires score-numbers, not full-line score. Use dev split first
when tuning, test only once frozen candidate chosen.

Existing adaptive selective multi-reader workflow, using the preserved module:

    "$PY" "$MFG" --target "$PWD" adaptive --mapping "$MAP" --max-lines 32

Optional --recover-held, --vision-model <installed-local-Ollama-vision-model>
for bounded crop proposals. No new model automatically downloaded. GPU /
VLM live readiness still needs server preflight. Existing source is retained.

Layout benchmark: use layout-export for baseline graph(s) and layout-score
for comparable source polygons from actual external engines. Candidate JSON:
{"schema":"super-layout-predictions-v1","dataset_sha256":"<actual hash>",
 "split":"dev","engine":"<actual model/version>","pages":[
 {"id":"<dataset page ID>","image_sha256":"<exact rendered image hash>",
  "regions":[{"id":"unique","role":"body","polygon":[[0.1,0.1],[0.3,0.1],[0.3,0.2],[0.1,0.2]]}]}]}
Coordinates are normalized, real image pixels. Roles are those in page config.
Use layout-score --dataset ... --predictions ... --split dev --output ...
No Surya or DocLayout-YOLO inference/adapter-specific claims yet.
For optional page VLM advisory run verify-layout --dataset ... --graph ...
--vision-model <installed model> --output ...; train/dev only, <=10 pages,
loopback Ollama, no automatic fixes.

Paired frozen test article reports:
    "$PY" "$MFG" --target "$PWD" gate --dataset "$DATA" \
      --baseline trials/measure-fix-gate/baseline-score.json \
      --candidate trials/measure-fix-gate/candidate-score.json \
      --output trials/measure-fix-gate/gate.json

This recomputes original graph evidence, requires target (default 90%),
nonregression by publisher, >=60 pages/10 publishers/2 dates per publisher,
1,000 line crops, distinct holdout, no incomplete references/mapped pages,
and measured improvement. Article gate only; independent OCR scores,
live acquisition coverage, latency, DB audit and reviewer approval remain
additional explicit gates. It **never** sets production_eligible or deploys.

## 7. Feedback, read-only MySQL and RAG

For reviewed TRAIN/DEV references use feedback --dataset ... --output ...
to export crop+text TSV, graph/layout annotation JSON and character trigram
advisory counts. Never train on test. Fine-tuning requires sufficient real
human labels + compatible training runtime; no unmeasured weekly promotion.
Synthetic font data generation and learned grouping models are deferred
until initial baseline and licensable source fonts are established.

For actual stored complete extraction report:
    "$PY" "$MFG" --target "$PWD" storage-audit \
      --extraction /home/amvt/Agent/article-extractor/validation/ACTUAL_COMPLETE_EXTRACTION.json \
      --output trials/measure-fix-gate/storage-audit.json

Replace documented placeholder with actual path. Uses existing NEWSPAPER_DB_USER
and password environment or protected console prompt. Prefer read-only
MySQL account. Checks all rows for that issue in consistent read-only
transaction, compares text/JSON/order/asset and review fields. Rejects partial
extraction. No DB writes. Source photo files checked for existence, not visual
accuracy. Choose 100 articles/day for additional source-image audits.
The report compares actual persisted content, not OCR truth.

qa-template --output trials/measure-fix-gate/questions.json
creates 200 empty categorized questions. Human fill/review expected_answer,
expected_evidence (source article/page IDs), reviewed=true; freeze before
asking. qa-score --reference ... --review ... --output ... expects
{"reference_sha256":"actual file hash","judgements":[{"id":"q001",
 "reviewer":"human reviewer","answer":"actual model output",
 "answer_correct":true,"evidence_correct":true,"no_invented_claims":true,
 "elapsed_seconds":1.2}]}. All questions require judgement. Source-grounded
enrichment/reranking/model residency/call merging remain RAG optimization
after collection/extraction benchmarks. No current search replacement.
