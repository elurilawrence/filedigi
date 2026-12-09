# PROJECT SUPER — Adaptive Document Intelligence V2

An isolated end-to-end experimental layer on the installed Structure V3 and
Targeted OCR Recovery V2. **No existing file is replaced. No MySQL, search
index, collection code, browser profile or PDF is modified.** The trial uses
the mandatory optimize-before-replace policy, and never promotes itself.

## V2: targeted changes after the server trial

The supplied V1 live report showed 27 baseline accepted articles, 28 fresh
candidates, 15 exact preserved records, 41 rather than 37 review items,
11 numeric disagreements and 302.714 seconds on two sampled raster pages.
The independent Paddle process failed because V1 resolved the symlinked venv
Python to /usr/bin/python3.12. These are not measured accuracy percentages.

- Preserve the actual venv launch path (do not resolve its symlink). Preflight
  verifies package metadata, Python import discovery, prefix and existing
  model hash before expensive extraction. CPU and GPU distribution names are
  recognized; actual inference uses CPU and remains separately tested.
- `--fresh-native` now reuses raster/untrusted-text baseline pages; only
  native/mixed candidates are remapped. Use explicit `--challenge-layout` for
  a separate all-page layout experiment. Fresh experiments copy existing
  assets when reusing pages. No source files are replaced.
- Always export protected_extraction.json as the unchanged baseline, and
  preservation_gate.json as strict record/content/asset comparison, with
  one-to-one exact-content matching across regenerated IDs. New or changed
  candidates remain shadow output; no accuracy or auto-promotion claims.
- Select risk-ranked examples across pages/regions; preserve conflicting
  same-box OCR alternatives. Numeric conflicts never auto-correct.
- Batch Paddle calls when the returned input paths prove correspondence.
  Fall back to single crops if correspondence or batch inference fails.
  Tesseract Best runs only when independent agreement did not settle the
  reading; optional preprocessing is also deferred until that stage.
  Run bounded parallel Best workers (one OpenMP thread each). Cache identity
  includes model/runtime/worker/batch policy. No forced new installations.
- Per-stage timing, requested reader counts, errors/cache hits, selection
  coverage and report-level collection eligibility inventory.
- Cross-publisher report sampling spreads the budget across publishers
  before selecting additional main/district editions. No acquisition change.

## What is implemented

- Input triage: native/raster/mixed text layers, Unicode sanity, embedded font
  encoding and ToUnicode evidence. No publisher or font-name-specific rule.
  Reliable PDF decoder output is used; unknown legacy mappings are NOT guessed.
- Fresh candidate mapper: reuse the existing pinned Heron detector, structure
  assembly and primary OCR. Check geometry before OCR; run installed tiled
  layout recovery on suspect layouts. Native text must agree with primary OCR;
  optional fast-native trial requires explicit font mapping and three
  separated exact OCR checks on a single-font native candidate page.
- Existing mapper controls DPI (default 220, optional 120–350, max rendered
  long side 4400 pixels). Optional original-preserving line cleanup creates
  contrast, denoise and measured narrow-angle deskew variants for Tesseract
  best, never changes the original crop or box.
- Unicode NFC comparison preserves shaping controls and numeric distinctions.
  Code-point CER, WER and extended grapheme cluster error (requires regex
  supporting Indic conjuncts). Grapheme clusters are not claimed to exactly
  equal linguistic aksharas.
- Bounded targeted line selection with deterministic agreement spot-checks.
  Existing local Paddle PP-OCRv5 recognition and optional existing
  tessdata_best. Same-family Tesseract comparison is not independent voting.
  Numeric conflict always goes to review. Native text is additional evidence.
- Constrained optional LOCAL Ollama vision supervisor sees only crop and
  actual readings, chooses an exact observed candidate or abstains.
  No cloud inference; no free-form invented replacement or auto-commit.
- Reuse generic Structure V3 article graph/ownership/reading-order and
  existing continuation checks. Explicit graph artifact with captions/photos,
  typed roles, advisory byline/masthead candidates and ownership ambiguity.
  Optional exact-title continuation requires explicit confirmation of printed
  page number equivalence; cannot combine with installed recovery mode.
- Optional existing Targeted OCR Recovery V2 for held cases; reuse its
  accepted article preservation gate. Candidate comparison never changes
  production. Annotate raw evidence and alternatives; reviewed line changes
  can be replayed into isolated candidate mapping and reassembled.
- Versioned on-disk mapping and recognition cache; raw mapping data, original
  crops, reader choices, hashes, model/version info and candidate articles in
  a trial SQLite audit database. Standard extraction JSON remains compatible
  with the installed assembler. No automatic MySQL promotion.
- Independent article ground-truth templates and paired existing
  validate_edition.py comparison. Reviewer reference import, matched OCR
  evaluation, verified corpus/character-trigram/word-frequency generation,
  learned equal-length grapheme substitutions, train/holdout exports by PDF
  hash. Optional gazetteer JSON list gives advisory exact matches, not name
  replacement.

This is executable trial code, not an accuracy guarantee. Most of the
existing layout/body handling is intentionally reused. A different layout
detector, cloud OCR, unknown legacy-font conversion tables and actual model
fine-tuning are not deployed. The fresh mapper and Paddle/vision inference
need the user's installed models and real server testing.

## Install and validate

Upload the ZIP under /home/amvt/Agent, then:

    cd /home/amvt/Agent
    mkdir -p trials
    unzip -n Project_SUPER_Adaptive_Document_Intelligence_V2.zip -d trials

V2 automatically reuses the V1 isolated regex dependency if present.
Only if not already installed, install into the V2 trial folder (never
the production extractor environment):

    ./article-extractor/.venv/bin/python -m pip install --target trials/adaptive-intelligence-v2/deps 'regex>=2024.11.6'

If unavailable, code-point CER and WER still work; grapheme error is explicitly
null. The runtime checks that the library handles an Indic conjunct.

    SUPER_AGENT_ROOT="$PWD" ./article-extractor/.venv/bin/python -m unittest discover -s trials/adaptive-intelligence-v2 -p 'test_*.py' -v

## Independent reader preflight (recommended)

From the Agent root, before attempting extraction:

    ./article-extractor/.venv/bin/python trials/adaptive-intelligence-v2/adaptive_document.py preflight \
      --secondary-python "$PWD/trials/ocr/.ocr-trial-venv/bin/python" \
      --paddle-model-dir "$HOME/.paddlex/official_models/te_PP-OCRv5_mobile_rec"

A successful result should display the actual trial venv prefix, not system
Python. Metadata and local model validation are not proof of live inference.

## First real sample: integrated candidate trial

Use the earlier Structure V3 mapping from the server (or another exact
publisher-independent revision-3 mapping). It must reference the original
PDF; supply --pdf if the file was moved. Keep it intact.

    ./article-extractor/.venv/bin/python trials/adaptive-intelligence-v2/adaptive_document.py run \
      --target "$PWD" \
      --mapping article-extractor/validation/structure-replay-v3-e9dxwydq/mapping.json \
      --fresh-native --fast-native-trial \
      --secondary paddle \
      --secondary-python "$PWD/trials/ocr/.ocr-trial-venv/bin/python" \
      --paddle-model-dir "$HOME/.paddlex/official_models/te_PP-OCRv5_mobile_rec" \
      --best-dir "$PWD/trials/ocr/tessdata_best" \
      --max-lines 32 --escalation-rate 0.10 --paddle-batch 8 --best-workers 4 --preprocess-lines

The Paddle model and trial venv paths are the existing paths previously used
on the server; if moved, adjust the arguments to the actual local files.
No new model is automatically downloaded. This does NOT install a new OCR
engine; it calls the previously installed local Paddle model. Use
--paddle-model-name for a different locally installed compatible line model.
If the Paddle environment is not available, remove --secondary paddle and
both Paddle path options and optionally --best-dir. The report records
missing independent comparison; it does not treat it as a successful result.
To replay existing geometry without fresh model inference, remove
--fresh-native --fast-native-trial. To challenge raster layout deliberately,
add --challenge-layout, and to attempt held-region repair add --recover-held
in a later separate trial. First establish the independent-reader baseline.
The original accepted output is always preserved.

An optional installed vision-capable Ollama model can be enabled with
--vision-model MODEL --max-vlm 4. Do NOT assume the current text-only chat
model can read images. The worker calls localhost only, does not request
cloud services, and its exact-candidate choice is advisory.

## Multi-publisher opt-in trial

After a normal collection run, use the actual full saved acquisition report.
This samples up to one edition per publisher/kind, four issues by default,
two pages per issue. Set --max-issues 0 for all sampled publishers/kinds only
after the first validation; --max-pages 0 means all pages.

    REPORT=$(find downloads -type f -name 'report-*.json' | sort | tail -1)
    ./article-extractor/.venv/bin/python trials/adaptive-intelligence-v2/adaptive_document.py run \
      --target "$PWD" --report "$REPORT" --fresh-native --fast-native-trial \
      --max-issues 6 --per-kind 1 --max-pages 2 --max-lines 32 \
      --secondary paddle --secondary-python "$PWD/trials/ocr/.ocr-trial-venv/bin/python" \
      --paddle-model-dir "$HOME/.paddlex/official_models/te_PP-OCRv5_mobile_rec" \
      --best-dir "$PWD/trials/ocr/tessdata_best" --preprocess-lines

The baseline in this package is the existing generic Structure V3 on the
same source/pages; it does not claim equivalence with the older production
legacy/default mapper. Before any production change, use the previous
multi-publisher benchmark to compare the actual production baseline too.

## Results

Find the printed Trial directory (inside article-extractor/validation). Each
issue includes baseline_extraction.json, candidate_extraction.json, triage.json,
layout_audit.json, article_graph.json, ocr_audit.json, source crops, optional
variants, review.html, review_template.json, article-validation templates,
audit.sqlite, protected_extraction.json, preservation_gate.json and summary.json. For report runs, collection_audit.json summarizes input status/eligibility. The root adaptive_report.json provides
cross-issue preservation and error status, including deferred lines. A raw
confidence value is routing evidence only. Accepted counts and OCR agreement
are not accuracy scores. Cache is under validation/adaptive-cache and keyed
by original PDF/model/settings/code fingerprints.

## Feedback and independent scoring

Open issue-folder/review.html locally. Copy review_template.json to a new
reference file. Enter a reviewer name. For each actually inspected crop,
supply exact printed line transcription and set verified=true. Leave other
lines false. Do not use an engine's output as automatic ground truth.

    ./article-extractor/.venv/bin/python trials/adaptive-intelligence-v2/adaptive_document.py feedback \
      --issue /home/amvt/Agent/article-extractor/validation/ACTUAL-RUN/ACTUAL-ISSUE \
      --reference /home/amvt/Agent/article-extractor/validation/ACTUAL-RUN/ACTUAL-ISSUE/verified.json \
      --output /home/amvt/Agent/article-extractor/validation/ACTUAL-RUN/ACTUAL-ISSUE/feedback.json

The ACTUAL-RUN and ACTUAL-ISSUE paths are printed by the run; replace them.
The feedback command checks audit, crop and sample hashes. To create corpus
and paired engine metrics, pass one or more --feedback files to learn:

    ./article-extractor/.venv/bin/python trials/adaptive-intelligence-v2/adaptive_document.py learn \
      --feedback /home/amvt/Agent/article-extractor/validation/ACTUAL-RUN/ACTUAL-ISSUE/feedback.json \
      --output /home/amvt/Agent/trials/adaptive-intelligence-v2/learned-v1

Use --corpus learned-v1/corpus.json (full actual path) on a later trial.
The optional --gazetteer accepts a JSON list of verified names, place names or
other language terms. Training and held-out issues are separated by PDF hash.
Corpus signals are advisory. No model fine-tuning is performed automatically.

For verified corrections only, apply-feedback supports --target, --issue,
--feedback, --output (new directory). It validates exact region/line
coordinates and original text, then generates a new mapping with all raw
text and layout review flags preserved plus reassembled extraction.json.
Never apply unverified AI drafts. It cannot write MySQL.

For article-level accuracy, complete the independent inventory in
article-validation/inventory.template.json, including all printed editorial
stories missed by the extractor. Story schema:
  {"id":"story-001","pages":[1],"lead_pages":[1],"text":"Exact printed body"}
Each baseline and candidate decisions form must judge every accepted
candidate ID. Decisions object value:
  {"story_id":"story-001","section_coverage":{"1":1.0},"mixed_text":false,
   "headline_correct":true,"reading_order_correct":true}
Non-editorial candidate: {"story_id":null}.
Run validate-articles --target ROOT --issue ISSUE --inventory COMPLETED_JSON
--baseline-decisions BASELINE_JSON --candidate-decisions CANDIDATE_JSON
--output NEW_VALIDATION_DIRECTORY. It invokes the existing independent
validator, reports deltas and retains promotion blocked even if one issue
passes. Full-issue and multi-publisher measured gates are required.

## Validation status

31 adaptive unit/integration tests passed (17 V1 + 14 V2), and 44 installed structure regression tests passed. Fresh mapper hooks were tested with a synthetic PDF and stubbed
layout detector/primary OCR; actual fresh Heron/Paddle/Ollama inference was
not available here. On real earlier Visakhapatnam Structure V3 mapped sample
(2 of 3 source pages), replay preserved all 27 baseline accepted candidates,
source hashes unchanged, generated graph, trial SQLite, 32 selected source
line crops, two reused pages and zero freshly mapped pages. No independent reader was run locally; all 32 stay review-only.
No measured cross-publisher accuracy or production performance improvement
is claimed. No existing production file was changed.
