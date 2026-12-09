# Project SUPER — Phase 1: Foundation and baseline

This patch is based on the uploaded archive `zip.zip` (the folder named `bk`).
It intentionally changes no extraction threshold, publisher selector, article
ownership rule, OCR language policy, chunking behavior, RAG ranking, model,
or database schema. Existing publisher-specific extraction code is inherited,
not introduced; its gradual removal is Phase 4, protected by Phase 2 tests.
Do not treat this patch as completion of publisher independence.

## What is included

- A consolidated Python 3.12+ dependency declaration (`pyproject.toml`), while
  keeping legacy requirements/install commands. Missing OCR/extractor imports
  RapidFuzz, PyMuPDF and fontTools were added to the extractor requirements.
  Version ranges are initial compatibility ranges, not a verified lockfile.
  The package installs the shared telemetry module; the existing CLI source
  files remain runnable from the checkout.
- Opt-in, structured content-free telemetry: acquisition, HTTP, browser
  discovery/capture, PDF quality checks, PDF rendering, layout detection,
  native text/OCR, page mapping, assembly, DB storage, index sync, retrieval,
  Ollama requests, model response durations, generation and verification.
- A per-process private JSONL event file, safe field allowlist, error-class
  diagnostics only, p50/p95 aggregation, result status counts and model call
  counts; no prompt, article, URL, cookies, credentials, request bodies or raw
  exception strings in the new telemetry.
- Source/dependency/hardware baseline capture; optional local model-file hash.
- Offline foundation tests and GitHub Actions CI definition.
- An external CLI profiler for hash-locked reconstruction runs. The generic
  V16 reconstruction runner and support modules are unchanged byte-for-byte
  so existing V16 code-hash locks are not invalidated by instrumentation.

Existing report fields, legacy logs and stdout remain unchanged; new
telemetry is separate, not a replacement for auditing legacy output.
No report is automatically uploaded. Logs are one file per PID per run;
archive/remove old diagnostic runs according to local retention needs.

## 1. Protect your current project

Use the patch installer from the extracted delivery bundle. First make your
normal source backup or Git commit, then create a clean baseline tag if you
already use Git (check `git status` and never commit credentials/models/data).

```bash
python /path/to/phase1-bundle/apply_phase1.py --target /home/amvt/Agent
# If hashes match and no conflicts:
python /path/to/phase1-bundle/apply_phase1.py --target /home/amvt/Agent --apply
```

Default mode checks only. Existing files that differ from the source archive
are rejected rather than silently overwritten. If your production tree has
newer V16.3 or other edits, send the mismatch list for a rebased patch.
The installer backs up replaced files and records new paths for manual rollback.
Do not run the old patch-distribution RAG installer against this newer source.

## 2. Install and freeze dependencies

```bash
cd /home/amvt/Agent
python3.12 -m venv .venv-super
source .venv-super/bin/activate
python -m pip install -e '.[dev]'
# Required OS packages (only if not already installed):
# sudo apt install tesseract-ocr tesseract-ocr-tel tesseract-ocr-eng
# python -m playwright install chromium
mkdir -p -m 700 telemetry
python -m pip freeze > telemetry/requirements-phase1.lock.txt
python tools/capture_baseline.py --output telemetry/baseline-phase1.json
```

Optional: pass `--model article-extractor/models/heron.onnx` if that model
actually exists; its full bytes are hashed. Capture installed Ollama model
identity with the existing RAG `doctor` command before benchmarking. Use your
existing working environment if desired instead of creating a new venv.
GitHub Actions runs the offline suites; actual browser/Ollama/live-publisher
validation is local and requires authorized access and installed assets.

## 3. Run tests

```bash
python -m unittest discover -s tests -v
(cd article-extractor && python -m unittest discover -s newspaper-extraction/benchmarks -p 'test_*.py' -v)
python article-extractor/newspaper_search/news_rag.py --version
```

Use a new clean environment for the dependency test. Do not mark failures
as passes. Tests need the actual installed dependencies for full coverage;
some legacy tests also require saved PDF/mapping fixtures.

## 4. Measure baseline on your server

The same run ID can correlate multiple stages and worker processes. Choose a
different ID for each baseline trial and equivalent before/after inputs.
The directory must be owned by your account with no group/world permissions.

```bash
cd /home/amvt/Agent
export NEWSPAPER_TELEMETRY_DIR="$PWD/telemetry"
export NEWSPAPER_RUN_ID="phase1-$(date +%Y%m%d-%H%M%S)"
# Example: your normal authorized, non-interactive command and configured date.
python agent.py --non-interactive --date 2026-12-05
# Substitute the actual successful report path and existing model path:
# python article-extractor/extract.py --input-root "$PWD" --report /actual/report.json --model /actual/heron.onnx --workers 4 --model-threads 2
# python article-extractor/newspaper-extraction/extract_articles.py /actual/mapping.json
# Use the existing V16 command with its exact previous parameters:
# python tools/profile_command.py --stage reconstruction.v16 -- python article-extractor/newspaper-extraction/benchmarks/run_newspaper_reconstruction_v16.py --input /actual/input --output /actual/output
# For RAG use the already existing index and representative questions:
# python article-extractor/newspaper_search/news_rag.py --index /actual/index.sqlite3 ask "What is the news about the river project?" --mode answer
python tools/telemetry_summary.py "$NEWSPAPER_TELEMETRY_DIR/$NEWSPAPER_RUN_ID" > "$NEWSPAPER_TELEMETRY_DIR/$NEWSPAPER_RUN_ID-summary.json"
unset NEWSPAPER_TELEMETRY_DIR NEWSPAPER_RUN_ID
```

Use your actual issue date, authorized sources, report paths and inputs.
Do not rerun a live collection unnecessarily for profiling when saved PDFs
are sufficient. Do not pass `--write-db` unless intentional. An output path
for V16 must be new or match its existing lock exactly.

The summary reports inclusive stage durations: parent/child and parallel
times overlap, so totals cannot be added to calculate end-to-end wall time.
Process CPU is not exclusive per-thread CPU or total OCR/Ollama child CPU.
Peak RSS is one process's lifetime maximum, not system-wide RAM. Use
`/usr/bin/time -v`, system monitoring, and repeated warm/cold trials for
actual resource utilization. Telemetry writes add a small measurement overhead.
A successful function invocation may still return a business failure status;
inspect acquisition result counts and the original reports.

### Profiling data to capture

- Successful PDF/page counts and wall time for each stage.
- OCR retries, detector/recognition times, and memory/CPU behavior.
- RAG p50/p95, vector scan, model calls by endpoint, model load/prompt/generation times when returned.
- Same source hashes and independently reviewed accuracy references for all future comparisons.

## 5. Acceptance and rollback

Phase 1 implementation is ready for local/server validation, not a claim
that the live server has passed its exit gate. The offline patch audit found
14 new tests passing and the legacy suite having the same 118 passing
entries, five module import errors (RapidFuzz unavailable here), and two
fixture skips with telemetry off and on. No actual Heron/Ollama inference,
live publisher access or MySQL writes were performed.

Before Phase 2, install the dependencies, obtain the frozen baseline report,
run the full applicable tests and resolve failures. Backups allow you to
restore the original files if necessary; turning telemetry off needs only
unsetting its environment variables. No DB migration is required.
