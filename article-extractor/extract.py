"""Run the article-mapping pilot on PDFs or completed Agent 1 reports."""

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[1])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import zip_longest
import json
from pathlib import Path
import shutil
import subprocess
import sys

from mapping import (
    MODEL_SHA256, cached_issue, file_hash, finish_issue, initialize,
    page_is_complete, prepare_issue, read_json, run_page,
)

SAVED = {"downloaded", "captured", "already_saved"}


def parse_report(path, root):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    for entry in report["editions"]:
        if entry["status"] not in SAVED or not entry.get("file"):
            continue
        recorded = Path(entry["file"].replace("\\", "/"))
        if recorded.is_absolute():
            pdf = recorded
        else:
            pdf = root / recorded
        if not pdf.is_file():
            # Permits transferring an entire date directory between machines.
            marker = report.get("issue_date_ist")
            tail = recorded.parts
            if marker and marker in tail:
                pdf = path.parent.joinpath(*tail[tail.index(marker) + 1:])
        if not pdf.is_file():
            raise FileNotFoundError(f"Report {path.name} lists a PDF that could not be found: {recorded}")
        metadata = {key: entry.get(key) for key in ("publisher", "edition", "kind", "source")}
        metadata["issue_date"] = report.get("issue_date_ist")
        yield pdf.resolve(), metadata


@_telemetry_instrument("mapping.publish")
def publish_issue(plan, pages):
    try:
        summary = finish_issue(plan, pages)
    except OSError as error:
        _telemetry_exception("pipeline.handled_exception", error)
        print(f"Failed to write {plan.target}: {error}", file=sys.stderr, flush=True)
        return 1
    print(f"mapped {plan.path.name}\n  {plan.target}\n  {json.dumps(summary)}", flush=True)
    return int(bool(summary["empty_layout_pages"]))


@_telemetry_instrument("mapping.batch")
def map_issues(jobs, output, params, model, workers, model_threads):
    plans = {}
    results = {}
    published = set()
    failures = 0
    for path, metadata in jobs.items():
        try:
            plan = prepare_issue(path, metadata, output, params)
            cached = cached_issue(plan)
            if cached is not None:
                print(f"cached {path.name}\n  {plan.target}\n  {json.dumps(cached)}", flush=True)
                failures += int(bool(cached["empty_layout_pages"]))
                continue
            completed = {}
            for number in plan.numbers:
                page = read_json(plan.checkpoint(number))
                if page_is_complete(plan, page, number):
                    completed[number] = page
            plans[path] = plan
            results[path] = completed
            print(f"{path.name}: {len(completed)}/{len(plan.numbers)} pages ready", flush=True)
            if len(completed) == len(plan.numbers):
                failures += publish_issue(plan, completed)
                published.add(path)
        except (OSError, ValueError, RuntimeError) as error:
            _telemetry_exception("pipeline.handled_exception", error)
            print(f"Failed {path.name}: {error}", file=sys.stderr, flush=True)
            failures += 1

    # Interleave pending pages from all PDFs. Every slot runs a page, so one
    # long edition can keep using the pool after other editions finish.
    pending_by_issue = [
        [(path, number) for number in plan.numbers if number not in results[path]]
        for path, plan in plans.items()
    ]
    remaining = sum(map(len, pending_by_issue))
    if remaining:
        tasks = (task for group in zip_longest(*pending_by_issue) for task in group if task is not None)
        count = min(workers, remaining)
        with ProcessPoolExecutor(max_workers=count, initializer=initialize, initargs=(model, model_threads)) as pool:
            active = {}

            def queue_page(task):
                path, number = task
                active[pool.submit(run_page, plans[path], number)] = task

            for _ in range(count):
                queue_page(next(tasks))
            try:
                while active:
                    finished, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in finished:
                        path, number = active.pop(future)
                        plan = plans[path]
                        try:
                            future.result()
                            page = read_json(plan.checkpoint(number))
                            if not page_is_complete(plan, page, number):
                                raise RuntimeError("Missing or incomplete page checkpoint.")
                            results[path][number] = page
                            print(f"{path.name}: {len(results[path])}/{len(plan.numbers)} pages ready "
                                  f"(finished page {number})", flush=True)
                        except Exception as error:
                            _telemetry_exception("pipeline.handled_exception", error)
                            _telemetry_exception("mapping.page_failure", error, page=number)
                            print(f"Failed {path.name} page {number}: {error}", file=sys.stderr, flush=True)
                        if len(results[path]) == len(plan.numbers):
                            failures += publish_issue(plan, results[path])
                            published.add(path)
                        following = next(tasks, None)
                        if following is not None:
                            queue_page(following)
            except KeyboardInterrupt as _phase1_error:
                _telemetry_exception("pipeline.handled_exception", _phase1_error)
                for future in active:
                    future.cancel()
                print("Stopping. Completed page checkpoints will be reused on the next run.", file=sys.stderr, flush=True)
                return 130

    for path, plan in plans.items():
        if path in published:
            continue
        missing = [number for number in plan.numbers if number not in results[path]]
        print(f"Incomplete {path.name}: pages still needed {', '.join(map(str, missing))}. "
              "Run the same command to resume.", file=sys.stderr, flush=True)
        failures += 1
    return int(bool(failures))


@_telemetry_instrument("mapping.run")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="*", type=Path)
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--input-root", type=Path, default=Path.cwd(),
                        help="Base directory for relative paths in Agent 1 reports")
    parser.add_argument("--layout-mode", choices=("legacy", "structure"), default="legacy",
                        help="Choose the original mapper or use page structure across all sources.")
    parser.add_argument("--model", type=Path, default=Path("models/heron.onnx"))
    parser.add_argument("--output", type=Path, default=Path("mapped"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4,
                        help="Maximum concurrent page workers across all PDFs")
    parser.add_argument("--model-threads", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--retry-page", dest="retry_pages", type=int, action="append", default=[],
                        help="Run a second, tiled layout pass on this PDF page (repeatable)")
    parser.add_argument("--layout-tiling", choices=("legacy", "adaptive", "off"), default="legacy",
                        help="Opt-in adaptive multiscale tiling; legacy retains existing behavior")
    parser.add_argument("--tile-size", type=int, default=1280,
                        help="Original-pixel crop size for adaptive layout detection")
    parser.add_argument("--tile-overlap", type=float, default=0.20,
                        help="Fractional overlap of adaptive tiles, 0.0 to 0.4")
    parser.add_argument("--max-tiles", type=int, default=36,
                        help="Maximum tile inferences per page in adaptive mode")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--languages", default="tel+eng")
    parser.add_argument("--overlays", action="store_true", help="Write review previews with detected region boxes")
    args = parser.parse_args()
    if not args.pdfs and not args.report:
        parser.error("Supply PDFs or one or more --report paths.")
    if args.start_page < 1 or (args.max_pages is not None and args.max_pages < 1) or any(
            page < 1 for page in args.retry_pages):
        parser.error("Page options must be positive.")
    if not (120 <= args.dpi <= 350 and 0.1 <= args.threshold <= 0.95):
        parser.error("DPI must be 120–350 and threshold must be 0.1–0.95.")
    if not (640 <= args.tile_size <= 3200 and 0 <= args.tile_overlap <= 0.40
            and 1 <= args.max_tiles <= 128):
        parser.error("Adaptive tiling requires --tile-size 640..3200, --tile-overlap 0..0.4, --max-tiles 1..128.")
    if not args.model.is_file() or file_hash(args.model) != MODEL_SHA256:
        parser.error(f"Download the official Heron ONNX file to {args.model}. See README.md.")
    if not shutil.which("tesseract"):
        parser.error("Tesseract is required. Install tesseract-ocr and tesseract-ocr-tel.")
    languages = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=False)
    missing = set(args.languages.split("+")) - set(languages.stdout.splitlines()[1:])
    if languages.returncode or missing:
        parser.error(f"Tesseract language packs missing or unavailable: {', '.join(sorted(missing))}.")

    jobs = {path.resolve(): {} for path in args.pdfs}
    try:
        for report in args.report:
            jobs.update(parse_report(report.resolve(), args.input_root))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not jobs or any(not path.is_file() or path.suffix.casefold() != ".pdf" for path in jobs):
        parser.error("No usable PDF inputs. Check file paths and Agent 1 report status.")

    params = {key: getattr(args, key) for key in ("start_page", "max_pages", "dpi", "threshold", "languages", "overlays")}
    if args.layout_mode == "structure":
        params["layout_mode"] = "structure"
    if args.layout_tiling != "legacy":
        params.update(layout_tiling=args.layout_tiling)
    if args.layout_tiling == "adaptive":
        params.update(tile_size=args.tile_size, tile_overlap=args.tile_overlap, max_tiles=args.max_tiles)
    params["model_sha256"] = MODEL_SHA256
    params["retry_pages"] = sorted(set(args.retry_pages))
    return map_issues(jobs, args.output.resolve(), params,
                      args.model.resolve(), args.workers, args.model_threads)


if __name__ == "__main__":
    raise SystemExit(main())
