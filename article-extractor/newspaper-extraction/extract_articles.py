#!/usr/bin/env python3
"""Review or import article chunks for one mapped newspaper issue."""

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[2])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from assemble import assemble
from mysql_store import connect, store_issue


def write_report(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            with stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@_telemetry_instrument("extraction.run")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path, help="Path to an existing mapping.json")
    parser.add_argument("--output", type=Path, help="JSON report path (default: extraction.json next to mapping)")
    parser.add_argument("--review", type=Path, help="Verified decisions for this exact mapping")
    parser.add_argument("--chunk-chars", type=int, default=1200, help="Target maximum Unicode characters per chunk")
    parser.add_argument("--printed-pages-match-pdf", action="store_true",
                        help="Allow exact-headline continuation links when printed pages match PDF indices")
    parser.add_argument("--write-db", action="store_true", help="Import the complete edition into MySQL")
    args = parser.parse_args()
    output = args.output or args.mapping.with_name("extraction.json")
    if output.resolve() in {path.resolve() for path in (args.mapping, args.review) if path}:
        parser.error("The output must be separate from the mapping and review inputs.")
    try:
        result = assemble(args.mapping, args.review, args.chunk_chars, args.printed_pages_match_pdf)
        issue, articles = result["issue"], result["articles"]
        result["summary"] = {
            "articles_ready": len(articles), "chunks": sum(len(article["chunks"]) for article in articles),
            "photos": sum(len(article["assets"]) for article in articles), "review_items": len(result["review"]),
        }
        stored_pages = {page for article in articles for chunk in article["chunks"]
                        if chunk["text"].strip() for page in chunk["pages"]}
        result["diagnostics"] = {
            "pages_with_text": sorted(stored_pages),
            "pages_without_text": sorted(set(range(1, issue["source_pages"] + 1)) - stored_pages),
            "review_by_reason": dict(Counter(item["reason"] for item in result["review"])),
        }
        write_report(output, result)
        print(f"{issue['edition']} | {issue['mapped_pages']}/{issue['source_pages']} pages")
        print(json.dumps(result["summary"]))
        print(f"Report: {output.resolve()}")
        if args.write_db:
            if not issue["complete"] or not articles:
                raise ValueError("MySQL import requires a complete mapping and at least one ready article.")
            with closing(connect()) as connection:
                try:
                    store_issue(connection, result)
                except Exception as exc:
                    raise RuntimeError(f"MySQL import failed: {exc}") from exc
            print("MySQL import committed.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Extraction error: {exc}\n")


if __name__ == "__main__":
    main()
