#!/usr/bin/env python3
"""Local browser interface for the installed Project SUPER newspaper RAG."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import date
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sys
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/NotoSansTelugu-Regular.ttf": ("NotoSansTelugu-Regular.ttf", "font/ttf"),
    "/NotoSansTelugu-Bold.ttf": ("NotoSansTelugu-Bold.ttf", "font/ttf"),
}
PAGE_SIZE = 6


class ClientError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def select_value(data, key, choices, default):
    value = data.get(key, default)
    if not isinstance(value, str) or value not in choices:
        raise ClientError(f"Invalid {key}.")
    return value


def optional_text(data, key, limit=255):
    value = data.get(key, "")
    if not isinstance(value, str) or len(value) > limit:
        raise ClientError(f"Invalid {key}.")
    return value.strip() or None


def date_filter(data, key):
    value = optional_text(data, key, 10)
    if value:
        try:
            if date.fromisoformat(value).isoformat() != value:
                raise ValueError()
        except ValueError:
            raise ClientError("Choose a valid publication date.") from None
    return value


def evidence_view(e):
    return {k: e.get(k) for k in ("headline", "publisher", "edition", "issue_date", "pages",
                                  "quote", "source_url", "evidence_status", "chunk_id")}


class Archive:
    def __init__(self, args):
        sys.path.insert(0, str(args.agent / "article-extractor" / "newspaper_search"))
        from rag_core import ANSWER_MODEL, LocalOllama, Filters, index_connect, get_snapshot, RAG_VERSION, MAX_QUESTION_CHARS
        from rag_adaptive import ask_adaptive, page_result, MODES, SIZES
        from rag_display import _plain_claims, WORDS

        self.index = args.index or args.agent / "article-extractor" / "var" / "newspaper-rag" / "index.sqlite3"
        self.model = args.model or ANSWER_MODEL
        self.port = args.ollama_port
        self.timeout = args.timeout
        self.ollama = LocalOllama
        self.filters = Filters
        self.connect = index_connect
        self.snapshot = get_snapshot
        self.ask = ask_adaptive
        self.page_result = page_result
        self.plain_claims = _plain_claims
        self.words = WORDS
        self.version = RAG_VERSION
        self.max_question = MAX_QUESTION_CHARS
        self.modes = MODES
        self.sizes = SIZES
        self.busy = Lock()
        self.results = OrderedDict()

    def metadata(self):
        with self.connect(self.index) as c:
            c.execute("BEGIN")
            snapshot = self.snapshot(c)
            issues = [dict(row) for row in c.execute("""
                SELECT publisher, edition, kind, MIN(issue_date) AS earliest,
                       MAX(issue_date) AS latest
                FROM rag_docs GROUP BY publisher, edition, kind
                ORDER BY publisher, edition, kind
            """)]
        return {"version": self.version, "model": self.model,
                "articles": snapshot["articles"], "chunks": snapshot["chunks"],
                "issues": snapshot["issues"], "synced_at": snapshot["synced_at"],
                "catalog": issues, "earliest": min((r["earliest"] for r in issues), default=None),
                "latest": max((r["latest"] for r in issues), default=None)}

    def get_filters(self, data):
        start, end = date_filter(data, "from_date"), date_filter(data, "to_date")
        if start and end and start > end:
            raise ClientError("Start date must be before or equal to end date.")
        kind = select_value(data, "kind", ("", "main", "district"), "") or None
        return self.filters(start, end, optional_text(data, "publisher"),
                            optional_text(data, "edition"), kind)

    def claims(self, result):
        return [{"text": text, "evidence": [evidence_view(e) for e in citations]}
                for text, citations in self.plain_claims(result, result.get("response_language", "en"))]

    def present(self, result, token=None):
        lang = result.get("response_language", "en")
        labels = self.words.get(lang, self.words["en"])
        coverage = result.get("archive_coverage", {})
        common = {"status": result.get("status"), "language": lang,
                  "scope": result.get("scope") or result.get("retrieval_scope"),
                  "coverage": coverage, "model": self.model,
                  "elapsed": 0, "token": token}
        if result.get("response_type") == "archive_search" and "pagination" in result:
            cards = []
            for article in result.get("articles", []):
                cards.append({k: article.get(k) for k in
                              ("number", "headline", "publisher", "edition", "issue_date",
                               "pages", "source_url", "relation", "summary_status", "original_excerpt")})
                cards[-1]["claims"] = self.claims({**article, "response_language": lang})
                cards[-1]["chunks"] = [{"text": c["text"], "subheading": c.get("subheading"),
                                      "pages": c.get("pages"), "chunk_id": c.get("chunk_id")}
                                     for c in article.get("chunks", [])]
            return {**common, "type": "archive", "articles": cards, "pagination": result["pagination"],
                    "counts": result.get("counts", []) if result.get("query_plan", {}).get("intent") == "analytics" else [],
                    "counts_by": result.get("counts_by"), "detail": result.get("response_size"),
                    "note": result.get("coverage_note"), "message": (labels["unclear"] if result.get("status") == "classification_incomplete"
                                else labels["empty"]) if not cards else "",
                    "unresolved": result.get("coverage", {}).get("articles_with_unresolved_segments", 0)}
        claims = self.claims(result) if result.get("status") == "answered" else []
        if result.get("status") == "clarification_required":
            message = labels["clarify"]
        elif not claims:
            message = labels["location"] if result.get("location_unconfirmed") else labels["unclear"]
        else:
            message = ""
        note = labels["location"] if claims and result.get("location_unconfirmed") else (
            labels["partial"] if claims and result.get("partial_answer") else "")
        return {**common, "type": "answer", "claims": claims, "message": message, "note": note}

    def purge(self):
        expired = [key for key, entry in self.results.items() if monotonic() - entry["used"] > 3600]
        for key in expired:
            self.results.pop(key)
        while len(self.results) >= 12:
            self.results.popitem(last=False)

    def answer(self, data):
        question = optional_text(data, "question", self.max_question)
        if not question:
            raise ClientError("Enter a question.")
        filt = self.get_filters(data)
        language = select_value(data, "language", ("auto", "en", "te", "roman-te"), "auto")
        mode = select_value(data, "mode", self.modes, "auto")
        size = select_value(data, "size", self.sizes, "auto")
        ollama = self.ollama(self.port, self.timeout)
        result = self.ask(self.index, question, ollama, filt, self.model, language, mode=mode, size=size)
        if result.get("response_type") == "archive_search" and result.get("status") != "clarification_required":
            token = secrets.token_urlsafe(24)
            entry = {"result": result, "cache": {}, "used": monotonic()}
            output = self.render_page(entry, token, 1, result["response_size"])
            self.purge()
            self.results[token] = entry
            return output
        return self.present(result)

    def render_page(self, entry, token, page, size):
        result = self.page_result(entry["result"], page, PAGE_SIZE,
                                  self.ollama(self.port, self.timeout), self.model,
                                  size, False, entry["cache"])
        # Keep only recently visited summary pages in memory.
        while len(entry["cache"]) > 24:
            del entry["cache"][next(iter(entry["cache"]))]
        return self.present(result, token)

    def page(self, data):
        token = optional_text(data, "token", 100)
        # Check expiry before retrieving the entry, without evicting active entries.
        entry = self.results.get(token)
        if not entry or monotonic() - entry["used"] > 3600:
            raise ClientError("This result has expired. Ask the question again.", 410)
        number = data.get("page")
        if type(number) is not int or not 1 <= number <= max(1, (len(entry["result"]["articles"]) + PAGE_SIZE - 1) // PAGE_SIZE):
            raise ClientError("Page number out of range.")
        size = select_value(data, "size", self.sizes[1:], entry["result"]["response_size"])
        output = self.render_page(entry, token, number, size)
        entry["used"] = monotonic()
        self.results.move_to_end(token)
        return output


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, archive, **kwargs):
        self.archive = archive
        super().__init__(*args, **kwargs)

    def log_message(self, fmt, *args):
        # Never log request bodies, questions or citations.
        print(f"{self.command} {urlsplit(self.path).path} — {args[1] if len(args) > 1 else ''}", file=sys.stderr)

    def respond(self, code, content, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, code, payload):
        self.respond(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                     "application/json; charset=utf-8")

    def allowed_host(self):
        # Keep the local UI accessible through an SSH tunnel. Reject DNS rebinding.
        host = self.headers.get("Host", "")
        try:
            parsed = urlsplit("//" + host)
            return parsed.hostname in ("localhost", "127.0.0.1", "::1") and not parsed.username and not parsed.password
        except ValueError:
            return False

    def do_GET(self):
        if not self.allowed_host():
            self.json(403, {"error": "Open the UI through localhost or an SSH tunnel."})
            return
        path = urlsplit(self.path).path
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            self.respond(200, (HERE / "static" / filename).read_bytes(), content_type)
        elif path == "/api/archive":
            try:
                self.json(200, self.archive.metadata())
            except (ValueError, OSError, RuntimeError) as exc:
                self.json(503, {"error": str(exc)})
            except Exception as exc:
                print(type(exc).__name__, file=sys.stderr)
                self.json(503, {"error": "Cannot read the current archive index. Check the server terminal."})
        else:
            self.json(404, {"error": "Page not found."})

    def do_POST(self):
        if not self.allowed_host():
            self.json(403, {"error": "Invalid host."})
            return
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.json(403, {"error": "Cross-site requests are disabled."})
            return
        path = urlsplit(self.path).path
        if path not in ("/api/ask", "/api/page"):
            self.json(404, {"error": "Page not found."})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ClientError("Send JSON.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ClientError("Invalid request size.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ClientError("Expected a JSON object.")
        except (ValueError, ClientError) as exc:
            self.json(400, {"error": str(exc)})
            return
        if not self.archive.busy.acquire(blocking=False):
            self.json(429, {"error": "Another question is being processed. Try again shortly."})
            return
        start = monotonic()
        try:
            output = self.archive.answer(data) if path == "/api/ask" else self.archive.page(data)
            output["elapsed"] = round(monotonic() - start, 2)
            self.json(200, output)
        except ClientError as exc:
            self.json(exc.status, {"error": str(exc)})
        except Exception as exc:
            print(f"Query failed: {type(exc).__name__}: {str(exc)[:180]}", file=sys.stderr)
            self.json(503, {"error": "The archive engine could not complete this request. Check the terminal and Ollama, then retry."})
        finally:
            self.archive.busy.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=Path, default=HERE.parent)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ollama-port", type=int, default=11434)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid UI port.")
    archive = Archive(args)
    handler = partial(Handler, archive=archive)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Project SUPER | http://127.0.0.1:{args.port}", flush=True)
        print(f"Archive: {archive.index} | Model: {archive.model}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
