"""Opt-in, content-free telemetry for newspaper processing.

The default is disabled. Never record arguments, request/response bodies,
URLs, text, exception messages, credentials, paths or stack traces.
"""
from __future__ import annotations

import contextlib
import functools
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
import uuid

try:
    import resource
except ImportError:  # non-POSIX
    resource = None

DIR_ENV = "NEWSPAPER_TELEMETRY_DIR"
RUN_ENV = "NEWSPAPER_RUN_ID"
SCHEMA = "newspaper-telemetry-v1"
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")
# Only explicitly permitted metadata keys; no user text or arbitrary dicts.
_TOKENS = {"publisher", "result", "phase", "endpoint", "exception_type"}
_NUMBERS = {"duration_ms", "process_cpu_ms", "peak_rss_bytes", "count",
            "page", "attempt", "total_ns", "load_ns", "prompt_eval_ns",
            "eval_ns", "prompt_tokens", "generated_tokens", "exit_code"}
_warned: set[int] = set()


def enabled() -> bool:
    return bool(os.environ.get(DIR_ENV))


def _warn() -> None:
    pid = os.getpid()
    if pid not in _warned:
        _warned.add(pid)
        try:
            print("Newspaper telemetry unavailable; processing continues. Check private telemetry directory and run ID.", file=sys.stderr)
        except OSError:
            pass


def _token(value):
    return value if isinstance(value, str) and _TOKEN.fullmatch(value) and value not in {".", ".."} else None


def run_id() -> str | None:
    """Initialize in a CLI parent before starting process workers."""
    if not enabled():
        return None
    value = os.environ.get(RUN_ENV)
    if value is None:
        value = os.environ.setdefault(RUN_ENV, uuid.uuid4().hex)
    if _token(value) is None:
        _warn()
        return None
    return value


def _private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise OSError("not a real directory")
    if os.name == "posix":
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("directory is not private")


def safe_fields(fields: dict) -> dict:
    result = {}
    for name, value in fields.items():
        if name in _TOKENS:
            if (value := _token(value)) is not None:
                result[name] = value
        elif name in _NUMBERS and type(value) in (int, float):
            if math.isfinite(value) and value >= 0:
                result[name] = value
    return result


def event(stage: str, status: str = "ok", **fields) -> None:
    """One bounded JSONL record; failures never change the caller's behavior."""
    if not enabled():
        return
    try:
        key = run_id()
        if key is None or _token(stage) is None or status not in {"ok", "error", "result", "attempt"}:
            return
        root = Path(os.environ[DIR_ENV]).expanduser()
        _private_directory(root)
        folder = root / key
        _private_directory(folder)
        record = {"schema": SCHEMA, "run_id": key, "pid": os.getpid(),
                  "unix_ns": time.time_ns(), "stage": stage, "status": status,
                  **safe_fields(fields)}
        payload = (json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(folder / f"events-{os.getpid()}.jsonl", flags, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and
                (info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1)):
                raise PermissionError("not a private regular file")
            # Single append syscall avoids shared-process thread record interleaving.
            if os.write(fd, payload) != len(payload):
                raise OSError("incomplete telemetry write")
        finally:
            os.close(fd)
    except Exception:
        _warn()


def exception(stage: str, exc: BaseException, **fields) -> None:
    event(stage, "error", exception_type=type(exc).__name__, **fields)


def _peak_rss() -> int | None:
    if resource is None:
        return None
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def span(stage: str, **fields):
    if not enabled():
        yield
        return
    run_id()
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    status = "ok"
    error = None
    try:
        yield
    except BaseException as exc:
        if not (isinstance(exc, SystemExit) and exc.code in (None, 0)):
            status, error = "error", type(exc).__name__
        raise
    finally:
        elapsed = (time.perf_counter_ns() - start) / 1e6
        process_cpu = (time.process_time_ns() - cpu) / 1e6
        event(stage, status, **fields, duration_ms=round(elapsed, 3),
              process_cpu_ms=round(process_cpu, 3), peak_rss_bytes=_peak_rss(),
              exception_type=error)


def instrument(stage: str):
    """Wrap ordinary functions (never generators); preserve signature via wraps."""
    def decorate(func):
        @functools.wraps(func)
        def wrapped(*args, **kwargs):
            if not enabled():
                return func(*args, **kwargs)
            with span(stage):
                return func(*args, **kwargs)
        return wrapped
    return decorate


def measure(stage: str, func, /, *args, **kwargs):
    if not enabled():
        return func(*args, **kwargs)
    with span(stage):
        return func(*args, **kwargs)


def model_response(stage: str, out: dict, *, phase: str | None = None) -> None:
    """Extract numerical Ollama timing only, not prompts, model text or reasoning."""
    if not enabled() or not isinstance(out, dict):
        return
    mapping = {"total_duration": "total_ns", "load_duration": "load_ns",
               "prompt_eval_duration": "prompt_eval_ns", "eval_duration": "eval_ns",
               "prompt_eval_count": "prompt_tokens", "eval_count": "generated_tokens"}
    event(stage, "result", phase=phase, **{dst: out.get(src) for src, dst in mapping.items()})
