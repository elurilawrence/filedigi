#!/usr/bin/env python3
"""Capture reproducible source/dependency fingerprints without live network calls."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("pypdf", "playwright", "Pillow", "PyMuPDF", "numpy", "onnxruntime",
            "pypdfium2", "PyMySQL", "rapidfuzz", "fontTools", "mysql-connector-python")
SKIP = {".git", ".venv", "venv", "__pycache__", "downloads", "mapped", "models",
        "var", "logs", "telemetry", "profiles", "browser-profiles", "build", "dist"}
SUFFIXES = {".py", ".toml", ".sh", ".sql"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(root):
    for current, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith(".") and not d.endswith(".egg-info"))
        for name in sorted(names):
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix in SUFFIXES or path.name == "requirements.txt":
                yield path


def command(argv, cwd):
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=10, check=False)
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def capture(root, models=()):
    packages = {}
    for pkg in PACKAGES:
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = None
    commit = command(["git", "rev-parse", "HEAD"], root).strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}",commit):
        commit = None
    tesseract = command(["tesseract", "--version"], root).splitlines()
    languages = command(["tesseract", "--list-langs"], root).splitlines()[1:]
    languages = sorted(x.strip() for x in languages if re.fullmatch(r"[A-Za-z0-9_+-]+", x.strip()))
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if memory <= 0: memory = None
    except (OSError, ValueError, AttributeError):
        memory = None
    return {"schema":"newspaper-baseline-v1", "captured_at_utc":datetime.now(timezone.utc).isoformat(),
            "git_commit":commit,"python":platform.python_version(),"os":platform.system(),
            "machine":platform.machine(),"logical_cpus":os.cpu_count(),"physical_memory_bytes":memory,
            "packages":packages,"tesseract_version":tesseract[0] if tesseract else None,
            "tesseract_languages":languages,
            "source_sha256":{str(p.relative_to(root)):digest(p) for p in files(root)},
            "model_files":[{"name":p.name,"bytes":p.stat().st_size,"sha256":digest(p)} for p in models]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", action="append", type=Path, default=[])
    args = parser.parse_args()
    data = capture(ROOT, args.model)
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        tmp=Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        # Do not overwrite a previously frozen baseline accidentally.
        os.link(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print("Baseline written.")

if __name__=="__main__":
    main()
