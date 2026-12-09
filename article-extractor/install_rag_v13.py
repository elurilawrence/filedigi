"""Guarded files-only installation; never accesses the real database/index."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PACKAGE=Path(__file__).resolve().parent

def digest(p:Path)->str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    a=p.parse_args()
    root=a.project.resolve(); dest=root/"newspaper_search"
    manifest=json.loads((PACKAGE/"manifest.json").read_text())
    items=manifest["files"]
    if not dest.is_dir() or dest.is_symlink():
        raise SystemExit(f"Existing newspaper_search directory not found or is a symlink: {dest}")
    # All checks are done before any changes to the existing project.
    diffs=[]
    for name,entry in items.items():
        if Path(name).name!=name:raise SystemExit("Unsafe patch filename")
        src=PACKAGE/"newspaper_search"/name
        if not src.is_file() or digest(src)!=entry["patch_sha256"]:
            raise SystemExit(f"Patch corrupt: {name}")
        target=dest/name
        expected=entry["base_sha256"]
        if target.is_symlink() or (expected is None and target.exists()) or (
            expected is not None and (not target.is_file() or digest(target)!=expected)
        ):
            diffs.append(name)
    if diffs:
        raise SystemExit("STOP: installed files differ from the known V1.2 baseline; nothing overwritten. Send these filenames to the developer: "+", ".join(diffs))
    with tempfile.TemporaryDirectory(prefix="rag-v13-stage-") as tmp:
        stage=Path(tmp)
        for f in dest.glob("*.py"):
            if f.is_file():shutil.copy2(f,stage/f.name)
        for name in items:shutil.copy2(PACKAGE/"newspaper_search"/name,stage/name)
        test=subprocess.run([sys.executable,"-m","unittest","discover","-s",str(stage),
                             "-p","test_*.py"],cwd=stage)
        if test.returncode:raise SystemExit("STOP: staged regression tests failed. No installed files changed.")
        ver=subprocess.check_output([sys.executable,str(stage/"news_rag.py"),"--version"],text=True).strip()
        if ver!=manifest["to_version"]:raise SystemExit("STOP: incorrect staged version")
        # Recheck base after tests to avoid overwriting concurrent source edits.
        for name,entry in items.items():
            f=dest/name; expected=entry["base_sha256"]
            if f.is_symlink() or (expected is None and f.exists()) or (expected is not None and (not f.is_file() or digest(f)!=expected)):
                raise SystemExit(f"STOP: {name} changed during staging; no installed files modified.")
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        backup=root/"backups"/f"newspaper-rag-v1.2-{stamp}"
        backup.mkdir(parents=True,exist_ok=False)
        for name,entry in items.items():
            if entry["base_sha256"] is not None:shutil.copy2(dest/name,backup/name)
        (backup/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        installed=[]
        def replace(src:Path,target:Path):
            fd,temp=tempfile.mkstemp(prefix=".rag-v13-",dir=dest)
            os.close(fd)
            try:
                shutil.copy2(src,temp);os.replace(temp,target)
            finally:
                if os.path.exists(temp):os.unlink(temp)
        try:
            for name in items:
                replace(stage/name,dest/name);installed.append(name)
            final=subprocess.check_output([sys.executable,str(dest/"news_rag.py"),"--version"],text=True).strip()
            if final!=manifest["to_version"]:raise RuntimeError("final version differs")
        except BaseException:
            for name in reversed(installed):
                if items[name]["base_sha256"] is None:(dest/name).unlink(missing_ok=True)
                else:replace(backup/name,dest/name)
            raise
    print("Installed rag-v1.3 successfully.")
    print("Backup:",backup)
    print("Existing database, index, embeddings and extraction files were not modified.")

if __name__=="__main__":main()
