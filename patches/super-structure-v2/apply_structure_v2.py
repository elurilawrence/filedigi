#!/usr/bin/env python3
"""Dry-run by default; hash-checked additive/replace-only structure extraction installer."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe_path(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or not rel.parts or any(p in {"..", "."} for p in rel.parts):
        raise ValueError("unsafe relative path")
    dst=root
    for part in rel.parts:
        dst=dst/part
        if dst.is_symlink():
            raise ValueError("symlink path rejected: " + name)
    return dst


def atomic_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=".super-structure-",dir=dst.parent)
    os.close(fd)
    tmp=Path(name)
    try:
        shutil.copy2(src,tmp)
        os.replace(tmp,dst)
    finally:
        tmp.unlink(missing_ok=True)


def plan(root, manifest):
    operations=[]
    conflicts=[]
    for row in manifest["files"]:
        name=row["path"]
        src=safe_path(HERE/"files",name)
        dst=safe_path(root,name)
        if not src.is_file() or digest(src)!=row["after_sha256"]:
            conflicts.append("PACKAGE INTEGRITY FAILURE: "+name);continue
        if dst.exists() and not dst.is_file():
            conflicts.append("NOT A FILE: "+name);continue
        current=digest(dst) if dst.is_file() else None
        if current==row["after_sha256"]:
            continue
        if current!=row["before_sha256"]:
            conflicts.append("LOCAL SOURCE DIFFERS: "+name);continue
        operations.append((row,src,dst))
    return operations,conflicts


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",required=True,type=Path)
    ap.add_argument("--apply",action="store_true",help="Apply only when all checks pass")
    args=ap.parse_args()
    root=args.target.resolve(strict=True)
    if not root.is_dir() or not (root/"agent.py").is_file():
        ap.error("target must be the project directory containing agent.py")
    if root==HERE or HERE in root.parents:
        ap.error("target cannot be inside the patch bundle")
    manifest=json.loads((HERE/"STRUCTURE_V2_MANIFEST.json").read_text())
    operations,conflicts=plan(root,manifest)
    if conflicts:
        print("STOP — no project files modified. Resolve these conflicts first:")
        for conflict in conflicts:print("  "+conflict)
        return 2
    print(f"Verified {len(manifest['files'])} package paths; {len(operations)} changes pending.")
    for row,_,_ in operations: print(("ADD     " if row["before_sha256"] is None else "REPLACE ")+row["path"])
    if not args.apply:
        print("Dry-run only. Use --apply after checking the list.")
        return 0
    if not operations:
        print("Already applied.");return 0
    lock=root/".phase1-apply.lock"
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    except FileExistsError:
        print("Another structure extraction install is active; stop.");return 2
    try:
        operations,conflicts=plan(root,manifest)
        if conflicts:
            print("STOP — source changed during preflight.");return 2
        backup=Path(tempfile.mkdtemp(prefix=".structure-v2-backup-",dir=root))
        applied=[]
        try:
            for row,_,dst in operations:
                if row["before_sha256"] is not None:
                    dest=safe_path(backup,row["path"])
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(dst,dest)
                    if digest(dest)!=row["before_sha256"]:raise RuntimeError("backup verification failed")
            (backup/"rollback.json").write_text(json.dumps([r for r,_,_ in operations],indent=2)+"\n")
            for row,src,dst in operations:
                current=digest(dst) if dst.is_file() else None
                if current!=row["before_sha256"]:
                    raise RuntimeError("target changed during apply")
                atomic_copy(src,dst)
                applied.append((row,dst))
                if digest(dst)!=row["after_sha256"]:raise RuntimeError("installed hash differs")
        except BaseException:
            print("Apply interrupted; restoring files that still match the patch.")
            for row,dst in reversed(applied):
                if not dst.is_file() or digest(dst)!=row["after_sha256"]:
                    print("MANUAL REVIEW REQUIRED: "+row["path"]);continue
                if row["before_sha256"] is None:dst.unlink()
                else:atomic_copy(safe_path(backup,row["path"]),dst)
            print("Backup retained: "+str(backup))
            raise
        print(f"Applied {len(applied)} files. Backup: {backup}")
        print("Run the extraction tests and follow README.md for the edition comparison.")
        return 0
    finally:lock.unlink(missing_ok=True)

if __name__=="__main__":
    raise SystemExit(main())
