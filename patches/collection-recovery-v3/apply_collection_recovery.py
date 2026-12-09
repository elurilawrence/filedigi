#!/usr/bin/env python3
"""Apply a compact, exact-revision collection patch. Dry run by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile

HERE=Path(__file__).resolve().parent
def digest(data):return hashlib.sha256(data).hexdigest()
def path_under(root,name):
    p=PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(x in {".",".."} for x in p.parts):
        raise ValueError("Unsafe relative path")
    path=root
    for part in p.parts:
        path=path/part
        if path.is_symlink():raise ValueError("Symlink rejected: "+name)
    return path

def plan(root,manifest):
    operations=[];conflicts=[]
    for row in manifest["files"]:
        name=row["path"];p=path_under(root,name)
        if p.exists() and not p.is_file():
            conflicts.append("NOT A FILE: "+name);continue
        original=p.read_bytes() if p.is_file() else None
        h=digest(original) if original is not None else None
        if h==row["after_sha256"]:continue
        if h!=row["before_sha256"]:
            conflicts.append("LOCAL SOURCE DIFFERS: "+name);continue
        lines=original.decode("utf-8").splitlines(keepends=True) if original is not None else []
        for start,end,replacement in reversed(row["edits"]):
            if not 0<=start<=end<=len(lines):raise ValueError("Invalid patch offsets")
            lines[start:end]=replacement
        after="".join(lines).encode("utf-8")
        if digest(after)!=row["after_sha256"]:
            conflicts.append("PATCH HASH MISMATCH: "+name);continue
        operations.append((p,original,after,row["path"]))
    return operations,conflicts

def atomic(path,data,mode):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".collection-recovery-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(tmp,mode);os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",type=Path,required=True)
    ap.add_argument("--apply",action="store_true")
    args=ap.parse_args()
    root=args.target.resolve(strict=True)
    if not (root/"agent.py").is_file():ap.error("target must be the Agent project")
    manifest=json.loads((HERE/"changes.json").read_text(encoding="utf-8"))
    operations,conflicts=plan(root,manifest)
    if conflicts:
        print("STOP: no files were modified.")
        for c in conflicts:print(c)
        return 2
    print(f"Verified {len(manifest['files'])} package paths; {len(operations)} changes pending.")
    for p,old,new,name in operations:print(("REPLACE " if old is not None else "ADD     ")+name)
    if not args.apply:
        print("Dry-run only. Pass --apply after checking.")
        return 0
    if not operations:return 0
    lock=root/".phase1-apply.lock"
    try:fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.close(fd)
    except FileExistsError:print("Another patch installer is active.");return 2
    applied=[]
    try:
        operations,conflicts=plan(root,manifest)
        if conflicts:raise RuntimeError("Source changed during installation.")
        backup_root=path_under(root,"patches/collection-recovery-backups")
        backup_root.mkdir(parents=True,exist_ok=True)
        backup=Path(tempfile.mkdtemp(prefix="v3-",dir=backup_root))
        for p,old,new,name in operations:
            if old is not None:
                dst=path_under(backup,name)
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,dst)
                if dst.read_bytes()!=old:raise RuntimeError("Backup hash mismatch")
        try:
            for p,old,new,name in operations:
                if (p.read_bytes() if p.exists() else None)!=old:
                    raise RuntimeError("Source changed: "+name)
                mode=stat.S_IMODE(p.stat().st_mode) if p.exists() else 0o644
                atomic(p,new,mode)
                applied.append((p,old,new,mode))
                if p.read_bytes()!=new:raise RuntimeError("Post-install verification failed")
        except BaseException:
            for p,old,new,mode in reversed(applied):
                if p.is_file() and p.read_bytes()==new:
                    if old is None:p.unlink()
                    else:atomic(p,old,mode)
            raise
        print(f"Applied {len(applied)} files. Backup: {backup}")
        return 0
    finally:lock.unlink(missing_ok=True)

if __name__=="__main__":raise SystemExit(main())
