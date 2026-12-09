#!/usr/bin/env python3
"""Restore the collector snapshot from before the 20-publisher expansion.

Only known code revisions are changed, all originals are retained under
Agent/patches/collection-restore-backups. Never touch PDFs, profiles, OCR or DB.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import stat
import sys
import tempfile

HERE=Path(__file__).resolve().parent
def digest(data):return None if data is None else hashlib.sha256(data).hexdigest()
def under(root,name):
    parts=PurePosixPath(name)
    if parts.is_absolute() or not parts.parts or any(p in (".","..") for p in parts.parts):
        raise ValueError("Unsafe relative path")
    p=root
    for part in parts.parts:
        p=p/part
        if p.is_symlink():raise ValueError("Symlink rejected: "+name)
    return p

def read(path):
    if not path.exists():return None
    if not path.is_file():raise ValueError("Not a file: "+str(path))
    return path.read_bytes()

def atomic(path,data,mode=0o644):
    if data is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".collector-restore-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(tmp,mode);os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)

def plan(root,manifest):
    out=[]
    for row in manifest["files"]:
        name=row["path"];path=under(root,name)
        before=read(path)
        wanted=None if row["stable_sha256"] is None else read(under(HERE/"files",name))
        if digest(wanted)!=row["stable_sha256"]:raise ValueError("Package integrity failure: "+name)
        if before==wanted:continue
        if digest(before) not in row["accepted_current_sha256"]:
            raise ValueError("LOCAL SOURCE DIFFERS: "+name+" (no files modified)")
        mode=stat.S_IMODE(path.stat().st_mode) if before is not None else 0o644
        out.append((name,path,before,wanted,mode))
    return out

def undo_plan(root,manifest,backup):
    permitted={r["path"]:r for r in manifest["files"]}
    data=json.loads(read(under(backup,"backup_manifest.json")))
    out=[]
    for row in data["files"]:
        name=row["path"]
        if name not in permitted:raise ValueError("Unexpected backup path")
        p=under(root,name);current=read(p)
        stable=permitted[name]["stable_sha256"]
        original=read(under(backup/"files",name))
        if digest(original)!=row["sha256"] or row["sha256"] not in permitted[name]["accepted_current_sha256"]:
            raise ValueError("Backup hash mismatch: "+name)
        if current==original:continue
        if digest(current)!=stable:raise ValueError("LOCAL SOURCE DIFFERS: "+name)
        out.append((name,p,current,original,row["mode"]))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",type=Path,required=True)
    ap.add_argument("--apply",action="store_true")
    ap.add_argument("--undo",type=Path,help="Restore experimental code from an exact rollback backup")
    a=ap.parse_args()
    root=a.target.resolve(strict=True)
    if not (root/"agent.py").is_file() or not (root/"article-extractor").is_dir():
        ap.error("target must be the Agent project root")
    manifest=json.loads((HERE/"restore_manifest.json").read_text())
    backup_root=under(root,"patches/collection-restore-backups")
    if a.undo:
        backup=a.undo.resolve(strict=True)
        if backup.parent!=backup_root.resolve():ap.error("undo backup must be inside Agent/patches/collection-restore-backups")
    def current_plan():
        return undo_plan(root,manifest,backup) if a.undo else plan(root,manifest)
    try:ops=current_plan()
    except Exception as exc:
        print("STOP:",exc);return 2
    print(("UNDO" if a.undo else "RESTORE PRE-20 COLLECTOR"),len(ops),"changes pending.")
    for name,path,before,after,mode in ops:print(("ARCHIVE " if after is None else "RESTORE ")+name)
    if not a.apply:
        print("Dry run only. Pass --apply after reviewing.");return 0
    if not ops:return 0
    lock=under(root,".phase1-apply.lock")
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    except FileExistsError:
        print("Another installer is active.");return 2
    applied=[]
    try:
        ops=current_plan()
        backup_root.mkdir(parents=True,exist_ok=True)
        saved=Path(tempfile.mkdtemp(prefix="before-undo-" if a.undo else "before-restore-",dir=backup_root))
        records=[]
        for name,path,before,after,mode in ops:
            if before is not None:
                dst=under(saved/"files",name)
                atomic(dst,before,mode)
                if read(dst)!=before:raise RuntimeError("Backup verification failed")
            records.append({"path":name,"sha256":digest(before),"mode":mode})
        atomic(saved/"backup_manifest.json",json.dumps({"files":records},indent=2).encode(),0o600)
        try:
            for name,path,before,after,mode in ops:
                if read(path)!=before:raise RuntimeError("Source changed during restore")
                atomic(path,after,mode)
                applied.append((name,path,before,after,mode))
                if read(path)!=after:raise RuntimeError("Restore verification failed")
        except BaseException:
            for name,path,before,after,mode in reversed(applied):
                if read(path)==after:atomic(path,before,mode)
            raise
        print("Applied",len(ops),"changes. Backup:",saved)
        print("Existing PDFs, session profiles, OCR, extraction, MySQL and RAG unchanged.")
        return 0
    except Exception as exc:
        print("STOP:",exc);return 2
    finally:lock.unlink(missing_ok=True)
if __name__=="__main__":sys.exit(main())
