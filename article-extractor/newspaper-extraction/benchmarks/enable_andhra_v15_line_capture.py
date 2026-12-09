"""Opt-in surgical patch: preserve body/caption TSV line coordinates on fresh V9 runs.
Does not replace the installed mapper. Unknown source versions fail closed.
"""
from __future__ import annotations
import argparse
import ast
from hashlib import sha256
from pathlib import Path
import os

PROJECT=Path(__file__).resolve().parents[2]
OLD='lines = [] if andhra_prabha and region["kind"] in HEADINGS else None'
NEW=('lines = [] if andhra_prabha and (region["kind"] in HEADINGS or '
     '(params.get("andhra_v15_line_capture") == 1 and region["kind"] in {"text", "list_item", "caption"})) else None')
ANCHOR='    settings = {"pdf_sha256": file_hash(path), "pipeline_version": VERSION, "parameters": params, "issue": metadata}'
PARAM=('    if v9 and os.environ.get("ARTICLE_ANDHRA_V15_LINE_CAPTURE") == "1":\n'
       '        params = {**params, "andhra_v15_line_capture": 1}\n')


def patched(text: str)->str:
    if NEW in text and PARAM in text:
        if text.count(NEW)!=1 or text.count(PARAM)!=1:raise ValueError("ambiguous installed V15 capture")
        return text
    if text.count(OLD)!=1 or text.count(ANCHOR)!=1 or NEW in text or PARAM in text:
        raise ValueError("installed mapping.py differs from the known V9 patch points; no changes made")
    result=text.replace(OLD,NEW,1).replace(ANCHOR,PARAM+ANCHOR,1)
    ast.parse(result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--apply",action="store_true")
    args=p.parse_args();path=PROJECT/"mapping.py";old=path.read_text(encoding="utf-8");new=patched(old)
    if new==old:
        print("V15 OCR line capture already installed (opt-in)");return
    if not args.apply:print("Compatible V9 mapper. Run with --apply to install capture hook.");return
    backup=path.with_name("mapping.py.before-v15-"+sha256(old.encode()).hexdigest()[:12])
    if backup.exists() and backup.read_text(encoding="utf-8")!=old:raise ValueError("backup differs")
    if not backup.exists():backup.write_text(old,encoding="utf-8")
    tmp=path.with_name("mapping.py.v15.tmp");tmp.write_text(new,encoding="utf-8")
    os.chmod(tmp,path.stat().st_mode & 0o777)
    if path.read_text(encoding="utf-8")!=old:raise ValueError("mapper changed while patching")
    tmp.replace(path)
    print("V15 OCR line capture installed. Previous mapper preserved:",backup)

if __name__=="__main__":main()
