#!/usr/bin/env python3
"""Profile an unchanged legacy or hash-locked CLI without changing its source."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newspaper_observability import span, event


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args=parser.parse_args()
    cmd=args.command[1:] if args.command and args.command[0]=="--" else args.command
    if not cmd:parser.error("provide a command after --")
    with span(args.stage):
        rc=subprocess.run(cmd,check=False).returncode
    event(args.stage+".exit","result",result="completed" if rc==0 else "failed",exit_code=rc if rc>=0 else 128-rc)
    return rc if rc>=0 else 128-rc

if __name__=="__main__":
    raise SystemExit(main())
