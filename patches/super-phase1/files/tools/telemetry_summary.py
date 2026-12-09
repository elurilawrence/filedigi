#!/usr/bin/env python3
"""Summarize one private telemetry run; overlapping stage times are inclusive."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def percentile(values, pct):
    if not values:
        return None
    values = sorted(values)
    return round(values[max(0, math.ceil(len(values) * pct) - 1)], 3)


def summarize(folder):
    groups = defaultdict(list)
    cpu_samples = defaultdict(list)
    counts = Counter()
    outcomes = Counter()
    endpoints = Counter()
    model = defaultdict(list)
    errors = Counter()
    peak = 0
    bad = 0
    files = 0
    for path in sorted(Path(folder).glob("events-*.jsonl")):
        if path.is_symlink() or not path.is_file():
            continue
        files += 1
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    stage = item["stage"]
                    if item["schema"] != "newspaper-telemetry-v1" or not isinstance(stage,str) or not TOKEN.fullmatch(stage):
                        raise ValueError("bad event")
                    status = item["status"]
                    if status not in {"ok", "error", "attempt", "result"}:
                        raise ValueError("bad status")
                except (ValueError, KeyError, TypeError):
                    bad += 1
                    continue
                publisher = item.get("publisher")
                key = stage + ("/" + publisher if isinstance(publisher, str) and TOKEN.fullmatch(publisher) else "")
                phase = item.get("phase")
                if isinstance(phase,str) and TOKEN.fullmatch(phase):
                    key += "/" + phase
                counts[(key, status)] += 1
                value = item.get("duration_ms")
                if number(value):
                    groups[key].append(value)
                cpu = item.get("process_cpu_ms")
                if number(cpu):
                    cpu_samples[key].append(cpu)
                result = item.get("result")
                if isinstance(result, str) and TOKEN.fullmatch(result):
                    outcomes[(key,result)] += item.get("count",1) if number(item.get("count")) else 1
                endpoint = item.get("endpoint")
                if isinstance(endpoint,str) and TOKEN.fullmatch(endpoint):
                    endpoints[endpoint] += 1
                typ = item.get("exception_type")
                if isinstance(typ,str) and TOKEN.fullmatch(typ):
                    errors[(key,typ)] += 1
                if number(item.get("peak_rss_bytes")):
                    peak=max(peak,item["peak_rss_bytes"])
                for field in ("total_ns","load_ns","prompt_eval_ns","eval_ns","prompt_tokens","generated_tokens"):
                    if number(item.get(field)):
                        model[(key,field)].append(item[field])
    if not files:
        raise ValueError("No telemetry event files in supplied directory.")
    stages = []
    for key in sorted({k for k,_ in counts}):
        samples = groups.get(key,[])
        stages.append({"stage": key,"events":sum(v for (k,_),v in counts.items() if k==key),
                       "timed_samples":len(samples),"errors":counts[(key,"error")],
                       "inclusive_total_ms":round(sum(samples),3),
                       "p50_ms":percentile(samples,.5),"p95_ms":percentile(samples,.95),
                       "inclusive_process_cpu_ms":round(sum(cpu_samples[key]),3)})
    return {"schema":"newspaper-telemetry-summary-v1","files":files,"invalid_lines":bad,
            "peak_single_process_rss_bytes":peak,"stages":stages,"endpoints":dict(endpoints),
            "results":[{"stage":k,"result":r,"count":v} for (k,r),v in sorted(outcomes.items())],
            "error_types":[{"stage":k,"type":r,"count":v} for (k,r),v in sorted(errors.items())],
            "model_metrics":[{"stage":k,"field":f,"samples":len(v),"total":sum(v),"p95":percentile(v,.95)}
                             for (k,f),v in sorted(model.items())],
            "note":"Stage totals overlap, so do not add them to calculate runtime. RSS is peak for one process, not total memory; CPU is process time, not exclusive per-thread CPU."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.run_dir),indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
