#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: %s YYYY-MM-DD OUTPUT_DIR [--reuse-downloads|--reuse-mappings]\n' "$0" >&2
    exit 2
fi
issue_date=$1
mode=${3:---download}
if [[ ! "$issue_date" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ||
      ( $# -eq 3 && "$mode" != --reuse-downloads && "$mode" != --reuse-mappings ) ]]; then
    printf 'Supply an ISO issue date and optionally --reuse-downloads or --reuse-mappings.\n' >&2
    exit 2
fi
mkdir -p -- "$2"
output=$(cd -- "$2" && pwd)
extractor_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
agent_dir=$(dirname -- "$extractor_dir")
article_python=${ARTICLE_PYTHON:-"$extractor_dir/.venv/bin/python"}
source_dir=${NEWSPAPER_DOWNLOADS:-"$agent_dir/downloads"}
agent_py=${NEWSPAPER_DOWNLOADER:-"$agent_dir/agent.py"}
agent_python=${DOWNLOADER_PYTHON:-"$agent_dir/.venv/bin/python"}
if [[ ! -f "$agent_py" && -f "$agent_dir/ap-telugu-newspaper-agent/agent.py" ]]; then
    agent_py="$agent_dir/ap-telugu-newspaper-agent/agent.py"
fi
if [[ ! -x "$agent_python" ]]; then
    agent_python=python3
fi

if [[ "$mode" == --download ]]; then
    "$agent_python" "$agent_py" --date "$issue_date" --publisher andhra-prabha \
        --kind main --edition "Ananthapuram Main" --output "$source_dir"
    "$agent_python" "$agent_py" --date "$issue_date" --publisher andhra-prabha \
        --kind district --edition Guntur --output "$source_dir"
fi

if [[ "$mode" != --reuse-mappings ]]; then
    "$article_python" - "$issue_date" "$source_dir" "$output" <<'PY'
import json
from pathlib import Path
import sys

day, root, output = sys.argv[1:]
wanted = {("main", "Ananthapuram Main"), ("district", "Guntur")}
found = {}
for report in sorted((Path(root) / day).glob("report-*.json")):
    data = json.loads(report.read_text(encoding="utf-8-sig"))
    if data.get("issue_date_ist") != day:
        continue
    for item in data.get("editions", []):
        key = item.get("kind"), item.get("edition")
        if (key not in wanted or item.get("publisher") != "andhra-prabha"
                or item.get("status") not in {"captured", "downloaded", "already_saved"}
                or not item.get("file")):
            continue
        original = Path(item["file"])
        relocated = report.parent / "andhra-prabha" / original.name
        path = next((p for p in (relocated, original) if p.is_file()), None)
        if path:
            found[key] = {**item, "file": str(path.resolve())}
if missing := wanted - found.keys():
    sys.exit("Missing successful downloads for: " + ", ".join(name for _, name in sorted(missing)))
for kind, name in sorted(wanted):
    (Path(output) / f"{kind}-input.json").write_text(json.dumps({
        "issue_date_ist": day, "editions": [found[kind, name]]
    }, ensure_ascii=False), encoding="utf-8")
PY
fi
cd -- "$extractor_dir"
for kind in main district; do
    if [[ "$mode" != --reuse-mappings ]]; then
        retry=()
        if [[ "$kind" == district && "$issue_date" == 2026-11-20 ]]; then
            retry=(--retry-page 1 --retry-page 3 --retry-page 20)
        fi
        "$article_python" extract.py --report "$output/$kind-input.json" --output "$output/$kind" \
            --workers "${ARTICLE_WORKERS:-4}" --overlays "${retry[@]}"
    fi
    if [[ ! -d "$output/$kind" ]]; then
        printf 'Mapping directory does not exist: %s/%s\n' "$output" "$kind" >&2
        exit 1
    fi
    mapfile -t mappings < <(find "$output/$kind" -mindepth 2 -maxdepth 2 -name mapping.json -type f)
    if (( ${#mappings[@]} != 1 )); then
        printf 'Expected one %s mapping in %s/%s, found %d.\n' "$kind" "$output" "$kind" "${#mappings[@]}" >&2
        exit 1
    fi
    mapping=${mappings[0]}
    extraction="$output/$kind-extraction.json"
    if [[ "$mode" == --reuse-mappings ]]; then
        extraction="$output/$kind-reextraction.json"
        "$article_python" - "$mapping" "$issue_date" "$kind" <<'PY'
import json
from pathlib import Path
import sys

path, day, kind = sys.argv[1:]
data = json.loads(Path(path).read_text(encoding="utf-8"))
issue = data["settings"]["issue"]
edition = {"main": "Ananthapuram Main", "district": "Guntur"}[kind]
if (issue["issue_date"], issue["kind"], issue["publisher"], issue["edition"]) != (day, kind, "andhra-prabha", edition):
    sys.exit(f"Mapping metadata does not match the requested issue: {path}")
if sorted(page["number"] for page in data["pages"] if page["regions"]) != list(range(1, data["summary"]["source_pages"] + 1)):
    sys.exit(f"Mapping is incomplete: {path}")
PY
    fi
    guide="newspaper-extraction/recovery-guides/$issue_date-$kind.json"
    if [[ "$kind" == district && ! -f "$guide" ]]; then
        guide="newspaper-extraction/recovery-guides/$issue_date-guntur.json"
    fi
    if [[ -f "$guide" ]]; then
        mapping=$("$article_python" repair_mapping.py "$mapping" "$guide")
    fi
    "$article_python" newspaper-extraction/extract_articles.py "$mapping" --output "$extraction"
    if [[ -f "$guide" ]]; then
        "$article_python" - "$guide" "$extraction" <<'PY'
import json
from pathlib import Path
import sys

guide, report = [json.loads(Path(value).read_text(encoding="utf-8")) for value in sys.argv[1:]]
if not guide.get("require_recovered_stories"):
    sys.exit(0)
stories = {item["id"]: item for item in guide["stories"]}
continuations = {item["continues_to"] for item in stories.values() if "continues_to" in item}
accepted = {article["candidate_id"]: article for article in report["articles"]}
for story_id in stories.keys() - continuations:
    story = stories[story_id]
    expected_headline = story["regions"][0].get("transcription")
    expected_pages = [story["page"]]
    while target := story.get("continues_to"):
        story = stories[target]
        expected_pages.append(story["page"])
    article = accepted.get(f"verified-{story_id}")
    text_pages = {page for chunk in (article or {}).get("chunks", []) if chunk["text"].strip()
                  for page in chunk["pages"]}
    if (not article or article["pages"] != expected_pages or text_pages != set(expected_pages)
            or (expected_headline and expected_headline != article["headline"])):
        sys.exit(f"Missing or incomplete recovered story: {story_id}. See {sys.argv[2]}")
    print(f"Verified {article['headline']} on pages {', '.join(map(str, expected_pages))}")
PY
    fi
done
