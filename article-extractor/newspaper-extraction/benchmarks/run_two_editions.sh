#!/usr/bin/env bash
set -euo pipefail

bench=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$bench/../.."
day=${1:-$(TZ=Asia/Kolkata date +%F)}
out=${2:-"validation/$day/two-edition-v6"}
python_bin=${BENCH_PYTHON:-.venv/bin/python}
"$python_bin" -c 'import mapping, rapidfuzz; assert mapping.ANDHRA_PRABHA_LAYOUT_VERSION == 6, "Install layout v6"'
main_pdf=()
district_pdf=()
if [[ -n ${MAIN_PDF:-} ]]; then
  main_pdf=(--pdf "$MAIN_PDF")
fi
if [[ -n ${DISTRICT_PDF:-} ]]; then
  district_pdf=(--pdf "$DISTRICT_PDF")
fi
"$python_bin" newspaper-extraction/validate_edition.py --date "$day" --publisher andhra-prabha \
  --kind main --edition "Ananthapuram Main" --output "$out/main" --overlays "${main_pdf[@]}"
"$python_bin" newspaper-extraction/validate_edition.py --date "$day" --publisher andhra-prabha \
  --kind district --edition Guntur --output "$out/district" --overlays "${district_pdf[@]}"
"$python_bin" "$bench/two_edition_gate.py" prepare "$out"
"$python_bin" "$bench/two_edition_gate.py" score "$out"
