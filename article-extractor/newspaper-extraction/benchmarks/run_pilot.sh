#!/usr/bin/env bash
set -euo pipefail

if (( $# != 6 )); then
  echo "Usage: bash run_pilot.sh ANANTHAPURAM_PDF GUNTUR_PDF HERON_ONNX BASELINE_TESSDATA BEST_TESSDATA OUTPUT_DIR" >&2
  exit 2
fi

bench_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$bench_dir/../.." && pwd)
python_bin=${BENCH_PYTHON:-"$project/.venv/bin/python"}
ana=$1
guntur=$2
model=$3
baseline=$4
best=$5
out=$6
regression="$bench_dir/ananthapuram-page8-regression.json"
reference="$bench_dir/guntur-page7-reference.json"

ana_mapping=$(TESSDATA_PREFIX="$baseline" "$python_bin" "$bench_dir/benchmark_layout.py" heron   --pdf "$ana" --reference "$regression" --model "$model" --output "$out/ananthapuram")
guntur_mapping=$(TESSDATA_PREFIX="$baseline" "$python_bin" "$bench_dir/benchmark_layout.py" heron   --pdf "$guntur" --reference "$reference" --model "$model" --output "$out/guntur")

regression_status=0
"$python_bin" "$bench_dir/benchmark_layout.py" regression   --pdf "$ana" --reference "$regression" --result "heron=$ana_mapping"   --output "$out/page8-regression.json" || regression_status=$?

"$python_bin" "$bench_dir/benchmark_layout.py" score   --pdf "$guntur" --reference "$reference" --result "heron=$guntur_mapping"   --output "$out/guntur-score.json"
"$python_bin" "$bench_dir/benchmark_layout.py" ocr   --pdf "$guntur" --reference "$reference" --baseline "$baseline" --best "$best"   --output "$out/guntur-ocr.json"

printf 'Ananthapuram regression report %s\n' "$out/page8-regression.json"
exit "$regression_status"
