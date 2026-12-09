#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../.."
base=${V6_RUN_DIR:-validation/2026-11-28/two-edition-v6}
v7=${V7_RUN_DIR:-validation/2026-11-28/two-edition-v7}
out=${1:-validation/2026-11-28/two-edition-v8}
py=${BENCH_PYTHON:-.venv/bin/python}
"$py" -c 'import mapping, rapidfuzz; assert mapping.ANDHRA_PRABHA_LAYOUT_VERSION == 8, "Install layout v8"'
out_dir=$(realpath -m "$out")
for previous in "$base" "$v7"; do
  previous_dir=$(realpath -m "$previous")
  if [[ "$out_dir" == "$previous_dir" || "$out_dir" == "$previous_dir/"* ]]; then
    echo "Choose an output directory outside the v6 and v7 runs." >&2
    exit 2
  fi
done

for kind in main district; do
  if [[ "$kind" == main ]]; then
    edition="Ananthapuram Main"
    stem=main-ananthapuram-main
  else
    edition=Guntur
    stem=district-guntur
  fi
  pdf="$base/$kind/downloads/2026-11-28/andhra-prabha/$stem.pdf"
  "$py" newspaper-extraction/validate_edition.py --date 2026-11-28 --publisher andhra-prabha \
    --kind "$kind" --edition "$edition" --pdf "$pdf" --overlays --output "$out/$kind"
  "$py" "$here/benchmark_layout.py" score \
    --pdf "$pdf" --reference "$here/2026-11-28-$kind-panel.json" \
    --result "extraction=$out/$kind/extraction.json" --output "$out/$kind-panel-score.json"
done

"$py" "$here/two_edition_gate.py" prepare "$out"
mapping_path() {
  "$py" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["issue"]["mapping_path"])' "$1"
}

main_mapping=$(mapping_path "$out/main/extraction.json")
district_mapping=$(mapping_path "$out/district/extraction.json")
status=0
"$py" "$here/v8_regression.py" mapping --main "$main_mapping" --district "$district_mapping" \
  --output "$out/mapping-regression.json" || status=$?
"$py" "$here/v8_regression.py" extraction --main "$out/main/extraction.json" \
  --district "$out/district/extraction.json" --output "$out/regression.json" || status=$?
printf 'V8 reports saved under %s\n' "$out"
exit "$status"
