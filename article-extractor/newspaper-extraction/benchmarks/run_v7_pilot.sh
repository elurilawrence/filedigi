#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../.."
base=${V6_RUN_DIR:-validation/2026-11-28/two-edition-v6}
out=${1:-validation/2026-11-28/two-edition-v7}
py=${BENCH_PYTHON:-.venv/bin/python}
"$py" -c 'import mapping; import rapidfuzz; assert mapping.ANDHRA_PRABHA_LAYOUT_VERSION == 7, "Install layout v7"'
if [[ "$(realpath -m "$base")" == "$(realpath -m "$out")" ]]; then
  echo "Choose a separate output directory for v7." >&2
  exit 2
fi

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
"$py" "$here/v7_regression.py" extraction --main "$out/main/extraction.json" \
  --district "$out/district/extraction.json" --output "$out/regression.json"
