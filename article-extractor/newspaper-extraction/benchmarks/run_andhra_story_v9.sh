#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 3 )); then
  printf 'Usage: %s YYYY-MM-DD [output-directory] [PDF-directory]\n' "$0" >&2
  exit 2
fi

cd -- "$(dirname -- "$0")/../.."
day=$1
out=${2:-validation/"$day"/andhra-story-v9}
pdfs=${3:-../downloads/"$day"/andhra-prabha}
python=.venv/bin/python

"$python" -c 'from datetime import date; import sys; day = date.fromisoformat(sys.argv[1]); assert day.isoformat() == sys.argv[1]' "$day"
for input in main-ananthapuram-main.pdf district-guntur.pdf; do
  if [[ ! -s "$pdfs/$input" ]]; then
    printf 'Missing source PDF: %s\n' "$pdfs/$input" >&2
    exit 2
  fi
done

"$python" -c 'import andhra_continuity, andhra_regions, andhra_story_v9, mapping; assert mapping.ANDHRA_STORY_V9_VERSION == 1'
for kind in main district; do
  case "$kind" in
    main) edition='Ananthapuram Main'; pdf=main-ananthapuram-main.pdf ;;
    district) edition=Guntur; pdf=district-guntur.pdf ;;
  esac
  ARTICLE_ANDHRA_STORY_V9=1 "$python" newspaper-extraction/validate_edition.py \
    --date "$day" --publisher andhra-prabha --kind "$kind" --edition "$edition" \
    --pdf "$pdfs/$pdf" --output "$out/$kind" --overlays
  "$python" newspaper-extraction/extract_andhra_v9.py \
    --validated "$out/$kind/extraction.json" --output "$out/$kind/extraction-v9.json"
done
