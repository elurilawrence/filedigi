# Project SUPER - Structure extraction V3

Install over the earlier Structure Extraction V2 patch. V3 adds a publisher-independent OCR overlap reconciliation pass after article ownership has been assigned. Select the existing `--layout-mode structure` to use this revision. Legacy mode keeps its existing behavior and the structure version key advances to 3.

## What is included

- Compare original OCR lines in contained body crops only after the two regions share an article owner.
- Require unique spatial line correspondence and textual evidence. Identical and clipped-prefix duplicates are recorded, and near readings require corroboration.
- Copy a stronger reading verbatim only when line geometry, text similarity, numeric agreement and OCR confidence support it. Preserve original OCR lines and text, alternate region ID and matched line indices in mapping.json. Extraction source spans carry the recovery references.
- Keep disagreements about numeric values, signs, decimal separators and percentages in the existing review process.
- The normal PDF mapping CLI applies these rules. No new OCR engine, model, package or database schema is required.

## Install

Upload the ZIP into /home/amvt/Agent, then run:

```bash
cd /home/amvt/Agent
unzip Project_SUPER_Structure_Extraction_V3.zip -d /home/amvt/super-structure-v3
cd /home/amvt/super-structure-v3
python3 apply_structure_v3.py --target /home/amvt/Agent
python3 apply_structure_v3.py --target /home/amvt/Agent --apply
cd /home/amvt/Agent
/home/amvt/Agent/article-extractor/.venv/bin/python -m unittest discover -s tests -p 'test_structure*.py' -v
```

The installer checks exact V2 source hashes before replacing any file and retains backups. The structure suite should run 25 tests.

## Replay saved V2 mapping

The replay requires the original version-2 mapping.json, its extraction.json (when present) and the same PDF hash.

```bash
/home/amvt/Agent/article-extractor/.venv/bin/python \
  /home/amvt/super-structure-v3/replay_structure.py \
  --target /home/amvt/Agent \
  --mapping /home/amvt/Agent/article-extractor/validation/structure-replay-v2-qdr7tb2g/mapping.json
```

Results are written into a fresh article-extractor/validation/structure-replay-v3-* folder, including a comparison.json, original/new OCR provenance in mapping.json, and extraction.json. The existing V2 mapping is retained. The replay regenerates source crops and applies the same grouping and line reconciliation as the normal mapper, using the previously saved OCR. It performs no database write and does not rerun Tesseract.

## Measured local comparison

On the supplied two mapped Visakhapatnam pages, V2 -> V3:
- Ready articles: 25 -> 27, retaining all 25 previous article identities.
- Chunks: 38 -> 40.
- Accepted photos: 23 -> 25.
- Total review items: 39 -> 37.
- Held article candidates: 9 -> 7.
- Eight redundant OCR crops resolved, two source-line replacements copied verbatim.

The 39 local foundation/structure tests passed, including 25 structure tests. The actual supplied two-page replay passed. These are acceptance counts, not a measured OCR or extraction accuracy percentage. Seven candidate review cases remain, including headline OCR disagreements and overlapping crops with insufficient evidence. Actual Telugu reruns and independent publisher validation remain necessary. The next recovery stage should target these held source pixels directly.
