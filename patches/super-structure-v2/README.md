# Project SUPER - Structure extraction V2

Install this update over the earlier Structure Extraction Trial patch. The production legacy mode is retained; `--layout-mode structure` now uses layout revision 2. Existing mapping settings receive a new version key so cached revision-1 pages are not mistaken for revision 2.

## Changes

- Group closely adjacent, smaller introductory subheadings with the preceding title, using line height, horizontal overlap, and nearby body support.
- Canonicalize coincident identical text and conservative nested headline repeats. Original detector regions and OCR strings remain present, with duplicate references.
- Hold suspected compound edge banners that have oversized headline-like labels but lack paragraph-sized text.
- Assign photos after body ownership is known; store the supporting region IDs, and hold ambiguous/unconfirmed photos and nested detections for review.
- Hold body-opening text detected as a photo caption.
- Preserve existing review and database import behavior.

## Installation

Upload the ZIP to /home/amvt/Agent. Run:

```bash
cd /home/amvt/Agent
unzip Project_SUPER_Structure_Extraction_V2.zip -d /home/amvt/super-structure-v2
cd /home/amvt/super-structure-v2
python3 apply_structure_v2.py --target /home/amvt/Agent
python3 apply_structure_v2.py --target /home/amvt/Agent --apply
cd /home/amvt/Agent
/home/amvt/Agent/article-extractor/.venv/bin/python -m unittest discover -s tests -p 'test_structure*.py' -v
```

The installer verifies exact version-1 file hashes, refuses conflicting versions, and backs up changed files on apply. No package installation is needed.

## Reuse your Visakhapatnam trial without repeating OCR

```bash
/home/amvt/Agent/article-extractor/.venv/bin/python \
  /home/amvt/super-structure-v2/replay_structure.py \
  --target /home/amvt/Agent \
  --mapping /home/amvt/Agent/article-extractor/validation/structure-check-k6royhip/structure/district-visakhapatnam-district-7ddc43ef840d/mapping.json
```

The replay reads saved revision-1 detector boxes and OCR, verifies the original PDF hash, reapplies grouping and assignment, regenerates photo crops and overlays, and writes a new mapping, extraction report and comparison in a fresh validation directory. If the PDF has moved, provide `--pdf /actual/original.pdf`. The old mapping and extraction report are retained. No database write is performed.

## Fresh validation

Use the existing compare_editions.py from the first structure trial with saved complete Agent reports for other publishers. A new `--layout-mode structure` run applies revision 2 directly through the normal mapping CLI.

Review the original printed page against the extracted headline, ordered body, image and caption ownership. Acceptance counts do not measure accuracy. Review unresolved overlapping regions and OCR disagreements before any production promotion or database import.

## Results on supplied two-page trial

Version 1: 46 candidates, 22 accepted, 32 chunks, 20 accepted photos, 53 review items, 24 held article candidates.
Version 2: 34 candidates, 25 accepted, 38 chunks, 23 accepted photos, 39 review items, 9 held article candidates.
The two previously split story examples use their main headline now; a source photo is no longer attached to the adjacent story or masthead. Three photo boxes are associated with the navy exercise story, whose full printed extent still requires review.

Local 31 foundation/structure tests pass (17 structure tests). Existing benchmark discovery: 118 pass, 2 skip, 5 pre-existing import errors because RapidFuzz is unavailable in this local test environment. No fresh real Heron/Telugu OCR run or cross-publisher accuracy measurement was performed here. Live server verification and additional publisher PDFs are necessary before changing the production default.
