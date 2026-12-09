# Project SUPER — OCR V5 shadow verification

After the successful OCR challenger pilot, use PaddleOCR V5 as an independent
recognizer on **every accepted text line**, with isolated Tesseract Best called
only on reading disagreement/error. This finds possible OCR mistakes that
survived existing article assembly checks, including numeric discrepancies.
No source-specific newspaper rules. No edits to production mapping, extraction,
MySQL or search index. A proposal is evidence for review, not a correction.

## Install (reuse the existing trial environment)

Upload Project_SUPER_OCR_V5_Shadow_Audit.zip into /home/amvt/Agent and run:

    cd /home/amvt/Agent
    unzip Project_SUPER_OCR_V5_Shadow_Audit.zip -d /home/amvt/super-ocr-trial
    cd /home/amvt/super-ocr-trial/shadow-audit
    ../.ocr-trial-venv/bin/python -m unittest -v test_ocr_shadow_audit.py

No new dependencies or model downloads are expected if the previously
installed V5 and tessdata_best models are available. The copy of the earlier
OCR challenger module is isolated within this directory, not a replacement.

## Audit the latest recovered mapping

    cd /home/amvt/super-ocr-trial
    .ocr-trial-venv/bin/python shadow-audit/ocr_shadow_audit.py \
      --mapping /home/amvt/Agent/article-extractor/validation/pixel-recovery-836pu_2w/mapping.json \
      --best-dir tessdata_best \
      --output "shadow-results-$(date +%Y%m%d-%H%M%S)" \
      --threads 4

Default audits all eligible lines. Use --max-lines 100 for a bounded smoke
test; the cap prioritizes lines with existing numeric tokens. Full-line audit
also catches newly inserted or previously omitted numbers on nonnumeric lines.
On the previously supplied two-page local copy, 28 accepted articles contained
99 source regions and 680 eligible OCR line records; all 680 were prepared.
Expect several minutes depending on real CPU/model speed and disagreements.
Uses the existing mapped line bounding boxes, rendered at up to 2x the source
mapping scale, so this does not measure missed lines or missing articles.

If the multi-publisher benchmark is already done, use its report instead:

    .ocr-trial-venv/bin/python shadow-audit/ocr_shadow_audit.py \
      --benchmark-report /absolute/path/to/benchmark_report.json \
      --best-dir tessdata_best \
      --output "all-publisher-shadow-$(date +%Y%m%d-%H%M%S)" \
      --threads 4

The script prefers the successful recovery mapping for each issue, falling
back to the successful Structure V3 mapping. Same engine for every publisher.
You can pass repeated --mapping paths as well.

## Artifacts

- batch_summary.json: coverage, results and failures across selected issues.
- issue-001/shadow_summary.json: per-article review and numeric counts.
- issue-001/ocr_shadow_audit.json: all lines with original OCR, V5, Best,
  source image, source coordinates, proposal, status, and article ownership.
- issue-001/line_comparison.csv: spreadsheet-friendly comparison.
- issue-001/review.html: visual review of disagreements with exact source crops.
- issue-001/lines/: source PNGs and hash-bound dataset.

First share batch_summary.json and issue-001/ocr_shadow_audit.json for analysis.
You can open review.html offline after copying its folder (with lines/).
An exact two-engine proposal still requires source-pixel validation and must
not be automatically written to the database. V5 agreeing with existing OCR
does not prove correctness if both engines make the same mistake.

The audit verifies PDF hash, exact mapping/extraction identity, accepted
headline/body/caption text against original mapping source spans, region
geometry, and source immutability. Unavailable line evidence and cap omissions
are reported explicitly. Hand-edited extraction reports whose source text
differs from the raw mapping are refused. Review counts are not accuracy.

## Validation

12 new shadow-audit unit tests passed. Actual source-preparation trial on the
supplied two-page Telugu mapping generated 680/680 accepted-source crops.
A local synthetic English integration used actual Tesseract for both readers
as a test surrogate; complete source/hash checks and reports passed. Actual
PaddleOCR V5 inference on the full 680-line set is pending server execution.
No new model accuracy claims or database changes are made.
