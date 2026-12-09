# Project SUPER — OCR Challenger Pilot

A local, read-only recognition trial for the existing Telugu + English
newspaper engine. The objective is to pick a stronger OCR model using the
same source pixels and measured transcription error, not confidence scores.

No production code or database changes. No cloud OCR calls. No publisher
specific extraction conditions. The existing Agent mapping/assembly remains
untouched. Model downloads and Python packages require internet on initial
setup; inference reads local PNG images.

## Quick start (Ubuntu CPU)

Upload the ZIP to /home/amvt/Agent, then:

    cd /home/amvt/Agent
    unzip Project_SUPER_OCR_Challenger_Pilot.zip -d /home/amvt/super-ocr-trial
    cd /home/amvt/super-ocr-trial
    bash setup_ocr_trial.sh

The script creates a separate .ocr-trial-venv inside this trial folder and
downloads official Tesseract best Telugu/English traineddata to tessdata_best.
It does not modify global Tesseract models or Agent's extraction venv.

    .ocr-trial-venv/bin/python -m unittest -v test_ocr_challenger.py

    .ocr-trial-venv/bin/python ocr_challenger.py run \
      --dataset pilot \
      --best-dir tessdata_best \
      --output "pilot-results-$(date +%Y%m%d-%H%M%S)" \
      --threads 4

The first Paddle invocation downloads the chosen recognition models. If
Hugging Face access is blocked, Paddle documents the alternative:
export PADDLE_PDX_MODEL_SOURCE=BOS
Then use a NEW output directory to rerun. If installation/model access fails,
share the error log; no changes to production are necessary.

## Models

- mapped: frozen original mapping line transcription (different OCR region
  segmentation/preprocessing; informative comparison, not a same-image rerun).
- current: installed system Tesseract LSTM, Telugu+English, single-line PSM 7.
- best: same Tesseract executable, PSM, crop and languages, using isolated
  official tessdata_best language models. If installed current models are
  already tessdata_best, hashes may match.
- paddle-v3: te_PP-OCRv3_mobile_rec.
- paddle-v5: te_PP-OCRv5_mobile_rec (Telugu + English).
- paddle-en (optional): en_PP-OCRv5_mobile_rec, an English-only contender.
  For English-specific samples, use --languages eng and include paddle-en.

The local trial deliberately tests both Telugu Paddle generations rather than
assuming that newer always wins. All actual reruns receive identical PNGs.
Paddle model version and Tesseract traineddata hashes are recorded where
available. Recognition scores from different engines are not interchangeable.
The trial never uses them as a quality gate.

Official documentation:
- https://www.paddleocr.ai/v3.3.0/en/version3.x/module_usage/text_recognition.html
- https://www.paddleocr.ai/latest/en/version3.x/paddlepaddle_installation.html
- https://github.com/tesseract-ocr/tessdata_best

## Included diagnostic pilot

14 line crops from the supplied original two newspaper pages. 12 provisional
visual transcriptions and 2 exclusion labels (adjacent printed ink in crop).
Included is the known numeric misread "263కి" -> "2638" as a test example.
All examples are data, isolated from the generic algorithm. Reference labels
were prepared by visual reading assisted by AI; independently proofread before
making a production decision. This small selected sample tests operation and
specific failures, not representative publisher-level accuracy.

Open pilot/review.html locally in a browser to verify/correct reference labels.
It keeps predictions hidden. Export references.json and put it in the dataset
folder (or use --reference with the score command).

## Larger independent multi-publisher benchmark

After running the earlier multi-publisher benchmark, prepare a new dataset
from its successful Structure V3 mappings:

    .ocr-trial-venv/bin/python ocr_challenger.py prepare \
      --benchmark-report /absolute/path/to/benchmark_report.json \
      --lines-per-pdf 32 --output broad-trial

Or pass repeated --mapping /absolute/path/to/mapping.json arguments.
The tool validates source PDF SHA-256 and exact mapping render geometry,
selects candidate lines across numeric, headline, low-confidence and other
body categories, and renders source crops at up to double the mapping scale.
Sampling does not depend on publisher name or extracted quality rankings;
the category stratification intentionally includes challenging lines.

Label the original images using broad-trial/review.html, which works offline
without starting a web server. Exclude unreadable/incomplete crops with a
recorded reason; never copy the OCR text as ground truth. Run:

    .ocr-trial-venv/bin/python ocr_challenger.py run \
      --dataset broad-trial --best-dir tessdata_best \
      --output "broad-results-$(date +%Y%m%d-%H%M%S)" --threads 4

If labels are completed after inference, rescore without OCR:

    .ocr-trial-venv/bin/python ocr_challenger.py score \
      --dataset broad-trial --readings /absolute/path/to/readings.json \
      --reference broad-trial/references.json --output broad-scored

## Outputs

- readings.json: raw per-image OCR outputs, status, time, model metadata.
- score.json: character error rate, word error rate, exact-line percentage,
  numeric-reference-line exact percentage, inserted numeric text on nonnumeric
  lines, per-publisher scores and failed counts.
- line_comparison.csv: each reference and each model's transcription for review.

All numeric-reference denominators are fixed by labeled reference lines.
Errors on failed inference are counted as missing text, and unavailable engines
are explicitly flagged rather than scored as successful. Blank labels do not
produce accuracy metrics. Normalization is Unicode NFC plus collapsed
whitespace and removal of nonprinting joiner controls; visible characters,
punctuation and numbers are retained.

## Integration gate

This tests text-line recognition on existing detected line crops, NOT layout
detection, article assembly or full-document recall. A winning engine must
improve real, independently labeled Telugu and English samples, particularly
numbers/names/dates, without introducing regressions for other publishers.
Check page-level segmentation and article reading order in the next trial.
Keep system Tesseract available as fallback until field validation is complete.
No automated promotion or production storage is performed by this kit.
