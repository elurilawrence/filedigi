#!/usr/bin/env bash
# Install trial models in an isolated environment, never modifying Agent's venv.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .ocr-trial-venv
PY="$PWD/.ocr-trial-venv/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
"$PY" -m pip install 'paddleocr==3.3.0' 'pypdfium2>=4.30,<6' 'Pillow>=10,<14'
"$PY" -c 'import paddle, paddleocr; print("Paddle", paddle.__version__, "PaddleOCR", paddleocr.__version__); paddle.utils.run_check()'
mkdir -p tessdata_best
for lang in tel eng; do
  if [ ! -s "tessdata_best/$lang.traineddata" ]; then
    curl --fail --location --retry 2 --output "tessdata_best/$lang.traineddata.part" \
      "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/$lang.traineddata"
    mv "tessdata_best/$lang.traineddata.part" "tessdata_best/$lang.traineddata"
  fi
done
tesseract --tessdata-dir "$PWD/tessdata_best" --list-langs
sha256sum tessdata_best/*.traineddata
echo 'Trial environment ready. Paddle model files download at first inference; source images remain local.'
