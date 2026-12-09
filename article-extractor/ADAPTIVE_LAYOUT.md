# Adaptive multi-scale layout detection

The article extractor now supports an **opt-in** adaptive tiling mode. The normal
`--layout-tiling legacy` default is unchanged and still uses the existing
global Heron pass and legacy four-tile recovery. Use `off` to suppress
automatic recovery (explicit `--retry-page` remains honored).

```bash
python article-extractor/extract.py issue.pdf \
  --model models/heron.onnx --layout-tiling adaptive \
  --tile-size 1280 --tile-overlap 0.20 --max-tiles 36 \
  --dpi 220 --overlays
```

- The global detector continues to run at its pinned 640 × 640 model input.
- Tiling runs on **original rendered-page pixels**, using overlapping crops.
- A bounded tile grid increases effective crop size if a page would exceed the
  configured `--max-tiles` inference budget.
- Adaptive retries are triggered by sparse headlines/editorial detections,
  low median layout confidence, suspiciously wide body regions or many tiny
  detections. `--retry-page N` also forces adaptive tiling.
- Tile-edge partial detections are rejected, detections are translated into
  global coordinates, and compatible near-duplicates are suppressed.
- Page checkpoints include `adaptive_layout` diagnostics (trigger reasons,
  tile count, effective tile size, added and rejected regions).
- Crops passed downstream for OCR still come from the original-resolution
  rendered page. No additional OCR model or cloud dependency is introduced.
- Adaptive flags become part of the issue settings/cache identity, so legacy
  checkpoints are not silently reused for adaptive runs.

## Verification

```bash
python -m unittest discover -s tests -p 'test_adaptive_layout.py'
python -m unittest discover -s tests -p 'test_structure_extraction.py'
```

Tests exercise geometry without requiring ONNX weights. Before enabling in
production, benchmark representative annotated publisher pages for missed
headlines, duplicate regions, article boundary F1, runtime and peak RAM. In
particular, check whether nested or large compound text regions need a
publisher-specific reconciliation rule. No accuracy improvement is claimed
without ground-truth measurement.
