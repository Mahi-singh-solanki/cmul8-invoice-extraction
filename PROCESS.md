# Processing Workflow

## 1. Dataset split
The assignment split is defined by `data/splits/assignment_split.json`:
- 200 development IDs in `train_document_ids`
- 150 test IDs in `test_document_ids`

Validate counts, uniqueness, no overlap, and expected coverage. Do not change the split during evaluation or use test annotations to tune the extractor.

## 2. PDF rendering
Implementation: `src/cmul8_invoice_extraction/preprocessing/pdf_renderer.py`.

PyMuPDF renders each PDF page to an image. The pipeline preserves page number, width, and height. The project has commonly used 200 DPI. OCR boxes and annotation boxes must be in compatible coordinate systems.

## 3. OCR
Implementation:
- `src/cmul8_invoice_extraction/ocr/baseline.py`
- `src/cmul8_invoice_extraction/ocr/batch_runner.py`
- `src/cmul8_invoice_extraction/ocr/engine.py`
- `src/cmul8_invoice_extraction/ocr/paddle_engine.py`

Supported engine names are `tesseract` and `paddleocr`. Tesseract configuration has included `--oem 3 --psm 11`; PSM 6 has also been tested. Record the actual configuration used.

Expected output location:

```text
artifacts/<split>/ocr/<engine>/<document_id>.json
```

A document contains a `pages` array. Each page includes page number, dimensions, and `regions`. Downstream error analysis expects OCR regions to contain `text` and `box`; inspect actual engine output before relying on optional fields such as confidence.

Commands (the current `batch_runner.py` accepts `--split`):

```powershell
uv run python -m src.cmul8_invoice_extraction.ocr.batch_runner --split development --engine paddleocr --output-dir artifacts/development/ocr/paddleocr
uv run python -m src.cmul8_invoice_extraction.ocr.batch_runner --split test --engine paddleocr --output-dir artifacts/test/ocr/paddleocr
uv run python -m src.cmul8_invoice_extraction.ocr.batch_runner --split test --engine tesseract --output-dir artifacts/test/ocr/tesseract
```

The runner validates the selected manifest split and reports missing PDFs, skipped files, and failures in `batch_summary.json`.

## 4. Field/value extraction
Implementation:
- `src/cmul8_invoice_extraction/extraction/label_value_extractor.py`
- `src/cmul8_invoice_extraction/extraction/run_extraction.py`

The extractor consumes OCR JSON and produces candidate values and value boxes for the seven target fields.

Expected output:

```text
artifacts/<split>/<stage>/predictions/<document_id>.json
```

Each prediction file has a `document_id` and a `predictions` mapping from field name to candidate arrays. The evaluator expects each candidate to contain `value` and `value_box`; `page` is optional and defaults to 1.

Example command (the current `run_extraction.py` accepts `--split`, `--ocr-dir`, and `--output-dir`):

```powershell
uv run python -m src.cmul8_invoice_extraction.extraction.run_extraction --split test --ocr-dir artifacts/test/ocr/paddleocr --output-dir artifacts/test/final/predictions
```

Inspect `batch_summary.json`. A complete test run should process all 150 expected documents with no missing OCR inputs or extraction failures.

## 5. Evaluation
Implementation: `src/cmul8_invoice_extraction/evaluation/evaluate_extraction.py`.

The evaluator currently uses these module-level paths for a final test evaluation:
- OCR: `artifacts/test/ocr/paddleocr/`
- Predictions: `artifacts/test/final/predictions/`
- Annotations: `data/raw/annotations/`
- Reports: `reports/evaluation/test/final/`

Run:

```powershell
uv run python -m src.cmul8_invoice_extraction.evaluation.evaluate_extraction
```

To evaluate a different split or stage, update the path constants near the top of `evaluate_extraction.py`; the script does not expose these paths as CLI options.

The evaluator reports value precision/recall/F1, normalized value accuracy, localization precision/recall/F1, mean IoU over value-correct matches, and joint value + IoU accuracy. IoU threshold is 0.50.

## 6. Error analysis
Implementation: `src/cmul8_invoice_extraction/evaluation/error_analysis.py`.

Run:

```powershell
uv run python -m src.cmul8_invoice_extraction.evaluation.error_analysis
```

Expected files:

```text
reports/evaluation/<split>/<stage>/error_analysis/
├── error_analysis.json
├── false_positives.jsonl
├── missed_fields.jsonl
├── correct_predictions.jsonl
└── field_summary.csv
```

Nearby OCR context can be retrieved for predictions with known page numbers. Missed annotations cannot be reliably associated with an OCR page because the annotation schema has no page number. The script also expects OCR regions to expose `box` and `text`.

## 7. Label Studio review
Configuration: `configs/label_studio_config.xml`.
Integration code: `src/cmul8_invoice_extraction/label_studio/`.
Artifacts: `artifacts/label_studio/`.

The review workflow is intended to support accepting/rejecting proposals, correcting values and boxes, and adding missed fields. Keep original annotations unchanged; store imports, exports, screenshots, and change records separately. Verify that exports contain sufficient before/after information before claiming a review action was classified precisely.

For local file serving, configure Label Studio's local-file-serving environment variables and use the repository root as the document root. Do not commit access tokens.

## 8. Recommended run order
1. Validate split manifest.
2. Generate OCR.
3. Verify expected OCR file count and batch summary.
4. Generate predictions using the frozen extractor.
5. Verify prediction count and extraction summary.
6. Run evaluation.
7. Run error analysis.
8. Archive reports and record code commit/configuration.

Do not tune on test annotations after inspecting test metrics.
