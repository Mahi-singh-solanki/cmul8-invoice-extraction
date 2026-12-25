# CMUL8 Invoice Understanding and Extraction

## Overview
A Python invoice-processing project that renders PDF invoices, extracts text and bounding boxes using OCR, applies field/value extraction rules, and evaluates predictions against supplied annotations.

Target fields:
- `Invoice_number`
- `Invoice_date`
- `due_date`
- `Purchase_order`
- `total_amount`
- `amount_due`
- `total_tax_amount`

## Dataset and status
- 350 invoice documents.
- 200 development documents and 150 held-out test documents.
- Split manifest: `data/splits/assignment_split.json`.
- PDF rendering: PyMuPDF, commonly at 200 DPI.
- OCR engines: Tesseract and PaddleOCR.
- Extraction: rule-based field/value extraction.
- Human review: Label Studio integration.

Recorded macro results (unweighted average over the seven fields, rounded to four decimals):

| Metric | Development | Test |
|---|---:|---:|
| Value F1 | 0.5101 | 0.4730 |
| Localization F1 | 0.3179 | 0.2992 |
| Joint Value + IoU Accuracy | 0.3217 | 0.2918 |

The development scores are recorded in `reports/evaluation/paddleocr/extraction_evaluation.json`. The held-out test scores are recorded in `reports/evaluation/test/final/extraction_evaluation.json`; that run completed all 150 test documents. These are recorded results, not values recomputed by the commands below.

## Repository structure

```text
cmul8-invoice-extraction/
├── configs/
│   └── label_studio_config.xml
├── data/
|   |-- metadata/
│   ├── raw/
│   │   ├── invoices/
│   │   └── annotations/
│   └── splits/
│       └── assignment_split.json
├── src/cmul8_invoice_extraction/
│   ├── preprocessing/
│   │   └── pdf_renderer.py
│   ├── ocr/
│   │   ├── baseline.py
│   │   ├── batch_runner.py
│   │   ├── engine.py
│   │   └── paddle_engine.py
│   ├── extraction/
│   │   ├── label_value_extractor.py
│   │   └── run_extraction.py
│   ├── evaluation/
│   │   ├── evaluate_extraction.py
│   │   └── error_analysis.py
│   ├── proposals/
│   │   └── generator.py
│   ├── dataset/
│   │   └── validation.py
│   └── label_studio/
├── artifacts/
├── reports/
├── DATA_CONTRACTS.md
├── PROCESS.md
├── README.md
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

Generated folders and some files appear only after their pipeline stages run.

## Setup

```powershell
uv sync
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

The second command installs the runtime packages listed in `requirements.txt`, which are not all declared in `pyproject.toml`. Ensure the Tesseract executable is installed separately if you use that OCR engine.

## Pipeline commands

The current batch OCR and extraction CLIs accept split arguments. These examples run the test split.

Run PaddleOCR on test PDFs:

```powershell
uv run python -m src.cmul8_invoice_extraction.ocr.batch_runner --split test --engine paddleocr --output-dir artifacts/test/ocr/paddleocr
```

Run the frozen extractor:

```powershell
uv run python -m src.cmul8_invoice_extraction.extraction.run_extraction --split test --ocr-dir artifacts/test/ocr/paddleocr --output-dir artifacts/test/final/predictions
```

Run evaluation and error analysis with the modules' current test/final paths:

```powershell
uv run python -m src.cmul8_invoice_extraction.evaluation.evaluate_extraction
uv run python -m src.cmul8_invoice_extraction.evaluation.error_analysis
```

The evaluation and error-analysis modules use paths set in their source files rather than CLI path options. Change those constants when evaluating another split or stage.

## Evaluation limitations
- The supplied annotation schema does not contain page numbers. Page accuracy and page-aware joint metrics are unavailable.
- Values are normalized by uppercasing and removing non-alphanumeric characters before exact matching.
- Localization uses IoU threshold 0.50.
- The current evaluator pairs exact normalized-value matches one-to-one. Unmatched annotations are `missed`; unmatched predictions are `false_positive`. It does not separately classify near-miss wrong values as `incorrect`.
- Do not tune extraction rules against test annotations. Use development data for iteration and retain the held-out test result as an independent evaluation.

## Reproducibility and security
Record the split, OCR engine/configuration, DPI, code commit, and evaluation threshold for each run. Keep development, baseline, and final outputs separate. Never commit API tokens, passwords, or private credentials.
