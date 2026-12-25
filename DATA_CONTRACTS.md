# Data Contracts

This document describes the data passed between dataset, OCR, extraction, evaluation, and review stages. Examples are illustrative; implementation code is authoritative for optional fields and exact engine-specific output.

## 1. Source files

Invoice PDFs:

```text
data/raw/invoices/<document_id>.pdf
```

Annotation JSON:

```text
data/raw/annotations/<document_id>.json
```

The filename stem is the document ID.

## 2. Annotation JSON

The evaluator reads this structure:

```json
{
  "image_dims": [2200, 1700],
  "Fields": [
    {
      "value": {
        "label": "Invoice_number",
        "tag": "12345",
        "bbox": [300, 120, 500, 160]
      }
    }
  ]
}
```

Contract:
- `Fields` is an array.
- `Fields[].value.label` is the field name.
- `Fields[].value.tag` is the ground-truth value.
- `Fields[].value.bbox` is the bounding box.
- `image_dims` is interpreted as `[height, width]` and may be a JSON string.
- The annotation schema used by the evaluator has no page number.

Annotations with unsupported labels, empty values, or invalid/missing boxes are skipped by the current evaluator.

## 3. Split manifest

File: `data/splits/assignment_split.json`.

Expected keys:

```json
{
  "train_count": 200,
  "test_count": 150,
  "train_document_ids": ["..."],
  "test_document_ids": ["..."]
}
```

The arrays above are abbreviated. Required properties:
- 200 unique development IDs.
- 150 unique test IDs.
- No overlap.
- 350 total unique documents.

The manifest is the source of truth for split membership.

## 4. OCR JSON

Location:

```text
artifacts/<split>/ocr/<engine>/<document_id>.json
```

Illustrative structure:

```json
{
  "document_id": "example_document",
  "source": "data/raw/invoices/example_document.pdf",
  "dpi": 200,
  "ocr_config": "--oem 3 --psm 11",
  "pages": [
    {
      "page": 1,
      "width": 1700,
      "height": 2200,
      "regions": [
        {
          "text": "Invoice Number 12345",
          "box": [100, 120, 500, 180],
          "confidence": 0.94
        }
      ],
      "ocr_engine": "paddleocr"
    }
  ],
  "errors": []
}
```

Downstream code expects document-level `pages`, page-level `page` and `regions`, and (for nearby-text analysis) region-level `text` and `box`. Confidence is engine-dependent and optional. Confirm the actual output from `paddle_engine.py` or `engine.py` before relying on additional keys.

## 5. Prediction JSON

Location examples:

```text
artifacts/development/predictions/paddleocr/<document_id>.json
artifacts/test/final/predictions/<document_id>.json
```

Illustrative structure:

```json
{
  "document_id": "example_document",
  "predictions": {
    "Invoice_number": [
      {
        "value": "12345",
        "value_box": [300, 120, 500, 160],
        "page": 1,
        "confidence": 0.95
      }
    ],
    "Invoice_date": [],
    "due_date": [],
    "Purchase_order": [],
    "total_amount": [],
    "amount_due": [],
    "total_tax_amount": []
  }
}
```

The evaluator reads `predictions`, then each candidate's `value` and `value_box`. It reads `page` with default 1. Confidence is optional.

Allowed scored field names:
- `Invoice_number`
- `Invoice_date`
- `due_date`
- `Purchase_order`
- `total_amount`
- `amount_due`
- `total_tax_amount`

A box may be a four-element sequence `[xmin, ymin, xmax, ymax]` or a dictionary with `xmin`, `ymin`, `xmax`, `ymax`.

## 6. Bounding boxes and coordinates

Bounding boxes use:

```text
[xmin, ymin, xmax, ymax]
```

Compared boxes must use the same coordinate system and scale. If an image is resized or cropped, apply the corresponding coordinate transformation before comparing it with the annotation box.

The evaluator uses IoU threshold 0.50. Since annotations do not contain page numbers, page-aware localization cannot be verified.

## 7. Evaluation report

Location:

```text
reports/evaluation/<split>/<stage>/extraction_evaluation.json
```

The report contains attempted/completed/failed counts, annotation and prediction totals, runtime, IoU threshold, page-metric status, and per-field metrics.

Matching rules:
1. Field names must match.
2. Values must match after normalization.
3. Matching is one-to-one.

Normalization uppercases text and removes non-alphanumeric characters. Unmatched annotations become `missed`; unmatched predictions become `false_positive`. The current matching code does not produce a separate `incorrect` status for near-miss values.

## 8. Error-analysis outputs

Location:

```text
reports/evaluation/<split>/<stage>/error_analysis/
```

- `error_analysis.json`: totals and per-field counts.
- `false_positives.jsonl`: unmatched predictions.
- `missed_fields.jsonl`: unmatched annotations.
- `correct_predictions.jsonl`: exact normalized-value matches.
- `field_summary.csv`: per-field counts.

JSONL files contain one JSON object per line. Nearby OCR text is available only when a prediction page can be located and OCR regions have compatible `box` and `text` fields. Missed annotations have no known page in the current annotation schema.

## 9. Phase 4 proposal artifacts

Recorded development artifacts:

```text
artifacts/development/extractions.jsonl
artifacts/development/proposals.jsonl
artifacts/development/errors.jsonl
artifacts/development/generation_summary.json
```

Recorded validation result:
- 200 development extraction records.
- 664 grounded proposals.
- 0 logged errors.
- Split validation: 200 development / 150 test / 350 unique total.

These proposal records are distinct from final prediction JSON files used by the evaluator.

## 10. Label Studio artifacts

Configuration: `configs/label_studio_config.xml`.
Integration: `src/cmul8_invoice_extraction/label_studio/`.
Artifacts: `artifacts/label_studio/`.

Keep images, imports, exports, screenshots, and change records separate. Preserve original annotations. Do not claim a review change was made unless the exported data supports that conclusion with sufficient before/after information.
