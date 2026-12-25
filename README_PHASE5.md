# CMUL8 Phase 5 — Label Studio review

## Important preconditions
- Phase 4 artifacts must exist: `artifacts/development/proposals.jsonl`.
- Source invoices must be in `data/raw/invoices/` and named so their file stem matches the document ID in proposals.
- PDF page images are rendered at 200 DPI. The converter intentionally stops if the rendered image dimensions do not match proposal page dimensions. Do not remove this check: incorrect scaling would make boxes appear in the wrong place.
- The Label Studio local-files document root is the project root. Generated images are stored in `artifacts/label_studio/images/`.

## 1. Install dependencies
From repository root:
```powershell
uv add label-studio requests
```
PyMuPDF and Pillow should already be installed. If Pillow is missing:
```powershell
uv add pillow
```

## 2. Generate page images, tasks and predictions
```powershell
uv run python -m cmul8_invoice_extraction.label_studio.converter
```
Outputs:
- `artifacts/label_studio/imports/tasks_with_predictions.json`
- `artifacts/label_studio/imports/tasks.json`
- `artifacts/label_studio/imports/predictions.json`
- `artifacts/label_studio/images/*.png`

The converter creates one task per document/page containing all proposals on that page.

## 3. Start Label Studio
Open a separate PowerShell terminal:
```powershell
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = (Get-Location).Path
uv run label-studio start --port 8080 --host 0.0.0.0
```
Open `http://localhost:8080`, create an account, then create a project named `CMUL8 Invoice Review`.

In the project's labeling setup, choose **Code** and paste the contents of `configs/label_studio_config.xml`. Save the configuration.

## 4. Configure API token and import
In Label Studio, open Account & Settings and copy the API token. In the project terminal:
```powershell
$env:LABEL_STUDIO_URL = "http://localhost:8080"
$env:LABEL_STUDIO_API_KEY = "PASTE_YOUR_TOKEN_HERE"
```
Find the project ID in the project URL, then:
```powershell
uv run python -m cmul8_invoice_extraction.label_studio.importer --project-id YOUR_PROJECT_ID
```
Do not commit the token.

## 5. Review a varied subset
Use the Label Studio Data Manager. Review at least 15–20 tasks from different documents/layouts and ensure the subset includes:
- correct prediction to accept;
- incorrect prediction to reject/remove;
- incorrect value to correct;
- incorrect box to correct;
- a missing field to add.

The project is page-based, so each task represents one PDF page. A PDF with multiple pages creates multiple tasks.

## 6. Capture evidence
Save actual screenshots (do not create synthetic screenshots) into `artifacts/label_studio/screenshots/` with these exact names:
- `accepted.png`
- `rejected.png`
- `value_corrected.png`
- `box_corrected.png`
- `missing_field_added.png`

Make sure the document ID and the action are identifiable in the screenshot or its caption.

## 7. Export reviewed results
```powershell
uv run python -m cmul8_invoice_extraction.label_studio.exporter --project-id YOUR_PROJECT_ID
```
This saves:
- `artifacts/label_studio/exports/reviewed_export.json`
- `artifacts/label_studio/changes/review_changes.jsonl`

The JSONL is a raw annotation-result log. To produce a strict before/after change ledger, compare each reviewed result to its matching proposal ID and classify accept/reject/value correction/box correction/addition. Keep the raw export unchanged.

## 8. Validate
```powershell
uv run python -m cmul8_invoice_extraction.label_studio.validator
uv run python -m cmul8_invoice_extraction.label_studio.validator --require-screenshots
```
The second command should only pass after all five screenshots exist.

## 9. Commit Phase 5
```powershell
git add configs/label_studio_config.xml src/cmul8_invoice_extraction/label_studio artifacts/label_studio
git commit -m "phase5: integrate Label Studio review workflow"
```

## Troubleshooting
- **Invoice file not found:** Check that `data/raw/invoices/<document_id>.pdf` exists. The converter recursively searches, but the file stem must exactly match the proposal document ID.
- **Page dimensions mismatch:** OCR and rendering DPI or preprocessing dimensions differ. Inspect OCR page metadata and the PDF renderer. Update the converter to reproduce the exact preprocessing image; never blindly scale proposal boxes.
- **Image 404 in Label Studio:** Restart Label Studio with `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT` set to the project root. Check the image URL in a browser while Label Studio is running.
- **API import error:** Confirm the API token, project ID, URL and that the labeling config is saved before importing.
