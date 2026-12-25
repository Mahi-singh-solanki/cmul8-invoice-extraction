
import json
from pathlib import Path

from cmul8_invoice_extraction.extraction.label_value_extractor import (
    extract_fields,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OCR_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "development"
    / "ocr"
    / "paddleocr"
    / "hgcf0145.json"
)

with OCR_PATH.open("r", encoding="utf-8") as file:
    ocr_data = json.load(file)

results = extract_fields(ocr_data)

print("\nINVOICE NUMBER CANDIDATES:")

for candidate in results["Invoice_number"]:
    print({
        "value": candidate["value"],
        "page": candidate["page"],
        "box": candidate["value_box"],
        "confidence": candidate["confidence"],
    })
