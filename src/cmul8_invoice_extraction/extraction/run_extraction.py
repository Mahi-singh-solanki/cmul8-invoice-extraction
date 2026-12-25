
import json
from pathlib import Path

from src.cmul8_invoice_extraction.extraction.label_value_extractor import (
    extract_fields,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OCR_DIR = PROJECT_ROOT / "artifacts" / "development" / "ocr" / "paddleocr"
MANIFEST_PATH = PROJECT_ROOT / "data" / "splits" / "assignment_split.json"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "development" / "predictions" / "paddleocr"


def load_train_ids():
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    train_ids = manifest["train_document_ids"]
    test_ids = set(manifest["test_document_ids"])

    if len(train_ids) != 200 or len(set(train_ids)) != 200:
        raise ValueError("Invalid development split.")

    if set(train_ids) & test_ids:
        raise ValueError("Train/test overlap detected.")

    return train_ids


def run_extraction():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ids = load_train_ids()

    successful = 0
    failed = []

    for index, document_id in enumerate(train_ids, start=1):
        ocr_path = OCR_DIR / f"{document_id}.json"

        if not ocr_path.exists():
            failed.append({
                "document_id": document_id,
                "error": "OCR file missing",
            })
            continue

        try:
            with ocr_path.open("r", encoding="utf-8") as file:
                ocr_data = json.load(file)

            predictions = extract_fields(ocr_data)

            output = {
                "document_id": document_id,
                "predictions": predictions,
            }

            output_path = OUTPUT_DIR / f"{document_id}.json"

            with output_path.open("w", encoding="utf-8") as file:
                json.dump(output, file, indent=4, ensure_ascii=False)

            successful += 1

        except Exception as error:
            failed.append({
                "document_id": document_id,
                "error": str(error),
            })

        print(
            f"[{index}/200] {document_id} "
            f"- {'SUCCESS' if document_id not in {
                item['document_id'] for item in failed
            } else 'FAILED'}"
        )

    summary = {
        "expected_documents": 200,
        "successful_documents": successful,
        "failed_documents": failed,
    }

    summary_path = OUTPUT_DIR / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Expected documents: {200}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_extraction()
