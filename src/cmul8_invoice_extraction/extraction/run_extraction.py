
import argparse
import json
from pathlib import Path

from src.cmul8_invoice_extraction.extraction.label_value_extractor import (
    extract_fields,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = PROJECT_ROOT / "data" / "splits" / "assignment_split.json"


def load_document_ids(split):
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if split == "development":
        ids = manifest["train_document_ids"]
        expected = 200
    elif split == "test":
        ids = manifest["test_document_ids"]
        expected = 150
    else:
        raise ValueError("Split must be development or test")

    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Invalid {split} split")

    return ids


def run_extraction(split, ocr_dir, output_dir):
    ocr_dir = Path(ocr_dir)
    output_dir = Path(output_dir)

    document_ids = load_document_ids(split)
    output_dir.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = []

    for index, document_id in enumerate(document_ids, start=1):
        ocr_path = ocr_dir / f"{document_id}.json"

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

            output_path = output_dir / f"{document_id}.json"

            with output_path.open("w", encoding="utf-8") as file:
                json.dump(output, file, indent=4, ensure_ascii=False)

            successful += 1
            status = "SUCCESS"

        except Exception as error:
            failed.append({
                "document_id": document_id,
                "error": str(error),
            })
            status = "FAILED"

        print(f"[{index}/{len(document_ids)}] {document_id} - {status}")

    summary = {
        "split": split,
        "expected_documents": len(document_ids),
        "successful_documents": successful,
        "failed_documents": failed,
    }

    summary_path = output_dir / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Expected: {len(document_ids)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development",
    )

    parser.add_argument("--ocr-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    run_extraction(
        split=args.split,
        ocr_dir=args.ocr_dir,
        output_dir=args.output_dir,
    )
