
import json
from pathlib import Path

from src.cmul8_invoice_extraction.extraction.label_value_extractor import (
    extract_fields,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OCR_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "development"
    / "ocr"
    / "paddleocr_test"
)

DOCUMENT_IDS = [
    "kllh0042",
    "pnnp0115",
    "tgmf0040",
]

EXPECTED_FIELDS = [
    "Invoice_date",
    "Invoice_number",
    "total_amount",
    "amount_due",
    "Purchase_order",
    "total_tax_amount",
    "due_date",
]


def main():
    print("=" * 60)
    print("PADDLEOCR EXTRACTION COMPATIBILITY TEST")
    print("=" * 60)

    total_candidates = 0

    for doc_id in DOCUMENT_IDS:
        print(f"\n{'=' * 60}")
        print(f"Document: {doc_id}")
        print("=" * 60)

        json_path = OCR_DIR / f"{doc_id}.json"

        if not json_path.exists():
            print(f"Missing OCR output: {json_path}")
            continue

        try:
            with open(json_path, "r", encoding="utf-8") as file:
                ocr_data = json.load(file)

            # Run the existing extraction logic.
            extracted_fields = extract_fields(ocr_data)

            if not isinstance(extracted_fields, dict):
                raise TypeError(
                    "extract_fields() should return a dictionary."
                )

            document_candidates = 0

            for field_name in EXPECTED_FIELDS:
                candidates = extracted_fields.get(field_name, [])

                if not isinstance(candidates, list):
                    print(
                        f"WARNING: Unexpected output type for "
                        f"{field_name}: {type(candidates)}"
                    )
                    continue

                count = len(candidates)
                document_candidates += count

                print(f"\n{field_name}: {count} candidates")

                for candidate in candidates[:5]:
                    if isinstance(candidate, dict):
                        value = candidate.get("value", "")
                        confidence = candidate.get("confidence", "N/A")
                        page = candidate.get("page", "N/A")

                        print(
                            f"  Value: {value} | "
                            f"Confidence: {confidence} | "
                            f"Page: {page}"
                        )
                    else:
                        print(f"  {candidate}")

            total_candidates += document_candidates

            print(
                f"\nTotal candidates for {doc_id}: "
                f"{document_candidates}"
            )

        except Exception as exc:
            print(f"EXTRACTION ERROR for {doc_id}: {exc}")
            raise

    print("\n" + "=" * 60)
    print("EXTRACTION TEST SUMMARY")
    print("=" * 60)
    print(f"Total candidates: {total_candidates}")
    print("PADDLEOCR EXTRACTION TEST COMPLETED")


if __name__ == "__main__":
    main()
