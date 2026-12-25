
import json
from pathlib import Path

from src.cmul8_invoice_extraction.extraction.label_value_extractor import (
    flatten_regions,
    find_label_matches,
    spatial_candidates,
    get_candidate_text,
    is_valid_candidate,
)

BASE_DIR = Path.cwd()

DOC_IDS = [
    "kllh0042",
    "pnnp0115",
    "tgmf0040",
]

OCR_DIR = (
    BASE_DIR
    / "artifacts"
    / "development"
    / "ocr"
    / "paddleocr_test"
)


def main():

    for doc_id in DOC_IDS:

        print("\n" + "=" * 70)
        print(f"DOCUMENT: {doc_id}")
        print("=" * 70)

        file_path = OCR_DIR / f"{doc_id}.json"

        with open(file_path, "r", encoding="utf-8") as file:
            ocr_data = json.load(file)

        regions = flatten_regions(ocr_data)
        matches = find_label_matches(regions)

        print("\nDETECTED LABELS")

        for match in matches:

            print(
                f"\nField: {match['field']}"
                f"\nLabel: {match['label']}"
                f"\nOCR text: {match['region']['text']}"
                f"\nBox: {match['box']}"
            )

            inline = (
                match["all_tokens"][match["end_token"]:]
            )

            print(f"Inline tokens: {inline}")

            print("\nSPATIAL CANDIDATES")

            candidates = spatial_candidates(
                match,
                regions,
            )

            if not candidates:
                print("No spatial candidates found.")

            for candidate in candidates:

                region = candidate["region"]

                value = get_candidate_text(
                    region,
                    match["field"],
                )

                valid = (
                    is_valid_candidate(
                        match["field"],
                        value,
                    )
                    if value
                    else False
                )

                print(
                    f"Text: {region['text']}"
                    f"\nBox: {region['box']}"
                    f"\nDirection: {candidate['direction']}"
                    f"\nDistance: {candidate['distance']}"
                    f"\nExtracted value: {value}"
                    f"\nValid: {valid}"
                    f"\n"
                )


if __name__ == "__main__":
    main()
