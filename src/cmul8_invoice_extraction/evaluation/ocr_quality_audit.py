
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OCR_DIR = PROJECT_ROOT / "artifacts" / "development" / "ocr"
REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"

EXPECTED_DOCUMENT_COUNT = 200
LOW_CONFIDENCE_THRESHOLD = 50.0


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def audit_document(path: Path) -> dict[str, Any]:

    result = {
        "document_id": path.stem,
        "valid": False,
        "total_pages": 0,
        "empty_pages": 0,
        "total_regions": 0,
        "total_words": 0,
        "average_word_confidence": None,
        "low_confidence_words": 0,
        "low_confidence_percentage": 0.0,
        "processing_errors": 0,
        "issues": [],
    }

    try:
        data = load_json(path)

        if not isinstance(data, dict):
            raise ValueError("JSON root must be an object.")

        if not isinstance(data.get("pages"), list):
            raise ValueError("Missing or invalid pages array.")

        if not isinstance(data.get("errors"), list):
            raise ValueError("Missing or invalid errors array.")

        result["processing_errors"] = len(data["errors"])

        confidences = []

        result["total_pages"] = len(data["pages"])

        for page in data["pages"]:

            if not isinstance(page, dict):
                result["issues"].append("Invalid page entry.")
                continue

            regions = page.get("regions")

            if not isinstance(regions, list):
                result["issues"].append(
                    f"Page {page.get('page')} has invalid regions."
                )
                continue

            if not regions:
                result["empty_pages"] += 1

            result["total_regions"] += len(regions)

            for region in regions:

                if not isinstance(region, dict):
                    result["issues"].append("Invalid region entry.")
                    continue

                words = region.get("words")

                if not isinstance(words, list):
                    result["issues"].append(
                        f"Page {page.get('page')} has region "
                        "without a valid words array."
                    )
                    continue

                for word in words:

                    if not isinstance(word, dict):
                        result["issues"].append("Invalid word entry.")
                        continue

                    confidence = word.get("confidence")
                    box = word.get("box")
                    text = word.get("text")

                    if not isinstance(text, str) or not text.strip():
                        result["issues"].append("Empty or invalid word text.")
                        continue

                    if (
                        not isinstance(box, list)
                        or len(box) != 4
                        or not all(
                            isinstance(value, (int, float))
                            for value in box
                        )
                    ):
                        result["issues"].append(
                            "Invalid word bounding box."
                        )
                        continue

                    if box[2] <= box[0] or box[3] <= box[1]:
                        result["issues"].append(
                            "Invalid bounding box dimensions."
                        )
                        continue

                    if not isinstance(confidence, (int, float)):
                        result["issues"].append(
                            "Invalid word confidence."
                        )
                        continue

                    result["total_words"] += 1
                    confidences.append(float(confidence))

                    if confidence < LOW_CONFIDENCE_THRESHOLD:
                        result["low_confidence_words"] += 1

        if confidences:
            result["average_word_confidence"] = round(
                mean(confidences), 2
            )

            result["low_confidence_percentage"] = round(
                result["low_confidence_words"]
                / len(confidences) * 100,
                2,
            )

        if result["total_pages"] == 0:
            result["issues"].append("Document has no pages.")

        result["valid"] = len(result["issues"]) == 0

    except Exception as exc:
        result["issues"].append(str(exc))

    return result


def run_audit(
    ocr_dir: Path = OCR_DIR,
    report_dir: Path = REPORT_DIR,
) -> dict[str, Any]:

    ocr_dir = Path(ocr_dir)
    report_dir = Path(report_dir)

    report_dir.mkdir(parents=True, exist_ok=True)

    if not ocr_dir.exists():
        raise FileNotFoundError(
            f"OCR directory does not exist: {ocr_dir}"
        )

    json_files = sorted(
        path for path in ocr_dir.glob("*.json")
        if path.name != "batch_summary.json"
    )

    document_results = [
        audit_document(path)
        for path in json_files
    ]

    total_pages = sum(
        item["total_pages"] for item in document_results
    )

    total_regions = sum(
        item["total_regions"] for item in document_results
    )

    total_words = sum(
        item["total_words"] for item in document_results
    )

    low_confidence_words = sum(
        item["low_confidence_words"]
        for item in document_results
    )

    all_confidences = []

    for item in document_results:
        if item["average_word_confidence"] is not None:
            # Re-read word confidence values for global average.
            path = ocr_dir / f"{item['document_id']}.json"
            data = load_json(path)

            for page in data.get("pages", []):
                for region in page.get("regions", []):
                    for word in region.get("words", []):
                        confidence = word.get("confidence")
                        if isinstance(confidence, (int, float)):
                            all_confidences.append(float(confidence))

    valid_documents = sum(
        item["valid"] for item in document_results
    )

    empty_pages = sum(
        item["empty_pages"] for item in document_results
    )

    documents_with_errors = sum(
        item["processing_errors"] > 0
        for item in document_results
    )

    summary = {
        "expected_documents": EXPECTED_DOCUMENT_COUNT,
        "ocr_json_files_found": len(json_files),
        "valid_documents": valid_documents,
        "invalid_documents": len(document_results) - valid_documents,
        "missing_document_outputs": max(
            0, EXPECTED_DOCUMENT_COUNT - len(json_files)
        ),
        "total_pages": total_pages,
        "empty_pages": empty_pages,
        "total_regions": total_regions,
        "total_words": total_words,
        "average_word_confidence": (
            round(mean(all_confidences), 2)
            if all_confidences else None
        ),
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "low_confidence_words": low_confidence_words,
        "low_confidence_percentage": (
            round(low_confidence_words / total_words * 100, 2)
            if total_words else 0.0
        ),
        "documents_with_processing_errors": documents_with_errors,
        "documents": document_results,
    }

    json_path = report_dir / "ocr_quality_summary.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    csv_path = report_dir / "ocr_quality_details.csv"

    csv_columns = [
        "document_id",
        "valid",
        "total_pages",
        "empty_pages",
        "total_regions",
        "total_words",
        "average_word_confidence",
        "low_confidence_words",
        "low_confidence_percentage",
        "processing_errors",
        "issues",
    ]

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_columns,
        )

        writer.writeheader()

        for item in document_results:
            row = {
                **item,
                "issues": " | ".join(item["issues"]),
            }

            writer.writerow({
                key: row[key] for key in csv_columns
            })

    print("\n========== OCR QUALITY AUDIT ==========")
    print(f"Expected documents: {EXPECTED_DOCUMENT_COUNT}")
    print(f"OCR JSON files: {len(json_files)}")
    print(f"Valid documents: {valid_documents}")
    print(f"Invalid documents: {len(document_results) - valid_documents}")
    print(f"Missing outputs: {summary['missing_document_outputs']}")
    print(f"Total pages: {total_pages}")
    print(f"Empty pages: {empty_pages}")
    print(f"Total regions: {total_regions}")
    print(f"Total words: {total_words}")
    print(
        "Average word confidence: "
        f"{summary['average_word_confidence']}"
    )
    print(
        "Low-confidence words: "
        f"{low_confidence_words} "
        f"({summary['low_confidence_percentage']}%)"
    )
    print(f"Documents with processing errors: {documents_with_errors}")

    print("\nReports saved:")
    print(json_path)
    print(csv_path)

    return summary


if __name__ == "__main__":
    run_audit()
