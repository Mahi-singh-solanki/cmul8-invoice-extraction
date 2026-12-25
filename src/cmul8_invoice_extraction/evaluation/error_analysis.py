import csv
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT = "test"

OCR_DIR = (
    PROJECT_ROOT / "artifacts" / SPLIT / "ocr" / "paddleocr"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "evaluation" / SPLIT / "final"
)

from src.cmul8_invoice_extraction.evaluation.evaluate_extraction import (
    FIELDS,
    load_document_ids,
    evaluate_document,
    load_json,
)

OUTPUT_DIR = REPORT_DIR / "error_analysis"


def get_nearby_ocr_text(document_id, target_box, page_number, limit=5):
    """
    Return OCR regions near a prediction or annotation box.

    Annotation page numbers are unavailable, so nearby OCR
    context is retrieved only for predictions with known pages.
    """
    ocr_path = OCR_DIR / f"{document_id}.json"

    if not ocr_path.exists():
        return []

    ocr_data = load_json(ocr_path)
    page_data = None

    for page in ocr_data.get("pages", []):
        if int(page.get("page", 0)) == int(page_number):
            page_data = page
            break

    if page_data is None:
        return []

    x1, y1, x2, y2 = target_box
    target_cx = (x1 + x2) / 2
    target_cy = (y1 + y2) / 2

    nearby = []

    for region in page_data.get("regions", []):
        box = region.get("box")

        if not box or len(box) != 4:
            continue

        rx1, ry1, rx2, ry2 = box
        cx = (rx1 + rx2) / 2
        cy = (ry1 + ry2) / 2

        distance = (
            (cx - target_cx) ** 2 +
            (cy - target_cy) ** 2
        ) ** 0.5

        nearby.append({
            "text": region.get("text", ""),
            "distance": round(distance, 2),
            "box": box,
        })

    nearby.sort(key=lambda item: item["distance"])

    return nearby[:limit]


def analyze_document(document_id):
    result = evaluate_document(document_id)

    analyzed = []

    for row in result["details"]:
        item = dict(row)

        # Only predictions have known page numbers.
        if item["status"] == "false_positive":
            item["nearby_ocr_text"] = get_nearby_ocr_text(
                document_id,
                item["prediction_bbox"],
                item["predicted_page"],
            )

        elif item["status"] == "correct":
            item["nearby_ocr_text"] = get_nearby_ocr_text(
                document_id,
                item["prediction_bbox"],
                item["predicted_page"],
            )

        else:
            # Ground-truth page number is unavailable.
            item["nearby_ocr_text"] = None

        analyzed.append(item)

    return analyzed


def build_field_summary(details):
    summary = {}

    for field in FIELDS:
        rows = [
            row for row in details
            if row["field"] == field
        ]

        counts = Counter(row["status"] for row in rows)

        summary[field] = {
            "correct": counts["correct"],
            "missed": counts["missed"],
            "false_positive": counts["false_positive"],
            "total_records": len(rows),
        }

    return summary


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


def write_summary_csv(path, summary):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "field",
                "correct",
                "missed",
                "false_positive",
                "total_records",
            ],
        )

        writer.writeheader()

        for field, values in summary.items():
            writer.writerow({
                "field": field,
                **values,
            })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    document_ids = load_document_ids(SPLIT)

    all_details = []
    failed_documents = []

    print(f"Starting error analysis for {len(document_ids)} documents")

    for index, document_id in enumerate(document_ids, start=1):
        try:
            details = analyze_document(document_id)
            all_details.extend(details)

            print(
                f"[{index}/{len(document_ids)}] "
                f"{document_id}: SUCCESS"
            )

        except Exception as error:
            failed_documents.append({
                "document_id": document_id,
                "error": str(error),
            })

            print(
                f"[{index}/{len(document_ids)}] "
                f"{document_id}: FAILED - {error}"
            )

    false_positives = [
        row for row in all_details
        if row["status"] == "false_positive"
    ]

    missed_fields = [
        row for row in all_details
        if row["status"] == "missed"
    ]

    correct_predictions = [
        row for row in all_details
        if row["status"] == "correct"
    ]

    field_summary = build_field_summary(all_details)

    report = {
        "attempted_documents": len(document_ids),
        "completed_documents": (
            len(document_ids) - len(failed_documents)
        ),
        "failed_documents": failed_documents,
        "total_records": len(all_details),
        "correct_predictions": len(correct_predictions),
        "missed_fields": len(missed_fields),
        "false_positives": len(false_positives),
        "field_summary": field_summary,
    }

    with (OUTPUT_DIR / "error_analysis.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    write_jsonl(
        OUTPUT_DIR / "false_positives.jsonl",
        false_positives,
    )

    write_jsonl(
        OUTPUT_DIR / "missed_fields.jsonl",
        missed_fields,
    )

    write_jsonl(
        OUTPUT_DIR / "correct_predictions.jsonl",
        correct_predictions,
    )

    write_summary_csv(
        OUTPUT_DIR / "field_summary.csv",
        field_summary,
    )

    print("\n========== ERROR ANALYSIS SUMMARY ==========")

    for field, values in field_summary.items():
        print(f"\n{field}")
        print(f"Correct: {values['correct']}")
        print(f"Missed: {values['missed']}")
        print(f"False positives: {values['false_positive']}")

    print("\nReports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
