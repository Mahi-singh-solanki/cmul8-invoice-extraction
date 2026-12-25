
import json
from pathlib import Path

from src.cmul8_invoice_extraction.extraction.label_value_extractor import (
    extract_fields,
)
from src.cmul8_invoice_extraction.evaluation import evaluate_extraction as evaluator


ROOT = Path(__file__).resolve().parents[3]

ANNOTATION_DIR = ROOT / "data/raw/annotations"

ENGINE_DIRS = {
    "tesseract": ROOT / "artifacts/development/ocr/tesseract",
    "paddleocr": ROOT / "artifacts/development/ocr/paddleocr_test",
}

OUTPUT_DIR = ROOT / "artifacts/development/engine_comparison"

DOCUMENT_IDS = [
    "kllh0042",
    "pnnp0115",
    "tgmf0040",
]
FIELD_NAMES = [
    "Invoice_number",
    "Invoice_date",
    "due_date",
    "Purchase_order",
    "total_amount",
    "amount_due",
    "total_tax_amount",
]

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def prepare_predictions(engine_name, ocr_dir):

    prediction_dir = OUTPUT_DIR / engine_name / "predictions"

    print(f"\nGenerating {engine_name} predictions...")

    for document_id in DOCUMENT_IDS:

        ocr_path = ocr_dir / f"{document_id}.json"

        if not ocr_path.exists():
            raise FileNotFoundError(
                f"Missing {engine_name} OCR output: {ocr_path}"
            )

        ocr_data = load_json(ocr_path)

        predictions = extract_fields(ocr_data)

        save_json(
            {"predictions": predictions},
            prediction_dir / f"{document_id}.json",
        )

        print(f"[DONE] {document_id}")

    return prediction_dir


def evaluate_engine(engine_name, ocr_dir, prediction_dir):

    evaluator.OCR_DIR = ocr_dir
    evaluator.PREDICTION_DIR = prediction_dir
    evaluator.ANNOTATION_DIR = ANNOTATION_DIR

    all_details = []

    print(f"\nEvaluating {engine_name}...")

    for document_id in DOCUMENT_IDS:

        result = evaluator.evaluate_document(document_id)

        all_details.extend(result["details"])

        print(
            f"[DONE] {document_id} | "
            f"GT: {result['annotation_count']} | "
            f"Predictions: {result['prediction_count']}"
        )

    return evaluator.calculate_metrics(all_details)


def main():

    print("=" * 65)
    print("CONTROLLED OCR ENGINE COMPARISON")
    print("=" * 65)

    results = {}

    for engine_name, ocr_dir in ENGINE_DIRS.items():

        prediction_dir = prepare_predictions(
            engine_name,
            ocr_dir,
        )

        metrics = evaluate_engine(
            engine_name,
            ocr_dir,
            prediction_dir,
        )

        results[engine_name] = metrics
        print(f"\nDEBUG: {engine_name} metric structure")

        for field, values in metrics.items():
            print(f"{field}: {values}")

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    for field in FIELD_NAMES:
        tess = results["tesseract"][field]
        paddle = results["paddleocr"][field]

        print(f"\n{field}")
        print("-" * 65)

        print(
        f"{'Metric':<25}"
        f"{'Tesseract':>15}"
        f"{'PaddleOCR':>15}"
    )

        metrics_to_compare = [
        ("Value precision", "value_precision"),
        ("Value recall", "value_recall"),
        ("Value F1", "value_f1"),
        ("Localization precision", "localization_precision"),
        ("Localization recall", "localization_recall"),
        ("Localization F1", "localization_f1"),
        ("Joint value-IoU accuracy", "joint_value_iou_accuracy"),
    ]

        for label, key in metrics_to_compare:
            print(
            f"{label:<25}"
            f"{tess[key]:>15.4f}"
            f"{paddle[key]:>15.4f}"
        )

        print(
        f"{'GT references':<25}"
        f"{tess['references']:>15}"
        f"{paddle['references']:>15}"
    )

    report_path = OUTPUT_DIR / "comparison_results.json"

    save_json(results, report_path)

    print("\nComparison saved to:")
    print(report_path)


if __name__ == "__main__":
    main()
