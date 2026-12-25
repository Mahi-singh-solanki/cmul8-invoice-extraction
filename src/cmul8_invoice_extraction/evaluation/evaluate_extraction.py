
import csv
import json
import time
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT = "test"

OCR_DIR = PROJECT_ROOT / "artifacts" / SPLIT / "ocr" / "paddleocr"

PREDICTION_DIR = (
    PROJECT_ROOT / "artifacts" / SPLIT / "final" / "predictions"
)

ANNOTATION_DIR = PROJECT_ROOT / "data" / "raw" / "annotations"

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "splits" / "assignment_split.json"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "evaluation" / SPLIT / "final"
)
FIELDS = [
    "Invoice_number",
    "Invoice_date",
    "due_date",
    "Purchase_order",
    "total_amount",
    "amount_due",
    "total_tax_amount",
]

IOU_THRESHOLD = 0.50



def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_value(value):
    if value is None:
        return ""

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(value).upper().strip()
    )


def bbox_to_list(bbox):
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return [float(x) for x in bbox]

    if isinstance(bbox, dict):
        required = ["xmin", "ymin", "xmax", "ymax"]

        if all(key in bbox for key in required):
            return [float(bbox[key]) for key in required]

    return None


def calculate_iou(box_a, box_b):
    if not box_a or not box_b:
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_document_ids(split="test"):
    manifest = load_json(MANIFEST_PATH)

    if split == "development":
        ids = manifest["train_document_ids"]
    elif split == "test":
        ids = manifest["test_document_ids"]
    else:
        raise ValueError("Split must be development or test")

    expected = 200 if split == "development" else 150

    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Invalid {split} split")

    return ids


def get_annotations(annotation_data, ocr_data):
    """
    Read the actual annotation structure:

    Fields[].value.label
    Fields[].value.tag
    Fields[].value.bbox

    The provided annotation schema does not contain page numbers.
    """

    image_dims = annotation_data["image_dims"]

    if isinstance(image_dims, str):
        image_dims = json.loads(image_dims)

    original_height = float(image_dims[0])
    original_width = float(image_dims[1])

    annotations = []

    for field in annotation_data.get("Fields", []):
        value = field.get("value", {})

        label = value.get("label")
        ground_truth = value.get("tag")
        bbox = bbox_to_list(value.get("bbox"))

        if label not in FIELDS:
            continue

        if not ground_truth:
            continue

        if bbox is None:
            continue

        annotations.append({
            "field": label,
            "value": str(ground_truth),
            "bbox": bbox,
            "page": None,
        })

    return annotations


def get_predictions(prediction_data):
    predictions = []

    for field_name, candidates in prediction_data.get(
        "predictions", {}
    ).items():

        if field_name not in FIELDS:
            continue

        for candidate in candidates:
            bbox = bbox_to_list(candidate.get("value_box"))

            if bbox is None:
                continue

            predictions.append({
                "field": field_name,
                "value": str(candidate.get("value", "")),
                "bbox": bbox,
                "page": int(candidate.get("page", 1)),
                "confidence": candidate.get("confidence"),
            })

    return predictions



def match_instances(annotations, predictions):
    """
    Value matching:
    - Same field and normalized value.
    - One-to-one matching.
    - Each annotation and prediction can match only once.

    Localization matching is handled separately because
    annotation page numbers are unavailable.
    """

    candidates = []

    for ai, annotation in enumerate(annotations):
        for pi, prediction in enumerate(predictions):
            if annotation["field"] != prediction["field"]:
                continue

            gt_value = normalize_value(annotation["value"])
            pred_value = normalize_value(prediction["value"])

            if gt_value and gt_value == pred_value:
                candidates.append({
                    "annotation_index": ai,
                    "prediction_index": pi,
                })

    used_annotations = set()
    used_predictions = set()
    matches = []

    for candidate in candidates:
        ai = candidate["annotation_index"]
        pi = candidate["prediction_index"]

        if ai in used_annotations or pi in used_predictions:
            continue

        used_annotations.add(ai)
        used_predictions.add(pi)

        matches.append({
            "annotation": annotations[ai],
            "prediction": predictions[pi],
            "iou": calculate_iou(
                annotations[ai]["bbox"],
                predictions[pi]["bbox"],
            ),
        })

    return matches, used_annotations, used_predictions




def evaluate_document(document_id):
    annotation_path = ANNOTATION_DIR / f"{document_id}.json"
    prediction_path = PREDICTION_DIR / f"{document_id}.json"
    ocr_path = OCR_DIR / f"{document_id}.json"

    for path in (annotation_path, prediction_path, ocr_path):
        if not path.exists():
            raise FileNotFoundError(path)

    annotation_data = load_json(annotation_path)
    prediction_data = load_json(prediction_path)
    ocr_data = load_json(ocr_path)

    annotations = get_annotations(annotation_data, ocr_data)
    predictions = get_predictions(prediction_data)

    matches, used_annotations, used_predictions = match_instances(
        annotations,
        predictions,
    )

    details = []

    # Correct value matches
    for match in matches:
        gt = match["annotation"]
        pred = match["prediction"]
        iou = match["iou"]

        details.append({
            "document_id": document_id,
            "field": gt["field"],
            "ground_truth": gt["value"],
            "prediction": pred["value"],
            "value_correct": True,
            "ground_truth_page": None,
            "predicted_page": pred["page"],
            "page_correct": None,
            "iou": round(iou, 4),
            "joint_value_iou_correct": iou >= IOU_THRESHOLD,
            "joint_value_page_iou_correct": None,
            "status": "correct",
            "localization_correct": iou >= IOU_THRESHOLD,
            "ground_truth_bbox": gt["bbox"],
            "prediction_bbox": pred["bbox"],
        })

    # Unmatched annotations: missed references
    for index, gt in enumerate(annotations):
        if index not in used_annotations:
            details.append({
                "document_id": document_id,
                "field": gt["field"],
                "ground_truth": gt["value"],
                "prediction": None,
                "value_correct": False,
                "ground_truth_page": None,
                "predicted_page": None,
                "page_correct": None,
                "iou": 0.0,
                "joint_value_iou_correct": False,
                "joint_value_page_iou_correct": None,
                "status": "missed",
                "localization_correct": False,
                "ground_truth_bbox": gt["bbox"],
                "prediction_bbox": None,
            })

    # Unmatched predictions: incorrect values or false positives
    for index, pred in enumerate(predictions):
        if index not in used_predictions:
            details.append({
                "document_id": document_id,
                "field": pred["field"],
                "ground_truth": None,
                "prediction": pred["value"],
                "value_correct": False,
                "ground_truth_page": None,
                "predicted_page": pred["page"],
                "page_correct": None,
                "iou": 0.0,
                "joint_value_iou_correct": False,
                "joint_value_page_iou_correct": None,
                "status": "false_positive",
                "localization_correct": False,
                "ground_truth_bbox": None,
                "prediction_bbox": pred["bbox"],
            })

    return {
        "annotation_count": len(annotations),
        "prediction_count": len(predictions),
        "details": details,
    }


def calculate_metrics(details):
    metrics = {}

    for field_name in FIELDS:
        rows = [
            row for row in details
            if row["field"] == field_name
        ]

        correct = sum(
            row["status"] == "correct" for row in rows
        )
        incorrect = sum(
            row["status"] == "incorrect" for row in rows
        )
        missed = sum(
            row["status"] == "missed" for row in rows
        )
        false_positive = sum(
            row["status"] == "false_positive" for row in rows
        )

        # Value extraction metrics
        tp = correct
        fp = incorrect + false_positive
        fn = incorrect + missed

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        reference_count = correct + incorrect + missed
        prediction_count = correct + incorrect + false_positive

        
        # Localization metrics
        # Only value-correct matches are eligible for
        # localization scoring because annotation page
        # numbers are unavailable.

        localized_tp = sum(
            row["status"] == "correct"
            and row["iou"] >= IOU_THRESHOLD
            for row in rows
        )

        localization_fp = prediction_count - localized_tp
        localization_fn = reference_count - localized_tp

        localization_precision = (
            localized_tp / (localized_tp + localization_fp)
            if localized_tp + localization_fp else 0.0
        )

        localization_recall = (
            localized_tp / (localized_tp + localization_fn)
            if localized_tp + localization_fn else 0.0
        )

        localization_f1 = (
            2 * localization_precision * localization_recall
            / (localization_precision + localization_recall)
            if localization_precision + localization_recall
            else 0.0
        )

        joint_correct = localized_tp

        matched_rows = [
            row for row in rows
            if row["status"] == "correct"
        ]


        metrics[field_name] = {
            "references": reference_count,
            "predictions": prediction_count,

            "correct_values": correct,
            "incorrect_values": incorrect,
            "missed": missed,
            "false_positive": false_positive,

            "value_precision": round(precision, 4),
            "value_recall": round(recall, 4),
            "value_f1": round(f1, 4),

            "normalized_value_accuracy": round(
                correct / reference_count, 4
            ) if reference_count else 0.0,

            "localization_tp": localized_tp,
            "localization_fp": localization_fp,
            "localization_fn": localization_fn,

            "localization_precision": round(
                localization_precision, 4
            ),
            "localization_recall": round(
                localization_recall, 4
            ),
            "localization_f1": round(
                localization_f1, 4
            ),

            "mean_matched_iou": round(
                sum(row["iou"] for row in matched_rows)
                / len(matched_rows), 4
            ) if matched_rows else 0.0,

            "joint_correct": joint_correct,
            "joint_value_iou_accuracy": round(
                joint_correct / reference_count, 4
            ) if reference_count else 0.0,

            "page_accuracy": None,
            "joint_value_page_iou_accuracy": None,
        }

    return metrics


def write_csv(details, path):
    if not details:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(details[0].keys())
        )
        writer.writeheader()
        writer.writerows(details)


def run_evaluation():
    start_time = time.perf_counter()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_ids = load_document_ids(SPLIT)

    all_details = []
    failed_documents = []

    attempted = len(train_ids)
    completed = 0
    total_annotations = 0
    total_predictions = 0

    for index, document_id in enumerate(train_ids, start=1):
        try:
            result = evaluate_document(document_id)

            all_details.extend(result["details"])
            total_annotations += result["annotation_count"]
            total_predictions += result["prediction_count"]
            completed += 1

            print(f"[{index}/{attempted}] {document_id} - SUCCESS")

        except Exception as error:
            failed_documents.append({
                "document_id": document_id,
                "error": str(error),
            })

            print(f"[{index}/{attempted}] {document_id} - FAILED: {error}")

    metrics = calculate_metrics(all_details)

    elapsed = time.perf_counter() - start_time

    summary = {
        "attempted_documents": attempted,
        "completed_documents": completed,
        "failed_document_count": len(failed_documents),
        "failed_documents": failed_documents,
        "scored_documents": completed,
        "total_annotations": total_annotations,
        "total_predictions": total_predictions,
        "processing_time_seconds": round(elapsed, 2),        
        "joint_iou_threshold": IOU_THRESHOLD,
        "page_metric_status": (
            "Unavailable: annotation JSON does not contain page numbers."
        ),
        "metrics": metrics,
    }

    summary_path = REPORT_DIR / "extraction_evaluation.json"
    details_path = REPORT_DIR / "extraction_evaluation_details.csv"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    write_csv(all_details, details_path)

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Attempted: {attempted}")
    print(f"Completed: {completed}")
    print(f"Failed: {len(failed_documents)}")

    for field, result in metrics.items():
        print(f"\n========== {field} ==========")

        print("Value Precision:", result["value_precision"])
        print("Value Recall:", result["value_recall"])
        print("Value F1:", result["value_f1"])

        print(
        "Normalized Value Accuracy:",
        result["normalized_value_accuracy"]
    )

        print(
        "Localization Precision:",
        result["localization_precision"]
    )

        print(
        "Localization Recall:",
        result["localization_recall"]
    )

        print(
        "Localization F1:",
        result["localization_f1"]
    )

        print(
        "Mean IoU:",
        result["mean_matched_iou"]
    )

        print(
        "Joint Value + IoU Accuracy:",
        result["joint_value_iou_accuracy"]
    )

if __name__ == "__main__":
    run_evaluation()
