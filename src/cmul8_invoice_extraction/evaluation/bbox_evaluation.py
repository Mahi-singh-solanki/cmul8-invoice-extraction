
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def calculate_iou(box_a, box_b):
    """Calculate Intersection over Union between two bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)
    intersection = intersection_width * intersection_height

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def bbox_to_list(bbox):
    """Convert annotation bbox dictionary to [xmin, ymin, xmax, ymax]."""
    if not isinstance(bbox, dict):
        return None

    required = ["xmin", "ymin", "xmax", "ymax"]

    if not all(key in bbox for key in required):
        return None

    return [bbox[key] for key in required]


def scale_bbox(box, original_width, original_height,
               target_width, target_height):
    """Scale annotation coordinates to OCR image dimensions."""
    if original_width <= 0 or original_height <= 0:
        raise ValueError("Original image dimensions must be positive.")

    scale_x = target_width / original_width
    scale_y = target_height / original_height

    return [
        box[0] * scale_x,
        box[1] * scale_y,
        box[2] * scale_x,
        box[3] * scale_y
    ]


def normalize_text(text):
    """
    Normalize text for comparison.
    Removes spaces and punctuation but preserves letters and digits.
    """
    text = str(text).upper()
    return re.sub(r"[^A-Z0-9]", "", text)


def calculate_text_similarity(ground_truth, ocr_text):
    """
    Compare ground truth against OCR text.

    Searches for the best matching substring so that an OCR region
    containing a field label and value can still be evaluated.
    """
    gt = normalize_text(ground_truth)
    ocr = normalize_text(ocr_text)

    if not gt or not ocr:
        return 0.0

    if gt in ocr:
        return 1.0

    # Test OCR substrings around the ground-truth length.
    min_length = max(1, len(gt) - 2)
    max_length = min(len(ocr), len(gt) + 2)

    best_similarity = 0.0

    for window_length in range(min_length, max_length + 1):
        for start in range(len(ocr) - window_length + 1):
            candidate = ocr[start:start + window_length]

            similarity = SequenceMatcher(
                None, gt, candidate
            ).ratio()

            best_similarity = max(best_similarity, similarity)

    return best_similarity


def evaluate_document(
    ocr_path,
    annotation_path,
    page_number=1
):
    with open(ocr_path, "r", encoding="utf-8") as file:
        ocr_data = json.load(file)

    with open(annotation_path, "r", encoding="utf-8") as file:
        annotation_data = json.load(file)

    # Get OCR regions for the requested page.
    page_data = next(
        (
            page for page in ocr_data["pages"]
            if page["page"] == page_number
        ),
        None
    )

    if page_data is None:
        raise ValueError(
            f"Page {page_number} not found in OCR output."
        )

    ocr_regions = page_data["regions"]

    # Annotation image dimensions: [height, width, channels]
    image_dims = json.loads(annotation_data["image_dims"])
    original_height, original_width = image_dims[:2]

    target_width = page_data["width"]
    target_height = page_data["height"]

    annotations = []

    for field in annotation_data.get("Fields", []):
        value = field.get("value", {})
        ground_truth = value.get("tag")
        bbox = bbox_to_list(value.get("bbox"))

        if not ground_truth or bbox is None:
            continue

        scaled_bbox = scale_bbox(
            bbox,
            original_width,
            original_height,
            target_width,
            target_height
        )

        annotations.append({
            "field": value.get("label", "Unknown"),
            "ground_truth": str(ground_truth),
            "bbox": scaled_bbox
        })

    # Generate candidate matches between every annotation and OCR region.
    candidates = []

    for annotation_index, annotation in enumerate(annotations):
        for region_index, region in enumerate(ocr_regions):
            ocr_box = region.get("box")

            if not ocr_box or len(ocr_box) != 4:
                continue

            iou = calculate_iou(annotation["bbox"], ocr_box)

            similarity = calculate_text_similarity(
                annotation["ground_truth"],
                region.get("text", "")
            )

            exact_match = (
                normalize_text(annotation["ground_truth"])
                == normalize_text(region.get("text", ""))
            )

            # Text similarity is weighted more heavily than IoU.
            match_score = (0.70 * similarity) + (0.30 * iou)

            candidates.append({
                "annotation_index": annotation_index,
                "region_index": region_index,
                "iou": iou,
                "similarity": similarity,
                "exact_match": exact_match,
                "match_score": match_score
            })

    # Greedy one-to-one matching: highest scoring pairs first.
    candidates.sort(
        key=lambda item: item["match_score"],
        reverse=True
    )

    assigned_annotations = set()
    assigned_regions = set()
    matches = {}

    for candidate in candidates:
        annotation_index = candidate["annotation_index"]
        region_index = candidate["region_index"]

        if annotation_index in assigned_annotations:
            continue

        if region_index in assigned_regions:
            continue

        # Avoid assigning completely unrelated OCR regions.
        if (
            candidate["similarity"] < 0.35
            and candidate["iou"] < 0.10
        ):
            continue

        matches[annotation_index] = candidate
        assigned_annotations.add(annotation_index)
        assigned_regions.add(region_index)

    # Build evaluation results.
    results = []

    for index, annotation in enumerate(annotations):
        candidate = matches.get(index)

        if candidate is None:
            results.append({
                "field": annotation["field"],
                "ground_truth": annotation["ground_truth"],
                "ocr_text": None,
                "confidence": None,
                "iou": 0.0,
                "text_similarity": 0.0,
                "exact_match": False,
                "status": "no_match"
            })
            continue

        region = ocr_regions[candidate["region_index"]]

        results.append({
            "field": annotation["field"],
            "ground_truth": annotation["ground_truth"],
            "ocr_text": region.get("text", ""),
            "confidence": region.get("confidence", 0),
            "iou": round(candidate["iou"], 4),
            "text_similarity": round(candidate["similarity"], 4),
            "exact_match": candidate["exact_match"],
            "match_score": round(candidate["match_score"], 4),
            "status": "matched"
        })

    matched_results = [
        result for result in results
        if result["status"] == "matched"
    ]

    total_fields = len(results)
    matched_fields = len(matched_results)

    summary = {
        "total_fields": total_fields,
        "matched_fields": matched_fields,
        "unmatched_fields": total_fields - matched_fields,
        "exact_matches": sum(
            result["exact_match"] for result in results
        ),
        "exact_match_rate": (
            sum(result["exact_match"] for result in results)
            / total_fields if total_fields else 0
        ),
        "mean_iou": (
            sum(result["iou"] for result in matched_results)
            / matched_fields if matched_fields else 0
        ),
        "mean_text_similarity": (
            sum(result["text_similarity"] for result in matched_results)
            / matched_fields if matched_fields else 0
        )
    }

    return {
        "document_id": ocr_data.get("document_id"),
        "page": page_number,
        "summary": summary,
        "results": results
    }


if __name__ == "__main__":
    ocr_path = Path(
        "artifacts/development/ocr/ffcy0002.json"
    )

    annotation_path = Path(
        "data/raw/annotations/ffcy0002.json"
    )

    evaluation = evaluate_document(
        ocr_path,
        annotation_path,
        page_number=1
    )

    print(f"\nDocument: {evaluation['document_id']}")
    print(f"Page: {evaluation['page']}")

    print("\n--- Summary ---")

    for key, value in evaluation["summary"].items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n--- Field Results ---")

    for result in evaluation["results"]:
        print(f"\nField: {result['field']}")
        print(f"Ground truth: {result['ground_truth']}")
        print(f"OCR text: {result['ocr_text']}")
        print(f"Exact match: {result['exact_match']}")
        print(f"Text similarity: {result['text_similarity']}")
        print(f"IoU: {result['iou']}")
        print(f"Status: {result['status']}")


def evaluate_dataset(
    ocr_dir,
    annotation_dir,
    document_ids,
    page_number=1,
    output_path=None
):
    """
    Evaluate multiple documents using existing OCR JSON outputs.

    document_ids: list of document IDs from the development split.
    """
    ocr_dir = Path(ocr_dir)
    annotation_dir = Path(annotation_dir)

    dataset_results = []

    for document_id in document_ids:
        ocr_path = ocr_dir / f"{document_id}.json"
        annotation_path = annotation_dir / f"{document_id}.json"

        if not ocr_path.exists():
            print(f"[SKIPPED] OCR output missing: {document_id}")
            continue

        if not annotation_path.exists():
            print(f"[SKIPPED] Annotation missing: {document_id}")
            continue

        try:
            result = evaluate_document(
                ocr_path,
                annotation_path,
                page_number=page_number
            )
            dataset_results.append(result)
            print(f"[DONE] {document_id}")

        except Exception as exc:
            print(f"[ERROR] {document_id}: {exc}")

    # Aggregate metrics across all evaluated fields.
    all_fields = [
        field
        for document in dataset_results
        for field in document["results"]
    ]

    matched_fields = [
        field for field in all_fields
        if field["status"] == "matched"
    ]

    total_fields = len(all_fields)
    total_matched = len(matched_fields)

    summary = {
        "documents_evaluated": len(dataset_results),
        "total_fields": total_fields,
        "matched_fields": total_matched,
        "unmatched_fields": total_fields - total_matched,
        "exact_matches": sum(
            field["exact_match"] for field in all_fields
        ),
        "exact_match_rate": (
            sum(field["exact_match"] for field in all_fields)
            / total_fields if total_fields else 0
        ),
        "mean_text_similarity": (
            sum(field["text_similarity"] for field in matched_fields)
            / total_matched if total_matched else 0
        ),
        "mean_iou": (
            sum(field["iou"] for field in matched_fields)
            / total_matched if total_matched else 0
        )
    }

    output = {
        "summary": summary,
        "documents": dataset_results
    }

    print("\n========== DATASET SUMMARY ==========")

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n========== PER-DOCUMENT RESULTS ==========")

    for document in dataset_results:
        doc_summary = document["summary"]

        print(
            f"{document['document_id']}: "
            f"Exact={doc_summary['exact_matches']}/"
            f"{doc_summary['total_fields']}, "
            f"Similarity={doc_summary['mean_text_similarity']:.4f}, "
            f"IoU={doc_summary['mean_iou']:.4f}"
        )

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=4, ensure_ascii=False)

        print(f"\nSaved evaluation report: {output_path}")

    return output



if __name__ == "__main__":

    # Add nine document IDs from your development split.
    # Do not include documents from the held-out test split.
    SAMPLE_DOCUMENT_IDS = [
            "ffcy0002",
            "lkxd0060",
            "kllh0042",
            "smmk0117",
            "jjly0035",
            "pnnp0115",
            "fzng0129",
            "tgmf0040",
            "hjfp0094",
            "rpbd0105"
        ]

    evaluate_dataset(
        ocr_dir="artifacts/development/ocr",
        annotation_dir="data/raw/annotations",
        document_ids=SAMPLE_DOCUMENT_IDS,
        page_number=1,
        output_path="artifacts/development/evaluation/baseline_report.json"
    )
