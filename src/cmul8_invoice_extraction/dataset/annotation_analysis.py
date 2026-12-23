
import argparse
import json
import logging

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any



PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_PDF_DIR = PROJECT_ROOT / "data" / "raw" / "invoices"

DEFAULT_ANNOTATION_DIR = PROJECT_ROOT / "data" / "raw" / "annotations"

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "metadata" / "annotation_analysis.json"
)

DEFAULT_INVENTORY = (
    PROJECT_ROOT / "data" / "metadata" / "dataset_inventory.json"
)



logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)



def parse_image_dimensions(
    image_dims: Any
) -> tuple[int, int] | None:
    """
    Parse image dimensions.

    Supports:
        "[2100, 1600, 1]"
        [2100, 1600, 1]

    Returns:
        (width, height) or None.
    """

    try:

        if isinstance(image_dims, str):
            image_dims = json.loads(image_dims)

        if not isinstance(image_dims, list):
            return None

        if len(image_dims) < 2:
            return None

        width = int(image_dims[0])
        height = int(image_dims[1])

        if width <= 0 or height <= 0:
            return None

        return width, height

    except (ValueError, TypeError, json.JSONDecodeError):
        return None



def validate_bbox(
    bbox: Any,
    width: int | None,
    height: int | None
) -> tuple[bool, str | None]:
    """
    Validate bounding box coordinates.

    Expected format:
    {
        "xmin": 100,
        "ymin": 200,
        "xmax": 300,
        "ymax": 400
    }
    """

    if not isinstance(bbox, dict):
        return False, "Bounding box missing or invalid."

    required = ["xmin", "ymin", "xmax", "ymax"]

    if not all(key in bbox for key in required):
        return False, "Missing bounding box coordinates."

    try:

        coordinates = {
            key: float(bbox[key])
            for key in required
        }

    except (ValueError, TypeError):
        return False, "Non-numeric bounding box coordinates."

    xmin = coordinates["xmin"]
    ymin = coordinates["ymin"]
    xmax = coordinates["xmax"]
    ymax = coordinates["ymax"]

    if not all(
        value == value and abs(value) != float("inf")
        for value in coordinates.values()
    ):
        return False, "Bounding box contains non-finite values."

    if xmin < 0 or ymin < 0:
        return False, "Negative bounding box coordinates."

    if xmax <= xmin or ymax <= ymin:
        return False, "Invalid bounding box dimensions."

    if width is not None and xmax > width:
        return False, "Bounding box exceeds image width."

    if height is not None and ymax > height:
        return False, "Bounding box exceeds image height."

    return True, None



def load_pdf_ids(inventory_path: Path) -> set[str]:
    """
    Load document IDs from dataset inventory.
    """

    if not inventory_path.exists():
        raise FileNotFoundError(
            f"Inventory not found: {inventory_path}"
        )

    with inventory_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        inventory = json.load(file)

    return {
        document["document_id"]
        for document in inventory["documents"]
    }



def analyze_annotation(
    annotation_path: Path
) -> dict[str, Any]:
    """
    Analyze one annotation JSON file.
    """

    result = {
        "document_id": annotation_path.stem,
        "filename": annotation_path.name,
        "status": "success",
        "image_width": None,
        "image_height": None,
        "total_fields": 0,
        "field_labels": [],
        "empty_values": 0,
        "missing_labels": 0,
        "invalid_key_boxes": 0,
        "invalid_value_boxes": 0,
        "bbox_errors": [],
        "error": None
    }

    try:

        with annotation_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            annotation = json.load(file)

        if not isinstance(annotation, dict):
            raise ValueError("Annotation root must be a JSON object.")

        # Parse image dimensions
        dimensions = parse_image_dimensions(
            annotation.get("image_dims")
        )

        if dimensions is not None:

            width, height = dimensions

            result["image_width"] = width
            result["image_height"] = height

        else:

            width = None
            height = None

            result["bbox_errors"].append(
                "Invalid or missing image dimensions."
            )

        fields = annotation.get("Fields")

        if not isinstance(fields, list):
            raise ValueError("'Fields' must be a list.")

        result["total_fields"] = len(fields)

        labels = []

        for index, field in enumerate(fields):

            if not isinstance(field, dict):
                result["bbox_errors"].append(
                    f"Field {index}: invalid field object."
                )
                continue

            key_data = field.get("key") or {}
            value_data = field.get("value") or {}

            if not isinstance(key_data, dict):
                key_data = {}

            if not isinstance(value_data, dict):
                value_data = {}

            label = value_data.get("label")

            if label is None or not str(label).strip():

                result["missing_labels"] += 1

            else:

                labels.append(str(label).strip())

            value = value_data.get("tag")

            if value is None or not str(value).strip():

                result["empty_values"] += 1

            # Validate key bounding box
            key_bbox = key_data.get("bbox")

            valid_key, key_error = validate_bbox(
                key_bbox,
                width,
                height
            )

            if not valid_key:

                result["invalid_key_boxes"] += 1

                result["bbox_errors"].append(
                    f"Field {index} key: {key_error}"
                )

            # Validate value bounding box
            value_bbox = value_data.get("bbox")

            valid_value, value_error = validate_bbox(
                value_bbox,
                width,
                height
            )

            if not valid_value:

                result["invalid_value_boxes"] += 1

                result["bbox_errors"].append(
                    f"Field {index} value: {value_error}"
                )

        result["field_labels"] = labels

    except Exception as error:

        result["status"] = "failed"
        result["error"] = str(error)

        logger.warning(
            "Unable to analyze %s: %s",
            annotation_path.name,
            error
        )

    return result



def generate_annotation_analysis(
    pdf_dir: Path,
    annotation_dir: Path,
    inventory_path: Path,
    output_path: Path
) -> dict[str, Any]:

    pdf_dir = pdf_dir.resolve()
    annotation_dir = annotation_dir.resolve()
    inventory_path = inventory_path.resolve()
    output_path = output_path.resolve()

    if not pdf_dir.is_dir():
        raise NotADirectoryError(
            f"PDF directory not found: {pdf_dir}"
        )

    if not annotation_dir.is_dir():
        raise NotADirectoryError(
            f"Annotation directory not found: {annotation_dir}"
        )

    # Load PDF IDs
    pdf_ids = load_pdf_ids(inventory_path)

    # Find all annotation JSON files
    annotation_files = sorted(
        path
        for path in annotation_dir.rglob("*.json")
        if path.is_file()
    )

    if not annotation_files:
        raise FileNotFoundError(
            "No annotation JSON files found."
        )

    logger.info(
        "Found %d annotation JSON files.",
        len(annotation_files)
    )

    # Detect duplicate annotation document IDs
    annotation_id_paths = defaultdict(list)

    for path in annotation_files:
        annotation_id_paths[path.stem].append(path)

    duplicate_annotation_ids = {
        document_id: [str(path) for path in paths]
        for document_id, paths in annotation_id_paths.items()
        if len(paths) > 1
    }

    # Analyze every annotation file
    records = []

    for index, path in enumerate(annotation_files, start=1):

        logger.info(
            "Analyzing annotation %d/%d: %s",
            index,
            len(annotation_files),
            path.name
        )

        records.append(
            analyze_annotation(path)
        )

    # Only successful annotation files
    successful_records = [
        record for record in records
        if record["status"] == "success"
    ]

    # Count field labels
    label_occurrences = Counter()

    label_documents = defaultdict(set)

    for record in successful_records:

        for label in record["field_labels"]:

            label_occurrences[label] += 1

            label_documents[label].add(
                record["document_id"]
            )

    # Calculate document-level annotation coverage
    successful_ids = {
        record["document_id"]
        for record in successful_records
    }

    unique_annotation_ids = set(annotation_id_paths)

    missing_annotations = sorted(
        pdf_ids - unique_annotation_ids
    )

    orphan_annotations = sorted(
        unique_annotation_ids - pdf_ids
    )

    # Summary
    summary = {

        "total_pdf_documents": len(pdf_ids),

        "total_annotation_files": len(annotation_files),

        "successfully_parsed_annotations": len(
            successful_records
        ),

        "failed_annotations": (
            len(records) - len(successful_records)
        ),

        "documents_with_annotations": len(
            pdf_ids & unique_annotation_ids
        ),

        "documents_without_annotations": len(
            missing_annotations
        ),

        "orphan_annotation_files": len(
            orphan_annotations
        ),

        "duplicate_annotation_id_groups": len(
            duplicate_annotation_ids
        ),

        "total_annotated_fields": sum(
            record["total_fields"]
            for record in successful_records
        ),

        "unique_field_labels": len(label_occurrences),

        "empty_values": sum(
            record["empty_values"]
            for record in successful_records
        ),

        "missing_labels": sum(
            record["missing_labels"]
            for record in successful_records
        ),

        "invalid_key_boxes": sum(
            record["invalid_key_boxes"]
            for record in successful_records
        ),

        "invalid_value_boxes": sum(
            record["invalid_value_boxes"]
            for record in successful_records
        )
    }

    # Label statistics
    label_statistics = []

    for label, count in label_occurrences.most_common():

        label_statistics.append({

            "label": label,

            "total_occurrences": count,

            "documents_containing_label": len(
                label_documents[label]
            )

        })

    # Final report
    report = {

        "project": "CMUL8 Invoice Understanding and Extraction",

        "annotation_directory": str(annotation_dir),

        "summary": summary,

        "field_statistics": label_statistics,

        "missing_annotations": missing_annotations,

        "orphan_annotations": orphan_annotations,

        "duplicate_annotation_ids": duplicate_annotation_ids,

        "documents": records

    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("-----------------------------------")
    logger.info("ANNOTATION ANALYSIS COMPLETED")
    logger.info("-----------------------------------")

    for key, value in summary.items():
        logger.info("%s: %s", key, value)

    logger.info("Output saved to: %s", output_path)

    return report


def main():

    parser = argparse.ArgumentParser(
        description="Analyze invoice ground-truth annotations."
    )

    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=DEFAULT_PDF_DIR
    )

    parser.add_argument(
        "--annotation-dir",
        type=Path,
        default=DEFAULT_ANNOTATION_DIR
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_INVENTORY
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    args = parser.parse_args()

    try:

        generate_annotation_analysis(
            pdf_dir=args.pdf_dir,
            annotation_dir=args.annotation_dir,
            inventory_path=args.inventory,
            output_path=args.output
        )

    except Exception as error:

        logger.error(
            "Annotation analysis failed: %s",
            error
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()
