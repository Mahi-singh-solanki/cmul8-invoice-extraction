
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter


REQUIRED_COORDS = ["xmin", "ymin", "xmax", "ymax"]


def parse_image_dims(raw_dims):
    """
    Expected format:
        "[1688, 2186, 1]"
        or [1688, 2186, 1]

    Assumes [height, width, channels].
    """
    if isinstance(raw_dims, str):
        raw_dims = json.loads(raw_dims)

    if not isinstance(raw_dims, (list, tuple)) or len(raw_dims) < 2:
        raise ValueError(f"Invalid image_dims: {raw_dims}")

    height = int(raw_dims[0])
    width = int(raw_dims[1])

    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {raw_dims}")

    return height, width



def validate_bbox(bbox, width, height):

    if bbox is None:
        return ["bbox_missing"]

    if not isinstance(bbox, dict):
        return ["bbox_invalid_type"]

    missing_coords = [
        coord for coord in REQUIRED_COORDS
        if coord not in bbox
    ]

    if missing_coords:
        return ["missing_coordinates"]

    coords = {}

    for key in REQUIRED_COORDS:
        try:
            value = float(bbox[key])

            if not math.isfinite(value):
                return [f"non_finite_{key}"]

            coords[key] = value

        except (TypeError, ValueError):
            return [f"non_numeric_{key}"]

    xmin = coords["xmin"]
    ymin = coords["ymin"]
    xmax = coords["xmax"]
    ymax = coords["ymax"]

    errors = []

    if xmin < 0 or ymin < 0:
        errors.append("negative_coordinates")

    if xmax <= xmin or ymax <= ymin:
        errors.append("invalid_box_dimensions")

    if xmax > width:
        errors.append("exceeds_image_width")

    if ymax > height:
        errors.append("exceeds_image_height")

    return errors



def audit_annotation(json_path):
    """
    Audit all key and value boxes in one annotation file.
    """
    results = []

    try:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        height, width = parse_image_dims(data.get("image_dims"))

        fields = data.get("Fields", [])

        if not isinstance(fields, list):
            raise ValueError("'Fields' must be a list")

        for index, field in enumerate(fields):

            for box_type in ["key", "value"]:

                item = field.get(box_type, {})

                bbox = item.get("bbox") if isinstance(item, dict) else None

                errors = validate_bbox(bbox, width, height)

                # Also check the opposite dimension interpretation.
                swapped_errors = validate_bbox(bbox, height, width)

                # An error under normal dimensions but no error
                # under swapped dimensions suggests a dimension issue.
                orientation_suspected = (
                    len(errors) > 0 and len(swapped_errors) == 0
                )

                label = (
                    item.get("label")
                    or item.get("tag")
                    or "UNKNOWN"
                ) if isinstance(item, dict) else "UNKNOWN"

                results.append({
                    "document_id": json_path.stem,
                    "field_index": index,
                    "box_type": box_type,
                    "label": label,
                    "image_width": width,
                    "image_height": height,
                    "bbox": json.dumps(bbox),
                    "errors": "; ".join(errors) if errors else "NONE",
                    "swapped_dimension_errors": (
                        "; ".join(swapped_errors)
                        if swapped_errors else "NONE"
                    ),
                    "orientation_suspected": orientation_suspected,
                    "status": "INVALID" if errors else "VALID"
                })

    except Exception as exc:
        results.append({
            "document_id": json_path.stem,
            "field_index": "",
            "box_type": "",
            "label": "",
            "image_width": "",
            "image_height": "",
            "bbox": "",
            "errors": f"FILE_ERROR: {exc}",
            "swapped_dimension_errors": "",
            "orientation_suspected": False,
            "status": "FILE_ERROR"
        })

    return results


def run_audit(annotation_dir, output_dir):

    annotation_dir = Path(annotation_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(annotation_dir.glob("*.json"))

    if not json_files:
        print(f"No JSON files found in: {annotation_dir}")
        return

    all_results = []

    for index, json_path in enumerate(json_files, start=1):

        results = audit_annotation(json_path)
        all_results.extend(results)

        if index % 25 == 0 or index == len(json_files):
            print(f"Audited {index}/{len(json_files)} files")
    invalid_results = [
    result for result in all_results
    if result["status"] == "INVALID"
]

    invalid_csv_path = output_dir / "invalid_boxes.csv"
    columns = [
            "document_id",
            "field_index",
            "box_type",
            "label",
            "image_width",
            "image_height",
            "bbox",
            "errors",
            "swapped_dimension_errors",
            "orientation_suspected",
            "status"
        ]
    with open(
    invalid_csv_path,
    "w",
    newline="",
    encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
        file,
        fieldnames=columns
    )
        writer.writeheader()
        writer.writerows(invalid_results)

    print(f"Invalid boxes report: {invalid_csv_path}")
    # CSV report
    csv_path = output_dir / "bbox_audit_details.csv"

    columns = [
        "document_id",
        "field_index",
        "box_type",
        "label",
        "image_width",
        "image_height",
        "bbox",
        "errors",
        "swapped_dimension_errors",
        "orientation_suspected",
        "status"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_results)

    # Summary statistics
    status_counts = Counter(
        result["status"] for result in all_results
    )

    error_counts = Counter()

    for result in all_results:
        if result["errors"] not in ("NONE", ""):
            for error in result["errors"].split("; "):
                if error.startswith("FILE_ERROR:"):
                    continue
                error_counts[error] += 1

    orientation_suspected = sum(
        1 for result in all_results
        if result["orientation_suspected"]
    )

    summary = {
        "total_annotation_files": len(json_files),
        "total_boxes_checked": len(all_results),
        "valid_boxes": status_counts["VALID"],
        "invalid_boxes": status_counts["INVALID"],
        "file_errors": status_counts["FILE_ERROR"],
        "suspected_dimension_orientation_issues": orientation_suspected,
        "error_breakdown": dict(error_counts),
        "dimension_interpretation": "[height, width, channels]"
    }

    summary_path = output_dir / "bbox_audit_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== BBOX AUDIT SUMMARY ==========")
    print(f"Annotation files: {len(json_files)}")
    print(f"Boxes checked: {len(all_results)}")
    print(f"Valid boxes: {status_counts['VALID']}")
    print(f"Invalid boxes: {status_counts['INVALID']}")
    print(f"File errors: {status_counts['FILE_ERROR']}")
    print(
        "Suspected dimension issues:",
        orientation_suspected
    )

    print("\nError breakdown:")

    for error, count in error_counts.items():
        print(f"{error}: {count}")

    print("\nReports saved:")
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Audit invoice annotation bounding boxes"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Directory containing annotation JSON files"
    )

    parser.add_argument(
        "--output",
        default="reports/bbox_audit",
        help="Directory for audit reports"
    )

    args = parser.parse_args()

    run_audit(args.input, args.output)
