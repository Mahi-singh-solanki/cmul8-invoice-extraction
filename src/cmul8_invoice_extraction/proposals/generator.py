

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OCR_DIR = PROJECT_ROOT / "artifacts" / "development" / "ocr" / "paddleocr"
PREDICTION_DIR = PROJECT_ROOT / "artifacts" / "development" / "predictions" / "paddleocr"
MANIFEST_PATH = PROJECT_ROOT / "data" / "splits" / "assignment_split.json"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "development"

# Canonical names used in the assignment-facing extraction records.
FIELD_MAP = {
    "Invoice_number": "invoice_number",
    "Purchase_order": "purchase_order_number",
    "Invoice_date": "invoice_date",
    "due_date": "due_date",
    "amount_due": "amount_due",
    "total_amount": "total_amount",
    "total_tax_amount": "total_tax",
}
RULE_VERSION = "rule_based_label_value_extractor_v1"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def load_development_ids(manifest_path: Path) -> list[str]:
    manifest = read_json(manifest_path)

    # Current project manifest uses train_document_ids / test_document_ids.
    development_ids = manifest.get("development_document_ids")
    if development_ids is None:
        development_ids = manifest.get("train_document_ids")
    test_ids = manifest.get("test_document_ids", [])

    if not isinstance(development_ids, list) or not isinstance(test_ids, list):
        raise ValueError(
            "Manifest must contain development_document_ids (or train_document_ids) "
            "and test_document_ids lists."
        )
    if len(development_ids) != 200 or len(set(development_ids)) != 200:
        raise ValueError("Expected exactly 200 unique development document IDs.")
    if len(test_ids) != 150 or len(set(test_ids)) != 150:
        raise ValueError("Expected exactly 150 unique test document IDs.")
    if set(development_ids) & set(test_ids):
        raise ValueError("Development/test split overlap detected.")
    if len(set(development_ids) | set(test_ids)) != 350:
        raise ValueError("Split manifest must cover exactly 350 unique documents.")
    return [str(item) for item in development_ids]


def valid_box(box: Any, width: int, height: int) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    try:
        x1, y1, x2, y2 = [float(value) for value in box]
    except (TypeError, ValueError):
        return False
    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


def page_metadata(ocr_data: dict[str, Any]) -> dict[int, dict[str, int]]:
    result = {}
    for page in ocr_data.get("pages", []):
        try:
            page_number = int(page["page"])
            width = int(page["width"])
            height = int(page["height"])
        except (KeyError, TypeError, ValueError):
            continue
        result[page_number] = {"width": width, "height": height}
    return result


def first_document_value(candidates: list[dict[str, Any]]) -> str | None:
    """Candidates are already ranked by the extractor; use the first valid value."""
    for candidate in candidates:
        value = candidate.get("value")
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def build_records(
    document_id: str,
    ocr_data: dict[str, Any],
    prediction_data: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    raw_predictions = prediction_data.get("predictions", {})
    if not isinstance(raw_predictions, dict):
        raise ValueError("Prediction file 'predictions' must be an object.")

    fields: dict[str, str | None] = {
        canonical_name: None for canonical_name in FIELD_MAP.values()
    }
    proposals: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    pages = page_metadata(ocr_data)

    for internal_name, canonical_name in FIELD_MAP.items():
        candidates = raw_predictions.get(internal_name, [])
        if candidates is None:
            candidates = []
        if not isinstance(candidates, list):
            errors.append({
                "document_id": document_id,
                "stage": "proposal_generation",
                "field": canonical_name,
                "error": f"Expected candidate list for {internal_name}.",
            })
            continue

        fields[canonical_name] = first_document_value(candidates)

        for index, candidate in enumerate(candidates, start=1):
            if not isinstance(candidate, dict):
                errors.append({
                    "document_id": document_id,
                    "stage": "proposal_generation",
                    "field": canonical_name,
                    "error": f"Candidate {index} is not an object.",
                })
                continue

            try:
                page_number = int(candidate["page"])
                value = str(candidate["value"]).strip()
                box = candidate["value_box"]
                metadata = pages[page_number]
                width, height = metadata["width"], metadata["height"]
            except (KeyError, TypeError, ValueError) as exc:
                errors.append({
                    "document_id": document_id,
                    "stage": "proposal_generation",
                    "field": canonical_name,
                    "candidate_index": index,
                    "error": f"Missing or invalid proposal data: {exc}",
                })
                continue

            if not value:
                continue
            if not valid_box(box, width, height):
                errors.append({
                    "document_id": document_id,
                    "stage": "proposal_generation",
                    "field": canonical_name,
                    "candidate_index": index,
                    "error": "Invalid value_box or box outside page dimensions.",
                    "box": box,
                    "page_width": width,
                    "page_height": height,
                })
                continue

            proposals.append({
                "proposal_id": f"{document_id}__{canonical_name}__p{page_number}__{index:03d}",
                "document_id": document_id,
                "field": canonical_name,
                "value": value,
                "page": page_number,
                "box": [float(v) for v in box],
                "page_width": width,
                "page_height": height,
                "confidence": candidate.get("confidence"),
                "candidate_score": candidate.get("candidate_score"),
                "detected_label": candidate.get("detected_label"),
                "label_box": candidate.get("label_box"),
                "rule_version": RULE_VERSION,
            })

    filename = f"{document_id}.pdf"
    source = ocr_data.get("source")
    # Keep the actual source path from OCR metadata; do not invent a hosted URL.
    fileurl = str(source) if source else filename

    extraction = {
        "id": document_id,
        "filename": filename,
        "fileurl": fileurl,
        "fields": fields,
    }
    return extraction, proposals, errors


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate(
    manifest_path: Path = MANIFEST_PATH,
    ocr_dir: Path = OCR_DIR,
    prediction_dir: Path = PREDICTION_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    document_ids = load_development_ids(manifest_path)
    extractions: list[dict[str, Any]] = []
    proposals: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for index, document_id in enumerate(document_ids, start=1):
        ocr_path = ocr_dir / f"{document_id}.json"
        prediction_path = prediction_dir / f"{document_id}.json"

        if not ocr_path.exists():
            errors.append({
                "document_id": document_id,
                "stage": "input_loading",
                "error": f"OCR file not found: {ocr_path}",
            })
            # Still emit exactly one extraction record per development PDF.
            extractions.append({
                "id": document_id,
                "filename": f"{document_id}.pdf",
                "fileurl": f"{document_id}.pdf",
                "fields": {name: None for name in FIELD_MAP.values()},
            })
            logger.warning("[%d/200] %s: OCR missing", index, document_id)
            continue

        if not prediction_path.exists():
            errors.append({
                "document_id": document_id,
                "stage": "input_loading",
                "error": f"Prediction file not found: {prediction_path}",
            })
            extractions.append({
                "id": document_id,
                "filename": f"{document_id}.pdf",
                "fileurl": f"{document_id}.pdf",
                "fields": {name: None for name in FIELD_MAP.values()},
            })
            logger.warning("[%d/200] %s: prediction missing", index, document_id)
            continue

        try:
            ocr_data = read_json(ocr_path)
            prediction_data = read_json(prediction_path)
            extraction, document_proposals, document_errors = build_records(
                document_id, ocr_data, prediction_data
            )
            extractions.append(extraction)
            proposals.extend(document_proposals)
            errors.extend(document_errors)
            logger.info("[%d/200] %s: proposals=%d", index, document_id, len(document_proposals))
        except Exception as exc:
            errors.append({
                "document_id": document_id,
                "stage": "proposal_generation",
                "error": f"{type(exc).__name__}: {exc}",
            })
            extractions.append({
                "id": document_id,
                "filename": f"{document_id}.pdf",
                "fileurl": f"{document_id}.pdf",
                "fields": {name: None for name in FIELD_MAP.values()},
            })
            logger.exception("[%d/200] %s failed", index, document_id)

    write_jsonl(output_dir / "extractions.jsonl", extractions)
    write_jsonl(output_dir / "proposals.jsonl", proposals)
    write_jsonl(output_dir / "errors.jsonl", errors)

    summary = {
        "expected_development_documents": 200,
        "extraction_records": len(extractions),
        "proposal_records": len(proposals),
        "error_records": len(errors),
        "rule_version": RULE_VERSION,
        "outputs": [
            "artifacts/development/extractions.jsonl",
            "artifacts/development/proposals.jsonl",
            "artifacts/development/errors.jsonl",
        ],
    }
    with (output_dir / "generation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(json.dumps(summary, indent=2))
    if len(extractions) != 200:
        raise RuntimeError(f"Expected 200 extraction records, got {len(extractions)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--ocr-dir", type=Path, default=OCR_DIR)
    parser.add_argument("--prediction-dir", type=Path, default=PREDICTION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    generate(args.manifest, args.ocr_dir, args.prediction_dir, args.output_dir)


if __name__ == "__main__":
    main()
