"""Validate Phase 4 development extraction and proposal artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DIR = PROJECT_ROOT / "schemas"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "development"
MANIFEST_PATH = PROJECT_ROOT / "data" / "splits" / "assignment_split.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL line must be an object")
            records.append(record)
    return records


def validate_schema(records: list[dict[str, Any]], schema_path: Path, label: str) -> None:
    schema = load_json(schema_path)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    failures = []
    for index, record in enumerate(records, start=1):
        for error in validator.iter_errors(record):
            failures.append(f"{label} record {index}: {error.message}")
    if failures:
        raise ValueError("\n".join(failures[:30]))


def main() -> None:
    manifest = load_json(MANIFEST_PATH)
    dev_ids = manifest.get("development_document_ids", manifest.get("train_document_ids"))
    test_ids = manifest.get("test_document_ids")

    if not isinstance(dev_ids, list) or len(dev_ids) != 200 or len(set(dev_ids)) != 200:
        raise ValueError("Manifest must contain exactly 200 unique development IDs.")
    if not isinstance(test_ids, list) or len(test_ids) != 150 or len(set(test_ids)) != 150:
        raise ValueError("Manifest must contain exactly 150 unique test IDs.")
    if set(dev_ids) & set(test_ids):
        raise ValueError("Development/test IDs overlap.")
    if len(set(dev_ids) | set(test_ids)) != 350:
        raise ValueError("Manifest does not cover 350 unique documents.")

    extractions = read_jsonl(ARTIFACT_DIR / "extractions.jsonl")
    proposals = read_jsonl(ARTIFACT_DIR / "proposals.jsonl")
    errors = read_jsonl(ARTIFACT_DIR / "errors.jsonl")

    validate_schema(extractions, SCHEMA_DIR / "extraction.schema.json", "Extraction")
    validate_schema(proposals, SCHEMA_DIR / "proposal.schema.json", "Proposal")

    extraction_ids = [record["id"] for record in extractions]
    if len(extractions) != 200:
        raise ValueError(f"Expected 200 extraction records, found {len(extractions)}.")
    if len(set(extraction_ids)) != 200:
        raise ValueError("Duplicate extraction document IDs.")
    if set(extraction_ids) != set(dev_ids):
        raise ValueError("Extraction document IDs do not match the development split.")

    proposal_ids = [record["proposal_id"] for record in proposals]
    if len(proposal_ids) != len(set(proposal_ids)):
        raise ValueError("Duplicate proposal IDs.")
    unexpected = {record["document_id"] for record in proposals} - set(dev_ids)
    if unexpected:
        raise ValueError(f"Proposals contain non-development IDs: {sorted(unexpected)[:10]}")

    # Defensive geometry check, in addition to the proposal schema.
    for proposal in proposals:
        x1, y1, x2, y2 = proposal["box"]
        if not (0 <= x1 < x2 <= proposal["page_width"]):
            raise ValueError(f"Invalid horizontal box for {proposal['proposal_id']}")
        if not (0 <= y1 < y2 <= proposal["page_height"]):
            raise ValueError(f"Invalid vertical box for {proposal['proposal_id']}")

    print("PHASE 4 VALIDATION: PASS")
    print(f"Development extraction records: {len(extractions)}")
    print(f"Grounded proposals: {len(proposals)}")
    print(f"Logged errors: {len(errors)}")
    print("Split: 200 development / 150 test / 350 unique total")


if __name__ == "__main__":
    main()
