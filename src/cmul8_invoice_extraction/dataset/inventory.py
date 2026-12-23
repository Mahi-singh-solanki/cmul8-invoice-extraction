import argparse
import hashlib
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz 

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "invoices"

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "metadata" / "dataset_inventory.json"
)

HASH_CHUNK_SIZE = 1024 * 1024  # 1 MB


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def calculate_sha256(file_path: Path) -> str:
    """
    Calculate SHA-256 hash of a file.

    Used to identify exact duplicate PDF files.
    """

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        while True:
            chunk = file.read(HASH_CHUNK_SIZE)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def extract_document_id(file_path: Path) -> str:
    """
    Extract document ID from the PDF filename.

    Example:
        invoice_001.pdf -> invoice_001
        jjlh0144.pdf    -> jjlh0144
    """

    return file_path.stem


def extract_pdf_metadata(document: fitz.Document) -> dict[str, Any]:
    """
    Extract available metadata from a PDF.
    """

    metadata = document.metadata or {}

    return {
        "title": metadata.get("title"),
        "author": metadata.get("author"),
        "subject": metadata.get("subject"),
        "keywords": metadata.get("keywords"),
        "creator": metadata.get("creator"),
        "producer": metadata.get("producer"),
        "creation_date": metadata.get("creationDate"),
        "modification_date": metadata.get("modDate"),
        "format": metadata.get("format"),
        "encryption": metadata.get("encryption")
    }



def inspect_pdf(file_path: Path, dataset_dir: Path) -> dict[str, Any]:
    """
    Inspect an individual PDF.

    Returns:
        Dictionary containing document ID, filename,
        file size, hash, page count, PDF metadata,
        and processing status.
    """

    relative_path = file_path.relative_to(dataset_dir)

    record = {
        "document_id": extract_document_id(file_path),
        "filename": file_path.name,
        "relative_path": relative_path.as_posix(),
        "file_size_bytes": None,
        "file_size_mb": None,
        "sha256": None,
        "page_count": None,
        "pdf_metadata": None,
        "status": "pending",
        "is_readable": False,
        "error": None
    }

    try:

        # File size
        file_size = file_path.stat().st_size

        record["file_size_bytes"] = file_size

        record["file_size_mb"] = round(
            file_size / (1024 * 1024), 3
        )

        # File hash
        record["sha256"] = calculate_sha256(file_path)

        # Open PDF
        with fitz.open(file_path) as document:

            # Check encryption
            if document.needs_pass:

                record["status"] = "password_protected"
                record["error"] = "PDF requires a password."

                return record

            # Extract page count
            record["page_count"] = document.page_count

            # Extract metadata
            record["pdf_metadata"] = extract_pdf_metadata(
                document
            )

            # Check whether the PDF has pages
            if document.page_count == 0:

                record["status"] = "empty_pdf"
                record["error"] = "PDF contains no pages."

                return record

            # Verify that pages can be accessed
            for page_index in range(document.page_count):
                document.load_page(page_index)

            record["is_readable"] = True
            record["status"] = "success"

    except Exception as error:

        record["status"] = "failed"
        record["error"] = str(error)

        logger.warning(
            "Failed to inspect %s: %s",
            file_path.name,
            error
        )

    return record



def identify_duplicates(
    records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Identify exact duplicate PDFs using SHA-256 hashes.

    PDFs with identical hashes are considered exact duplicates.
    """

    hash_groups = defaultdict(list)

    for record in records:

        file_hash = record.get("sha256")

        if file_hash:
            hash_groups[file_hash].append(
                record["document_id"]
            )

    duplicate_groups = []

    for file_hash, document_ids in hash_groups.items():

        if len(document_ids) > 1:

            duplicate_groups.append({
                "sha256": file_hash,
                "document_ids": document_ids,
                "duplicate_count": len(document_ids)
            })

    return duplicate_groups



def generate_inventory(
    dataset_dir: Path,
    output_path: Path
) -> dict[str, Any]:
    """
    Scan the dataset and generate a complete inventory.

    Parameters:
        dataset_dir: Directory containing invoice PDFs.
        output_path: Destination JSON file.

    Returns:
        Complete inventory dictionary.
    """

    dataset_dir = dataset_dir.resolve()
    output_path = output_path.resolve()

    if not dataset_dir.exists():

        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_dir}"
        )

    if not dataset_dir.is_dir():

        raise NotADirectoryError(
            f"Expected a directory: {dataset_dir}"
        )

    logger.info("Scanning dataset: %s", dataset_dir)

    # Find all PDFs recursively
    pdf_files = sorted(
        file_path
        for file_path in dataset_dir.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() == ".pdf"
    )

    if not pdf_files:

        raise FileNotFoundError(
            f"No PDF files found inside {dataset_dir}"
        )

    logger.info("Found %d PDF documents.", len(pdf_files))

    # Inspect every PDF
    records = []

    for index, file_path in enumerate(pdf_files, start=1):

        logger.info(
            "Inspecting PDF %d/%d: %s",
            index,
            len(pdf_files),
            file_path.name
        )

        record = inspect_pdf(file_path, dataset_dir)

        records.append(record)

    # Identify duplicate files
    duplicate_groups = identify_duplicates(records)

    # Identify duplicate document IDs
    id_groups = defaultdict(list)

    for record in records:

        id_groups[record["document_id"]].append(
            record["relative_path"]
        )

    duplicate_ids = [
        {
            "document_id": document_id,
            "paths": paths
        }
        for document_id, paths in id_groups.items()
        if len(paths) > 1
    ]

    # Calculate statistics
    successful = sum(
        record["status"] == "success"
        for record in records
    )

    failed = sum(
        record["status"] == "failed"
        for record in records
    )

    protected = sum(
        record["status"] == "password_protected"
        for record in records
    )

    empty = sum(
        record["status"] == "empty_pdf"
        for record in records
    )

    total_size = sum(
        record["file_size_bytes"] or 0
        for record in records
    )

    total_pages = sum(
        record["page_count"] or 0
        for record in records
    )

    # Final inventory
    inventory = {

        "project": "CMUL8 Invoice Understanding and Extraction",

        "inventory_generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_directory": str(dataset_dir),

        "statistics": {

            "total_pdf_documents": len(records),

            "successful_documents": successful,

            "failed_documents": failed,

            "password_protected_documents": protected,

            "empty_documents": empty,

            "total_pages": total_pages,

            "total_size_bytes": total_size,

            "total_size_mb": round(
                total_size / (1024 * 1024), 3
            ),

            "exact_duplicate_groups": len(
                duplicate_groups
            ),

            "documents_in_exact_duplicate_groups": sum(
                group["duplicate_count"]
                for group in duplicate_groups
            ),

            "duplicate_document_id_groups": len(
                duplicate_ids
            )
        },

        "duplicate_groups": duplicate_groups,

        "duplicate_document_ids": duplicate_ids,

        "documents": records
    }

    # Create output directory
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save JSON
    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            inventory,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("-----------------------------------")
    logger.info("DATASET INVENTORY COMPLETED")
    logger.info("-----------------------------------")
    logger.info("Total PDFs: %d", len(records))
    logger.info("Successful: %d", successful)
    logger.info("Failed: %d", failed)
    logger.info("Password protected: %d", protected)
    logger.info("Empty PDFs: %d", empty)
    logger.info("Total pages: %d", total_pages)
    logger.info("Exact duplicate groups: %d", len(duplicate_groups))
    logger.info("Duplicate ID groups: %d", len(duplicate_ids))
    logger.info("Output: %s", output_path)

    return inventory


def main():

    parser = argparse.ArgumentParser(
        description="Generate INV-CDIP dataset inventory."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing invoice PDFs."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path where inventory JSON will be saved."
    )

    args = parser.parse_args()

    try:

        generate_inventory(
            dataset_dir=args.dataset_dir,
            output_path=args.output
        )

    except Exception as error:

        logger.error("Inventory generation failed: %s", error)

        raise SystemExit(1)


if __name__ == "__main__":
    main()
