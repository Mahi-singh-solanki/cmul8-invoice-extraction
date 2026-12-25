
import argparse
import json
from pathlib import Path
from typing import Any

from src.cmul8_invoice_extraction.ocr.baseline import (
    process_pdf,
    save_ocr_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "splits" / "assignment_split.json"
DEFAULT_PDF_DIR = PROJECT_ROOT / "data" / "raw" / "invoices"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "development" / "ocr"
)


def load_development_ids(manifest_path: Path) -> list[str]:

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}"
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object in split manifest.")

    if data.get("train_count") != 200:
        raise ValueError("Expected train_count to be 200.")

    if data.get("test_count") != 150:
        raise ValueError("Expected test_count to be 150.")

    document_ids = data.get("train_document_ids")

    if not isinstance(document_ids, list):
        raise ValueError("train_document_ids must be a list.")

    if len(document_ids) != 200:
        raise ValueError(
            f"Expected 200 training IDs, found {len(document_ids)}."
        )

    if len(set(document_ids)) != 200:
        raise ValueError("Duplicate training document IDs found.")

    test_ids = set(data.get("test_document_ids", []))

    if set(document_ids) & test_ids:
        raise ValueError("Training and test document IDs overlap.")

    return document_ids

def run_batch(
    manifest_path: Path,
    pdf_dir: Path,
    output_dir: Path,
    dpi: int = 200,
    overwrite: bool = False,
    engine: str = "tesseract",
) -> dict[str, Any]:

    document_ids = load_development_ids(manifest_path)

    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "total_documents": len(document_ids),
        "processed": 0,
        "skipped_existing": 0,
        "missing_pdfs": [],
        "failed_documents": [],
        "documents_with_page_errors": [],
    }

    print(f"Development documents: {len(document_ids)}")
    print(f"PDF directory: {pdf_dir}")
    print(f"Output directory: {output_dir}")
    print("-" * 60)

    for index, document_id in enumerate(document_ids, start=1):
        pdf_path = pdf_dir / f"{document_id}.pdf"
        output_path = output_dir / f"{document_id}.json"

        print(
            f"[{index}/{len(document_ids)}] "
            f"Processing {document_id}"
        )

        if not pdf_path.exists():
            print(f"  [MISSING] {pdf_path}")
            summary["missing_pdfs"].append(document_id)
            continue

        if output_path.exists() and not overwrite:
            print("  [SKIPPED] OCR output already exists.")
            summary["skipped_existing"] += 1
            continue

        try:
            result = process_pdf(
                pdf_path=pdf_path,
                dpi=dpi,
                config="--oem 3 --psm 11",
                engine=engine,
            )

            save_ocr_result(result, output_dir)

            if not result["pages"]:
                summary["failed_documents"].append({
                    "document_id": document_id,
                    "reason": "No pages successfully processed.",
                    "errors": result["errors"],
                })
                print("  [FAILED] No pages processed.")
                continue

            summary["processed"] += 1

            if result["errors"]:
                summary["documents_with_page_errors"].append({
                    "document_id": document_id,
                    "errors": result["errors"],
                })

            print(
                f"  [DONE] Pages: {len(result['pages'])}, "
                f"Errors: {len(result['errors'])}"
            )

        except Exception as exc:
            summary["failed_documents"].append({
                "document_id": document_id,
                "reason": str(exc),
            })
            print(f"  [ERROR] {exc}")

    summary_path = output_dir / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total: {summary['total_documents']}")
    print(f"Processed: {summary['processed']}")
    print(f"Skipped existing: {summary['skipped_existing']}")
    print(f"Missing PDFs: {len(summary['missing_pdfs'])}")
    print(f"Failed: {len(summary['failed_documents'])}")
    print(
        "Documents with page errors: "
        f"{len(summary['documents_with_page_errors'])}"
    )
    print(f"Summary saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run baseline OCR on development invoices."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )

    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=DEFAULT_PDF_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess documents even if OCR JSON already exists.",
    )
    parser.add_argument(
    "--engine",
    type=str,
    choices=["tesseract", "paddleocr"],
    default="tesseract",
    help="OCR engine to use.",
)

    args = parser.parse_args()

    run_batch(
        manifest_path=args.manifest,
        pdf_dir=args.pdf_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
        overwrite=args.overwrite,
        engine=args.engine,
    )
