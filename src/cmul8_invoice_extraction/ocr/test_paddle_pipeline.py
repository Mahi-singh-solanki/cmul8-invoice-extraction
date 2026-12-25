
import json
from pathlib import Path

from src.cmul8_invoice_extraction.ocr.baseline import process_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PDF_DIR = PROJECT_ROOT / "data" / "raw" / "invoices"
SPLIT_FILE = PROJECT_ROOT / "data" / "splits" / "assignment_split.json"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "development"
    / "ocr"
    / "paddleocr_test"
)

PREFERRED_IDS = [
    "kllh0042",
    "pnnp0115",
    "tgmf0040",
]


def load_development_ids():
    """Load the frozen training IDs from the assignment split."""

    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    return set(split_data["train_document_ids"])


def main():
    print("=" * 60)
    print("PADDLEOCR PIPELINE TEST")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure that we only process development documents.
    train_ids = load_development_ids()

    selected_ids = [
        doc_id
        for doc_id in PREFERRED_IDS
        if doc_id in train_ids
    ]

    if len(selected_ids) != len(PREFERRED_IDS):
        raise ValueError(
            "One or more selected documents are not in the "
            "development split. Check the split manifest."
        )

    summary = {
        "ocr_engine": "paddle",
        "dpi": 200,
        "documents_processed": 0,
        "documents_failed": 0,
        "results": [],
    }

    for doc_id in selected_ids:
        print(f"\nProcessing: {doc_id}")

        pdf_path = PDF_DIR / f"{doc_id}.pdf"

        if not pdf_path.exists():
            print(f"PDF not found: {pdf_path}")

            summary["documents_failed"] += 1
            summary["results"].append({
                "document_id": doc_id,
                "status": "failed",
                "error": "PDF file not found",
            })
            continue

        try:
            result = process_pdf(
                pdf_path=pdf_path,
                dpi=200,
                engine="paddle",
            )

            output_path = OUTPUT_DIR / f"{doc_id}.json"

            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(
                    result,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            pages = result.get("pages", [])
            total_regions = sum(
                len(page.get("regions", []))
                for page in pages
            )

            summary["documents_processed"] += 1

            summary["results"].append({
                "document_id": doc_id,
                "status": "success",
                "pages": len(pages),
                "regions": total_regions,
                "output_file": str(output_path.relative_to(PROJECT_ROOT)),
            })

            print(f"Pages: {len(pages)}")
            print(f"Regions: {total_regions}")
            print(f"Saved: {output_path}")

        except Exception as exc:
            summary["documents_failed"] += 1

            summary["results"].append({
                "document_id": doc_id,
                "status": "failed",
                "error": str(exc),
            })

            print(f"ERROR: {exc}")

    summary_path = OUTPUT_DIR / "test_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("PIPELINE TEST SUMMARY")
    print("=" * 60)
    print(f"Processed: {summary['documents_processed']}")
    print(f"Failed: {summary['documents_failed']}")
    print(f"Summary: {summary_path}")

    if summary["documents_failed"] > 0:
        raise RuntimeError(
            "Some PaddleOCR pipeline tests failed. "
            "Check the errors above."
        )

    print("\nPADDLEOCR PIPELINE TEST PASSED")


if __name__ == "__main__":
    main()
