
import json
from pathlib import Path
from typing import Any

from src.cmul8_invoice_extraction.preprocessing.pdf_renderer import (
    render_pdf,
)
from src.cmul8_invoice_extraction.ocr.engine import (
    extract_text_regions,
)



def process_pdf(
    pdf_path: str | Path,
    dpi: int = 200,
    engine: str = "tesseract",
    config: str = "--oem 3 --psm 11",
) -> dict[str, Any]:
    if engine == "tesseract":
        from src.cmul8_invoice_extraction.ocr.engine import (
        extract_text_regions,
    )
        ocr_function = lambda image: extract_text_regions(
        image,
        config=config,
     )

    elif engine == "paddleocr":
        from src.cmul8_invoice_extraction.ocr.paddle_engine import (
        extract_text_regions,
    )
        ocr_function = extract_text_regions

    else:
        raise ValueError(f"Unsupported OCR engine: {engine}")

    pdf_path = Path(pdf_path)
    document_id = pdf_path.stem

    result = {
        "document_id": document_id,
        "source": str(pdf_path),
        "dpi": dpi,
        "ocr_config": config,
        "pages": [],
        "errors": [],
    }

    try:
        rendered_pages = render_pdf(pdf_path, dpi=dpi)

    except Exception as exc:
        result["errors"].append({
            "stage": "pdf_rendering",
            "error": str(exc),
        })
        return result

    for page in rendered_pages:
        try:
            regions = ocr_function(page.image)

            result["pages"].append({
                "page": page.page_number,
                "width": page.width,
                "height": page.height,
                "regions": regions,
                "ocr_engine": engine,
            })

        except Exception as exc:
            result["errors"].append({
                "stage": "ocr",
                "page": page.page_number,
                "error": str(exc),
            })

    return result



def save_ocr_result(
    result: dict[str, Any],
    output_dir: str | Path
) -> Path:
    """
    Save OCR output as a JSON file.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{result['document_id']}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    return output_path


def process_multiple_pdfs(document_ids, pdf_dir, output_dir, dpi=200):
    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)

    for document_id in document_ids:
        pdf_path = pdf_dir / f"{document_id}.pdf"

        if not pdf_path.exists():
            print(f"[SKIPPED] PDF not found: {document_id}")
            continue

        try:
            result = process_pdf(pdf_path, dpi=dpi)
            output_path = save_ocr_result(result, output_dir)

            print(
                f"[DONE] {document_id} | "
                f"Pages: {len(result['pages'])} | "
                f"Errors: {len(result['errors'])} | "
                f"Saved: {output_path}"
            )

        except Exception as exc:
            print(f"[ERROR] {document_id}: {exc}")


if __name__ == "__main__":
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

    process_multiple_pdfs(
        document_ids=SAMPLE_DOCUMENT_IDS,
        pdf_dir="data/raw/invoices",
        output_dir="artifacts/development/ocr",
        dpi=200
    )
