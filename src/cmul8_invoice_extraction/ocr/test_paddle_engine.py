
from pathlib import Path

from src.cmul8_invoice_extraction.preprocessing.pdf_renderer import (
    render_pdf,
)
from src.cmul8_invoice_extraction.ocr.paddle_engine import (
    extract_text_regions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SAMPLE_PDF = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "invoices"
    / "kllh0042.pdf"
)


def main():

    print("=" * 60)
    print("PADDLEOCR ENGINE TEST")
    print("=" * 60)

    if not SAMPLE_PDF.exists():
        raise FileNotFoundError(
            f"Sample PDF not found: {SAMPLE_PDF}"
        )

    print(f"\nPDF: {SAMPLE_PDF.name}")

    # 1. Render PDF
    print("\n[1] Rendering PDF...")

    pages = render_pdf(SAMPLE_PDF, dpi=200)

    print(f"Pages rendered: {len(pages)}")

    if not pages:
        raise RuntimeError("No pages were rendered.")

    # 2. Run PaddleOCR on the first page
    print("\n[2] Running PaddleOCR...")

    page = pages[0]

    regions = extract_text_regions(page.image)

    print(f"Regions detected: {len(regions)}")

    if not regions:
        raise RuntimeError(
            "PaddleOCR returned no text regions."
        )

    # 3. Validate output structure
    print("\n[3] Validating OCR output...")

    required_keys = {
        "text",
        "confidence",
        "box",
        "words",
    }

    for index, region in enumerate(regions):

        missing = required_keys - set(region.keys())

        if missing:
            raise ValueError(
                f"Region {index} missing keys: {missing}"
            )

        if len(region["box"]) != 4:
            raise ValueError(
                f"Invalid bounding box in region {index}"
            )

        x1, y1, x2, y2 = region["box"]

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Invalid coordinates in region {index}"
            )

        if not 0 <= region["confidence"] <= 100:
            raise ValueError(
                f"Invalid confidence in region {index}"
            )

    print("Output structure is valid.")

    # 4. Display sample OCR results
    print("\n[4] Sample recognized text:")
    print("-" * 60)

    for region in regions[:20]:
        print(
            f"Text: {region['text']}\n"
            f"Confidence: {region['confidence']}\n"
            f"Box: {region['box']}\n"
        )

    print("=" * 60)
    print("PADDLEOCR ENGINE TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
