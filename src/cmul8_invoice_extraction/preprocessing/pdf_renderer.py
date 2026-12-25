
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz
from PIL import Image


@dataclass
class RenderedPage:
    document_id: str
    page_number: int
    width: int
    height: int
    image: Image.Image


class PDFRenderError(Exception):
    """Raised when a PDF cannot be rendered."""


def render_pdf(
    pdf_path: str | Path,
    dpi: int = 200
) -> List[RenderedPage]:
    """
    Render every page of a PDF into a PIL RGB image.

    Args:
        pdf_path: Path to the input PDF.
        dpi: Rendering resolution.

    Returns:
        List of RenderedPage objects.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input file must be a PDF.")

    if dpi <= 0:
        raise ValueError("DPI must be greater than zero.")

    document_id = pdf_path.stem
    rendered_pages = []

    try:
        with fitz.open(pdf_path) as pdf:

            if pdf.is_encrypted:
                raise PDFRenderError(
                    f"Encrypted PDF cannot be opened: {pdf_path}"
                )

            if pdf.page_count == 0:
                raise PDFRenderError(
                    f"PDF contains no pages: {pdf_path}"
                )

            # Convert DPI into PyMuPDF scaling factor.
            scale = dpi / 72.0
            matrix = fitz.Matrix(scale, scale)

            for page_index in range(pdf.page_count):

                try:
                    page = pdf.load_page(page_index)

                    # Render page into a pixmap.
                    pix = page.get_pixmap(
                        matrix=matrix,
                        colorspace=fitz.csRGB,
                        alpha=False
                    )

                    # Convert pixmap into PIL image.
                    image = Image.frombytes(
                        "RGB",
                        [pix.width, pix.height],
                        pix.samples
                    )

                    rendered_page = RenderedPage(
                        document_id=document_id,
                        page_number=page_index + 1,
                        width=pix.width,
                        height=pix.height,
                        image=image
                    )

                    rendered_pages.append(rendered_page)

                except Exception as exc:
                    raise PDFRenderError(
                        f"Failed to render {document_id}, "
                        f"page {page_index + 1}: {exc}"
                    ) from exc

    except PDFRenderError:
        raise

    except Exception as exc:
        raise PDFRenderError(
            f"Failed to open PDF {pdf_path}: {exc}"
        ) from exc

    return rendered_pages


if __name__ == "__main__":

    sample_pdf = Path("data/raw/invoices/ffcy0002.pdf")

    pages = render_pdf(sample_pdf, dpi=200)

    print(f"Document: {sample_pdf.stem}")
    print(f"Pages rendered: {len(pages)}")

    for page in pages:
        print(
            f"Page {page.page_number}: "
            f"{page.width} x {page.height}"
        )

        # Save rendered page for visual inspection.
        output_dir = Path("artifacts/rendered_samples")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            output_dir /
            f"{page.document_id}_page_{page.page_number}.png"
        )

        page.image.save(output_path)

        print(f"Saved: {output_path}")
