import json
import re
from pathlib import Path

import pytesseract
from PIL import Image, ImageEnhance, ImageFilter

from src.cmul8_invoice_extraction.preprocessing.pdf_renderer import render_pdf


# These IDs are taken from your existing evaluation script.
# Verify that all ten belong to the frozen development split.
DOCUMENT_IDS = [
    "kllh0042",
    "ffcy0002",
    "lkxd0060",
    "smmk0117",
    "jjly0035",
    "pnnp0115",
    "fzng0129",
    "tgmf0040",
    "hjfp0094",
    "rpbd0105",
]

PDF_DIR = Path("data/raw/invoices")
ANNOTATION_DIR = Path("data/raw/annotations")

OUTPUT_DIR = Path("artifacts/development/experiments/batch_10")


def preprocess_image(image: Image.Image) -> Image.Image:
    image = image.convert("L")
    image = ImageEnhance.Contrast(image).enhance(1.8)
    image = image.filter(ImageFilter.SHARPEN)
    return image


def normalize_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def extract_ground_truth(annotation_path: Path) -> list:
    with annotation_path.open("r", encoding="utf-8") as file:
        annotation_data = json.load(file)

    fields = []

    for field in annotation_data.get("Fields", []):
        value = field.get("value", {})
        label = value.get("label")
        tag = value.get("tag")

        if label and tag:
            fields.append({
                "field": label,
                "ground_truth": str(tag)
            })

    return fields


def evaluate_text(ground_truth: list, ocr_text: str) -> list:
    normalized_ocr = normalize_text(ocr_text)
    results = []

    for item in ground_truth:
        expected = normalize_text(item["ground_truth"])

        exact_match = bool(expected) and expected in normalized_ocr

        results.append({
            "field": item["field"],
            "ground_truth": item["ground_truth"],
            "exact_match": exact_match
        })

    return results


def run_document(document_id: str) -> dict:
    pdf_path = PDF_DIR / f"{document_id}.pdf"
    annotation_path = ANNOTATION_DIR / f"{document_id}.json"

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation not found: {annotation_path}"
        )

    document_output = OUTPUT_DIR / document_id
    document_output.mkdir(parents=True, exist_ok=True)

    pages = render_pdf(pdf_path, dpi=200)

    if not pages:
        raise RuntimeError("No pages rendered.")

    # First-page experiment for now.
    image = pages[0].image
    width, height = image.size

    header = image.crop((
        0,
        0,
        width,
        int(height * 0.22)
    ))

    processed_header = preprocess_image(header)

    header.save(document_output / "header_original.png")
    processed_header.save(document_output / "header_processed.png")

    configurations = {
        "baseline_psm_11_full_page": (
            image,
            "--oem 3 --psm 11"
        ),
        "experiment_psm_6_header": (
            processed_header,
            "--oem 3 --psm 6"
        ),
        "diagnostic_psm_4_header": (
            processed_header,
            "--oem 3 --psm 4"
        ),
        "diagnostic_psm_11_header": (
            processed_header,
            "--oem 3 --psm 11"
        )
    }

    ground_truth = extract_ground_truth(annotation_path)
    document_results = {}

    for name, (ocr_image, config) in configurations.items():
        text = pytesseract.image_to_string(
            ocr_image,
            lang="eng",
            config=config
        )

        (document_output / f"{name}.txt").write_text(
            text,
            encoding="utf-8"
        )

        document_results[name] = {
            "ocr_text": text,
            "field_results": evaluate_text(ground_truth, text)
        }

    return {
        "document_id": document_id,
        "page": 1,
        "ground_truth": ground_truth,
        "experiments": document_results
    }


def run_experiments():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for document_id in DOCUMENT_IDS:
        print(f"\nProcessing {document_id}...")

        try:
            result = run_document(document_id)
            all_results.append(result)
            print(f"[DONE] {document_id}")

        except Exception as exc:
            print(f"[ERROR] {document_id}: {exc}")

    report_path = OUTPUT_DIR / "batch_results.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Aggregate exact-match counts for the two main configurations.
    print("\n========== EXPERIMENT SUMMARY ==========")

    for experiment_name in [
        "baseline_psm_11_full_page",
        "experiment_psm_6_header"
    ]:
        total = 0
        correct = 0

        for document in all_results:
            experiment = document["experiments"][experiment_name]

            for field in experiment["field_results"]:
                total += 1
                correct += field["exact_match"]

        rate = correct / total if total else 0

        print(f"\n{experiment_name}")
        print(f"Exact matches: {correct}/{total}")
        print(f"Exact match rate: {rate:.2%}")

    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    run_experiments()