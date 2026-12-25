
import json
import re
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parents[3]

ANNOTATION_DIR = ROOT / "data/raw/annotations"
OCR_DIR = ROOT / "artifacts/development/ocr"
MANIFEST = ROOT / "data/splits/assignment_split.json"


def normalize(text):
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    manifest = load_json(MANIFEST)
    train_ids = manifest["train_document_ids"]

    # Actual annotation key labels, grouped by extracted field.
    annotation_labels = defaultdict(Counter)

    # OCR lines containing relevant keywords.
    ocr_lines = Counter()

    keywords = (
        "INVOICE", "DATE", "DUE", "PURCHASE",
        "ORDER", "TOTAL", "TAX", "BALANCE",
        "SUBTOTAL", "AMOUNT", "PO"
    )

    for document_id in train_ids:
        annotation_path = ANNOTATION_DIR / f"{document_id}.json"
        ocr_path = OCR_DIR / f"{document_id}.json"

        if annotation_path.exists():
            data = load_json(annotation_path)

            for item in data.get("Fields", []):
                key = item.get("key", {})
                value = item.get("value", {})

                field_name = value.get("label")
                field_name = str(field_name).strip() if field_name else ""
                label = str(key.get("tag") or "").strip()
                if field_name and label:
                    annotation_labels[field_name][label] += 1

        if ocr_path.exists():
            data = load_json(ocr_path)

            for page in data.get("pages", []):
                for region in page.get("regions", []):
                    words = region.get("words", [])

                    grouped = defaultdict(list)

                    for word in words:
                        key = (
                            word.get("block_num"),
                            word.get("par_num"),
                            word.get("line_num"),
                        )
                        grouped[key].append(word)

                    for line_words in grouped.values():
                        line_words.sort(
                            key=lambda w: w["box"][0]
                        )

                        line = " ".join(
                            w["text"] for w in line_words
                        ).strip()

                        upper_line = line.upper()

                        if any(k in upper_line for k in keywords):
                            ocr_lines[line] += 1

    print("\n========== ANNOTATION LABEL FREQUENCIES ==========")

    for field_name, counter in annotation_labels.items():
        print(f"\n{field_name}")

        for label, count in counter.most_common():
            print(f"  {label}: {count}")

    print("\n========== FREQUENT OCR LABEL LINES ==========")

    for line, count in ocr_lines.most_common(100):
        print(f"{count:4} | {line}")


if __name__ == "__main__":
    main()
