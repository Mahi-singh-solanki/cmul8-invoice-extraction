
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OCR_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "development"
    / "ocr"
    / "paddleocr_test"
)

DOCUMENT_IDS = [
    "kllh0042",
    "pnnp0115",
    "tgmf0040",
]


def main():
    for doc_id in DOCUMENT_IDS:
        path = OCR_DIR / f"{doc_id}.json"

        print("\n" + "=" * 100)
        print(f"DOCUMENT: {doc_id}")
        print("=" * 100)

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        for page in data.get("pages", []):
            print(f"\nPAGE {page.get('page')}")

            regions = page.get("regions", [])

            for region in regions:
                text = region.get("text", "").strip()

                if not text:
                    continue

                print(
                    f"TEXT: {text:<45} "
                    f"CONF: {region.get('confidence')} "
                    f"BOX: {region.get('box')}"
                )

                for word in region.get("words", []):
                    print(
                        f"    WORD: {word.get('text'):<20} "
                        f"BOX: {word.get('box')} "
                        f"LINE: {word.get('line_num')}"
                    )


if __name__ == "__main__":
    main()
