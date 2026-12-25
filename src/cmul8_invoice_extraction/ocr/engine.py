
import os
from collections import defaultdict
from typing import Any

import pytesseract
from PIL import Image
from pytesseract import Output


# Override this through the TESSERACT_CMD environment variable if needed.
DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

tesseract_path = os.getenv("TESSERACT_CMD", DEFAULT_TESSERACT_PATH)
pytesseract.pytesseract.tesseract_cmd = tesseract_path


class OCRProcessingError(Exception):
    pass


def extract_text_regions(
    image: Image.Image,
    language: str = "eng",
    config: str = "--oem 3 --psm 11",
) -> list[dict[str, Any]]:

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    try:
        data = pytesseract.image_to_data(
            image,
            lang=language,
            config=config,
            output_type=Output.DICT,
        )

        lines = defaultdict(list)

        for i, raw_text in enumerate(data["text"]):
            word = raw_text.strip()

            if not word:
                continue

            try:
                confidence = float(data["conf"][i])
            except (ValueError, TypeError):
                continue

            if confidence < 0:
                continue

            x = int(data["left"][i])
            y = int(data["top"][i])
            width = int(data["width"][i])
            height = int(data["height"][i])

            if width <= 0 or height <= 0:
                continue

            word_data = {
                "text": word,
                "confidence": confidence,
                "box": [x, y, x + width, y + height],
                "block_num": data["block_num"][i],
                "par_num": data["par_num"][i],
                "line_num": data["line_num"][i],
            }

            line_key = (
                data["block_num"][i],
                data["par_num"][i],
                data["line_num"][i],
            )

            lines[line_key].append(word_data)

        regions = []

        for words in lines.values():
            words.sort(key=lambda item: item["box"][0])

            text = " ".join(word["text"] for word in words)

            xmin = min(word["box"][0] for word in words)
            ymin = min(word["box"][1] for word in words)
            xmax = max(word["box"][2] for word in words)
            ymax = max(word["box"][3] for word in words)

            avg_confidence = sum(
                word["confidence"] for word in words
            ) / len(words)

            regions.append({
                "text": text,
                "confidence": round(avg_confidence, 2),
                "box": [xmin, ymin, xmax, ymax],
                "words": words,
            })

        return regions

    except Exception as exc:
        raise OCRProcessingError(
            f"OCR processing failed: {exc}"
        ) from exc
