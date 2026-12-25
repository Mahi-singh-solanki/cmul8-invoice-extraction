
import re
from typing import Any

import numpy as np
from PIL import Image
from paddleocr import PaddleOCR


class PaddleOCRProcessingError(Exception):
    pass


_ocr = None


def get_ocr():
    global _ocr

    if _ocr is None:
        _ocr = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            show_log=False,
            enable_mkldnn=False,
        )

    return _ocr


def split_line_into_words(
    text: str,
    box: list[int],
    confidence: float,
    line_num: int,
) -> list[dict[str, Any]]:
    """
    Split a PaddleOCR line detection into approximate word detections.

    PaddleOCR 2.x provides line-level bounding boxes.
    Individual word boxes are estimated proportionally using
    character counts. These are not genuine OCR word boxes.
    """

    matches = list(re.finditer(r"\S+", text))

    if not matches:
        return []

    xmin, ymin, xmax, ymax = box
    total_width = xmax - xmin

    total_characters = sum(
        len(match.group())
        for match in matches
    )

    if total_characters == 0 or total_width <= 0:
        return []

    words = []

    current_x = xmin

    for index, match in enumerate(matches):

        word_text = match.group()

        # Allocate horizontal width proportionally.
        if index == len(matches) - 1:
            word_xmax = xmax
        else:
            word_width = (
                total_width
                * len(word_text)
                / total_characters
            )

            word_xmax = round(current_x + word_width)

        word_xmax = max(
            current_x + 1,
            min(word_xmax, xmax),
        )

        word_box = [
            int(current_x),
            int(ymin),
            int(word_xmax),
            int(ymax),
        ]

        words.append({
            "text": word_text,
            "confidence": confidence,
            "box": word_box,
            "block_num": 0,
            "par_num": 0,
            "line_num": line_num,
            "box_estimated": True,
        })

        current_x = word_xmax

    return words


def extract_text_regions(
    image: Image.Image,
) -> list[dict[str, Any]]:

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    try:
        image_array = np.array(image.convert("RGB"))

        results = get_ocr().ocr(
            image_array,
            cls=False,
        )

        regions = []

        if not results:
            return regions

        line_num = 0

        for page_results in results:

            if not page_results:
                continue

            for item in page_results:

                box_points = item[0]
                text = str(item[1][0]).strip()
                confidence = round(
                    float(item[1][1]) * 100,
                    2,
                )

                if not text:
                    continue

                xs = [
                    int(point[0])
                    for point in box_points
                ]

                ys = [
                    int(point[1])
                    for point in box_points
                ]

                xmin = min(xs)
                ymin = min(ys)
                xmax = max(xs)
                ymax = max(ys)

                if xmax <= xmin or ymax <= ymin:
                    continue

                box = [
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                ]

                line_num += 1

                words = split_line_into_words(
                    text=text,
                    box=box,
                    confidence=confidence,
                    line_num=line_num,
                )

                regions.append({
                    "text": text,
                    "confidence": confidence,
                    "box": box,
                    "words": words,
                })

        return regions

    except Exception as exc:
        raise PaddleOCRProcessingError(
            f"PaddleOCR processing failed: {exc}"
        ) from exc
