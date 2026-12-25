
from pathlib import Path
from PIL import Image
import pytesseract
from pytesseract import Output

image_path = Path(
    "artifacts/rendered_samples/ffcy0002_page_1.png"
)

image = Image.open(image_path)

for psm in [4, 6, 11]:

    config = f"--oem 3 --psm {psm}"

    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=Output.DICT
    )

    words = []

    for i, word in enumerate(data["text"]):
        word = word.strip()

        if word:
            words.append(word)

    print(f"\n{'=' * 50}")
    print(f"PSM MODE: {psm}")
    print(f"Recognized words: {len(words)}")
    print(" ".join(words[:150]))
