from __future__ import annotations

from pathlib import Path


def normalize_tesseract_guess(text: str) -> str:
    cleaned = "".join(character for character in text.strip() if character.isalnum())
    return cleaned.translate(str.maketrans({"1": "l", "S": "5"}))


def read_ocr_guess(image_path: str | Path, tesseract_cmd: str | None = None) -> str:
    try:
        import cv2
        import numpy as np
        import pytesseract
        from PIL import Image
    except Exception:
        return ""

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        image = Image.open(image_path).convert("L")
        array = np.array(image)
        scaled = cv2.resize(array, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        blurred = cv2.medianBlur(scaled, 3)
        thresholded = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
        config = "--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        text = pytesseract.image_to_string(thresholded, config=config)
    except Exception:
        return ""

    return normalize_tesseract_guess(text)
