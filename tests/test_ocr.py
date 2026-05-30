from image_labeler.ocr import normalize_tesseract_guess


def test_tesseract_guess_normalization_handles_known_confusions():
    assert normalize_tesseract_guess("416K6S") == "4l6K65"


def test_tesseract_guess_normalization_keeps_other_characters():
    assert normalize_tesseract_guess("abZ507") == "abZ507"
