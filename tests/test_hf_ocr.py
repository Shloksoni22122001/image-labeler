from image_labeler.hf_ocr import normalize_hf_guess


def test_hf_guess_normalization_is_lowercase_alphanumeric():
    assert normalize_hf_guess(" AbC-123 \n") == "abc123"
