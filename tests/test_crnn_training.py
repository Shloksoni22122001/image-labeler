from colab_train_crnn import CaptchaAlphabet, compute_metrics


def test_captcha_alphabet_round_trip():
    alphabet = CaptchaAlphabet()

    encoded = alphabet.encode("a1z")

    assert alphabet.decode(encoded) == "a1z"


def test_captcha_alphabet_ctc_decode_collapses_repeats_and_blanks():
    alphabet = CaptchaAlphabet()
    blank = alphabet.blank_index

    indices = [
        alphabet.char_to_index["a"],
        alphabet.char_to_index["a"],
        blank,
        alphabet.char_to_index["1"],
        alphabet.char_to_index["1"],
        alphabet.char_to_index["z"],
    ]

    assert alphabet.decode_ctc(indices) == "a1z"


def test_compute_metrics_uses_lowercase_exact_and_character_accuracy():
    metrics = compute_metrics([("abc123", "ABC123"), ("llll", "ll1l")])

    assert metrics["exact_lower"] == 1
    assert metrics["total"] == 2
    assert metrics["exact_lower_accuracy"] == 0.5
    assert metrics["char_accuracy"] == 0.9
