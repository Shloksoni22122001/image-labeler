from colab_train_fixed_cnn import FixedCaptchaAlphabet, compute_metrics


def test_fixed_alphabet_round_trip():
    alphabet = FixedCaptchaAlphabet()

    encoded = alphabet.encode("a1z9lm")

    assert alphabet.decode(encoded) == "a1z9lm"


def test_fixed_metrics_are_case_insensitive():
    metrics = compute_metrics([("abc123", "ABC123"), ("llllll", "lll1ll")])

    assert metrics["exact_lower"] == 1
    assert metrics["total"] == 2
    assert metrics["exact_lower_accuracy"] == 0.5
    assert metrics["char_accuracy"] == 11 / 12
