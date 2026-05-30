from image_labeler.labeler import IMAGE_SHORTCUTS


def test_arrow_keys_are_reserved_for_text_editing():
    assert IMAGE_SHORTCUTS["previous"] == "<Prior>"
    assert IMAGE_SHORTCUTS["next"] == "<Next>"
    assert "<Left>" not in IMAGE_SHORTCUTS.values()
    assert "<Right>" not in IMAGE_SHORTCUTS.values()
