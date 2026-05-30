from pathlib import Path

from image_labeler.core import (
    ImageRecord,
    discover_images,
    find_next_unfinished_index,
    find_resume_index,
    load_labels,
    save_labels,
)


def test_discover_images_returns_supported_files_in_natural_order(tmp_path: Path):
    for name in ["captcha10.png", "notes.txt", "captcha2.jpg", "captcha1.webp"]:
        (tmp_path / name).write_text("x")

    images = discover_images(tmp_path)

    assert [image.name for image in images] == [
        "captcha1.webp",
        "captcha2.jpg",
        "captcha10.png",
    ]


def test_save_and_load_labels_round_trip(tmp_path: Path):
    csv_path = tmp_path / "labels.csv"
    records = {
        "captcha1.png": ImageRecord(
            filename="captcha1.png",
            label="a7gk",
            status="labeled",
            ocr_guess="a7gk",
            updated_at="2026-05-21T02:00:00",
        ),
        "captcha2.png": ImageRecord(
            filename="captcha2.png",
            label="",
            status="skipped",
            ocr_guess="",
            updated_at="2026-05-21T02:01:00",
        ),
    }

    save_labels(csv_path, records)

    assert load_labels(csv_path) == records


def test_find_resume_index_prefers_first_unfinished_image(tmp_path: Path):
    images = []
    for name in ["captcha1.png", "captcha2.png", "captcha3.png"]:
        image_path = tmp_path / name
        image_path.write_text("x")
        images.append(image_path)

    records = {
        "captcha1.png": ImageRecord("captcha1.png", "abc", "labeled", "", "now"),
        "captcha3.png": ImageRecord("captcha3.png", "", "skipped", "", "now"),
    }

    assert find_resume_index(images, records) == 1


def test_find_resume_index_returns_last_image_when_all_done(tmp_path: Path):
    images = []
    records = {}
    for index in range(1, 4):
        name = f"captcha{index}.png"
        image_path = tmp_path / name
        image_path.write_text("x")
        images.append(image_path)
        records[name] = ImageRecord(name, "abc", "labeled", "", "now")

    assert find_resume_index(images, records) == 2


def test_find_next_unfinished_index_skips_labeled_rows(tmp_path: Path):
    images = []
    for name in ["captcha1.png", "captcha2.png", "captcha3.png", "captcha4.png"]:
        image_path = tmp_path / name
        image_path.write_text("x")
        images.append(image_path)

    records = {
        "captcha1.png": ImageRecord("captcha1.png", "abc", "labeled", "", "now"),
        "captcha2.png": ImageRecord("captcha2.png", "abc", "labeled", "", "now"),
        "captcha3.png": ImageRecord("captcha3.png", "", "skipped", "", "now"),
    }

    assert find_next_unfinished_index(images, records, 0) == 3
