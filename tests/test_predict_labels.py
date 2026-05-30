from datetime import datetime
from pathlib import Path

from image_labeler.core import ImageRecord
from image_labeler.predict_labels import (
    PredictionResult,
    chunked,
    iter_prediction_targets,
    merge_prediction,
)


def test_merge_prediction_adds_unlabeled_image_as_predicted(tmp_path: Path):
    image = tmp_path / "captcha_1.jpg"
    image.write_text("x")
    records: dict[str, ImageRecord] = {}
    updated_at = datetime(2026, 5, 21, 3, 10, 0)

    merge_prediction(
        records,
        PredictionResult(image_path=image, text="zu6m6p"),
        overwrite=False,
        updated_at=updated_at,
    )

    assert records[image.name] == ImageRecord(
        filename="captcha_1.jpg",
        label="zu6m6p",
        status="predicted",
        ocr_guess="zu6m6p",
        updated_at="2026-05-21T03:10:00",
    )


def test_merge_prediction_does_not_overwrite_labeled_work_without_flag(tmp_path: Path):
    image = tmp_path / "captcha_1.jpg"
    image.write_text("x")
    existing = ImageRecord("captcha_1.jpg", "human", "labeled", "bad", "old")
    records = {image.name: existing}

    merge_prediction(
        records,
        PredictionResult(image_path=image, text="model"),
        overwrite=False,
        updated_at=datetime(2026, 5, 21, 3, 10, 0),
    )

    assert records[image.name] == existing


def test_merge_prediction_overwrites_previous_prediction(tmp_path: Path):
    image = tmp_path / "captcha_1.jpg"
    image.write_text("x")
    records = {
        image.name: ImageRecord("captcha_1.jpg", "old", "predicted", "old", "old")
    }

    merge_prediction(
        records,
        PredictionResult(image_path=image, text="new"),
        overwrite=False,
        updated_at=datetime(2026, 5, 21, 3, 10, 0),
    )

    assert records[image.name].label == "new"
    assert records[image.name].status == "predicted"


def test_chunked_groups_items_by_batch_size():
    assert list(chunked([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_prediction_targets_skip_existing_predictions_unless_refreshing(tmp_path: Path):
    images = []
    records = {}
    for name, status in [
        ("captcha_1.jpg", "labeled"),
        ("captcha_2.jpg", "predicted"),
        ("captcha_3.jpg", ""),
    ]:
        image = tmp_path / name
        image.write_text("x")
        images.append(image)
        if status:
            records[name] = ImageRecord(name, "abc", status, "abc", "old")

    targets = list(iter_prediction_targets(images, records, overwrite=False, refresh=False))

    assert [target.name for target in targets] == ["captcha_3.jpg"]
