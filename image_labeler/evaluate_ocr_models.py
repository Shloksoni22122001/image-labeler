from __future__ import annotations

import argparse
import csv
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

from PIL import Image


PredictionFn = Callable[[Path], str]


@dataclass
class LabeledImage:
    filename: str
    label: str
    path: Path


@dataclass
class ModelResult:
    name: str
    total: int
    exact: int
    char_correct: int
    char_total: int
    seconds: float
    errors: list[tuple[str, str, str]]

    @property
    def exact_accuracy(self) -> float:
        return self.exact / self.total if self.total else 0.0

    @property
    def char_accuracy(self) -> float:
        return self.char_correct / self.char_total if self.char_total else 0.0


def normalize(text: str) -> str:
    return "".join(character.lower() for character in text.strip() if character.isalnum())


def load_labeled_images(csv_path: Path, image_folder: Path, limit: int | None) -> list[LabeledImage]:
    rows: list[LabeledImage] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = normalize(row.get("label", ""))
            filename = row.get("filename", "")
            image_path = image_folder / filename
            if row.get("status") == "labeled" and label and image_path.exists():
                rows.append(LabeledImage(filename=filename, label=label, path=image_path))
            if limit and len(rows) >= limit:
                break
    return rows


def score_prediction(expected: str, predicted: str) -> tuple[bool, int, int]:
    predicted = normalize(predicted)
    char_total = max(len(expected), len(predicted))
    char_correct = sum(
        1 for expected_char, predicted_char in zip(expected, predicted) if expected_char == predicted_char
    )
    return expected == predicted, char_correct, char_total


def make_trocr_predictor(model_id: str) -> PredictionFn:
    import torch
    from transformers import (
        RobertaTokenizer,
        ViTImageProcessor,
        VisionEncoderDecoderConfig,
        VisionEncoderDecoderModel,
    )

    image_processor = ViTImageProcessor.from_pretrained(model_id)
    tokenizer = RobertaTokenizer.from_pretrained(model_id, use_fast=False)
    config = VisionEncoderDecoderConfig.from_pretrained(model_id)
    if getattr(config, "early_stopping", None) is None:
        config.early_stopping = False
    model = VisionEncoderDecoderModel.from_pretrained(model_id, config=config)
    model.eval()

    def predict(image_path: Path) -> str:
        image = Image.open(image_path).convert("RGB")
        with torch.no_grad():
            pixel_values = image_processor(images=image, return_tensors="pt").pixel_values
            ids = model.generate(pixel_values, max_new_tokens=16)
        return tokenizer.batch_decode(ids, skip_special_tokens=True)[0]

    return predict


def make_tesseract_predictor(tesseract_cmd: str | None) -> PredictionFn:
    from image_labeler.ocr import read_ocr_guess

    def predict(image_path: Path) -> str:
        return read_ocr_guess(image_path, tesseract_cmd)

    return predict


def evaluate(name: str, predictor: PredictionFn, images: list[LabeledImage]) -> ModelResult:
    start = time.perf_counter()
    exact = 0
    char_correct = 0
    char_total = 0
    errors: list[tuple[str, str, str]] = []

    for index, item in enumerate(images, start=1):
        raw_prediction = predictor(item.path)
        prediction = normalize(raw_prediction)
        is_exact, item_char_correct, item_char_total = score_prediction(item.label, prediction)
        exact += int(is_exact)
        char_correct += item_char_correct
        char_total += item_char_total
        if not is_exact and len(errors) < 25:
            errors.append((item.filename, item.label, prediction))
        if index % 25 == 0:
            print(f"{name}: {index}/{len(images)}")

    return ModelResult(
        name=name,
        total=len(images),
        exact=exact,
        char_correct=char_correct,
        char_total=char_total,
        seconds=time.perf_counter() - start,
        errors=errors,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OCR models against labeled images.")
    parser.add_argument("--folder", default="image_labeler/captchas")
    parser.add_argument("--csv", default="image_labeler/labels.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tesseract-cmd", default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tesseract", "anuashok/ocr-captcha-v3", "DunnBC22/trocr-base-printed_captcha_ocr"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images = load_labeled_images(Path(args.csv), Path(args.folder), args.limit)
    print(f"Loaded {len(images)} labeled images")

    for model_name in args.models:
        if model_name == "tesseract":
            predictor = make_tesseract_predictor(args.tesseract_cmd)
        else:
            predictor = make_trocr_predictor(model_name)

        result = evaluate(model_name, predictor, images)
        print()
        print(f"MODEL {result.name}")
        print(f"exact: {result.exact}/{result.total} = {result.exact_accuracy:.2%}")
        print(f"chars: {result.char_correct}/{result.char_total} = {result.char_accuracy:.2%}")
        print(f"time: {result.seconds:.1f}s")
        print("sample errors:")
        for filename, expected, predicted in result.errors[:10]:
            print(f"  {filename}: expected={expected} predicted={predicted}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
