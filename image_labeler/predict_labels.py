from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

from PIL import Image

from image_labeler.core import ImageRecord, discover_images, load_labels, save_labels

DEFAULT_MODEL = "anuashok/ocr-captcha-v3"
PROTECTED_STATUSES = {"labeled", "skipped"}
COMPLETED_PREDICTION_STATUSES = {"labeled", "skipped", "predicted"}
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


@dataclass(frozen=True)
class PredictionResult:
    image_path: Path
    text: str


def clean_prediction(text: str) -> str:
    return "".join(character for character in text.strip() if character.isalnum())


def chunked(items: Sequence[Path], batch_size: int) -> Iterable[list[Path]]:
    size = max(1, batch_size)
    for index in range(0, len(items), size):
        yield list(items[index : index + size])


def merge_prediction(
    records: dict[str, ImageRecord],
    prediction: PredictionResult,
    overwrite: bool,
    updated_at: datetime | None = None,
) -> bool:
    filename = prediction.image_path.name
    existing = records.get(filename)
    if existing and existing.status in PROTECTED_STATUSES and not overwrite:
        return False

    timestamp = (updated_at or datetime.now()).isoformat(timespec="seconds")
    text = clean_prediction(prediction.text)
    records[filename] = ImageRecord(
        filename=filename,
        label=text,
        status="predicted",
        ocr_guess=text,
        updated_at=timestamp,
    )
    return True


def iter_prediction_targets(
    images: Iterable[Path],
    records: dict[str, ImageRecord],
    overwrite: bool,
    refresh: bool,
) -> Iterable[Path]:
    for image_path in images:
        existing = records.get(image_path.name)
        if overwrite or existing is None:
            yield image_path
        elif refresh and existing.status not in PROTECTED_STATUSES:
            yield image_path
        elif existing.status not in COMPLETED_PREDICTION_STATUSES:
            yield image_path


def load_huggingface_predictor(
    model_name: str, device: str
) -> Callable[[Sequence[Path]], list[str]]:
    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except Exception as exc:
        raise RuntimeError(
            "Missing model dependencies. Install them with: "
            "python -m pip install torch transformers sentencepiece"
        ) from exc

    resolved_device = device
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.to(resolved_device)
    model.eval()

    def predict(image_paths: Sequence[Path]) -> list[str]:
        images = [Image.open(image_path).convert("RGB") for image_path in image_paths]
        pixel_values = processor(images=images, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(resolved_device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)
        texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [clean_prediction(text) for text in texts]

    return predict


def run_predictions(
    folder: Path,
    csv_path: Path,
    model_name: str,
    device: str,
    overwrite: bool,
    refresh: bool,
    limit: int | None,
    save_every: int,
    batch_size: int,
) -> int:
    images = discover_images(folder)
    records = load_labels(csv_path)
    targets = list(iter_prediction_targets(images, records, overwrite, refresh))
    if limit is not None:
        targets = targets[:limit]

    if not targets:
        print("No images need prediction.")
        return 0

    print(f"Loading model: {model_name}")
    predictor = load_huggingface_predictor(model_name, device)
    print(f"Predicting {len(targets)} image(s).")

    saved = 0
    processed = 0
    last_save = 0
    for batch in chunked(targets, batch_size):
        texts = predictor(batch)
        for image_path, text in zip(batch, texts):
            processed += 1
            if merge_prediction(records, PredictionResult(image_path, text), overwrite):
                saved += 1
            print(f"[{processed}/{len(targets)}] {image_path.name}: {text}")
        if processed - last_save >= save_every:
            save_labels(csv_path, records)
            last_save = processed

    save_labels(csv_path, records)
    print(f"Saved {saved} prediction(s) to {csv_path}")
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch pre-label images with a local Hugging Face OCR model."
    )
    parser.add_argument("--folder", default="image_labeler/captchas")
    parser.add_argument("--csv", default="image_labeler/labels.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Use cpu for maximum compatibility, cuda if PyTorch CUDA is installed.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite labeled/skipped rows too. Default preserves human work.",
    )
    parser.add_argument(
        "--refresh-predicted",
        action="store_true",
        help="Re-run rows that already have status=predicted.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_predictions(
        folder=Path(args.folder),
        csv_path=Path(args.csv),
        model_name=args.model,
        device=args.device,
        overwrite=args.overwrite,
        refresh=args.refresh_predicted,
        limit=args.limit,
        save_every=max(1, args.save_every),
        batch_size=max(1, args.batch_size),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
