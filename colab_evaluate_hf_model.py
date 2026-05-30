"""
Colab prototype: evaluate one Hugging Face captcha OCR model on your labeled data.

Change MODEL_NAME below, or run with:

    python colab_evaluate_hf_model.py --model anuashok/ocr-captcha-v3

Expected Drive layout:

    /content/drive/MyDrive/captcha_dataset/
    ├── labels.csv
    ├── captcha_0.jpg
    ├── captcha_1.jpg
    └── ...

The script does not modify labels.csv. It writes mistakes to model_eval_mistakes.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_NAME = "anuashok/ocr-captcha-v3"
PROCESSOR_NAME = None
DATASET_DIR = Path("/content/drive/MyDrive/captcha_dataset")
CSV_NAME = "labels.csv"
BATCH_SIZE = 16
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def clean(text: str) -> str:
    return "".join(ch for ch in text.strip() if ch.isalnum())


def natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def chunked(items: list[Path], size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def load_labeled_items(dataset_dir: Path, csv_path: Path) -> list[tuple[Path, str]]:
    image_index = {
        path.name: path
        for path in sorted(dataset_dir.rglob("*"), key=natural_key)
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    }

    items: list[tuple[Path, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("status") != "labeled":
                continue
            label = clean(row.get("label") or "")
            if not label:
                continue
            image_path = image_index.get(row.get("filename") or "")
            if image_path:
                items.append((image_path, label))
    return items


class CaptchaModelEvaluator:
    def __init__(
        self,
        dataset_dir: str | Path = DATASET_DIR,
        csv_name: str = CSV_NAME,
        batch_size: int = BATCH_SIZE,
        device: str | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.csv_path = self.dataset_dir / csv_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.items = load_labeled_items(self.dataset_dir, self.csv_path)
        if not self.items:
            raise RuntimeError("No rows with status=labeled and matching image files were found.")

    def evaluate(
        self,
        model_name: str = MODEL_NAME,
        processor_name: str | None = PROCESSOR_NAME,
        batch_size: int | None = None,
        mistakes_filename: str | None = None,
    ) -> dict[str, object]:
        processor_source = processor_name or model_name
        batch_size = batch_size or self.batch_size

        print(f"Dataset:   {self.dataset_dir}")
        print(f"CSV:       {self.csv_path}")
        print(f"Model:     {model_name}")
        print(f"Processor: {processor_source}")
        print(f"Device:    {self.device}")
        print(f"Items:     {len(self.items)}")

        processor = TrOCRProcessor.from_pretrained(processor_source)
        model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device)
        model.eval()

        labels_by_path = dict(self.items)
        results: list[dict[str, str | int]] = []
        paths = [path for path, _label in self.items]

        for batch_paths in tqdm(list(chunked(paths, batch_size)), desc="Evaluating"):
            images = [Image.open(path).convert("RGB") for path in batch_paths]
            pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(self.device)
            with torch.no_grad():
                generated_ids = model.generate(pixel_values)
            predictions = processor.batch_decode(generated_ids, skip_special_tokens=True)

            for path, prediction in zip(batch_paths, predictions):
                label = labels_by_path[path]
                predicted = clean(prediction)
                results.append(
                    {
                        "filename": path.name,
                        "label": label,
                        "prediction": predicted,
                        "exact": int(predicted == label),
                        "exact_lower": int(predicted.lower() == label.lower()),
                        "edit_distance_lower": levenshtein(label.lower(), predicted.lower()),
                    }
                )

        summary = self._summarize(results)
        mistakes = [row for row in results if not row["exact_lower"]]
        mistakes_path = self._write_mistakes(model_name, mistakes, mistakes_filename)

        print()
        print("RESULTS")
        print(
            f"Exact case-sensitive:   {summary['exact']}/{summary['total']} = "
            f"{summary['exact_accuracy']:.2%}"
        )
        print(
            f"Exact case-insensitive: {summary['exact_lower']}/{summary['total']} = "
            f"{summary['exact_lower_accuracy']:.2%}"
        )
        print(f"Character accuracy:     {summary['char_accuracy']:.2%}")
        print()
        print(f"Mistakes saved to: {mistakes_path}")
        print("First 20 mistakes:")
        for row in mistakes[:20]:
            print(f"{row['filename']}: label={row['label']} pred={row['prediction']}")

        return {
            "model": model_name,
            "processor": processor_source,
            "mistakes_path": str(mistakes_path),
            "summary": summary,
            "results": results,
            "mistakes": mistakes,
        }

    def _summarize(self, results: list[dict[str, str | int]]) -> dict[str, float | int]:
        exact = sum(int(row["exact"]) for row in results)
        exact_lower = sum(int(row["exact_lower"]) for row in results)
        total_chars = sum(len(str(row["label"])) for row in results)
        total_edits = sum(int(row["edit_distance_lower"]) for row in results)
        total = len(results)
        return {
            "total": total,
            "exact": exact,
            "exact_lower": exact_lower,
            "exact_accuracy": exact / total,
            "exact_lower_accuracy": exact_lower / total,
            "char_accuracy": 1 - (total_edits / total_chars if total_chars else 0),
        }

    def _write_mistakes(
        self,
        model_name: str,
        mistakes: list[dict[str, str | int]],
        mistakes_filename: str | None,
    ) -> Path:
        safe_model_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_")
        path = self.dataset_dir / (mistakes_filename or f"model_eval_mistakes_{safe_model_name}.csv")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "filename",
                    "label",
                    "prediction",
                    "exact",
                    "exact_lower",
                    "edit_distance_lower",
                ],
            )
            writer.writeheader()
            writer.writerows(mistakes)
        return path


def evaluate_model(
    model_name: str,
    processor_name: str | None,
    dataset_dir: Path,
    csv_name: str,
    batch_size: int,
) -> dict[str, object]:
    evaluator = CaptchaModelEvaluator(
        dataset_dir=dataset_dir,
        csv_name=csv_name,
        batch_size=batch_size,
    )
    return evaluator.evaluate(model_name=model_name, processor_name=processor_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--processor", default=PROCESSOR_NAME)
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--csv", default=CSV_NAME)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_model(
        model_name=args.model,
        processor_name=args.processor,
        dataset_dir=Path(args.dataset_dir),
        csv_name=args.csv,
        batch_size=args.batch_size,
    )


# Notebook-first file: import CaptchaModelEvaluator and call evaluator.evaluate(...).
# If you need CLI mode locally, uncomment the next two lines.
# if __name__ == "__main__":
#     main()
