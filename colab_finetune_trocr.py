"""
Colab prototype: fine-tune a TrOCR captcha model on your labeled captchas.

Notebook usage:

    from colab_finetune_trocr import CaptchaFineTuner

    tuner = CaptchaFineTuner(
        dataset_dir="/content/drive/MyDrive/captcha_dataset",
        csv_name="labels.csv",
        base_model="anuashok/ocr-captcha-v3",
        output_dir="/content/drive/MyDrive/captcha_dataset/trocr_finetuned",
        batch_size=8,
        epochs=10,
    )

    history = tuner.train()
"""

from __future__ import annotations

import csv
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def clean(text: str) -> str:
    return "".join(ch for ch in text.strip().lower() if ch.isalnum())


def natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class CaptchaItem:
    image_path: Path
    label: str


def load_labeled_items(dataset_dir: Path, csv_path: Path) -> list[CaptchaItem]:
    image_index = {
        path.name: path
        for path in sorted(dataset_dir.rglob("*"), key=natural_key)
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    }

    items: list[CaptchaItem] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("status") != "labeled":
                continue
            label = clean(row.get("label") or "")
            image_path = image_index.get(row.get("filename") or "")
            if label and image_path:
                items.append(CaptchaItem(image_path=image_path, label=label))
    return items


class CaptchaDataset(Dataset):
    def __init__(self, items: list[CaptchaItem], processor: TrOCRProcessor, max_label_length: int = 16):
        self.items = items
        self.processor = processor
        self.max_label_length = max_label_length

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        image = Image.open(item.image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            item.label,
            padding="max_length",
            max_length=self.max_label_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


class CaptchaFineTuner:
    def __init__(
        self,
        dataset_dir: str | Path = "/content/drive/MyDrive/captcha_dataset",
        csv_name: str = "labels.csv",
        base_model: str = "anuashok/ocr-captcha-v3",
        output_dir: str | Path = "/content/drive/MyDrive/captcha_dataset/trocr_finetuned",
        batch_size: int = 8,
        epochs: int = 10,
        learning_rate: float = 5e-5,
        val_fraction: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.csv_path = self.dataset_dir / csv_name
        self.base_model = base_model
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.val_fraction = val_fraction
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def train(self) -> list[dict[str, float | int]]:
        items = load_labeled_items(self.dataset_dir, self.csv_path)
        if len(items) < 50:
            raise RuntimeError(f"Only found {len(items)} labeled items. Label more before fine-tuning.")

        random.Random(self.seed).shuffle(items)
        val_count = max(1, int(len(items) * self.val_fraction))
        val_items = items[:val_count]
        train_items = items[val_count:]

        print(f"Base model: {self.base_model}")
        print(f"Device:     {self.device}")
        print(f"Train:      {len(train_items)}")
        print(f"Val:        {len(val_items)}")
        print(f"Output:     {self.output_dir}")

        processor = TrOCRProcessor.from_pretrained(self.base_model)
        model = VisionEncoderDecoderModel.from_pretrained(self.base_model).to(self.device)
        self._configure_model(model, processor)

        train_loader = DataLoader(
            CaptchaDataset(train_items, processor),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)

        best_exact = -1.0
        history: list[dict[str, float | int]] = []

        for epoch in range(1, self.epochs + 1):
            model.train()
            total_loss = 0.0

            for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{self.epochs}"):
                pixel_values = batch["pixel_values"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.detach().cpu())

            metrics = self.evaluate(model, processor, val_items)
            metrics["epoch"] = epoch
            metrics["train_loss"] = total_loss / max(1, len(train_loader))
            history.append(metrics)

            print(
                f"epoch={epoch} loss={metrics['train_loss']:.4f} "
                f"exact_lower={metrics['exact_lower_accuracy']:.2%} "
                f"char={metrics['char_accuracy']:.2%}"
            )

            if metrics["exact_lower_accuracy"] > best_exact:
                best_exact = float(metrics["exact_lower_accuracy"])
                self.output_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(self.output_dir)
                processor.save_pretrained(self.output_dir)
                print(f"saved best model to {self.output_dir}")

        return history

    def evaluate(
        self,
        model: VisionEncoderDecoderModel,
        processor: TrOCRProcessor,
        items: list[CaptchaItem],
    ) -> dict[str, float]:
        model.eval()
        results: list[tuple[str, str]] = []

        for start in tqdm(range(0, len(items), self.batch_size), desc="Validating"):
            batch_items = items[start : start + self.batch_size]
            images = [Image.open(item.image_path).convert("RGB") for item in batch_items]
            pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(self.device)

            with torch.no_grad():
                generated_ids = model.generate(pixel_values)
            predictions = processor.batch_decode(generated_ids, skip_special_tokens=True)

            for item, prediction in zip(batch_items, predictions):
                results.append((item.label, clean(prediction)))

        exact_lower = sum(1 for label, pred in results if label.lower() == pred.lower())
        total_chars = sum(len(label) for label, _pred in results)
        total_edits = sum(levenshtein(label.lower(), pred.lower()) for label, pred in results)
        return {
            "total": len(results),
            "exact_lower": exact_lower,
            "exact_lower_accuracy": exact_lower / len(results),
            "char_accuracy": 1 - (total_edits / total_chars if total_chars else 0),
        }

    def _configure_model(
        self,
        model: VisionEncoderDecoderModel,
        processor: TrOCRProcessor,
    ) -> None:
        tokenizer = processor.tokenizer
        model.config.decoder_start_token_id = tokenizer.cls_token_id or tokenizer.bos_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.eos_token_id = tokenizer.sep_token_id or tokenizer.eos_token_id
        model.config.vocab_size = model.config.decoder.vocab_size
        model.config.max_length = 16
        model.config.early_stopping = True
        model.config.no_repeat_ngram_size = 0
        model.config.length_penalty = 1.0
        model.config.num_beams = 4
