"""
Train a lightweight CRNN+CTC captcha recognizer from labels.csv.

Notebook usage:

    from colab_train_crnn import CrnnCaptchaTrainer

    trainer = CrnnCaptchaTrainer(
        dataset_dir="/content/drive/MyDrive/captcha_dataset",
        csv_name="labels.csv",
        output_dir="/content/drive/MyDrive/captcha_dataset/crnn_model",
        epochs=40,
        batch_size=64,
    )

    history = trainer.train()

The model is much smaller than TrOCR and is intended for CPU deployment after
you have enough clean labels.
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def clean_label(text: str) -> str:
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


class CaptchaAlphabet:
    def __init__(self, characters: str = "0123456789abcdefghijklmnopqrstuvwxyz") -> None:
        self.characters = characters
        self.blank_index = 0
        self.char_to_index = {char: index + 1 for index, char in enumerate(characters)}
        self.index_to_char = {index + 1: char for index, char in enumerate(characters)}

    @property
    def num_classes(self) -> int:
        return len(self.characters) + 1

    def encode(self, text: str) -> list[int]:
        return [self.char_to_index[char] for char in clean_label(text) if char in self.char_to_index]

    def decode(self, indices: list[int]) -> str:
        return "".join(self.index_to_char[index] for index in indices if index != self.blank_index)

    def decode_ctc(self, indices: list[int]) -> str:
        result: list[str] = []
        previous = self.blank_index
        for index in indices:
            if index != self.blank_index and index != previous:
                result.append(self.index_to_char.get(index, ""))
            previous = index
        return "".join(result)


def compute_metrics(label_prediction_pairs: list[tuple[str, str]]) -> dict[str, float | int]:
    total = len(label_prediction_pairs)
    exact_lower = sum(1 for label, pred in label_prediction_pairs if label.lower() == pred.lower())
    total_chars = sum(len(label) for label, _pred in label_prediction_pairs)
    total_edits = sum(levenshtein(label.lower(), pred.lower()) for label, pred in label_prediction_pairs)
    return {
        "total": total,
        "exact_lower": exact_lower,
        "exact_lower_accuracy": exact_lower / total if total else 0.0,
        "char_accuracy": 1 - (total_edits / total_chars if total_chars else 0.0),
    }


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
            label = clean_label(row.get("label") or "")
            image_path = image_index.get(row.get("filename") or "")
            if label and image_path:
                items.append(CaptchaItem(image_path=image_path, label=label))
    return items


class CaptchaCrnnDataset(Dataset):
    def __init__(
        self,
        items: list[CaptchaItem],
        alphabet: CaptchaAlphabet,
        image_width: int,
        image_height: int,
    ) -> None:
        self.items = items
        self.alphabet = alphabet
        self.image_width = image_width
        self.image_height = image_height

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        image = Image.open(item.image_path).convert("L")
        image = image.resize((self.image_width, self.image_height), Image.BILINEAR)
        tensor = torch.tensor(list(image.getdata()), dtype=torch.float32)
        tensor = tensor.view(1, self.image_height, self.image_width) / 255.0
        tensor = (tensor - 0.5) / 0.5
        label = torch.tensor(self.alphabet.encode(item.label), dtype=torch.long)
        return tensor, label, item.label


def collate_batch(batch):
    images, labels, texts = zip(*batch)
    label_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
    flat_labels = torch.cat(labels)
    return torch.stack(images), flat_labels, label_lengths, list(texts)


class CaptchaCrnn(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
        )
        self.rnn = nn.LSTM(
            input_size=512 * 4,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.1,
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.cnn(images)
        batch, channels, height, width = features.shape
        features = features.permute(0, 3, 1, 2).contiguous()
        features = features.view(batch, width, channels * height)
        sequence, _hidden = self.rnn(features)
        logits = self.classifier(sequence)
        return logits.log_softmax(dim=2)


class CrnnCaptchaTrainer:
    def __init__(
        self,
        dataset_dir: str | Path = "image_labeler/captchas",
        csv_name: str | Path = "image_labeler/labels.csv",
        output_dir: str | Path = "models/crnn_captcha",
        epochs: int = 40,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        val_fraction: float = 0.2,
        seed: int = 42,
        image_width: int = 192,
        image_height: int = 64,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.csv_path = Path(csv_name)
        if not self.csv_path.is_absolute() and not self.csv_path.exists():
            self.csv_path = self.dataset_dir / str(csv_name)
        self.output_dir = Path(output_dir)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.val_fraction = val_fraction
        self.seed = seed
        self.image_width = image_width
        self.image_height = image_height
        self.alphabet = CaptchaAlphabet()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def train(self) -> list[dict[str, float | int]]:
        items = load_labeled_items(self.dataset_dir, self.csv_path)
        if len(items) < 50:
            raise RuntimeError(f"Only found {len(items)} labeled items.")

        random.Random(self.seed).shuffle(items)
        val_count = max(1, int(len(items) * self.val_fraction))
        val_items = items[:val_count]
        train_items = items[val_count:]

        print(f"Device: {self.device}")
        print(f"Train:  {len(train_items)}")
        print(f"Val:    {len(val_items)}")
        print(f"Output: {self.output_dir}")

        train_loader = DataLoader(
            CaptchaCrnnDataset(train_items, self.alphabet, self.image_width, self.image_height),
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_batch,
            num_workers=0,
        )
        val_loader = DataLoader(
            CaptchaCrnnDataset(val_items, self.alphabet, self.image_width, self.image_height),
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_batch,
            num_workers=0,
        )

        model = CaptchaCrnn(self.alphabet.num_classes).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
        criterion = nn.CTCLoss(blank=self.alphabet.blank_index, zero_infinity=True)

        best_exact = -1.0
        history: list[dict[str, float | int]] = []
        for epoch in range(1, self.epochs + 1):
            model.train()
            total_loss = 0.0
            for images, labels, label_lengths, _texts in tqdm(train_loader, desc=f"Epoch {epoch}/{self.epochs}"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                label_lengths = label_lengths.to(self.device)
                log_probs = model(images).permute(1, 0, 2)
                input_lengths = torch.full(
                    size=(images.shape[0],),
                    fill_value=log_probs.shape[0],
                    dtype=torch.long,
                    device=self.device,
                )
                loss = criterion(log_probs, labels, input_lengths, label_lengths)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu())

            metrics = self.evaluate(model, val_loader)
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
                self.save_model(model, metrics)
                print(f"saved best model to {self.output_dir}")
        return history

    def evaluate(self, model: CaptchaCrnn, loader: DataLoader) -> dict[str, float | int]:
        model.eval()
        pairs: list[tuple[str, str]] = []
        with torch.no_grad():
            for images, _labels, _label_lengths, texts in tqdm(loader, desc="Validating"):
                images = images.to(self.device)
                predictions = model(images).argmax(dim=2).cpu().tolist()
                decoded = [self.alphabet.decode_ctc(indices) for indices in predictions]
                pairs.extend((label, pred) for label, pred in zip(texts, decoded))
        return compute_metrics(pairs)

    def save_model(self, model: CaptchaCrnn, metrics: dict[str, float | int]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), self.output_dir / "crnn_captcha.pt")
        metadata = {
            "alphabet": self.alphabet.characters,
            "blank_index": self.alphabet.blank_index,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "metrics": metrics,
        }
        (self.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_default() -> list[dict[str, float | int]]:
    trainer = CrnnCaptchaTrainer()
    return trainer.train()
