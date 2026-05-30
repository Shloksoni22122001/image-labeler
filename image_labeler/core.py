from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CSV_FIELDS = ["filename", "label", "status", "ocr_guess", "updated_at"]


@dataclass(frozen=True)
class ImageRecord:
    filename: str
    label: str
    status: str
    ocr_guess: str
    updated_at: str


def natural_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def discover_images(folder: str | Path) -> list[Path]:
    image_folder = Path(folder)
    if not image_folder.exists():
        return []

    return sorted(
        (
            path
            for path in image_folder.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=natural_key,
    )


def load_labels(csv_path: str | Path) -> dict[str, ImageRecord]:
    path = Path(csv_path)
    if not path.exists():
        return {}

    records: dict[str, ImageRecord] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = (row.get("filename") or "").strip()
            if not filename:
                continue
            records[filename] = ImageRecord(
                filename=filename,
                label=row.get("label") or "",
                status=row.get("status") or "",
                ocr_guess=row.get("ocr_guess") or "",
                updated_at=row.get("updated_at") or "",
            )
    return records


def save_labels(csv_path: str | Path, records: dict[str, ImageRecord]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in _sorted_records(records.values()):
            writer.writerow(
                {
                    "filename": record.filename,
                    "label": record.label,
                    "status": record.status,
                    "ocr_guess": record.ocr_guess,
                    "updated_at": record.updated_at,
                }
            )


def find_resume_index(images: list[Path], records: dict[str, ImageRecord]) -> int:
    if not images:
        return 0

    for index, image_path in enumerate(images):
        record = records.get(image_path.name)
        if record is None or record.status not in {"labeled", "skipped"}:
            return index

    return len(images) - 1


def find_next_unfinished_index(
    images: list[Path], records: dict[str, ImageRecord], start_index: int
) -> int:
    if not images:
        return 0

    for index in range(start_index + 1, len(images)):
        record = records.get(images[index].name)
        if record is None or record.status not in {"labeled", "skipped"}:
            return index

    return min(start_index + 1, len(images) - 1)


def _sorted_records(records: Iterable[ImageRecord]) -> list[ImageRecord]:
    return sorted(records, key=lambda record: natural_key(Path(record.filename)))
