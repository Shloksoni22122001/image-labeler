from __future__ import annotations

import os
import threading
from pathlib import Path

from PIL import Image

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def normalize_hf_guess(text: str) -> str:
    return "".join(character for character in text.strip().lower() if character.isalnum())


class HuggingFaceOcrReader:
    def __init__(self, model_path: str | Path, device: str = "auto") -> None:
        self.model_path = str(Path(model_path))
        self.device_name = device
        self._lock = threading.Lock()
        self._loaded = False
        self._device = None
        self._processor = None
        self._model = None

    def read(self, image_path: str | Path) -> str:
        self._ensure_loaded()
        assert self._processor is not None
        assert self._model is not None
        assert self._device is not None

        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self._processor(images=image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self._device)
            with self._torch.no_grad():
                generated_ids = self._model.generate(pixel_values)
            text = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return normalize_hf_guess(text)
        except Exception:
            return ""

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        with self._lock:
            if self._loaded:
                return

            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            if self.device_name == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device_name

            self._torch = torch
            self._device = device
            self._processor = TrOCRProcessor.from_pretrained(self.model_path)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.model_path)
            self._model.to(device)
            self._model.eval()
            self._loaded = True
