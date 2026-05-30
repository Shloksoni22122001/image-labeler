from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

from colab_finetune_trocr import CaptchaFineTuner


def main() -> None:
    output_dir = Path("models/trocr_finetuned_latest")
    tuner = CaptchaFineTuner(
        dataset_dir="image_labeler/captchas",
        csv_name="../labels.csv",
        base_model="models/trocr_finetuned_zip/trocr_finetuned",
        output_dir=output_dir,
        batch_size=1,
        epochs=3,
        learning_rate=5e-7,
        val_fraction=0.15,
        seed=42,
    )
    history = tuner.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "training_history.json"
    history_path.write_text(
        json.dumps(
            {
                "trained_at": datetime.now().isoformat(timespec="seconds"),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved training history to {history_path}")


if __name__ == "__main__":
    main()
