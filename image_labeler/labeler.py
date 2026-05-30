from __future__ import annotations

import argparse
import logging
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

IMAGE_SHORTCUTS = {
    "previous": "<Prior>",
    "next": "<Next>",
}


@dataclass
class PendingSaveTracker:
    batch_size: int
    pending_count: int = 0
    has_pending: bool = False

    def mark_changed(self) -> bool:
        self.pending_count += 1
        self.has_pending = True
        return self.pending_count >= self.batch_size

    def mark_flushed(self) -> None:
        self.pending_count = 0
        self.has_pending = False


if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from image_labeler.core import ImageRecord, discover_images, find_next_unfinished_index, find_resume_index, load_labels, save_labels
    from image_labeler.hf_ocr import HuggingFaceOcrReader
    from image_labeler.ocr import read_ocr_guess
else:
    from .core import ImageRecord, discover_images, find_next_unfinished_index, find_resume_index, load_labels, save_labels
    from .hf_ocr import HuggingFaceOcrReader
    from .ocr import read_ocr_guess


class ImageLabelerApp:
    def __init__(
        self,
        root: tk.Tk,
        image_folder: Path,
        csv_path: Path,
        tesseract_cmd: str | None,
        hf_model: str | None,
        hf_device: str,
        zoom: float,
        autosave_every: int,
        log_path: Path,
    ) -> None:
        self.root = root
        self.image_folder = image_folder
        self.csv_path = csv_path
        self.tesseract_cmd = tesseract_cmd
        self.hf_ocr_reader = HuggingFaceOcrReader(hf_model, hf_device) if hf_model else None
        self.zoom = zoom
        self.save_tracker = PendingSaveTracker(batch_size=max(1, autosave_every))
        self.logger = logging.getLogger("image_labeler")
        self.images = discover_images(image_folder)
        self.records = load_labels(csv_path)
        self.current_index = find_resume_index(self.images, self.records)
        self.photo: ImageTk.PhotoImage | None = None
        self._ocr_request_id = 0

        self.filename_var = tk.StringVar()
        self.progress_var = tk.StringVar()
        self.ocr_var = tk.StringVar()
        self.status_var = tk.StringVar(value=f"Batch saving every {self.save_tracker.batch_size}; log: {log_path}")
        self.label_var = tk.StringVar()

        self._build_ui()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._show_current_image()
        self._raise_window()
        self.logger.info("labeler opened images=%s records=%s csv=%s", len(self.images), len(self.records), self.csv_path)

    def _build_ui(self) -> None:
        self.root.title("Image Labeler")
        self.root.geometry("900x620")
        self.root.minsize(720, 480)

        main = ttk.Frame(self.root, padding=14)
        main.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        top = ttk.Frame(main)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        top.columnconfigure(0, weight=1)

        ttk.Label(top, textvariable=self.filename_var, font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(top, textvariable=self.progress_var).grid(row=0, column=1, sticky="e")

        image_frame = ttk.Frame(main, relief="groove", padding=8)
        image_frame.grid(row=1, column=0, sticky="nsew")
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)

        self.image_label = ttk.Label(image_frame, anchor="center")
        self.image_label.grid(row=0, column=0, sticky="nsew")

        form = ttk.Frame(main)
        form.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Label").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.entry = ttk.Entry(form, textvariable=self.label_var, font=("Consolas", 18))
        self.entry.grid(row=0, column=1, sticky="ew")

        ttk.Label(form, text="OCR").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(8, 0))
        ttk.Label(form, textvariable=self.ocr_var).grid(row=1, column=1, sticky="w", pady=(8, 0))

        controls = ttk.Frame(main)
        controls.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        controls.columnconfigure(6, weight=1)

        ttk.Button(controls, text="Previous", command=self.previous_image).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(controls, text="Skip", command=self.skip_image).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(controls, text="Save / Next", command=self.save_and_next).grid(row=0, column=2, padx=(0, 8))
        ttk.Button(controls, text="Save Now", command=self.save_now).grid(row=0, column=3, padx=(0, 8))
        ttk.Button(controls, text="Next", command=self.next_image).grid(row=0, column=4, padx=(0, 8))
        ttk.Label(controls, textvariable=self.status_var).grid(row=0, column=6, sticky="e")

    def _bind_keys(self) -> None:
        self.root.bind("<Return>", lambda _event: self.save_and_next())
        self.root.bind(IMAGE_SHORTCUTS["previous"], lambda _event: self.previous_image())
        self.root.bind(IMAGE_SHORTCUTS["next"], lambda _event: self.next_image())
        self.root.bind("<Control-s>", lambda _event: self.save_now())
        self.root.bind("<Escape>", lambda _event: self.skip_image())
        self.root.bind("<Control-k>", lambda _event: self.skip_image())

    def _show_current_image(self) -> None:
        if not self.images:
            self.filename_var.set("No supported images found")
            self.progress_var.set("0 / 0")
            self.ocr_var.set("")
            self.label_var.set("")
            self.image_label.configure(text=f"Put images in {self.image_folder}", image="")
            return

        image_path = self.images[self.current_index]
        record = self.records.get(image_path.name)
        guess = record.ocr_guess if record else ""
        label = record.label if record else ""

        self.filename_var.set(image_path.name)
        self.progress_var.set(f"{self.current_index + 1} / {len(self.images)}")
        self.ocr_var.set(guess or "OCR running...")
        self.label_var.set(label)
        self._display_image(image_path)
        self.entry.focus_set()
        self.entry.selection_range(0, tk.END)
        if record is None or not record.ocr_guess:
            self._run_ocr_in_background(image_path, self.current_index)

    def _display_image(self, image_path: Path) -> None:
        try:
            image = Image.open(image_path)
        except Exception as exc:
            self.image_label.configure(text=f"Could not load image: {exc}", image="")
            return

        width = max(1, int(image.width * self.zoom))
        height = max(1, int(image.height * self.zoom))
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        resized = image.resize((width, height), resampling)
        self.photo = ImageTk.PhotoImage(resized)
        self.image_label.configure(image=self.photo, text="")

    def save_current(self) -> None:
        if not self.images:
            return

        image_path = self.images[self.current_index]
        self.records[image_path.name] = ImageRecord(
            filename=image_path.name,
            label=self.label_var.get().strip(),
            status="labeled",
            ocr_guess=self._current_ocr_guess(),
            updated_at=datetime.now().isoformat(timespec="seconds"),
        )
        should_flush = self.save_tracker.mark_changed()
        self.logger.info(
            "queued label filename=%s pending=%s should_flush=%s",
            image_path.name,
            self.save_tracker.pending_count,
            should_flush,
        )
        if should_flush:
            self.flush_changes("autosave")
        else:
            self.status_var.set(
                f"Queued {image_path.name} ({self.save_tracker.pending_count}/{self.save_tracker.batch_size} before autosave)"
            )

    def save_and_next(self) -> None:
        self.save_current()
        if not self.images:
            return
        self.current_index = find_next_unfinished_index(
            self.images, self.records, self.current_index
        )
        self._show_current_image()

    def skip_image(self) -> None:
        if not self.images:
            return

        image_path = self.images[self.current_index]
        self.records[image_path.name] = ImageRecord(
            filename=image_path.name,
            label="",
            status="skipped",
            ocr_guess=self._current_ocr_guess(),
            updated_at=datetime.now().isoformat(timespec="seconds"),
        )
        should_flush = self.save_tracker.mark_changed()
        self.logger.info(
            "queued skip filename=%s pending=%s should_flush=%s",
            image_path.name,
            self.save_tracker.pending_count,
            should_flush,
        )
        if should_flush:
            self.flush_changes("autosave")
        else:
            self.status_var.set(
                f"Queued skip {image_path.name} ({self.save_tracker.pending_count}/{self.save_tracker.batch_size} before autosave)"
            )
        self.next_image()

    def previous_image(self) -> None:
        if not self.images:
            return
        self.current_index = max(0, self.current_index - 1)
        self._show_current_image()

    def next_image(self) -> None:
        if not self.images:
            return
        if self.current_index >= len(self.images) - 1:
            self.status_var.set("At last image")
        else:
            self.current_index += 1
        self._show_current_image()

    def _current_ocr_guess(self) -> str:
        guess = self.ocr_var.get()
        return "" if guess in {"(no OCR guess)", "OCR running..."} else guess

    def save_now(self) -> None:
        self.flush_changes("manual")

    def flush_changes(self, reason: str) -> None:
        if not self.save_tracker.has_pending:
            self.status_var.set("Nothing new to save")
            self.logger.info("flush skipped reason=%s pending=0", reason)
            return

        self.status_var.set(f"Saving {self.save_tracker.pending_count} change(s)...")
        self.root.update_idletasks()
        self.logger.info(
            "flush start reason=%s pending=%s rows=%s csv=%s",
            reason,
            self.save_tracker.pending_count,
            len(self.records),
            self.csv_path,
        )
        try:
            save_labels(self.csv_path, self.records)
        except Exception:
            self.logger.exception("flush failed reason=%s", reason)
            self.status_var.set("Save failed; check labeler.log")
            return

        saved_count = self.save_tracker.pending_count
        self.save_tracker.mark_flushed()
        self.status_var.set(f"Saved {saved_count} change(s)")
        self.logger.info("flush complete reason=%s saved=%s", reason, saved_count)

    def close(self) -> None:
        self.logger.info("close requested pending=%s", self.save_tracker.pending_count)
        if self.save_tracker.has_pending:
            self.flush_changes("close")
        self.root.destroy()

    def _run_ocr_in_background(self, image_path: Path, image_index: int) -> None:
        self._ocr_request_id += 1
        request_id = self._ocr_request_id

        def worker() -> None:
            if self.hf_ocr_reader is not None:
                guess = self.hf_ocr_reader.read(image_path)
            else:
                guess = read_ocr_guess(image_path, self.tesseract_cmd)
            self.root.after(
                0,
                lambda: self._apply_ocr_guess(
                    request_id, image_index, image_path.name, guess
                ),
            )

        threading.Thread(target=worker, daemon=True).start()

    def _apply_ocr_guess(
        self, request_id: int, image_index: int, filename: str, guess: str
    ) -> None:
        if request_id != self._ocr_request_id or image_index != self.current_index:
            return
        self.ocr_var.set(guess or "(no OCR guess)")
        if not self.label_var.get().strip() and guess:
            self.label_var.set(guess)
            self.entry.selection_range(0, tk.END)

    def _raise_window(self) -> None:
        self.root.update_idletasks()
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.root.attributes("-topmost", True)
        self.root.after(1500, lambda: self.root.attributes("-topmost", False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast desktop image labeler with OCR prefill.")
    parser.add_argument("--folder", default="captchas", help="Folder containing images to label.")
    parser.add_argument("--csv", default="labels.csv", help="CSV file to autosave labels into.")
    parser.add_argument(
        "--tesseract-cmd",
        default=None,
        help="Optional full path to tesseract.exe on Windows.",
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help="Optional local Hugging Face TrOCR model folder for OCR prefill.",
    )
    parser.add_argument(
        "--hf-device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for --hf-model. Use cpu for compatibility, cuda if available.",
    )
    parser.add_argument("--zoom", type=float, default=3.0, help="Image display zoom multiplier.")
    parser.add_argument(
        "--autosave-every",
        type=int,
        default=25,
        help="Write CSV after this many label changes. Ctrl+S/Save Now always flushes.",
    )
    parser.add_argument(
        "--log",
        default="image_labeler/labeler.log",
        help="Path for labeler diagnostics log.",
    )
    return parser.parse_args(argv)


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    image_folder = Path(args.folder)
    csv_path = Path(args.csv)
    log_path = Path(args.log)
    configure_logging(log_path)

    if not image_folder.exists():
        image_folder.mkdir(parents=True)

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        messagebox.showerror("Image Labeler", f"Could not start Tkinter: {exc}")
        return 1

    ImageLabelerApp(
        root=root,
        image_folder=image_folder,
        csv_path=csv_path,
        tesseract_cmd=args.tesseract_cmd,
        hf_model=args.hf_model,
        hf_device=args.hf_device,
        zoom=args.zoom,
        autosave_every=args.autosave_every,
        log_path=log_path,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
