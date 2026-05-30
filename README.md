# Image Labeler

Desktop image labeling tool for fast CAPTCHA-style datasets.

## Setup

```bash
python -m pip install -r requirements.txt
```

Install Tesseract OCR for prefill guesses:

- Windows installer: https://github.com/UB-Mannheim/tesseract/wiki
- Common install path: `C:\Program Files\Tesseract-OCR\tesseract.exe`

The app still works without Tesseract; the label box will simply start blank.

## Usage

Put images in:

```text
image_labeler/captchas/
```

Run:

```bash
python -m image_labeler.labeler --folder image_labeler/captchas --csv image_labeler/labels.csv
```

If Tesseract is not on PATH:

```bash
python -m image_labeler.labeler --folder image_labeler/captchas --csv image_labeler/labels.csv --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

## Controls

- `Enter`: save label and go next
- `PageUp`: previous image
- `PageDown`: next image
- `Esc` or `Ctrl+K`: skip image
- `Ctrl+S`: save current label without moving

Labels autosave to CSV with:

```text
filename,label,status,ocr_guess,updated_at
```

## Fast-Track With Local Model Predictions

After you have a seed set of human labels, use a local Hugging Face OCR model to
pre-label the remaining images:

```bash
python -m pip install -r requirements.txt
python -m image_labeler.predict_labels --folder image_labeler/captchas --csv image_labeler/labels.csv --device cuda --batch-size 8
```

The default model is:

```text
anuashok/ocr-captcha-v3
```

Rows written by this script use `status=predicted`. The GUI treats those rows as
unfinished, so reviewing is fast: press `Enter` when the prediction is correct,
or type the correction and press `Enter`.

Re-running the prediction command skips existing `predicted`, `labeled`, and
`skipped` rows by default. Add `--refresh-predicted` only if you want to run the
model again for previously predicted rows.

To test the pipeline on a small batch first:

```bash
python -m image_labeler.predict_labels --folder image_labeler/captchas --csv image_labeler/labels.csv --device cuda --batch-size 8 --limit 20
```
