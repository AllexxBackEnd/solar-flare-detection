# Solar flare detection on full-disk H-alpha images

*[Русская версия](README.ru.md)*

Object detection on full-disk solar images. Fine-tunes a YOLO11 detector to
localise flare-like brightenings, then validates the result against NASA's
official flare catalogue.

## Read this first: the dataset has a problem

Source: [`airglow/solar-flare-m38z2`](https://universe.roboflow.com/airglow/solar-flare-m38z2)
(CC BY 4.0, 1159 images, 1 class, object detection).

What the inspection found:

| Property | Value | Consequence |
|---|---|---|
| Images | 1159, all in `train` | No val/test exists. You must build the split yourself. |
| Published versions | **0** | Cannot be downloaded directly. Fork it first (step 1). |
| Class names | a single class literally named `0` | Nobody named it. Treat all semantics as unverified. |
| Filenames | `2024_0821_162843.png` — UTC timestamps | Lets us cross-check labels against real catalogues. |
| Time coverage | ~Aug 2024 and earlier, 24h/day | Full 24h coverage means a ground-station *network*, most likely GONG H-alpha. |
| Boxes per frame | frequently 8–14 | **The Sun almost never has 10 simultaneous flares.** |
| Near-duplicate frames | pairs 3–8 minutes apart exist | A random split leaks them and inflates mAP. |

The last two rows are the important ones. A count of 8–14 boxes per frame is
consistent with **active regions / plage**, not with flares in progress.
`scripts/03_verify_labels.py` settles this empirically by querying NASA's
Heliophysics Events Knowledgebase for the exact observation times and comparing
counts. Run it before you train anything.

If it reports that the labels are active regions, you have two honest options:

1. **Re-scope**: call the project *active region detection*. Still a real,
   useful computer-vision task, and the labels support it.
2. **Rebuild the labels**: HEK gives flare time, GOES class and heliographic
   coordinates. Combined with `sunpy` you can generate boxes automatically for
   tens of thousands of frames — better labels than any hand annotation, and a
   far stronger portfolio project.

What you must not do is train on these labels and call the result a flare
detector.

## Setup

```bash
uv sync
```

## Pipeline

### 1. Get the data

The upstream project has no published version, so Roboflow will not serve it.
Fork it into your own workspace:

1. Sign in at [roboflow.com](https://roboflow.com) (free tier is enough).
2. Open the dataset page and press **Fork Dataset**.
3. In your copy, **Generate** a version with **no augmentations** and no
   preprocessing beyond `Resize`. Augmentations baked into the download would
   scatter copies of the same frame across train and val.
4. Copy `.env.example` to `.env` and fill in your API key and workspace slug.
   `.env` is gitignored — never commit it.

```bash
cp .env.example .env
uv run python scripts/01_download_dataset.py
```

### 2. Look at the data before modelling it

```bash
uv run python scripts/02_explore_dataset.py
```

Box counts, box sizes, temporal coverage, near-duplicate frames. Writes plots
and `reports/images.csv`.

### 3. Verify the labels are what they claim to be

```bash
uv run python scripts/03_verify_labels.py
```

Queries HEK and correlates catalogued flares against drawn boxes. This is the
step that decides what the project actually is.

### 4. Build a leak-free split

```bash
uv run python scripts/04_split_by_time.py
```

Chronological, not random. An active region stays visible for ~13 days as the
Sun rotates, so the same region would otherwise appear on both sides of a random
split. The script cuts the timeline into three blocks and discards a 14-day
buffer around each boundary.

### 5. Train

```bash
uv run python scripts/05_train_model.py --model yolo11n.pt --epochs 60 --imgsz 640
```

Fine-tunes from COCO-pretrained weights. Augmentation is domain-tuned: free
rotation and flips (the Sun has no canonical orientation), no hue/saturation
jitter (colour is calibrated signal), no mosaic (it invents impossible Suns).

### 6. Measure, once

```bash
uv run python scripts/06_evaluate_on_test.py --weights runs/baseline/weights/best.pt
```

Only after you have stopped iterating. Report recall alongside mAP — a missed
flare costs more than a false alarm.

### 7. Predict

```bash
uv run python scripts/07_detect_flares.py path/to/image.png
```

## Measured training speed (Apple M4, 10-core GPU, MPS)

Benchmarked on this machine with 640px synthetic frames of the same shape:

| Model | imgsz | batch | per image | ~700 train images | 100 epochs |
|---|---|---|---|---|---|
| yolo11n | 640 | 16 | 0.13 s | ~1.6 min/epoch | ~2.5 h |
| yolo11s | 640 | 16 | 0.37 s | ~4.3 min/epoch | ~7 h |
| yolo11s | 1024 | 8 | 0.73 s | ~8.5 min/epoch | ~14 h |

Start with `yolo11n` at 640. Move to 1024 only if error analysis shows small
objects being missed, and run that on a free Colab/Kaggle T4 rather than the
laptop.

Notes on Apple silicon: Ultralytics has no working mixed-precision path on MPS,
so `amp` is disabled and `workers=0` (the MPS dataloader deadlocks otherwise) —
both handled in `05_train_model.py`. A fanless MacBook Air throttles under sustained
load, so expect the longer end of these ranges.

## Layout

```
scripts/01_download_dataset.py   Roboflow -> data/raw/
scripts/02_explore_dataset.py    dataset statistics -> reports/
scripts/03_verify_labels.py      labels vs NASA HEK flare catalogue
scripts/04_split_by_time.py      chronological leak-free split -> data/processed/
scripts/05_train_model.py        YOLO11 fine-tuning -> runs/
scripts/06_evaluate_on_test.py   final held-out test measurement
scripts/07_detect_flares.py      inference on new images
```

## Citation

```bibtex
@misc{solar-flare-m38z2_dataset,
  title  = {solar-flare Dataset},
  author = {airglow},
  url    = {https://universe.roboflow.com/airglow/solar-flare-m38z2},
  year   = {2026}
}
```
