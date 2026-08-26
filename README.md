# Solar flare classification from SDO/AIA 131 Å images

*[Русская версия](README.ru.md)*

Binary classification of full-disk solar images: **is a flare in progress right
now?** Images come from SDO/AIA via Helioviewer, labels come from NASA's HEK
flare catalogue. No API key, no account, no hand annotation.

## Why 131 Å, and why classification

**Why classification.** Localising flares needs bounding boxes, and no public
dataset has them — the field frames this as either flare *prediction* from
active-region cutouts or as event *catalogues* of coordinates without images.
Reducing the task to flare/no-flare makes the label derivable from a timestamp
alone, which removes the entire annotation problem.

**Why 131 Å.** This is the Fe XXI line, ~10 MK plasma. The quiet Sun is nearly
black there and a flare is an unmistakable compact source:

| quiet, same day | X8.7 flare, 2024-05-14 |
|---|---|
| no compact bright source | blazing point with diffraction spikes |

That matters more than it sounds. A flare covers roughly 1% of the disk. On a
full-disk H-alpha or 171 Å image it is a faint smudge against permanently bright
plage — but *how many active regions are on the disk* correlates strongly with
whether a flare is happening. A classifier will happily learn that shortcut,
score well, and know nothing about flares. Picking a channel where the flare
dominates the frame is what keeps the task honest.

**Known limits, stated up front.** GOES X-ray sensors answer this question more
accurately and more cheaply than any image model. This is a learning project,
not an operational instrument. The more useful neighbouring questions are flare
*prediction* (will one happen in the next N hours) and flare *class* regression
(C / M / X from the frame at peak).

## Class balance — measured, not guessed

Fraction of 12-minute slots with a GOES-classified flare in progress:

| Period | Flares in month | Frames with a flare | With M/X |
|---|---|---|---|
| May 2024 (solar maximum) | 470 | **26.6%** | 10.1% |
| October 2019 (solar minimum) | 7 | **0.6%** | 0% |

Build your dataset from **2012–2015 or 2023–2025**. Solar minimum years give a
0.6% positive rate and a hopeless needle-in-a-haystack problem.

## Setup

```bash
uv sync
```

## Pipeline

### 1. Build the dataset

```bash
uv run python scripts/01_build_dataset.py --start 2024-01-01 --end 2024-03-31
```

Queries HEK once, lays a 30-minute grid over the range, labels each instant
flare/quiet, then pulls one 512×512 PNG per instant from Helioviewer. Downloads
are resumable — rerun the same command to fill gaps.

Measured cost: **1.28 frames/s, ~270 KB each**. Three months at 30-minute
cadence is ~4400 frames, about 57 minutes and 1.2 GB.

`--min-class` sets what counts as a flare. `C` (default) gives a ~25/75 balance
at solar maximum; `M` gives ~10/90 but a far more obvious visual signal.

### 2. Look at the data before modelling it

```bash
uv run python scripts/02_explore_dataset.py
```

Class balance, the majority-class accuracy you must beat, GOES class mix,
temporal coverage, near-duplicate count.

### 3. Build a leak-free split

```bash
uv run python scripts/03_split_by_time.py
```

Chronological, not random — frames 30 minutes apart are near-identical, and an
active region recurs for ~13 days as the Sun rotates. Cuts the timeline into
three blocks and discards a buffer around each boundary. `--gap-days` defaults
to 3, which kills the near-duplicate leak; 14 fully decorrelates active regions
but costs 28 days of data, so only use it on a range spanning many months.

### 4. Train

```bash
uv run python scripts/04_train_model.py --epochs 60
```

Fine-tunes `yolo11n-cls` from ImageNet weights. Augmentation is domain-tuned:
free rotation and flips (the Sun has no canonical orientation), no colour jitter
(brightness is calibrated signal), no random erasing (it can delete the flare
and keep the label), no auto_augment.

### 5. Measure, once

```bash
uv run python scripts/05_evaluate_on_test.py
```

Reports confusion matrix, precision, recall, false alarm rate, PR-AUC, HSS and
**TSS** — plus a threshold sweep.

### 6. Classify new images

```bash
uv run python scripts/06_classify_images.py path/to/image.png
```

## Report TSS, not accuracy

At a 22/78 split a model that always answers "quiet" scores **78% accuracy**.
From an actual smoke run on this pipeline:

```
accuracy    0.750     <- above the 0.722 baseline, looks fine
TSS         0.100     <- almost no skill
```

**TSS** (True Skill Statistic) = recall − false alarm rate. It is the standard
score in solar flare forecasting, it is insensitive to class balance, and 0
means no skill whether the model guesses randomly or answers "quiet" every time.
Put TSS in the README, not accuracy.

## Measured speed (Apple M4, 10-core GPU, MPS)

| Stage | Measured | Three months of data |
|---|---|---|
| Download | 1.28 frames/s | ~57 min, 1.2 GB |
| Training, `yolo11n-cls` @ 448px | 0.051 s/image/epoch | ~2.4 min/epoch, ~2.4 h for 60 epochs |

Dropping `--imgsz` to 320 roughly halves training time at some cost to recall on
weak C-class flares. Ultralytics has no working mixed-precision path on MPS, so
`amp` is off and `workers=0` — both handled in `04_train_model.py`. A fanless
MacBook Air throttles under sustained load.

## Layout

```
scripts/01_build_dataset.py      HEK labels + Helioviewer images -> data/raw/
scripts/02_explore_dataset.py    class balance and leak checks -> reports/
scripts/03_split_by_time.py      chronological split -> data/processed/
scripts/04_train_model.py        yolo11n-cls fine-tuning -> runs/
scripts/05_evaluate_on_test.py   TSS / HSS / PR-AUC on held-out test
scripts/06_classify_images.py    inference on new images
```

## Data sources

- Images: [Helioviewer](https://helioviewer.org/) — SDO/AIA, NASA
- Labels: [Heliophysics Events Knowledgebase](https://www.lmsal.com/hek/) via
  [sunpy](https://sunpy.org/), GOES/SWPC flare list
