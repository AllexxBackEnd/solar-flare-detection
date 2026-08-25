"""Build a leak-free chronological train/val/test split.

Why not a random split: two things make random splitting dishonest here.

  1. Consecutive frames minutes apart are near-identical images.
  2. A solar active region stays visible for ~13 days as it rotates across the
     disk, so the *same* region appears in hundreds of frames spread over two
     weeks.

Either one puts near-copies of a validation image into training. The fix is to
cut the timeline into three contiguous blocks and throw away a buffer of
`--gap-days` around each cut, so no active region survives across a boundary.
"""

from __future__ import annotations

import argparse
import re
import shutil
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
STAMP_RE = re.compile(r"(\d{4})_(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def parse_timestamp(name: str) -> pd.Timestamp | None:
    """Extract the UTC observation time encoded in a frame filename."""
    m = STAMP_RE.search(name)
    if m is None:
        return None
    year, month, day, hour, minute, second = (int(g) for g in m.groups())
    return pd.Timestamp(year, month, day, hour, minute, second)


def index_dataset(src: Path) -> pd.DataFrame:
    """Pair every image under `src` with its label file and observation time."""
    records: list[dict[str, object]] = []
    for img in sorted(src.rglob("images/*")):
        if img.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = img.parent.parent / "labels" / f"{img.stem}.txt"
        records.append(
            {
                "image": img,
                "label": label if label.exists() else None,
                "timestamp": parse_timestamp(img.stem),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit(f"No images found under {src}")

    undated = df["timestamp"].isna().sum()
    if undated:
        raise SystemExit(
            f"{undated} filenames carry no timestamp — a chronological split is "
            "impossible. Inspect the filenames before continuing."
        )
    return df.sort_values("timestamp").reset_index(drop=True)


def assign_splits(
    df: pd.DataFrame, val_frac: float, test_frac: float, gap_days: int
) -> pd.DataFrame:
    """Label each row train/val/test by time, dropping frames inside the buffer gaps."""
    t_min, t_max = df["timestamp"].min(), df["timestamp"].max()
    span = t_max - t_min
    gap = timedelta(days=gap_days)

    # The two buffer gaps are carved out of the timeline, so the split
    # fractions apply to what is left over — otherwise the gaps push the test
    # window past the end of the data and it comes out empty.
    usable = span - 2 * gap
    if usable.total_seconds() <= 0:
        raise SystemExit(
            f"Timeline is {span.days} days but the buffers need {2 * gap_days}. "
            "Lower --gap-days or collect a longer time range."
        )

    train_end = t_min + usable * (1.0 - val_frac - test_frac)
    val_start, val_end = train_end + gap, train_end + gap + usable * val_frac
    test_start = val_end + gap

    def bucket(ts: pd.Timestamp) -> str:
        if ts <= train_end:
            return "train"
        if val_start <= ts <= val_end:
            return "val"
        if ts >= test_start:
            return "test"
        return "dropped"

    df = df.copy()
    df["split"] = df["timestamp"].map(bucket)

    print(f"Timeline: {t_min.date()} .. {t_max.date()}  ({span.days} days, "
          f"{usable.days} usable after buffers)")
    print(f"  train  <= {train_end.date()}")
    print(f"  val     {val_start.date()} .. {val_end.date()}")
    print(f"  test    {test_start.date()} .. {t_max.date()}")
    print(f"  buffer gaps: {gap_days} days on each side of a cut")
    print(f"\nCounts: {dict(df['split'].value_counts())}")
    return df


def materialise(df: pd.DataFrame, dst: Path, class_names: list[str]) -> None:
    """Copy files into dst/{split}/{images,labels}/ and write data.yaml."""
    if dst.exists():
        shutil.rmtree(dst)

    for split in ("train", "val", "test"):
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)

    for row in df.itertuples():
        if row.split == "dropped":
            continue
        shutil.copy2(row.image, dst / row.split / "images" / row.image.name)
        target = dst / row.split / "labels" / f"{row.image.stem}.txt"
        if row.label is not None:
            shutil.copy2(row.label, target)
        else:
            target.touch()  # explicit negative: image with no objects

    config = {
        "path": str(dst.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": dict(enumerate(class_names)),
    }
    (dst / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"\nWrote {dst / 'data.yaml'}")


def read_class_names(src: Path) -> list[str]:
    """Reuse the class names from the downloaded dataset's data.yaml if present."""
    for candidate in sorted(src.rglob("data.yaml")):
        names = yaml.safe_load(candidate.read_text()).get("names")
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        if isinstance(names, list):
            return names
    return ["flare"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--dst", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument(
        "--gap-days", type=int, default=14,
        help="days discarded around each split boundary (~1 active region lifetime)",
    )
    args = parser.parse_args()

    df = index_dataset(args.src)
    df = assign_splits(df, args.val_frac, args.test_frac, args.gap_days)
    materialise(df, args.dst, read_class_names(args.src))


if __name__ == "__main__":
    main()
