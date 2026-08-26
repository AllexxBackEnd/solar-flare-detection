"""Build a leak-free chronological split in the folder-per-class layout YOLO expects.

Why not a random split: two things make random splitting dishonest here.

  1. Frames 30 minutes apart are near-identical images.
  2. A solar active region stays visible for ~13 days as it rotates across the
     disk, so the same magnetic configuration recurs in hundreds of frames
     spread over two weeks.

Either one puts near-copies of a validation frame into training. The fix is to
cut the timeline into three contiguous blocks and discard a buffer of
`--gap-days` around each cut.

Choosing --gap-days is a real trade-off, not a formality. 2-3 days kills the
near-duplicate leak. Fully decorrelating active regions needs ~14, which costs
28 days of data — only worth it if your range spans many months.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("flare", "quiet")


def assign_splits(
    df: pd.DataFrame, val_frac: float, test_frac: float, gap_days: int
) -> pd.DataFrame:
    """Label each row train/val/test by time, dropping frames inside the buffer gaps."""
    t_min, t_max = df["timestamp"].min(), df["timestamp"].max()
    span = t_max - t_min
    gap = timedelta(days=gap_days)

    # The two buffer gaps are carved out of the timeline, so the split fractions
    # apply to what is left over — otherwise the gaps push the test window past
    # the end of the data and it comes out empty.
    usable = span - 2 * gap
    if usable.total_seconds() <= 0:
        raise SystemExit(
            f"Timeline is {span.days} days but the buffers need {2 * gap_days}. "
            "Lower --gap-days or build a longer time range."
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
    print(f"  buffer gaps: {gap_days} days on each side of a cut\n")

    table = pd.crosstab(df["split"], df["label"])
    print(table.to_string())
    for split in ("train", "val", "test"):
        if split in table.index and table.loc[split].min() == 0:
            print(f"\nWARNING: '{split}' has no frames of one class — widen the date range.")
    return df


def materialise(df: pd.DataFrame, src: Path, dst: Path) -> None:
    """Copy files into dst/{split}/{class}/ — the layout Ultralytics classify expects."""
    if dst.exists():
        shutil.rmtree(dst)

    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (dst / split / cls).mkdir(parents=True, exist_ok=True)

    copied = 0
    for row in df.itertuples():
        if row.split == "dropped":
            continue
        source = src / "images" / row.file
        if not source.exists():
            continue
        shutil.copy2(source, dst / row.split / row.label / row.file)
        copied += 1

    df[df["split"] != "dropped"].to_csv(dst / "split.csv", index=False)
    print(f"\nCopied {copied} frames into {dst}")
    print(f"Wrote {dst / 'split.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--dst", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--gap-days", type=int, default=3)
    args = parser.parse_args()

    labels = args.src / "labels.csv"
    if not labels.exists():
        raise SystemExit(f"{labels} not found — run scripts/01_build_dataset.py first.")

    df = pd.read_csv(labels, parse_dates=["timestamp"]).sort_values("timestamp")
    df = assign_splits(df, args.val_frac, args.test_frac, args.gap_days)
    materialise(df, args.src, args.dst)


if __name__ == "__main__":
    main()
