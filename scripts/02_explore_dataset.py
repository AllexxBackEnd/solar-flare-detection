"""Dataset sanity check: box statistics, temporal coverage, near-duplicate frames.

Run this before training. Every number it prints is something you must be able
to explain; anything surprising here is a bug in the data, not in the model.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# Filenames look like 2024_0821_162843.png -> 2024-08-21 16:28:43 UTC
STAMP_RE = re.compile(r"(\d{4})_(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")

# Frames closer together than this are near-identical views of the same Sun.
NEAR_DUPLICATE_WINDOW = timedelta(minutes=30)


def parse_timestamp(name: str) -> datetime | None:
    """Extract the UTC observation time encoded in a frame filename."""
    m = STAMP_RE.search(name)
    if m is None:
        return None
    year, month, day, hour, minute, second = (int(g) for g in m.groups())
    return datetime(year, month, day, hour, minute, second)


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse one YOLO .txt label file into (class_id, xc, yc, w, h) rows."""
    rows: list[tuple[int, float, float, float, float]] = []
    for line in path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        rows.append(
            (int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        )
    return rows


def collect(dataset_dir: Path) -> pd.DataFrame:
    """Walk every labels/ directory under `dataset_dir` into a per-image DataFrame."""
    label_files = sorted(dataset_dir.rglob("labels/*.txt"))
    if not label_files:
        raise SystemExit(f"No YOLO label files found under {dataset_dir}")

    records: list[dict[str, object]] = []
    for lf in label_files:
        boxes = read_label(lf)
        records.append(
            {
                "stem": lf.stem,
                "split": lf.parent.parent.name,
                "timestamp": parse_timestamp(lf.stem),
                "n_boxes": len(boxes),
                "classes": [b[0] for b in boxes],
                "widths": [b[3] for b in boxes],
                "heights": [b[4] for b in boxes],
            }
        )
    return pd.DataFrame(records)


def report(df: pd.DataFrame) -> None:
    """Print the summary and write plots to reports/."""
    REPORTS.mkdir(exist_ok=True)

    print(f"\nImages:            {len(df)}")
    print(f"Splits:            {dict(df['split'].value_counts())}")

    total_boxes = int(df["n_boxes"].sum())
    print(f"Total boxes:       {total_boxes}")
    print(f"Boxes per image:   mean {df['n_boxes'].mean():.2f}, median "
          f"{df['n_boxes'].median():.0f}, max {df['n_boxes'].max()}")
    print(f"Empty images:      {(df['n_boxes'] == 0).sum()}")

    class_counts = Counter(c for row in df["classes"] for c in row)
    print(f"Class histogram:   {dict(class_counts)}")

    widths = np.array([w for row in df["widths"] for w in row])
    heights = np.array([h for row in df["heights"] for h in row])
    if widths.size:
        areas = widths * heights
        print(f"Box width  (rel):  mean {widths.mean():.4f}, p50 {np.median(widths):.4f}")
        print(f"Box height (rel):  mean {heights.mean():.4f}, p50 {np.median(heights):.4f}")
        print(f"Box area   (rel):  p50 {np.median(areas):.6f}  "
              f"-> at 640px that is ~{np.sqrt(np.median(areas)) * 640:.1f}px on a side")

    dated = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if not dated.empty:
        print(f"\nTime range:        {dated['timestamp'].min()} .. {dated['timestamp'].max()}")
        gaps = dated["timestamp"].diff().dropna()
        near_dupes = int((gaps < NEAR_DUPLICATE_WINDOW).sum())
        print(f"Frames <30 min apart from the previous one: {near_dupes} "
              f"({near_dupes / len(dated):.1%})")
        if near_dupes:
            print("  -> these are near-duplicates. A random train/val split leaks them")
            print("     across sides and inflates mAP. Use 04_split_by_time.py instead.")

        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(dated["timestamp"], dated["n_boxes"], ".", ms=3)
        ax.set_xlabel("observation time (UTC)")
        ax.set_ylabel("boxes per frame")
        ax.set_title("Annotation count over time")
        fig.tight_layout()
        fig.savefig(REPORTS / "boxes_over_time.png", dpi=130)
        print(f"\nSaved {REPORTS / 'boxes_over_time.png'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].hist(df["n_boxes"], bins=range(0, int(df["n_boxes"].max()) + 2), align="left")
    axes[0].set_xlabel("boxes per image")
    axes[0].set_ylabel("images")
    if widths.size:
        axes[1].scatter(widths, heights, s=4, alpha=0.25)
        axes[1].set_xlabel("box width (relative)")
        axes[1].set_ylabel("box height (relative)")
    fig.tight_layout()
    fig.savefig(REPORTS / "box_stats.png", dpi=130)
    print(f"Saved {REPORTS / 'box_stats.png'}")

    dated.drop(columns=["classes", "widths", "heights"]).to_csv(
        REPORTS / "images.csv", index=False
    )
    print(f"Saved {REPORTS / 'images.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data" / "raw",
        help="directory containing the YOLO-format dataset",
    )
    args = parser.parse_args()
    report(collect(args.dataset))


if __name__ == "__main__":
    main()
