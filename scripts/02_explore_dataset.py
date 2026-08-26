"""Dataset sanity check: class balance, temporal coverage, near-duplicate frames.

Run this before training. Every number it prints is something you must be able
to explain; anything surprising here is a bug in the data, not in the model.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# Frames closer together than this show near-identical Suns.
NEAR_DUPLICATE_WINDOW = timedelta(minutes=45)


def report(df: pd.DataFrame, images: Path) -> None:
    """Print the summary and write plots to reports/."""
    REPORTS.mkdir(exist_ok=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    counts = df["label"].value_counts()
    n = len(df)
    print(f"\nFrames:            {n}")
    for label in ("flare", "quiet"):
        c = counts.get(label, 0)
        print(f"  {label:6s}           {c:5d}  ({c / n:.1%})")

    majority = counts.max() / n
    print(f"\nAlways-guess-the-majority accuracy: {majority:.1%}")
    print("  -> any model scoring near this has learned nothing. Judge by TSS.")

    flares = df[df["label"] == "flare"]
    if not flares.empty:
        by_class = flares["goes_class"].astype(str).str[0].value_counts()
        print(f"\nGOES class of flare frames: {dict(by_class)}")

    print(f"\nTime range:        {df['timestamp'].min()} .. {df['timestamp'].max()}")
    span_days = (df["timestamp"].max() - df["timestamp"].min()).days
    print(f"Span:              {span_days} days")

    gaps = df["timestamp"].diff().dropna()
    near = int((gaps < NEAR_DUPLICATE_WINDOW).sum())
    print(f"Frames <45 min apart from the previous one: {near} ({near / n:.1%})")
    if near:
        print("  -> near-duplicates. A random split leaks them across sides and")
        print("     inflates every metric. Use 03_split_by_time.py instead.")

    missing = [f for f in df["file"] if not (images / f).exists()]
    if missing:
        print(f"\nWARNING: {len(missing)} rows in labels.csv have no image file")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    is_flare = (df["label"] == "flare").astype(int)
    axes[0].plot(df["timestamp"], is_flare, ".", ms=3)
    axes[0].set_ylabel("flare = 1")
    axes[0].set_yticks([0, 1])
    axes[0].set_title("Label over time")
    daily = df.set_index("timestamp")["label"].eq("flare").resample("1D").mean()
    axes[1].bar(daily.index, daily.to_numpy(), width=0.9)
    axes[1].set_ylabel("flare fraction / day")
    axes[1].set_xlabel("UTC")
    fig.tight_layout()
    fig.savefig(REPORTS / "labels_over_time.png", dpi=130)
    print(f"\nSaved {REPORTS / 'labels_over_time.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()

    labels = args.dataset / "labels.csv"
    if not labels.exists():
        raise SystemExit(f"{labels} not found — run scripts/01_build_dataset.py first.")

    report(pd.read_csv(labels, parse_dates=["timestamp"]), args.dataset / "images")


if __name__ == "__main__":
    main()
