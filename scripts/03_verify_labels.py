"""Cross-check the dataset labels against NASA's official flare catalogue (HEK).

This answers the single question the whole project rests on: are the boxes in
this dataset actually solar flares?

Every frame filename carries its UTC observation time, so for each frame we can
ask the Heliophysics Events Knowledgebase how many GOES-classified flares were
in progress at that moment, and compare with how many boxes the annotator drew.

Interpretation of the output:
  * counts roughly agree, positive correlation -> the labels are flares.
  * boxes >> catalogued flares, no correlation  -> the labels are active
    regions / plage, and the project is really "active region detection".
    That is still a fine project, but it must be renamed and re-scoped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sunpy.net import Fido
from sunpy.net import attrs as a

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# HEK aggregates several detection pipelines; this one is the standard
# GOES/SWPC-derived flare list and avoids counting the same flare many times.
PREFERRED_SOURCE = "SSW Latest Events"


def fetch_flares(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch GOES-classified flares from HEK for the given time range."""
    print(f"Querying HEK for flares between {start} and {end} ...")
    result = Fido.search(
        a.Time(start.isoformat(), end.isoformat()),
        a.hek.EventType("FL"),
    )
    table = result["hek"]

    columns = ["event_starttime", "event_peaktime", "event_endtime", "fl_goescls", "frm_name"]
    df = table[columns].to_pandas()

    df = df[df["fl_goescls"].astype(str).str.strip() != ""]
    preferred = df[df["frm_name"] == PREFERRED_SOURCE]
    if not preferred.empty:
        df = preferred
    else:
        print(f"  warning: no '{PREFERRED_SOURCE}' entries; keeping all sources "
              "(flare counts may be inflated by duplicate detections)")

    for col in ("event_starttime", "event_peaktime", "event_endtime"):
        df[col] = pd.to_datetime(df[col])

    df["goes_class"] = df["fl_goescls"].astype(str).str[0]
    print(f"  {len(df)} flares: {dict(df['goes_class'].value_counts())}")
    return df.reset_index(drop=True)


def count_active_flares(images: pd.DataFrame, flares: pd.DataFrame) -> pd.Series:
    """For each frame, count flares whose start..end interval contains its timestamp."""
    starts = flares["event_starttime"].to_numpy()
    ends = flares["event_endtime"].to_numpy()

    counts = []
    for ts in images["timestamp"].to_numpy():
        counts.append(int(((starts <= ts) & (ends >= ts)).sum()))
    return pd.Series(counts, index=images.index, name="n_flares_hek")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, default=REPORTS / "images.csv",
        help="images.csv produced by 02_explore_dataset.py",
    )
    args = parser.parse_args()

    if not args.images.exists():
        raise SystemExit(f"{args.images} not found — run scripts/02_explore_dataset.py first.")

    images = pd.read_csv(args.images, parse_dates=["timestamp"]).dropna(subset=["timestamp"])
    flares = fetch_flares(images["timestamp"].min(), images["timestamp"].max())

    images["n_flares_hek"] = count_active_flares(images, flares)

    matched = images[["n_boxes", "n_flares_hek"]]
    corr = matched["n_boxes"].corr(matched["n_flares_hek"])

    print("\n--- labels vs HEK catalogue ---")
    print(f"Frames compared:            {len(images)}")
    print(f"Mean boxes drawn:           {matched['n_boxes'].mean():.2f}")
    print(f"Mean flares in HEK:         {matched['n_flares_hek'].mean():.2f}")
    print(f"Frames with 0 HEK flares:   {(matched['n_flares_hek'] == 0).sum()}")
    print(f"Pearson correlation:        {corr:.3f}")

    if corr < 0.2 and matched["n_boxes"].mean() > 2 * max(matched["n_flares_hek"].mean(), 0.1):
        print(
            "\nVERDICT: the boxes do NOT track catalogued flares.\n"
            "They are almost certainly active regions / plage, not flares.\n"
            "Rename the task to 'active region detection' or rebuild the labels\n"
            "from HEK coordinates (see README, 'Building honest labels')."
        )
    else:
        print("\nVERDICT: box counts track the flare catalogue — labels look plausible.")

    out = REPORTS / "labels_vs_hek.csv"
    images.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
