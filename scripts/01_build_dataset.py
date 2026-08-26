"""Build the dataset: SDO/AIA images from Helioviewer, labels from the HEK flare catalogue.

No account, no API key, no manual annotation. Every frame is labelled by asking
NASA's Heliophysics Events Knowledgebase whether a GOES-classified flare was in
progress at that exact moment.

Why 131 A by default: it is the Fe XXI line, ~10 MK plasma. The quiet Sun is
nearly black there and a flare is an unmistakable compact source, so the label
is actually visible in the pixels. On a full-disk H-alpha or 171 A image a flare
is a faint smudge against permanently bright plage, and a classifier ends up
learning "how many active regions are on the disk" instead of "is a flare
happening" -- the same confusion that ruins hand-annotated flare datasets.

Downloads are resumable: rerun the same command to fill in whatever is missing.
"""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sunpy.net import Fido
from sunpy.net import attrs as a
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

HELIOVIEWER = "https://api.helioviewer.org/v2/takeScreenshot/"
# HEK aggregates several detection pipelines. This is the GOES/SWPC-derived
# official flare list -- the others either lack a GOES class or fire on every
# small brightening.
CATALOGUE = "SSW Latest Events"
GOES_ORDER = ["A", "B", "C", "M", "X"]

# Helioviewer only accepts scales that are power-of-two multiples of the
# instrument's native 0.6 arcsec/px. 4.8 puts the whole disk in 512 px.
IMAGE_SCALE = 4.8


def fetch_flare_intervals(start: str, end: str, min_class: str) -> pd.DataFrame:
    """Fetch GOES-classified flares from HEK and keep those at or above min_class."""
    print(f"Querying HEK for flares between {start} and {end} ...")
    table = Fido.search(a.Time(start, end), a.hek.EventType("FL"))["hek"]

    threshold = GOES_ORDER.index(min_class.upper())
    rows: list[dict[str, object]] = []
    for i in range(len(table)):
        cls = str(table["fl_goescls"][i]).strip()
        if not cls or table["frm_name"][i] != CATALOGUE:
            continue
        if cls[0].upper() not in GOES_ORDER or GOES_ORDER.index(cls[0].upper()) < threshold:
            continue
        rows.append(
            {
                "start": pd.Timestamp(str(table["event_starttime"][i])),
                "end": pd.Timestamp(str(table["event_endtime"][i])),
                "goes_class": cls,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(
            f"HEK returned no {min_class}-class-or-stronger flares in this range. "
            "Solar minimum years (2018-2020) are nearly empty -- try 2012-2015 or 2023-2025."
        )
    print(f"  {len(df)} flares at or above class {min_class.upper()}")
    return df


def label_grid(grid: pd.DatetimeIndex, flares: pd.DataFrame) -> pd.DataFrame:
    """Mark each grid instant flare/quiet by testing it against every flare interval."""
    starts = flares["start"].to_numpy()
    ends = flares["end"].to_numpy()

    labels: list[str] = []
    classes: list[str] = []
    for ts in grid.to_numpy():
        hits = (starts <= ts) & (ends >= ts)
        if hits.any():
            labels.append("flare")
            # if several overlap, record the strongest
            classes.append(max(flares.loc[hits, "goes_class"], key=_class_key))
        else:
            labels.append("quiet")
            classes.append("")
    return pd.DataFrame({"timestamp": grid, "label": labels, "goes_class": classes})


def _class_key(cls: str) -> tuple[int, float]:
    """Sort key turning a GOES class like 'M1.5' into something comparable."""
    letter = GOES_ORDER.index(cls[0].upper()) if cls[:1].upper() in GOES_ORDER else -1
    try:
        return (letter, float(cls[1:]))
    except ValueError:
        return (letter, 0.0)


def download_one(ts: pd.Timestamp, wavelength: int, size: int, dest: Path) -> bool:
    """Fetch one full-disk PNG. Returns False if the frame is unavailable."""
    if dest.exists() and dest.stat().st_size > 1024:
        return True

    url = (
        f"{HELIOVIEWER}?date={ts.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"&imageScale={IMAGE_SCALE}&layers=%5BSDO,AIA,{wavelength},1,100%5D"
        f"&x0=0&y0=0&width={size}&height={size}&display=true&watermark=false"
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1024:
                return False
            dest.write_bytes(data)
            return True
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 2:
                return False
            time.sleep(2 * (attempt + 1))
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-01-01", help="UTC date, inclusive")
    parser.add_argument("--end", default="2024-03-31", help="UTC date, inclusive")
    parser.add_argument("--cadence", type=int, default=30, help="minutes between frames")
    parser.add_argument(
        "--min-class", default="C", choices=["A", "B", "C", "M", "X"],
        help="weakest GOES class that counts as a flare. C gives a ~25/75 balance at "
             "solar maximum; M gives ~10/90 but a far more obvious visual signal",
    )
    parser.add_argument("--wavelength", type=int, default=131, help="AIA channel in angstrom")
    parser.add_argument("--size", type=int, default=512, help="output PNG side in pixels")
    parser.add_argument("--workers", type=int, default=4, help="parallel downloads (be polite)")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()

    flares = fetch_flare_intervals(args.start, args.end, args.min_class)
    grid = pd.date_range(args.start, f"{args.end} 23:59", freq=f"{args.cadence}min")
    df = label_grid(grid, flares)

    balance = df["label"].value_counts()
    print(f"\nGrid: {len(df)} frames every {args.cadence} min")
    print(f"  flare: {balance.get('flare', 0)} ({balance.get('flare', 0) / len(df):.1%})")
    print(f"  quiet: {balance.get('quiet', 0)} ({balance.get('quiet', 0) / len(df):.1%})")

    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    df["file"] = [images / f"{ts.strftime('%Y_%m%d_%H%M%S')}.png" for ts in df["timestamp"]]

    print(f"\nDownloading AIA {args.wavelength} A into {images} ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = list(
            tqdm(
                pool.map(
                    lambda r: download_one(r[0], args.wavelength, args.size, r[1]),
                    zip(df["timestamp"], df["file"], strict=True),
                ),
                total=len(df),
                unit="frame",
            )
        )

    df["downloaded"] = ok
    missing = (~df["downloaded"]).sum()
    df = df[df["downloaded"]].drop(columns=["downloaded"])
    df["file"] = df["file"].map(lambda p: p.name)

    labels_csv = args.out / "labels.csv"
    df.to_csv(labels_csv, index=False)

    final = df["label"].value_counts()
    print(f"\n{len(df)} frames saved, {missing} unavailable (SDO data gaps)")
    print(f"  flare: {final.get('flare', 0)}   quiet: {final.get('quiet', 0)}")
    print(f"Wrote {labels_csv}")


if __name__ == "__main__":
    main()
