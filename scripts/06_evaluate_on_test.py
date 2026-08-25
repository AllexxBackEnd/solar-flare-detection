"""Final measurement on the held-out test split.

Run this ONCE, at the very end. Every time you look at the test set and then
change something, the number it gives you becomes a little more optimistic and
a little less true.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "runs" / "baseline" / "weights" / "best.pt"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.data), split="test", imgsz=args.imgsz, device=args.device)

    print(f"\ntest mAP50    = {metrics.box.map50:.4f}")
    print(f"test mAP50-95 = {metrics.box.map:.4f}")
    print(f"test precision = {metrics.box.mp:.4f}")
    print(f"test recall    = {metrics.box.mr:.4f}")
    print(
        "\nRecall matters more than mAP for this task: a missed flare costs more\n"
        "than a false alarm. Report both."
    )


if __name__ == "__main__":
    main()
