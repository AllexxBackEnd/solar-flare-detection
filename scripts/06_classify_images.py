"""Run the trained classifier on new full-disk images."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="image file or directory")
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "runs" / "baseline" / "weights" / "best.pt"
    )
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    results = model.predict(
        source=str(args.source), imgsz=args.imgsz, device=args.device, verbose=False
    )

    for r in results:
        top = int(r.probs.top1)
        print(f"{Path(r.path).name}: {r.names[top]}  (p={float(r.probs.data[top]):.3f})")


if __name__ == "__main__":
    main()
