"""Run the trained detector on new images and save annotated results."""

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
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    results = model.predict(
        source=str(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=str(ROOT / "runs"),
        name="predict",
        exist_ok=True,
    )

    for r in results:
        print(f"{Path(r.path).name}: {len(r.boxes)} detections")


if __name__ == "__main__":
    main()
