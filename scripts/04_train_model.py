"""Fine-tune a YOLO11 classifier to tell flare frames from quiet ones.

The weights start from ImageNet pretraining — we are not training from scratch,
only adapting an existing feature extractor.

Augmentation is tuned for this domain:
  * full rotation and flips are safe — the Sun has no canonical orientation;
  * colour jitter is off — brightness here is calibrated signal, not noise;
  * random erasing is off — it can delete the flare and keep the "flare" label;
  * auto_augment is off — it bundles colour and posterise ops that corrupt the
    physical meaning of pixel intensity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def pick_device(requested: str) -> str:
    """Resolve 'auto' to the best backend available on this machine."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--model", default="yolo11n-cls.pt", help="yolo11n/s/m -cls weights")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--imgsz", type=int, default=448,
        help="a flare covers ~1% of the disk, so resolution matters more than usual",
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Training on device: {device}")

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT / "runs"),
        name=args.name,
        patience=15,
        # Apple GPUs have no usable mixed-precision path in Ultralytics yet.
        amp=device != "mps",
        workers=4 if device != "mps" else 0,
        # domain-appropriate augmentation
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        erasing=0.0,
        auto_augment=None,
        scale=0.1,
        translate=0.05,
    )

    print("\nNow run scripts/05_evaluate_on_test.py — top-1 accuracy is not the metric")
    print("that matters here, TSS is.")


if __name__ == "__main__":
    main()
