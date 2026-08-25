"""Fine-tune a YOLO detector on the prepared split.

The weights start from COCO pretraining — we are not training from scratch, only
adapting an existing feature extractor. That is why ~1k images is enough.

Augmentation is tuned for this domain:
  * full rotation and flips are safe — the Sun has no canonical orientation;
  * hue/saturation jitter is off — colour here is calibrated signal, not noise;
  * mosaic is off — it stitches four frames and invents Suns that cannot exist.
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
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "data.yaml")
    parser.add_argument("--model", default="yolo11s.pt", help="yolo11n/s/m .pt starting weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640, help="use 1024 for small flares")
    parser.add_argument("--batch", type=int, default=16)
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
        patience=25,
        # Apple GPUs have no usable mixed-precision path in Ultralytics yet.
        amp=device != "mps",
        workers=4 if device != "mps" else 0,
        # domain-appropriate augmentation
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,
        mosaic=0.0,
        scale=0.2,
        translate=0.1,
    )

    # Without an explicit device this silently falls back to CPU and is ~5x slower.
    metrics = model.val(split="val", device=device, imgsz=args.imgsz)
    print(f"\nval mAP50    = {metrics.box.map50:.4f}")
    print(f"val mAP50-95 = {metrics.box.map:.4f}")
    print("\nRun scripts/06_evaluate_on_test.py only when you are done iterating.")


if __name__ == "__main__":
    main()
