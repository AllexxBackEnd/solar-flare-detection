"""Final measurement on the held-out test split, with the metrics this task needs.

Run this ONCE, at the very end. Every time you look at the test set and then
change something, the number it gives you becomes a little more optimistic and
a little less true.

Accuracy is close to useless on an imbalanced problem: at a 22/78 split, a model
that always answers "quiet" scores 78%. The metrics that mean something:

  TSS  True Skill Statistic = recall - false alarm rate. The standard score in
       solar flare forecasting. 0 means no skill (a coin flip or a constant
       answer), 1 is perfect. Insensitive to class balance, which is exactly why
       the field uses it.
  HSS  Heidke Skill Score — improvement over random guessing that respects the
       observed class frequencies.
  PR-AUC  Area under precision-recall, the honest summary curve for rare events.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("flare", "quiet")


def collect_predictions(
    model: YOLO, split_dir: Path, imgsz: int, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return (true labels, predicted flare probability) over every image in split_dir."""
    files: list[Path] = []
    truth: list[int] = []
    for idx, cls in enumerate(CLASSES):
        found = sorted((split_dir / cls).glob("*.png"))
        files.extend(found)
        truth.extend([1 - idx] * len(found))  # flare -> 1, quiet -> 0

    if not files:
        raise SystemExit(f"No images under {split_dir}")

    flare_idx = [k for k, v in model.names.items() if v == "flare"]
    if not flare_idx:
        raise SystemExit(f"Model has no 'flare' class; it knows {model.names}")
    col = flare_idx[0]

    probs: list[float] = []
    for batch_start in tqdm(range(0, len(files), 32), unit="batch"):
        chunk = files[batch_start : batch_start + 32]
        results = model.predict(
            [Image.open(f).convert("RGB") for f in chunk],
            imgsz=imgsz, device=device, verbose=False,
        )
        probs.extend(float(r.probs.data[col]) for r in results)

    return np.array(truth), np.array(probs)


def skill_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the forecasting skill scores from a binary confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    recall = tp / (tp + fn) if tp + fn else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0

    hss_den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "false_alarm_rate": far,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "TSS": recall - far,
        "HSS": 2 * (tp * tn - fn * fp) / hss_den if hss_den else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "runs" / "baseline" / "weights" / "best.pt"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    y_true, p_flare = collect_predictions(
        model, args.data / args.split, args.imgsz, args.device
    )

    base_rate = y_true.mean()
    print(f"\n{args.split}: {len(y_true)} frames, {base_rate:.1%} flare")
    print(f"Always-'quiet' baseline accuracy: {1 - base_rate:.1%}  (TSS = 0.000)\n")

    m = skill_scores(y_true, (p_flare >= args.threshold).astype(int))
    print(f"  confusion   TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"  accuracy    {m['accuracy']:.3f}")
    print(f"  precision   {m['precision']:.3f}")
    print(f"  recall      {m['recall']:.3f}")
    print(f"  false alarm {m['false_alarm_rate']:.3f}")
    print(f"  F1          {m['f1']:.3f}")
    print(f"  PR-AUC      {average_precision_score(y_true, p_flare):.3f}")
    print(f"\n  TSS         {m['TSS']:.3f}   <- the number to report")
    print(f"  HSS         {m['HSS']:.3f}")

    best = max(
        ((t, skill_scores(y_true, (p_flare >= t).astype(int))["TSS"])
         for t in np.arange(0.05, 0.96, 0.05)),
        key=lambda x: x[1],
    )
    print(f"\n  Best TSS {best[1]:.3f} at threshold {best[0]:.2f}")
    print("  Tune the threshold on val, never on test.")


if __name__ == "__main__":
    main()
