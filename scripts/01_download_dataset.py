"""Download the forked Roboflow dataset into data/raw/.

The upstream project `airglow/solar-flare-m38z2` has **no published versions**,
so it cannot be downloaded directly. Fork it into your own workspace and
generate a version first — see README step 1.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    load_dotenv()

    api_key = os.getenv("ROBOFLOW_API_KEY")
    workspace = os.getenv("ROBOFLOW_WORKSPACE")
    project_id = os.getenv("ROBOFLOW_PROJECT", "solar-flare-m38z2")
    version_num = os.getenv("ROBOFLOW_VERSION", "1")

    if not api_key or not workspace:
        sys.exit(
            "ROBOFLOW_API_KEY and ROBOFLOW_WORKSPACE must be set in .env "
            "(copy .env.example to .env and fill them in)."
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_id)
    version = project.version(int(version_num))

    # `yolov11` gives the classic YOLO layout: images/ + labels/ + data.yaml
    dataset = version.download("yolov11", location=str(RAW_DIR / project_id), overwrite=False)
    print(f"Downloaded to {dataset.location}")


if __name__ == "__main__":
    main()
