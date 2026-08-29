"""
Run this ONCE to download the weapon detection dataset.
Get your API key from: https://app.roboflow.com/settings/api

Set it as an environment variable first (don't paste it directly into
this file — keeps it out of git history entirely):

    Windows (PowerShell/cmd), this session only:
        set ROBOFLOW_API_KEY=your_key_here

    Or set it permanently via Windows search -> "Environment Variables"
    -> New under User variables -> name: ROBOFLOW_API_KEY

Usage:
    python download_weapon_dataset.py
"""

import os
from roboflow import Roboflow

API_KEY = os.environ.get("ROBOFLOW_API_KEY")
if not API_KEY:
    raise SystemExit(
        "ROBOFLOW_API_KEY environment variable not set.\n"
        "Run: set ROBOFLOW_API_KEY=your_key_here\n"
        "(get your key from https://app.roboflow.com/settings/api)"
    )

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("train-yolov8-on-custom-dataset").project("weapon-detect-vwfx8")
version = project.version(1)  # if this version doesn't exist, try version(2), (3), etc.
dataset = version.download("yolov8")

print(f"\nDataset downloaded to: {dataset.location}")
print("Look inside that folder for data.yaml — you'll need its path for training.")