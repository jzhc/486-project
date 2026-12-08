"""Shared paths. DEV_ROOT = development/, REPO_ROOT = its parent.

Raw audio (WAVs, gitignored) stays at its original paths under the repo root
(`sample data/`, `training/<noise>/`, `results/driving/`, ...). Point
MOE_DATA_ROOT elsewhere if the audio lives in another checkout.
"""
import os

DEV_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DEV_ROOT)
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", REPO_ROOT)
