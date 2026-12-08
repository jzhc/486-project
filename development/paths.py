"""Shared paths. DEV_ROOT = development/, REPO_ROOT = its parent.

All audio lives under DATA_ROOT/dataset/ (gitignored audio; layout and
manifest in dataset/README.md, built by tools/data_prep/organize_dataset.py).
DATA_ROOT = $MOE_DATA_ROOT, or the repo root. Every script takes the file
locations below from here, relative to DATA_ROOT (so --data-root still works).
"""
import os

DEV_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DEV_ROOT)
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", REPO_ROOT)

SPEECH_FILE = "dataset/speech/audiobook_48k.wav"
NOISE_FILES = {  # manager class index -> our noise recording
    1: "dataset/noise/plane_ambiance_48k.wav",
    2: "dataset/noise/emf_raw_48k.wav",
    3: "dataset/noise/keyboard_raw_48k.wav",
    4: "dataset/noise/fan_48k.wav",
}
REAL_WORLD_CLIPS = {"driving": "dataset/real_world/driving.wav",
                    "street interview": "dataset/real_world/street_interview.wav"}
EXTERNAL_DIR = "dataset/external"   # VCTK / ESC-50 / DEMAND (tools/data_prep/fetch_external.py)
