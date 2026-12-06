"""
build_live_package.py
---------------------
Copies the files needed for live-microphone testing into deliverables/live_mode/,
so that folder can be zipped or copied to another computer on its own.

    python development/tools/build_live_package.py

The copies are generated: edit the originals in development/ and re-run this
script, never edit deliverables/live_mode/ by hand.
"""

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(HERE)
REPO = os.path.dirname(DEV)
OUT = os.path.join(REPO, "deliverables", "live_mode")

FILES = [
    "cleaning/__init__.py",
    "cleaning/cleaner.py",       # manager CNN + inference helpers used by streaming.py
    "cleaning/experts.py",       # buzz estimator + notch design
    "cleaning/streaming.py",     # causal frame-by-frame MoE
    "cleaning/live.py",          # mic -> headphones demo
    "training/manager_model.pth",
    "training/mfcc_stats.npz",
    "training/class_map.txt",
]

REQUIREMENTS = """\
# Live-mode only. Python 3.10+ (developed on 3.12).
numpy
scipy
soundfile
librosa
torch
pyrnnoise==0.4.5
sounddevice
"""


def main():
    for rel in FILES:
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(DEV, rel), dst)
        print("copied", rel)
    with open(os.path.join(OUT, "requirements.txt"), "w") as f:
        f.write(REQUIREMENTS)
    print("wrote requirements.txt ->", OUT)


if __name__ == "__main__":
    main()
