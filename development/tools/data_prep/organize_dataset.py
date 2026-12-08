"""
organize_dataset.py
-------------------
Builds the submission dataset layout under $DATA_ROOT/dataset/ from the raw
recordings at their original working paths. Files are HARD-LINKED (same bytes,
no extra disk space, originals untouched); if hard links are impossible (other
volume) they are copied. Idempotent. Writes dataset/MANIFEST.csv.

  dataset/
    speech/audiobook_48k.wav                 clean speech (one narrator)
    noise/{plane_ambiance,emf_raw,keyboard_raw,fan}_48k.wav   our 4 noise recordings
    real_world/{driving,street_interview}.wav  real noisy clips (no clean reference)
    original_sources/                        pre-conversion originals (mp3)
    legacy_week4/                            Week-4 fixed-SNR training mixes (historical)
    external/                                public data, fetched by fetch_external.py

  python development/tools/data_prep/organize_dataset.py
"""
import csv
import hashlib
import os
import shutil
import sys

import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import DATA_ROOT  # noqa: E402

LAYOUT = {  # new path (under DATA_ROOT) <- original working path
    "dataset/speech/audiobook_48k.wav": "sample data/audiobook_48k.wav",
    "dataset/noise/plane_ambiance_48k.wav": "sample data/plane_ambiance_48k.wav",
    "dataset/noise/emf_raw_48k.wav": "training/emf_static/emf_raw_48k.wav",
    "dataset/noise/keyboard_raw_48k.wav": "training/keyboard_clicks/keyboard_raw_48k.wav",
    "dataset/noise/fan_48k.wav": "sample data/fan_48k.wav",
    "dataset/real_world/driving.wav": "results/driving/noisy_input.wav",
    "dataset/real_world/street_interview.wav": "results/street interview/noisy_input.wav",
    "dataset/original_sources/audiobook_clean.mp3": "misc/audiobook_clean.mp3",
    "dataset/original_sources/plane_ambiance.mp3": "misc/plane ambiance.mp3",
    "dataset/legacy_week4/clean_speech_5min.wav": "training/audiobook_plane/clean_speech_5min.wav",
    "dataset/legacy_week4/plane_5min.wav": "sample data/plane_5min.wav",
    "dataset/legacy_week4/training_mix_plane.wav": "training/audiobook_plane/training_mix_1.wav",
    "dataset/legacy_week4/training_mix_emf.wav": "training/emf_static/training_mix_emf.wav",
    "dataset/legacy_week4/training_mix_keyboard.wav": "training/keyboard_clicks/training_mix_keyboard.wav",
    "dataset/legacy_week4/training_mix_fan.wav": "training/fan_hum/training_mix_fan.wav",
}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def main(root=DATA_ROOT):
    rows = []
    for new, old in LAYOUT.items():
        src, dst = os.path.join(root, old), os.path.join(root, new)
        if not os.path.exists(dst):
            if not os.path.exists(src):
                print("MISSING", old)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        info = sf.info(dst) if dst.endswith(".wav") else None
        rows.append({"path": new, "original_path": old, "bytes": os.path.getsize(dst),
                     "sample_rate": info.samplerate if info else "", "channels": info.channels if info else "",
                     "duration_s": round(info.duration, 2) if info else "", "sha256_16": _sha(dst)})
        print("ok", new, flush=True)
    with open(os.path.join(root, "dataset", "MANIFEST.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
