"""
ood_real.py
-----------
Real-world out-of-distribution check on recordings with no clean reference
(dataset/real_world/driving.wav, dataset/real_world/street_interview.wav).
Reports what the manager routes each 1 s chunk to (with and without the
confidence fallback) and its confidence, and writes RNNoise and MoE outputs
to deliverables/demo/real_world/ for listening (inputs are not touched).

No objective quality metric is possible without clean speech; these runs
support listening comparisons and routing-behaviour statements only.

Usage: python eval/ood_real.py --data-root /path/to/486-project
Writes results/ood_real/routing.csv and summary.csv.
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from paths import DATA_ROOT, REAL_WORLD_CLIPS  # noqa: E402

NAMES = {-1: "fallback_rnnoise", 0: "clean_speech", 1: "plane_ambiance", 2: "emf_static",
         3: "keyboard_clicks", 4: "fan_hum"}


def main():
    import pandas as pd
    from cleaning.cleaner import classify_chunks, route, denoise_control, denoise_moe, FALLBACK_CONF
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--no-audio", action="store_true", help="skip writing output WAVs")
    a = ap.parse_args()

    rows, summ = [], []
    for clip, rel in REAL_WORLD_CLIPS.items():
        path = os.path.join(a.data_root, rel)
        x, sr = sf.read(path, dtype="float32")
        assert sr == 48000, f"{rel}: {sr} Hz"
        x = x.mean(axis=1) if x.ndim > 1 else x
        probs = classify_chunks(x)
        lab_argmax, lab_fb = route(probs, None), route(probs, FALLBACK_CONF)
        for i in range(len(probs)):
            rows.append({"clip": clip, "chunk": i, "argmax": NAMES[int(lab_argmax[i])],
                         "routed": NAMES[int(lab_fb[i])], "conf": float(probs[i].max())})
        for mode, lab in [("argmax", lab_argmax), ("with_fallback", lab_fb)]:
            vals, cnt = np.unique(lab, return_counts=True)
            summ.append({"clip": clip, "mode": mode, "duration_s": round(len(x) / sr, 1),
                         "median_conf": float(np.median(probs.max(1))),
                         **{NAMES[int(v)]: round(c / len(lab), 3) for v, c in zip(vals, cnt)}})
        if not a.no_audio:
            d = os.path.join(os.path.dirname(_ROOT), "deliverables", "demo", "real_world")
            os.makedirs(d, exist_ok=True)
            tag = clip.replace(" ", "_")
            sf.write(os.path.join(d, f"{tag}_rnnoise.wav"), denoise_control(x), sr)
            sf.write(os.path.join(d, f"{tag}_moe.wav"), denoise_moe(x, labels=lab_fb)[0], sr)
        print(f"done {clip}", flush=True)

    out = os.path.join(_ROOT, "results", "ood_real")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "routing.csv"), index=False)
    s = pd.DataFrame(summ).fillna(0)
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
