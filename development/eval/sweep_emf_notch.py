"""
sweep_emf_notch.py
------------------
Tunes the EMF expert's notch comb on the VALIDATION split (oracle routing).

Variants: 840 Hz-harmonic comb quality factor Q, with and without the
60/120/180 Hz powerline notches. Higher Q = narrower notch = less speech
energy removed, but less tolerance to drift in the buzz frequency.

Usage: python eval/sweep_emf_notch.py --data-root /path/to/486-project
Writes results/benchmark/emf_notch_sweep/{scores.csv,summary.csv}.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# raw audio (WAVs, gitignored) lives under the repo root, one level above development/
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", os.path.dirname(_ROOT))
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import build_set  # noqa: E402

VARIANTS = [  # (powerline Q or None, PWM comb Q)
    (35, 35),      # Week-4 setting
    (None, 35), (None, 100), (None, 250), (None, 400), (None, 700),
    (35, 400), (400, 400),
]


def _run(item):
    from scipy.signal import sosfiltfilt
    from cleaning.cleaner import denoise_moe
    from cleaning.experts import (build_experts, ExpertSpec, _hpf_sos, _notch_sos,
                                  POWERLINE, PWM_840_FULL)
    from metrics import score
    rows = []
    for qp, qw in VARIANTS:
        parts = [_hpf_sos(50.0)] + ([_notch_sos(POWERLINE, qp)] if qp else []) + \
                [_notch_sos(PWM_840_FULL, qw)]
        sos = np.vstack(parts)
        ex = build_experts()
        ex[2] = ExpertSpec("emf", lambda x, s=sos: sosfiltfilt(s, x.astype(np.float64)).astype(np.float32))
        y = denoise_moe(item.noisy, labels=item.labels, experts=ex)[0]
        rows.append({"item": item.name, "snr_db": item.snr_db, "powerline_q": qp or 0,
                     "pwm_q": qw, **score(item.clean, y, align_output=False)})
    return rows


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()
    items = [i for i in build_set(a.data_root, "val", 0) if i.cls == 2]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        df = pd.DataFrame([r for rr in ex.map(_run, items) for r in rr])
    out = os.path.join(_ROOT, "results", "benchmark", "emf_notch_sweep")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    summ = df.groupby(["powerline_q", "pwm_q"])[["si_sdr", "pesq_wb", "stoi"]].mean().round(3)
    summ.to_csv(os.path.join(out, "summary.csv"))
    print(summ.to_string())
