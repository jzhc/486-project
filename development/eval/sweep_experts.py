"""
sweep_experts.py
----------------
Per-class expert selection on the VALIDATION split (never the test split).

For each noise class, every candidate expert is run with oracle routing on
that class's validation items and scored. Selection rule (fixed before
looking at results):

    Among candidates whose mean SI-SDR AND mean STOI are >= plain RNNoise on
    that class, pick the one with the highest mean PESQ-WB. If none qualify,
    fall back to plain RNNoise ("do no harm": an MoE should never be worse
    than its generalist on a class it recognises).

Usage:
    python eval/sweep_experts.py --data-root /path/to/486-project
Writes results/benchmark/expert_sweep/{scores.csv,summary.csv,selection.json}.
"""

from __future__ import annotations

import argparse
import json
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
from metrics import score   # noqa: E402


def candidates(cls: int):
    """name -> ExpertSpec for class `cls`."""
    from cleaning.experts import (ExpertSpec, make_prefilter, POWERLINE, PWM_840_FULL,
                                  PWM_840_LOW)
    import noisereduce as nr
    import librosa

    def nr_stationary(x):
        # Spectral gating with a noise profile estimated from the run itself
        # (non-causal; offline only).
        return nr.reduce_noise(y=x, sr=48000, stationary=True, prop_decrease=0.8).astype(np.float32)

    def hpss_soft(x):
        # Harmonic/percussive separation; keep harmonic + 30% percussive to
        # attenuate clicks while keeping some consonant energy.
        h, p = librosa.effects.hpss(x, margin=2.0)
        return (h + 0.3 * p).astype(np.float32)

    own = {1: make_prefilter(45.0), 2: make_prefilter(50.0, POWERLINE + PWM_840_FULL),
           3: make_prefilter(50.0, POWERLINE + PWM_840_LOW), 4: make_prefilter(45.0)}[cls]
    c = {
        "rnnoise": ExpertSpec("rnnoise", None, True, False),
        "rnnoise+gate": ExpertSpec("rnnoise+gate", None, True, True),
        "prefilter+rnnoise": ExpertSpec("pre+rn", own, True, False),
        "prefilter+rnnoise+gate": ExpertSpec("pre+rn+gate", own, True, True),   # Week-4 design
        "specgate+rnnoise": ExpertSpec("nr+rn", nr_stationary, True, False),
        "specgate+rnnoise+gate": ExpertSpec("nr+rn+gate", nr_stationary, True, True),
    }
    if cls == 3:
        c["hpf50+rnnoise"] = ExpertSpec("hpf+rn", make_prefilter(50.0), True, False)
        c["hpss+rnnoise"] = ExpertSpec("hpss+rn", hpss_soft, True, False)
        c["hpss+rnnoise+gate"] = ExpertSpec("hpss+rn+gate", hpss_soft, True, True)
    if cls in (1, 4):
        c["prefilter+specgate+rnnoise"] = ExpertSpec(
            "pre+nr+rn", lambda x, f=own: nr_stationary(f(x)), True, False)
    return c


def _run(item):
    from cleaning.cleaner import denoise_moe
    from cleaning.experts import build_experts
    rows = []
    for name, spec in candidates(item.cls).items():
        ex = build_experts()
        ex[item.cls] = spec
        y = denoise_moe(item.noisy, labels=item.labels, experts=ex)[0]
        rows.append({"item": item.name, "cls": item.cls, "snr_db": item.snr_db,
                     "variant": name, **score(item.clean, y, align_output=False)})
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    items = [it for it in build_set(a.data_root, "val", a.seed) if it.cls in (1, 2, 3, 4)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        for r in ex.map(_run, items):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out = os.path.join(_ROOT, "results", "benchmark", "expert_sweep")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)

    summ = df.groupby(["cls", "variant"])[["si_sdr", "pesq_wb", "stoi"]].mean().round(3)
    summ.to_csv(os.path.join(out, "summary.csv"))
    pd.set_option("display.width", 200)
    print(summ.to_string())

    selection = {}
    for cls, g in summ.groupby(level=0):
        g = g.droplevel(0)
        base = g.loc["rnnoise"]
        ok = g[(g.si_sdr >= base.si_sdr) & (g.stoi >= base.stoi)]
        selection[int(cls)] = ok.pesq_wb.idxmax() if len(ok) else "rnnoise"
    print("\nSelected per class:", selection)
    with open(os.path.join(out, "selection.json"), "w") as f:
        json.dump({"rule": "max PESQ-WB s.t. SI-SDR and STOI >= plain RNNoise; else RNNoise",
                   "split": "val", "seed": a.seed, "selection": selection}, f, indent=2)


if __name__ == "__main__":
    main()
