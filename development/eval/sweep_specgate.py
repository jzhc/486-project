"""
sweep_specgate.py
-----------------
Tunes the classical spectral-gating baseline (noisereduce) on the VALIDATION
split, so the baseline is not judged at its (aggressive) library defaults.
Grid: stationary / non-stationary x prop_decrease (how much of the gated
noise is removed). Selection rule: highest mean PESQ-WB over the noise classes.

Usage: python development/eval/sweep_specgate.py
Writes development/results/benchmark/specgate_sweep/{scores.csv, selection.json}.
"""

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

GRID = [(st, pd_) for st in (False, True) for pd_ in (0.25, 0.5, 0.75, 1.0)]


def _job(item):
    import noisereduce as nr
    from metrics import score
    rows = []
    for st, pd_ in GRID:
        y = nr.reduce_noise(y=item.noisy, sr=48000, stationary=st, prop_decrease=pd_).astype(np.float32)
        rows.append({"item": item.name, "cls": item.cls, "snr_db": item.snr_db,
                     "stationary": st, "prop_decrease": pd_, **score(item.clean, y)})
    return rows


def main():
    import pandas as pd
    from data import build_set
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()
    items = [i for i in build_set(a.data_root, "val", 0) if i.cls in (1, 2, 3, 4)]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        df = pd.DataFrame([r for rr in ex.map(_job, items) for r in rr])
    out = os.path.join(_ROOT, "results", "benchmark", "specgate_sweep")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    g = df.groupby(["stationary", "prop_decrease"])[["si_sdr", "pesq_wb", "stoi"]].mean()
    print(g.round(3).to_string())
    best = g.pesq_wb.idxmax()
    sel = {"stationary": bool(best[0]), "prop_decrease": float(best[1]),
           "rule": "max mean PESQ-WB over noise classes, validation split"}
    json.dump(sel, open(os.path.join(out, "selection.json"), "w"), indent=2)
    print("selected:", sel)


if __name__ == "__main__":
    main()
