"""
tune_fallback.py
----------------
Chooses the manager confidence threshold for the RNNoise fallback, using
validation data only:
  * in-distribution: the manager's own validation chunks
    (results/manager_split/val_conf.npy: pred, y, max-softmax, snr)
  * out-of-distribution: 1 s chunks of babble / pink-noise mixtures built from
    the VALIDATION speech region (eval/data.py build_ood_set(split="val"))

Rule (fixed in advance): the largest threshold whose fallback rate on
in-distribution validation chunks is <= 1 %. Then report how much
out-of-distribution audio it catches.

Usage: python eval/tune_fallback.py --data-root /path/to/486-project
Writes results/manager_split/fallback_sweep.csv. With MOE_MANAGER=v2 it tunes
the v2 manager on its own validation chunks (results/manager_split_v2/).
"""

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
from paths import DATA_ROOT  # noqa: E402

THRESHOLDS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]


def main():
    import pandas as pd
    from data import build_ood_set
    from benchmark import manager_probs
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()

    res = os.path.join(_ROOT, "results", "manager_split" + ("_v2" if os.environ.get("MOE_MANAGER") == "v2" else ""))
    pred, y, conf, _ = np.load(os.path.join(res, "val_conf.npy"))
    ood = build_ood_set(a.data_root, split="val", seed=11)
    probs = np.concatenate([manager_probs(it.noisy) for it in ood])
    kind = np.concatenate([[it.name.split("_snr")[0]] * len(it.labels) for it in ood])
    oconf, opred = probs.max(1), probs.argmax(1)

    rows = []
    for t in THRESHOLDS:
        keep = conf >= t
        r = {"threshold": t,
             "indist_fallback_rate": float(1 - keep.mean()),
             "indist_acc_of_kept": float((pred[keep] == y[keep]).mean()) if keep.any() else np.nan}
        for k in np.unique(kind):
            m = kind == k
            r[f"{k}_fallback_rate"] = float((oconf[m] < t).mean())
            r[f"{k}_to_clean_rate"] = float(((oconf[m] >= t) & (opred[m] == 0)).mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "fallback_sweep.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("\nOOD argmax routing (no fallback):")
    for k in np.unique(kind):
        print(" ", k, dict(zip(*np.unique(opred[kind == k], return_counts=True))))
    ok = df[df.indist_fallback_rate <= 0.01]
    print("\nSelected threshold:", ok.threshold.max() if len(ok) else None)


if __name__ == "__main__":
    main()
