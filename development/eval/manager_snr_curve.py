"""
manager_snr_curve.py
--------------------
Stress test for the Manager: chunk accuracy on the TEST region (noise 80-100%,
speech 9000-12000 s) over an SNR range wider than the benchmark, for the
Week-4 checkpoint and the retrained (time-split) checkpoint.

At high SNR the noise becomes nearly inaudible and the correct label becomes
ambiguous with "clean_speech"; this shows where the manager stops working and
which way it errs.

Usage: python eval/manager_snr_curve.py --data-root /path/to/486-project
Writes results/manager_split/snr_curve.csv and snr_curve_confusions.csv.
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
for p in (_ROOT, _HERE, os.path.join(_ROOT, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

SNRS = [-10, -5, 0, 5, 10, 15, 20, 25, 30, 40]
PER = 60  # chunks per (class, SNR)


def _chunk(args):
    root, cls, snr, seed = args
    from data import _noise_segment, _speech_segment, mix_at_snr
    from train_manager_split import mfcc
    rng = np.random.default_rng(seed)
    s = _speech_segment(root, "test", 1.0, rng)
    s = s * (10 ** (rng.uniform(-35, -15) / 20) / (np.sqrt(np.mean(s ** 2)) + 1e-9))
    if cls == 0:
        x = s
    else:
        _, x = mix_at_snr(s, _noise_segment(root, cls, "test", 1.0, rng), snr)
    return mfcc(x.astype(np.float32)), cls, snr


def main():
    import pandas as pd
    import torch
    from cleaning.cleaner import ManagerCNN
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()

    jobs = [(a.data_root, c, snr, 7_000_000 + c * 10_000 + int(snr + 50) * 100 + i)
            for c in (1, 2, 3, 4) for snr in SNRS for i in range(PER)]
    jobs += [(a.data_root, 0, np.nan, 9_000_000 + i) for i in range(PER * 2)]
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        rows = list(ex.map(_chunk, jobs, chunksize=32))
    X = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    snr = np.array([r[2] for r in rows], dtype=float)

    out = []
    for name, mp, sp in [("week4", "manager_model_week4.pth", "mfcc_stats_week4.npz"),
                         ("time_split", "manager_model.pth", "mfcc_stats.npz")]:
        st = np.load(os.path.join(_ROOT, "training", sp))
        m = ManagerCNN(5)
        m.load_state_dict(torch.load(os.path.join(_ROOT, "training", mp), map_location="cpu"))
        m.eval()
        xt = torch.tensor((X - float(st["mean"])) / (float(st["std"]) + 1e-9), dtype=torch.float32)[:, None]
        with torch.no_grad():
            pred = m(xt).argmax(1).numpy()
        out.append(pd.DataFrame({"model": name, "y": y, "snr_db": snr, "pred": pred}))
    df = pd.concat(out)
    df["ok"] = df.y == df.pred
    res = os.path.join(_ROOT, "results", "manager_split")
    os.makedirs(res, exist_ok=True)
    curve = df[df.y > 0].pivot_table(index=["model", "y"], columns="snr_db", values="ok")
    curve.to_csv(os.path.join(res, "snr_curve.csv"))
    errs = df[~df.ok].groupby(["model", "y", "pred"]).size().rename("n")
    errs.to_csv(os.path.join(res, "snr_curve_confusions.csv"))
    pd.set_option("display.width", 200)
    print(curve.round(2).to_string())
    print("\nclean_speech accuracy:", df[df.y == 0].groupby("model").ok.mean().round(3).to_dict())
    print("\nerrors (true -> pred):\n", errs.to_string())


if __name__ == "__main__":
    main()
