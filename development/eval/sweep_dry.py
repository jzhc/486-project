"""
sweep_dry.py
------------
Dry/wet mixing on the VALIDATION split (oracle routing): how much of the
(pre-filtered) input should be mixed back into RNNoise's output? At high SNR
RNNoise removes speech detail along with little noise, so its output scores
below the noisy input on SI-SDR. Mixing some input back can help there.

Step 1: constant shares beta in {0, .1, .2, .3, .5}, scored per true SNR.
Also records RNNoise's own per-chunk SNR estimate, so a mapping
"estimated SNR -> beta" can be fitted without knowing the true SNR.

Usage: python eval/sweep_dry.py --data-root /path/to/486-project
Writes results/benchmark/dry_sweep/{scores.csv, snr_est.csv}.
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
# raw audio (WAVs, gitignored) lives under the repo root, one level above development/
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", os.path.dirname(_ROOT))
for p in (_ROOT, _HERE):
    if p not in sys.path: sys.path.insert(0, p)
from data import build_set  # noqa: E402

BETAS = [0.0, 0.1, 0.2, 0.3, 0.5]
# step 2: SNR-dependent mappings (beta_max, lo_db, hi_db) for cleaner.dry_share
MAPPINGS = [(0.1, 0.0, 3.0), (0.1, -3.0, 3.0), (0.15, 0.0, 6.0), (0.1, 3.0, 8.0)]


def _run(item):
    from cleaning.cleaner import denoise_moe
    from metrics import score
    rows = []
    from functools import partial
    from cleaning.cleaner import dry_share
    variants = [(str(b), b) for b in BETAS] + \
               [(f"map{m}", partial(dry_share, beta_max=m[0], lo_db=m[1], hi_db=m[2])) for m in MAPPINGS]
    for name, b in variants:
        y, _, est = denoise_moe(item.noisy, labels=item.labels, dry=b, return_snr=True)
        rows.append({"item": item.name, "cls": item.cls, "snr_db": item.snr_db, "beta": name,
                     "snr_est_med": float(np.median(est)), **score(item.clean, y, align_output=False)})
    return rows


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", default=DATA_ROOT); a = ap.parse_args()
    items = [i for i in build_set(a.data_root, "val", 0) if i.cls in (1, 2, 3, 4)]
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        df = pd.DataFrame([r for rr in ex.map(_run, items) for r in rr])
    out = os.path.join(_ROOT, "results", "benchmark", "dry_sweep"); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    pd.set_option("display.width", 220)
    print(df.groupby("beta")[["si_sdr", "pesq_wb", "stoi"]].mean().round(3).to_string())
    print(df.pivot_table(index="cls", columns="beta", values="pesq_wb").round(3).to_string())
    for m in ("si_sdr", "pesq_wb", "stoi"):
        print(f"\n{m} by true SNR x beta (mean over classes)")
        print(df.pivot_table(index="snr_db", columns="beta", values=m).round(3).to_string())
    print("\nRNNoise SNR estimate (median dB) vs true SNR, by class")
    print(df[df.beta == "0.0"].pivot_table(index="cls", columns="snr_db", values="snr_est_med").round(1).to_string())
