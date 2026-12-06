"""
sweep_stationary.py
-------------------
Candidate improvements for the stationary-noise classes (plane, fan) on the
VALIDATION split, oracle routing, applied to the current MoE output:

  * cascade      : RNNoise run a second time on the MoE output
  * wiener(a,g)  : residual Wiener post-filter. The noise PSD is the average
                   STFT power of the frames RNNoise's VAD marks as non-speech
                   (VAD < 0.2) - valid because these noises are stationary.
                   gain = max(1 - a * N / |Y|^2, g_min), smoothed over 3 frames.

Usage: python eval/sweep_stationary.py --data-root /path/to/486-project
Writes results/benchmark/stationary_sweep/scores.csv.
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


def wiener_post(y, vad, a=1.0, g_min=0.3, n_fft=1024, hop=480):
    import librosa
    from scipy.ndimage import uniform_filter1d
    Y = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    P = np.abs(Y) ** 2
    v = np.interp(np.arange(P.shape[1]), np.arange(len(vad)), vad)
    quiet = v < 0.2
    if quiet.sum() < 10:
        return y
    N = P[:, quiet].mean(axis=1, keepdims=True)
    G = np.maximum(1.0 - a * N / (P + 1e-12), g_min)
    G = uniform_filter1d(G, 3, axis=1)
    return librosa.istft(G * Y, hop_length=hop, length=len(y)).astype(np.float32)


def _run(item):
    from cleaning.cleaner import denoise_moe, _rnnoise_aligned
    from metrics import score
    y, _ = denoise_moe(item.noisy, labels=item.labels)
    _, vad = _rnnoise_aligned(item.noisy)
    vad = vad[: int(np.ceil(len(y) / 480))]
    variants = {"moe": y, "cascade": _rnnoise_aligned(y)[0]}
    for a, g in [(1.0, 0.3), (1.0, 0.5), (2.0, 0.3), (0.5, 0.5)]:
        variants[f"wiener_a{a}_g{g}"] = wiener_post(y, vad, a, g)
    return [{"item": item.name, "cls": item.cls, "snr_db": item.snr_db, "variant": k,
             **score(item.clean, v, align_output=False)} for k, v in variants.items()]


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", default=DATA_ROOT); a = ap.parse_args()
    items = [i for i in build_set(a.data_root, "val", 0) if i.cls in (1, 4)]
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        df = pd.DataFrame([r for rr in ex.map(_run, items) for r in rr])
    out = os.path.join(_ROOT, "results", "benchmark", "stationary_sweep"); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["cls", "variant"])[["si_sdr", "pesq_wb", "stoi"]].mean().round(3).to_string())
    print(df.pivot_table(index=["cls", "snr_db"], columns="variant", values="pesq_wb").round(2).to_string())
