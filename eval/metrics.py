"""
metrics.py
----------
Objective speech-quality metrics, with the caveats from CLAUDE.md:
  * PESQ only supports 8/16 kHz -> resample to 16 kHz, wideband mode.
  * pystoi resamples internally (to 10 kHz), so it is given 48 kHz audio.
  * SI-SDR is computed at the native 48 kHz.

RNNoise delays its output by 960 samples (20 ms). Any output that is not
time-aligned with the reference gets a badly wrong SI-SDR/PESQ, so `align`
estimates the lag by cross-correlation and the lag is reported with the
scores. A well-behaved pipeline should report lag 0 after its own compensation.
"""

import numpy as np
import librosa
from pesq import pesq
from pystoi import stoi
from scipy.signal import fftconvolve

SR = 48000


def estimate_lag(ref: np.ndarray, est: np.ndarray, max_lag: int = 4800) -> int:
    """Positive lag = est is delayed relative to ref."""
    c = fftconvolve(est, ref[::-1], mode="full")
    mid = len(ref) - 1
    win = c[mid - max_lag: mid + max_lag + 1]
    return int(np.argmax(win)) - max_lag


def align(ref: np.ndarray, est: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(ref)
    if lag >= 0:
        seg = est[lag:lag + len(ref)]
    else:
        seg = np.concatenate([np.zeros(-lag, est.dtype), est])[: len(ref)]
    out[: len(seg)] = seg
    return out


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref.astype(np.float64) - np.mean(ref)
    est = est.astype(np.float64) - np.mean(est)
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    target = a * ref
    noise = est - target
    return float(10 * np.log10((np.sum(target ** 2) + 1e-12) / (np.sum(noise ** 2) + 1e-12)))


def score(ref: np.ndarray, est: np.ndarray, align_output: bool = True) -> dict:
    lag = estimate_lag(ref, est) if align_output else 0
    est = align(ref, est, lag)
    r16 = librosa.resample(ref, orig_sr=SR, target_sr=16000)
    e16 = librosa.resample(est, orig_sr=SR, target_sr=16000)
    try:
        p = float(pesq(16000, r16, e16, "wb"))
    except Exception:  # e.g. no utterance detected
        p = float("nan")
    return {
        "lag": lag,
        "si_sdr": si_sdr(ref, est),
        "pesq_wb": p,
        "stoi": float(stoi(ref, est, SR, extended=False)),
    }
