"""
data.py
-------
Reproducible evaluation mixtures for the MoE vs RNNoise benchmark.

Everything is generated in memory from the raw recordings plus a seed, so no
mixture WAVs need to be stored (CLAUDE.md: "generated mixtures must be
reproducible from a seed and a config").

Held-out design (by *time region* of each source recording):
  * Speech: the 5-min manager training speech is the start of the audiobook
    (0-300 s). Validation speech comes from 3000-6000 s and test speech from
    9000-12000 s, so neither overlaps the training narration text.
  * Noise: validation draws noise from the first 80% of each noise recording,
    test draws from the last 20%. The manager (training/train_manager_split.py)
    trains on noise 0-70% and speech 0-2900 s / 12100-17900 s, so it never
    sees the test region. (It does overlap this file's "val" region, which is
    used only for expert tuning, not for manager evaluation.)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

SR = 48000

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # development/ for paths.py
from paths import SPEECH_FILE, NOISE_FILES as _NF  # noqa: E402
NOISE_FILES = {  # class index (training/class_map.txt) -> raw noise recording
    1: ("plane_ambiance", _NF[1]),
    2: ("emf_static", _NF[2]),
    3: ("keyboard_clicks", _NF[3]),
    4: ("fan_hum", _NF[4]),
}
SPEECH_REGIONS = {"val": (3000.0, 6000.0), "test": (9000.0, 12000.0)}
NOISE_REGIONS = {"val": (0.0, 0.8), "test": (0.8, 1.0)}  # fraction of file


@dataclass
class Mixture:
    name: str
    cls: int                 # ground-truth class of the whole item (-1 = switching)
    snr_db: float            # nan for clean-only items
    clean: np.ndarray
    noisy: np.ndarray
    labels: np.ndarray = field(default=None)  # oracle class per 1 s chunk


def _read_mono(path: str, start_s: float, dur_s: float) -> np.ndarray:
    start = int(round(start_s * SR))
    x, sr = sf.read(path, start=start, stop=start + int(dur_s * SR), dtype="float32")
    assert sr == SR, f"{path}: expected {SR} Hz, got {sr}"
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-12


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float):
    """Same definition as training/mix_noise.py: SNR = 20 log10(rms_s / rms_n).
    If the mixture would clip, clean and noisy are scaled by the same factor so
    the reference stays consistent with the input."""
    noise = noise * (_rms(clean) / (_rms(noise) * 10 ** (snr_db / 20.0)))
    noisy = clean + noise
    peak = float(np.max(np.abs(noisy)))
    if peak > 0.99:
        g = 0.99 / peak
        clean, noisy = clean * g, noisy * g
    return clean.astype(np.float32), noisy.astype(np.float32)


def _noise_segment(root, cls, split, dur_s, rng):
    path = os.path.join(root, NOISE_FILES[cls][1])
    total = sf.info(path).duration
    lo, hi = NOISE_REGIONS[split]
    lo_s, hi_s = lo * total, hi * total - dur_s
    assert hi_s > lo_s, f"{path}: {split} region shorter than {dur_s} s"
    return _read_mono(path, rng.uniform(lo_s, hi_s), dur_s)


def _speech_segment(root, split, dur_s, rng):
    lo, hi = SPEECH_REGIONS[split]
    return _read_mono(os.path.join(root, SPEECH_FILE), rng.uniform(lo, hi - dur_s), dur_s)


def build_set(root: str, split: str = "val", seed: int = 0,
              snrs=(-5.0, 0.0, 5.0, 10.0, 15.0), seg_s: float = 30.0,
              reps: int = 2, switch_items: int = 2) -> list[Mixture]:
    """
    Items:
      * stationary-class items: one noise class for the whole segment,
        every (class, SNR) pair `reps` times with different speech/noise offsets
      * clean-only items (speech with no noise): tests "do no harm"
      * switching items: noise class changes every 5 s (incl. clean stretches)
        at 5 dB SNR; exercises routing transitions and chunk boundaries
    """
    rng = np.random.default_rng(seed)
    items: list[Mixture] = []
    n_chunks = int(seg_s)

    for cls in sorted(NOISE_FILES):
        for snr in snrs:
            for r in range(reps):
                s = _speech_segment(root, split, seg_s, rng)
                n = _noise_segment(root, cls, split, seg_s, rng)
                c, x = mix_at_snr(s, n, snr)
                items.append(Mixture(f"{NOISE_FILES[cls][0]}_snr{snr:+.0f}_r{r}", cls, snr, c, x,
                                     np.full(n_chunks, cls)))

    for r in range(reps):
        s = _speech_segment(root, split, seg_s, rng)
        s = s * (0.1 / _rms(s))
        items.append(Mixture(f"clean_only_r{r}", 0, float("nan"), s, s.copy(), np.zeros(n_chunks, int)))

    block = 5
    for r in range(switch_items):
        s = _speech_segment(root, split, seg_s, rng)
        order = rng.permutation([0, 1, 2, 3, 4, *rng.integers(0, 5, size=n_chunks // block - 5)])
        noise = np.zeros_like(s)
        labels = np.zeros(n_chunks, int)
        for b, cls in enumerate(order[: n_chunks // block]):
            sl = slice(b * block * SR, (b + 1) * block * SR)
            labels[b * block:(b + 1) * block] = cls
            if cls == 0:
                continue
            seg = _noise_segment(root, int(cls), split, block, rng)
            # each block is scaled so the *block-local* SNR is 5 dB
            noise[sl] = seg * (_rms(s[sl]) / (_rms(seg) * 10 ** (5.0 / 20.0)))
        x = s + noise
        g = min(1.0, 0.99 / float(np.max(np.abs(x))))
        items.append(Mixture(f"switching_r{r}", -1, 5.0, (s * g).astype(np.float32),
                             (x * g).astype(np.float32), labels))
    return items


# ── out-of-distribution noise (no specialist exists; ideal route = RNNoise) ──
OOD_TYPES = {-2: "babble", -3: "pink_noise"}


def _pink(n, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return (x / (np.std(x) + 1e-12)).astype(np.float32)


def build_ood_set(root: str, split: str = "test", seed: int = 1,
                  snrs=(0.0, 5.0, 10.0), seg_s: float = 30.0, reps: int = 2) -> list[Mixture]:
    """Speech + noise types the manager was never trained on: 5-talker babble
    (other excerpts of the audiobook) and pink noise. Oracle labels are -1
    (plain RNNoise fallback), the best a 'do no harm' MoE can do here."""
    rng = np.random.default_rng(seed)
    n_chunks = int(seg_s)
    items = []
    for cls, name in OOD_TYPES.items():
        for snr in snrs:
            for r in range(reps):
                s = _speech_segment(root, split, seg_s, rng)
                if name == "babble":
                    talkers = [_speech_segment(root, split, seg_s, rng) for _ in range(5)]
                    n = sum(t / _rms(t) for t in talkers)
                else:
                    n = _pink(len(s), rng)
                c, x = mix_at_snr(s, n, snr)
                items.append(Mixture(f"{name}_snr{snr:+.0f}_r{r}", cls, snr, c, x,
                                     np.full(n_chunks, -1)))
    return items
