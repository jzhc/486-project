"""
data_v2.py
----------
Multi-source training data and a cross-source test set for the learned experts.

Why: v1 trains every model on ONE speaker and ONE ~5 min recording per noise
class, and tests on a later part of the same recordings. That measures
generalization across time, not across speakers, devices or rooms. v2 adds
variety from public datasets, physically-motivated synthetic noise, and
augmentation, and adds a test set whose speakers and noise sources never
appear in training.

Sources (external data in $DATA_ROOT/external/, see tools/data_prep/fetch_external.py)
  speech  train: audiobook train regions + VCTK speakers 0-21
          val:   audiobook val region     + VCTK speakers 22-23
          test:  VCTK speakers 24-29 (never in training)
  noise   class   real recording (v1 regions)   + other source
          plane   yes                           DEMAND TBUS (bus interior) train/val;
                                                DEMAND TCAR (car interior) test
          emf     yes                           synthetic SMPS buzz (random f0 / harmonics / mains AM)
          keyboard yes                          ESC-50 keyboard_typing: folds 1-3 train, 4 val, 5 test
          fan     yes                           synthetic fan (blade-pass tones + low-pass noise)
  Training: 50 % of sequences use the real recording, 50 % the other source.
  The cross-source test set uses ONLY the other sources (TCAR, ESC fold 5,
  synthetic with held-out seeds) with VCTK test speakers.

Augmentation (training and validation only, each with p = 0.5):
  room reverb on speech and (independently) on noise: exponential-decay noise
  RIR, RT60 U(0.15, 0.7) s; microphone colouration: first-order tilt applied
  to speech and noise alike; noise speed change U(0.85, 1.15).
  The training target keeps the reverb of the speech (we denoise, not dereverb).

Data-scaling runs: MOE_V2_FRAC=f (0 < f <= 1) keeps only a fraction of the
external TRAINING sources: VCTK speakers ceil(22 f), ESC-50 clips ceil(24 f),
DEMAND channels ceil(16 f), and a fixed pool of ceil(200 f) synthetic EMF/fan
"devices" (f = 1: every sequence is a new random device). Val/test unchanged.

Caveat: EMF and fan have no public recordings; their cross-source test items
are synthetic (from held-out seeds), so for those two classes the test checks
"new devices of the same physical kind", not real-world recordings.
"""

from __future__ import annotations

import glob
import os
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter, resample_poly

SR = 48000
EXT = "external"


def _frac():
    return float(os.environ.get("MOE_V2_FRAC", "1"))


def _keep(seq, split):
    f = _frac()
    if split != "train" or f >= 1:
        return seq
    return seq[: max(1, int(np.ceil(len(seq) * f)))]
AUDIOBOOK = "sample data/audiobook_48k.wav"
REAL_NOISE = {1: "sample data/plane_ambiance_48k.wav", 2: "training/emf_static/emf_raw_48k.wav",
              3: "training/keyboard_clicks/keyboard_raw_48k.wav", 4: "sample data/fan_48k.wav"}
REAL_REGION = {"train": (0.0, 0.7), "val": (0.7, 0.8), "test": (0.8, 1.0)}
BOOK_REGIONS = {"train": [(0.0, 2900.0), (12100.0, 17900.0)], "val": [(6000.0, 9000.0)]}
VCTK_SPLIT = {"train": slice(0, 22), "val": slice(22, 24), "test": slice(24, 30)}
ESC_FOLDS = {"train": (1, 2, 3), "val": (4,), "test": (5,)}
DEMAND_ENV = {"train": ("TBUS", (0.0, 0.7)), "val": ("TBUS", (0.7, 1.0)), "test": ("TCAR", (0.0, 1.0))}


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))) + 1e-12


def _read(path, start_s, dur_s):
    x, sr = sf.read(path, start=int(start_s * SR), stop=int(start_s * SR) + int(dur_s * SR), dtype="float32")
    assert sr == SR, (path, sr)
    return x.mean(axis=1) if x.ndim > 1 else x


# ── source lists (cached per process) ───────────────────────────────────────
@lru_cache(None)
def _vctk_speakers(root):
    d = os.path.join(root, EXT, "vctk")
    spk = sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)))
    assert len(spk) >= 30, f"expected 30 VCTK speakers in {d}, found {len(spk)}"
    return tuple(spk)


@lru_cache(None)
def _vctk_files(root, split):
    spk = _keep(_vctk_speakers(root)[VCTK_SPLIT[split]], split)
    return tuple(f for s in spk for f in sorted(glob.glob(os.path.join(root, EXT, "vctk", s, "*.flac"))))


@lru_cache(None)
def _esc_keyboard(root, split):
    base = os.path.join(root, EXT, "esc50", "ESC-50-master")
    out = []
    for line in open(os.path.join(base, "meta", "esc50.csv")).read().splitlines()[1:]:
        fn, fold, _, cat = line.split(",")[:4]
        if cat == "keyboard_typing" and int(fold) in ESC_FOLDS[split]:
            out.append(os.path.join(base, "audio", fn))
    return tuple(_keep(out, split))


@lru_cache(None)
def _esc_audio(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == 44100
    return resample_poly(x, 160, 147).astype(np.float32)   # 44.1 -> 48 kHz


# ── speech ──────────────────────────────────────────────────────────────────
def _vctk_speech(root, split, dur, rng):
    files = _vctk_files(root, split)
    n = int(dur * SR)
    out = np.zeros(0, np.float32)
    while len(out) < n:
        x, sr = sf.read(files[rng.integers(len(files))], dtype="float32")
        assert sr == SR
        x = x / _rms(x) * 0.05            # VCTK sentences differ in level; equalize per sentence
        out = np.concatenate([out, x, np.zeros(int(rng.uniform(0.1, 0.4) * SR), np.float32)])
    i = rng.integers(0, len(out) - n + 1)
    return out[i:i + n]


def speech(root, split, dur, rng):
    if split == "test" or rng.random() < 0.5:
        return _vctk_speech(root, split, dur, rng)
    regs = BOOK_REGIONS[split]
    lens = np.array([b - a - dur for a, b in regs])
    a, b = regs[rng.choice(len(regs), p=lens / lens.sum())]
    return _read(os.path.join(root, AUDIOBOOK), rng.uniform(a, b - dur), dur)


# ── synthetic noise ─────────────────────────────────────────────────────────
def synth_emf(dur, rng):
    """SMPS / coil buzz: harmonic comb at f0 (log-uniform 60-1500 Hz), random
    spectral roll-off and per-harmonic jitter, slow f0 drift, mains-rate
    amplitude modulation (100 or 120 Hz), plus a little broadband hiss."""
    n = int(dur * SR)
    f0 = np.exp(rng.uniform(np.log(60), np.log(1500)))
    K = int(18000 // f0)
    k = np.arange(1, K + 1)
    amp = k ** -rng.uniform(0.2, 1.5) * np.exp(rng.normal(0, 0.5, K))
    T = 4096                                     # one period as a wavetable
    spec = np.zeros(T // 2 + 1, complex)
    spec[k[k < T // 2]] = amp[k < T // 2] * np.exp(1j * rng.uniform(0, 2 * np.pi, (k < T // 2).sum()))
    table = np.fft.irfft(spec, T)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.002 * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t + rng.uniform(0, 6.3)))
    phase = (np.cumsum(f) / SR) % 1.0
    x = np.interp(phase * T, np.arange(T + 1), np.append(table, table[0]))
    mains = rng.choice([100.0, 120.0])
    x *= 1 + rng.uniform(0, 0.5) * np.sin(2 * np.pi * mains * t)
    x /= _rms(x)
    x += rng.standard_normal(n) * 10 ** (rng.uniform(-40, -20) / 20)
    return x.astype(np.float32)


def synth_fan(dur, rng):
    """Fan: low-pass broadband airflow noise (1-pole, 200-3000 Hz) plus
    blade-pass tones at rpm/60 * blades (45-450 Hz) with harmonics and slow
    wobble, and a weak motor hum at 50/60 Hz."""
    n = int(dur * SR)
    fc = np.exp(rng.uniform(np.log(200), np.log(3000)))
    a = np.exp(-2 * np.pi * fc / SR)
    x = lfilter([1 - a], [1, -a], rng.standard_normal(n))
    x /= _rms(x)
    t = np.arange(n) / SR
    fb = rng.uniform(900, 3000) / 60 * rng.integers(3, 10)
    tone = np.zeros(n)
    wob = 1 + 0.003 * np.sin(2 * np.pi * rng.uniform(0.1, 1.0) * t)
    for h in range(1, 7):
        if h * fb < 8000:
            tone += h ** -1.0 * np.sin(2 * np.pi * h * fb * np.cumsum(wob) / SR + rng.uniform(0, 6.3))
    tone += 0.3 * np.sin(2 * np.pi * rng.choice([50.0, 60.0]) * t)
    x += tone / _rms(tone) * 10 ** (rng.uniform(-15, 0) / 20)
    return (x / _rms(x)).astype(np.float32)


# ── noise ───────────────────────────────────────────────────────────────────
def _demand(root, split, dur, rng):
    env, (lo, hi) = DEMAND_ENV[split]
    chans = _keep(list(range(1, 17)), split)
    path = os.path.join(root, EXT, "demand", env, f"ch{chans[rng.integers(len(chans))]:02d}.wav")
    total = sf.info(path).duration
    return _read(path, rng.uniform(lo * total, hi * total - dur), dur)


def _esc_keys(root, split, dur, rng):
    """Keyboard: random ESC-50 typing clips back to back (each 5 s)."""
    files = _esc_keyboard(root, split)
    n = int(dur * SR)
    out = np.zeros(0, np.float32)
    while len(out) < n:
        out = np.concatenate([out, _esc_audio(files[rng.integers(len(files))])])
    i = rng.integers(0, len(out) - n + 1)
    return out[i:i + n]


def other_noise(root, cls, split, dur, rng):
    if cls in (2, 4) and split == "train" and _frac() < 1:   # limited pool of synthetic devices
        dev = int(rng.integers(int(np.ceil(200 * _frac()))))
        rng = np.random.default_rng(1_000_000 + 1000 * cls + dev)
    if cls == 1:
        return _demand(root, split, dur, rng)
    if cls == 2:
        return synth_emf(dur, rng)
    if cls == 3:
        return _esc_keys(root, split, dur, rng)
    return synth_fan(dur, rng)


def real_noise(root, cls, split, dur, rng):
    path = os.path.join(root, REAL_NOISE[cls])
    total = sf.info(path).duration
    lo, hi = REAL_REGION[split]
    return _read(path, rng.uniform(lo * total, hi * total - dur), dur)


# ── augmentation ────────────────────────────────────────────────────────────
def _reverb(x, rng):
    rt60 = rng.uniform(0.15, 0.7)
    t = np.arange(int(rt60 * SR)) / SR
    rir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60) * rng.uniform(0.05, 0.3)
    rir[0] = 1.0
    y = fftconvolve(x, rir)[: len(x)]
    return (y * _rms(x) / _rms(y)).astype(np.float32)


def _speed(x_long, n, factor):
    """Read factor*n samples and squeeze them into n (pitch and speed change)."""
    src = np.arange(n) * factor
    return np.interp(src, np.arange(len(x_long)), x_long).astype(np.float32)


def augment(s, n_fn, dur, rng):
    """s: speech (dur s). n_fn(d) -> noise of d seconds. Returns (speech, noise)."""
    f = rng.uniform(0.85, 1.15) if rng.random() < 0.5 else 1.0
    n = n_fn(dur * f + 0.01)
    n = _speed(n, len(s), f) if f != 1.0 else n[: len(s)]
    if rng.random() < 0.5:
        s = _reverb(s, rng)
    if rng.random() < 0.5:
        n = _reverb(n, rng)
    if rng.random() < 0.5:                       # mic colouration, same on both
        a = rng.uniform(-0.6, 0.6)
        tilt = lambda x: lfilter([1, -a], [1], x).astype(np.float32)
        s, n = tilt(s), tilt(n)
    return s, n


# ── training sequences ──────────────────────────────────────────────────────
def make_pair(root, split, cls, dur, rng):
    """(speech, noise) for one training/validation sequence, before SNR mixing."""
    s = speech(root, split, dur, rng)
    src = real_noise if rng.random() < 0.5 else other_noise
    return augment(s, lambda d: src(root, cls, split, d, rng), dur, rng)


# ── cross-source test set ───────────────────────────────────────────────────
def build_xsource_set(root, seed=0, snrs=(-5.0, 0.0, 5.0, 10.0, 15.0), seg_s=30.0, reps=2):
    """Same layout as eval/data.build_set (per class x SNR x reps, 30 s, plus
    clean-only items) but with unseen speakers and unseen noise sources.
    No augmentation: the sources themselves are the change."""
    from data import Mixture, mix_at_snr          # eval/data.py (on sys.path in the harness)
    names = {1: "cabin_TCAR", 2: "emf_synth", 3: "keyboard_ESC50", 4: "fan_synth"}
    rng = np.random.default_rng(10_000 + seed)    # seeds disjoint from training draws
    items, nch = [], int(seg_s)
    for cls in (1, 2, 3, 4):
        for snr in snrs:
            for r in range(reps):
                s = _vctk_speech(root, "test", seg_s, rng)
                n = other_noise(root, cls, "test", seg_s, rng)[: len(s)]
                c, x = mix_at_snr(s, n, snr)
                items.append(Mixture(f"x_{names[cls]}_snr{snr:+.0f}_r{r}", cls, snr, c, x, np.full(nch, cls)))
    for r in range(reps):
        s = _vctk_speech(root, "test", seg_s, rng)
        s = s * (0.1 / _rms(s))
        items.append(Mixture(f"x_clean_only_r{r}", 0, float("nan"), s, s.copy(), np.zeros(nch, int)))
    return items
