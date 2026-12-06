"""
experts.py
----------
Mixture-of-Experts (MoE) expert definitions.

Every expert is a combination of three stages (none of them is a retrained
network; all use the same pretrained RNNoise):

    zero-phase DSP pre-filter  ->  RNNoise (or bypass)  ->  VAD pause gate (optional)

Class map (matches training/class_map.txt). Chosen per class on the
VALIDATION split by eval/sweep_experts.py (rule: best PESQ-WB among variants
that do not lower SI-SDR or STOI vs plain RNNoise; else plain RNNoise):
    0  clean_speech    -> passthrough (no RNNoise)
    1  plane_ambiance  -> 45 Hz zero-phase HPF + RNNoise
    2  emf_static      -> 50 Hz HPF + ADAPTIVE notch comb (Q=100): the buzz
                          fundamental and its present harmonics are estimated
                          from the audio (estimate_buzz). On our recording it
                          matches the fixed 840 Hz comb (val: -0.03 PESQ); on
                          buzz shifted to another frequency (a different power
                          supply) it is +0.4-0.5 PESQ better
                          (eval/sweep_adaptive_comb.py). History: tuned by
                          eval/sweep_emf_notch.py: dropping the Week-4
                          60/120/180 Hz notches (they cut male-voice F0/H1
                          energy) and narrowing the comb from Q=35 to Q=100
                          gained +1.7 dB SI-SDR on validation. Q=100 is within
                          0.2 dB of the best Q but keeps an ~8 Hz notch width
                          at 840 Hz, so small PWM frequency drift is tolerated.
    3  keyboard_clicks -> 50 Hz zero-phase HPF + RNNoise
                          (Week 4 used the desk-EMF notch comb here; it removed
                          speech harmonics and lost 0.75 dB SI-SDR vs RNNoise)
    4  fan_hum         -> plain RNNoise (the 45 Hz HPF gave no gain: fallback)

The Week-4 VAD "pause gate" is still available (use_gate=True) but the sweep
showed it changes nothing measurable (RNNoise's VAD is rarely < 0.05 and
RNNoise already suppresses noise in pauses), so no expert uses it.

Week-5 change: experts are now *specs*, not stateful processors. The routing
pipeline (cleaner.denoise_moe) runs ONE shared RNNoise instance over the whole
stream, so RNNoise's recurrent state is never stale when the route changes.
Pre-filters are applied to whole same-class runs with extra context on both
sides, so zero-phase filters no longer restart every 1 s. See cleaner.py for
the full rationale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

SAMPLE_RATE = 48000

# Pause gate: frames whose RNNoise VAD probability is below this are attenuated
# proportionally (vad / threshold); frames above it pass with gain exactly 1.0.
GATE_VAD_THRESHOLD = 0.05


def _hpf_sos(fc: float, sr: int = SAMPLE_RATE, order: int = 2):
    return butter(order, fc / (sr / 2.0), btype="highpass", output="sos")


def _notch_sos(freqs, q: float = 35.0, sr: int = SAMPLE_RATE):
    return np.vstack([tf2sos(*iirnotch(f, Q=q, fs=sr)) for f in freqs])


def make_prefilter(hpf_hz: Optional[float] = None, notch_freqs=(), notch_q: float = 35.0):
    """Zero-phase (forward-backward) HPF + notch cascade. sosfiltfilt is used
    instead of filtfilt(b, a) for numerical stability of the high-Q cascade."""
    parts = []
    if hpf_hz:
        parts.append(_hpf_sos(hpf_hz))
    if len(notch_freqs):
        parts.append(_notch_sos(notch_freqs, notch_q))
    if not parts:
        return None
    sos = np.vstack(parts)

    def f(x: np.ndarray) -> np.ndarray:
        return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    return f


def estimate_buzz(x: np.ndarray, sr: int = SAMPLE_RATE, fmin: float = 150.0, fmax: float = 2000.0,
                  min_prom_db: float = 10.0, f_top: float = 23000.0):
    """
    Find a harmonic buzz (e.g. SMPS PWM whine) in `x` without assuming its
    frequency.

    1. Long-term PSD (Welch, 0.73 Hz resolution) and its "prominence": dB above
       a running-median floor. Speech harmonics move with pitch and smear out in
       a long-term average; a switching-supply comb stays put and stands out.
    2. Harmonic-sum search over f0 in [fmin, fmax]: score = sum over harmonics
       of (prominence clipped to [0, 40] dB - 3 dB). The -3 dB per harmonic
       stops f0/2 from tying with f0 (its extra odd "harmonics" are empty).
    3. Return f0 and the harmonics whose prominence exceeds min_prom_db.
    Returns (None, []) when no harmonic series is found.
    """
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import welch, medfilt
    nper = min(1 << 16, len(x))
    f, P = welch(x.astype(np.float64), sr, nperseg=nper)
    L = 10 * np.log10(P + 1e-20)
    prom = np.clip(L - medfilt(L, 301), 0.0, 40.0)
    peakv = maximum_filter1d(prom, 5)            # max prominence within +-2 bins
    peakv[-3:] = 0.0
    df = f[1] - f[0]

    def scores(f0s, penalty):
        # (n_f0, n_harmonics) grid of harmonic frequencies, vectorised
        kmax = int(f_top // f0s.min())
        hk = f0s[:, None] * np.arange(1, kmax + 1)[None, :]
        valid = hk < f_top
        idx = np.minimum(np.rint(hk / df).astype(int), len(peakv) - 1)
        return np.where(valid, peakv[idx] - penalty, 0.0).sum(axis=1)

    grid = np.arange(fmin, fmax, 0.5)
    sc = scores(grid, 3.0)
    if sc.max() <= 0:
        return None, []
    fine = np.arange(grid[sc.argmax()] - 1.0, grid[sc.argmax()] + 1.0, 0.05)
    best_f0 = float(fine[np.argmax(scores(fine, 0.0))])   # refine on high harmonics
    hk = best_f0 * np.arange(1, int(f_top // best_f0) + 1)
    harm = [float(h) for h in hk if peakv[min(int(round(h / df)), len(peakv) - 1)] > min_prom_db]
    return (best_f0, harm) if len(harm) >= 3 else (None, [])


def make_adaptive_comb(hpf_hz: float = 50.0, q: float = 100.0):
    """EMF pre-filter that finds the buzz frequency in the audio it is given
    (the whole same-class run plus context) and notches only harmonics that
    are actually present, up to just below Nyquist. Falls back to the HPF alone
    if no harmonic series is found."""
    hpf = _hpf_sos(hpf_hz)

    def f(x: np.ndarray) -> np.ndarray:
        _, harm = estimate_buzz(x)
        sos = np.vstack([hpf] + ([_notch_sos(harm, q)] if harm else []))
        return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    return f


POWERLINE = [60.0, 120.0, 180.0]
PWM_840_FULL = [840.0 * k for k in range(1, 23) if 840.0 * k < 18500]
PWM_840_LOW = [840.0 * k for k in range(1, 13) if 840.0 * k < 11000]


@dataclass
class ExpertSpec:
    name: str
    prefilter: Optional[Callable[[np.ndarray], np.ndarray]] = None
    use_rnnoise: bool = True
    use_gate: bool = False
    # Max share of the pre-filtered input mixed back into RNNoise's output when
    # the estimated SNR is high (see cleaner.dry_share). 0.1 raised validation
    # PESQ-WB by ~0.07 for plane/EMF/fan; it did not help keyboard, so 0 there.
    dry_max: float = 0.1


def build_experts() -> dict[int, ExpertSpec]:
    """Standard 5-class expert table matching training/class_map.txt."""
    return {
        0: ExpertSpec("clean_passthrough", None, use_rnnoise=False),
        1: ExpertSpec("plane_hpf45+rnnoise", make_prefilter(45.0)),
        2: ExpertSpec("emf_adaptive_comb+rnnoise", make_adaptive_comb(50.0, 100.0)),
        3: ExpertSpec("keyboard_hpf50+rnnoise", make_prefilter(50.0), dry_max=0.0),
        4: ExpertSpec("fan_rnnoise", None),
        -1: ExpertSpec("fallback_rnnoise", None),   # low manager confidence
    }
