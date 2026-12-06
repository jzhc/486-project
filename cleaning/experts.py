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
    2  emf_static      -> 50 Hz HPF + 840 Hz-harmonic notch comb up to 18.5 kHz,
                          Q=100 (all zero-phase) + RNNoise. Tuned by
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


POWERLINE = [60.0, 120.0, 180.0]
PWM_840_FULL = [840.0 * k for k in range(1, 23) if 840.0 * k < 18500]
PWM_840_LOW = [840.0 * k for k in range(1, 13) if 840.0 * k < 11000]


@dataclass
class ExpertSpec:
    name: str
    prefilter: Optional[Callable[[np.ndarray], np.ndarray]] = None
    use_rnnoise: bool = True
    use_gate: bool = False


def build_experts() -> dict[int, ExpertSpec]:
    """Standard 5-class expert table matching training/class_map.txt."""
    return {
        0: ExpertSpec("clean_passthrough", None, use_rnnoise=False),
        1: ExpertSpec("plane_hpf45+rnnoise", make_prefilter(45.0)),
        2: ExpertSpec("emf_comb+rnnoise", make_prefilter(50.0, PWM_840_FULL, notch_q=100.0)),
        3: ExpertSpec("keyboard_hpf50+rnnoise", make_prefilter(50.0)),
        4: ExpertSpec("fan_rnnoise", None),
    }
