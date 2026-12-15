"""
bandgain.py
-----------
A small learned denoiser in the style of RNNoise, trained from scratch on this
project's data. Used to test the core MoE question with *learned* experts:
do noise-specific specialists beat a generalist of the same size?

Signal path (48 kHz, causal, no look-ahead):
  STFT: 960-sample sqrt-Hann window, 480-sample hop (20 ms / 10 ms), 481 bins
  -> 32 triangular mel-spaced bands, log band energy = the 32 input features
  -> Linear(32, H) + tanh -> GRU(H) -> Linear(H, 32) + sigmoid = band gains
  -> gains interpolated back to the 481 bins with the same triangles
  -> masked STFT -> inverse STFT (sqrt-Hann, 50 % overlap = perfect reconstruction)

Training target is the ideal band gain sqrt(E_clean / E_noisy), clipped to
[0, 1] (the same target RNNoise uses). Loss: MSE on the square root of the
gains, which weights small gains (strong suppression) more, as in RNNoise.

H = 64 gives ~29k parameters ("small"); H = 128 gives ~107k (~3.7x, "large").
"""

from __future__ import annotations

import numpy as np

SR = 48000
HOP = 480
WIN = 960
N_BINS = WIN // 2 + 1
N_BANDS = 32
_WINDOW = np.sqrt(np.hanning(WIN + 1)[:WIN]).astype(np.float32)   # periodic sqrt-Hann


def _band_matrix():
    """(N_BANDS, N_BINS) triangular filters on a mel scale, 0..24 kHz."""
    import librosa
    edges = librosa.mel_frequencies(N_BANDS + 2, fmin=0.0, fmax=SR / 2)
    f = np.linspace(0, SR / 2, N_BINS)
    B = np.zeros((N_BANDS, N_BINS), np.float32)
    for b in range(N_BANDS):
        lo, c, hi = edges[b], edges[b + 1], edges[b + 2]
        up = (f - lo) / max(c - lo, 1e-9)
        down = (hi - f) / max(hi - c, 1e-9)
        B[b] = np.clip(np.minimum(up, down), 0, 1)
    B[0, f <= edges[1]] = 1.0                  # cover DC .. first centre
    B[-1, f >= edges[-2]] = 1.0                # cover last centre .. Nyquist
    return B


BANDS = _band_matrix()
_INTERP = BANDS / np.maximum(BANDS.sum(0, keepdims=True), 1e-9)   # bin gain = weighted band gains


def stft(x: np.ndarray) -> np.ndarray:
    """(n,) -> (frames, N_BINS) complex. Frame t covers samples [t*HOP - HOP, t*HOP + HOP)."""
    x = np.pad(x.astype(np.float32), (HOP, WIN))
    n = (len(x) - WIN) // HOP + 1
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(x[idx] * _WINDOW, axis=1)


def istft(X: np.ndarray, n: int) -> np.ndarray:
    frames = np.fft.irfft(X, n=WIN, axis=1) * _WINDOW
    y = np.zeros(HOP * (len(frames) - 1) + WIN, np.float32)
    for t, fr in enumerate(frames):
        y[t * HOP:t * HOP + WIN] += fr
    return y[HOP:HOP + n]


def band_energy(X: np.ndarray) -> np.ndarray:
    return (np.abs(X) ** 2) @ BANDS.T


def features(X: np.ndarray) -> np.ndarray:
    return np.log(band_energy(X) + 1e-9).astype(np.float32)


def ideal_gains(Xc: np.ndarray, Xn: np.ndarray) -> np.ndarray:
    return np.clip(np.sqrt((band_energy(Xc) + 1e-9) / (band_energy(Xn) + 1e-9)), 0, 1).astype(np.float32)


def make_model(hidden: int):
    import torch.nn as nn

    class BandGainGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(N_BANDS, hidden), nn.Tanh())
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            self.out = nn.Sequential(nn.Linear(hidden, N_BANDS), nn.Sigmoid())

        def forward(self, f, h=None):
            y, h = self.gru(self.inp(f), h)
            return self.out(y), h

    return BandGainGRU()


class Denoiser:
    """Loads a trained checkpoint (dict with state, hidden, feat_mean, feat_std)."""

    def __init__(self, path: str):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = make_model(ck["hidden"])
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.mu, self.sd = ck["feat_mean"], ck["feat_std"]
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def gains(self, X: np.ndarray) -> np.ndarray:
        import torch
        f = (features(X) - self.mu) / self.sd
        with torch.no_grad():
            g, _ = self.model(torch.tensor(f[None]))
        return g[0].numpy()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        assert x.ndim == 1
        X = stft(x)
        return istft(X * (self.gains(X) @ _INTERP), len(x))
