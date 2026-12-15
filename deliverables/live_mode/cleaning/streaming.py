"""
streaming.py
------------
Causal, frame-by-frame version of the MoE denoiser for live input.

Why a separate implementation: the offline pipeline (cleaner.denoise_moe) uses
zero-phase sosfiltfilt over whole runs, 1 s of look-ahead context and a
per-chunk manager decision. All of that needs future audio. Here:

  * Pre-filters are causal. The 45/50 Hz high-pass is a 1023-tap LINEAR-PHASE
    FIR (constant 10.6 ms delay): a causal 2nd-order IIR high-pass rotated the
    phase of the 100-300 Hz speech band so much that clean speech alone scored
    only 7 dB SI-SDR against itself (FIR: 33 dB). Every route, including the
    bypass, gets the same 511-sample delay so paths stay aligned. The EMF
    notches stay causal IIR (Q=100 notches only shift phase within a few Hz).
    Every expert's filter runs on every frame, so a route switch crossfades
    between two already-settled outputs (no filter start-up click). To keep
    that cheap, the 50 Hz FIR is computed once and shared: the EMF notches
    run on its output, and the bypass path is a plain delay line, not a
    convolution (2 FIRs per frame instead of 4).
  * The manager classifies the trailing 1 s every 0.5 s. A new route is adopted
    only after it wins HYSTERESIS consecutive decisions (avoids flapping), and
    low-confidence decisions fall back to plain RNNoise.
  * The EMF expert's buzz frequency is estimated from the trailing audio
    (first after 2 s, every 2 s until 8 s are buffered, then every 4 s on the
    trailing 8 s); filter swaps are crossfaded over one frame.
  * One RNNoise state, fed one 480-sample (10 ms) frame at a time.

Latency budget
  algorithmic : 10 ms frame buffering + 10.6 ms linear-phase FIR + 20 ms
                RNNoise (overlapping window and one frame of look-ahead inside
                RNNoise) = ~41 ms
  routing lag : a noise change is reflected after 1.0-1.5 s (1 s analysis
                window, 0.5 s decision period, 2-decision hysteresis); until
                then the previous expert (or the fallback) keeps running.

Output is aligned with the input by denoise_stream(); StreamingMoE.process()
itself returns audio delayed by OUTPUT_DELAY samples.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections import deque

import numpy as np
from scipy.signal import firwin, lfilter, sosfilt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pyrnnoise.rnnoise import lib as _rn  # noqa: E402

from cleaning.cleaner import dry_share  # noqa: E402
from cleaning.experts import _notch_sos, estimate_buzz  # noqa: E402

SR = 48000
FRAME = 480
RNNOISE_DELAY = 960
FIR_TAPS = 1023
FIR_DELAY = (FIR_TAPS - 1) // 2          # 511 samples = 10.6 ms
OUTPUT_DELAY = RNNOISE_DELAY + FIR_DELAY
FALLBACK = -1
_RAMP = np.linspace(0, 1, FRAME)                       # 10 ms crossfade
_DECAY = (1 - 0.05) ** np.arange(1, FRAME // 48 + 1)   # one-pole smoothing, 10 x 48-sample steps


class _FIR:
    """Causal linear-phase FIR high-pass with carried state (FIR_DELAY delay)."""

    def __init__(self, hpf_hz):
        self.b = firwin(FIR_TAPS, hpf_hz, fs=SR, pass_zero=False)
        self.zf = np.zeros(FIR_TAPS - 1)

    def __call__(self, x):
        y, self.zf = lfilter(self.b, 1.0, x, zi=self.zf)
        return y


class _Delay:
    """Pure FIR_DELAY-sample delay (the bypass path), so every route has the
    same latency. Equivalent to a unit-impulse FIR, without the convolution."""

    def __init__(self, n=FIR_DELAY):
        self.buf = np.zeros(n)

    def __call__(self, x):
        z = np.concatenate([self.buf, x])
        self.buf = z[len(x):]
        return z[:len(x)]


class _Notches:
    """Causal IIR notch cascade with carried state (identity if sos is None)."""

    def __init__(self, sos=None):
        self.sos = sos
        self.zs = None if sos is None else np.zeros((sos.shape[0], 2))

    def __call__(self, x):
        if self.sos is None:
            return x
        y, self.zs = sosfilt(self.sos, x, zi=self.zs)
        return y


class StreamingMoE:
    def __init__(self, min_conf=0.90, decide_every_s=0.5, hysteresis=2,
                 buzz_every_s=4.0, buzz_window_s=8.0, dry_max=None, background=False):
        """background=True runs the (~0.2 s) buzz-frequency estimate in a
        worker thread so the 10 ms audio callback never blocks (live use).
        background=False runs it inline, which keeps offline evaluation
        deterministic."""
        self.background = background
        self._buzz_thread, self._buzz_ready = None, None
        from cleaning.cleaner import _load_manager, MODEL_PATH, STATS_PATH
        import torch
        self.dev = torch.device("cpu")
        self.model, self.mean, self.std, _ = _load_manager(MODEL_PATH, STATS_PATH, self.dev)
        self.min_conf, self.hyst = min_conf, hysteresis
        self.decide_every = int(decide_every_s * SR / FRAME)
        self.buzz_every = int(buzz_every_s * SR / FRAME)
        self.raw = deque(maxlen=int(buzz_window_s * SR / FRAME))   # trailing raw frames

        # route -> (filter key, uses RNNoise, dry cap); mirrors cleaning.experts
        self.routes = {0: ("none", False, 0.0), 1: ("hpf45", True, 0.1), 2: ("emf", True, 0.1),
                       3: ("hpf50", True, 0.0), 4: ("none", True, 0.1), FALLBACK: ("none", True, 0.1)}
        if dry_max is not None:
            self.routes = {k: (f, r, dry_max if r else 0.0) for k, (f, r, _) in self.routes.items()}
        self.delay_line, self.fir45, self.fir50 = _Delay(), _FIR(45.0), _FIR(50.0)
        self.notches = _Notches()        # EMF notches, applied to the shared 50 Hz FIR output
        self.pending_emf = None          # new _Notches, crossfaded in over one frame

        # warm-up: the first librosa/torch call costs ~0.2 s (lazy init), which
        # would otherwise land inside the audio callback at the first decision
        from cleaning.cleaner import _classify_chunk
        _classify_chunk(np.zeros(SR, dtype=np.float32), self.model, self.mean, self.std, self.dev)
        estimate_buzz(np.random.default_rng(0).standard_normal(SR * 2) * 1e-3)

        self.state = _rn.rnnoise_create(None)
        self.route, self.prev_route = FALLBACK, FALLBACK
        self.candidate, self.cand_count = None, 0
        self.n = 0
        self.delay = np.zeros(RNNOISE_DELAY, dtype=np.float32)   # aligns bypass path with RNNoise
        self.w_rn, self.beta = 1.0, 0.0
        self.e_s, self.e_n = 1e-6, 1e-6
        self.route_log = []

    def __del__(self):
        try:
            _rn.rnnoise_destroy(self.state)
        except Exception:
            pass

    # ── manager ────────────────────────────────────────────────────────────
    def _decide(self):
        from cleaning.cleaner import _classify_chunk
        if len(self.raw) < SR // FRAME:
            return
        x = np.concatenate(list(self.raw)[-(SR // FRAME):]).astype(np.float32)
        p = _classify_chunk(x, self.model, self.mean, self.std, self.dev)
        c = int(p.argmax()) if p.max() >= self.min_conf else FALLBACK
        if c == self.route:
            self.candidate, self.cand_count = None, 0
            return
        if c == self.candidate:
            self.cand_count += 1
        else:
            self.candidate, self.cand_count = c, 1
        if self.cand_count >= self.hyst:
            self.prev_route, self.route = self.route, c
            self.candidate, self.cand_count = None, 0

    @staticmethod
    def _build_emf_filter(x):
        _, harm = estimate_buzz(x)
        new = _Notches(_notch_sos(harm, 100.0) if harm else None)
        # warm the notches on the 50 Hz-filtered recent audio so they start settled
        new(lfilter(firwin(FIR_TAPS, 50.0, fs=SR, pass_zero=False), 1.0, x[-SR // 2:]))
        return new

    def _update_buzz(self):
        x = np.concatenate(list(self.raw))
        if not self.background:
            self.pending_emf = self._build_emf_filter(x)
            return
        if self._buzz_thread is not None and self._buzz_thread.is_alive():
            return
        import threading

        def work():
            self._buzz_ready = self._build_emf_filter(x)
        self._buzz_thread = threading.Thread(target=work, daemon=True)
        self._buzz_thread.start()

    # ── per-frame processing ───────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> np.ndarray:
        """frame: 480 float samples in [-1, 1]. Returns 480 output samples,
        delayed by OUTPUT_DELAY relative to the input."""
        frame = np.asarray(frame, dtype=np.float64)
        assert frame.shape == (FRAME,)
        self.raw.append(frame)
        self.n += 1
        if self.n % self.decide_every == 0:
            self._decide()
        # buzz estimate: every 2 s while the 8 s buffer fills (first at 2 s),
        # then every buzz_every frames
        warm = len(self.raw) < self.raw.maxlen
        if (warm and self.n >= 200 and self.n % 200 == 0) or (not warm and self.n % self.buzz_every == 0):
            self._update_buzz()

        if self._buzz_ready is not None:            # result from the worker thread
            self.pending_emf, self._buzz_ready = self._buzz_ready, None
        h50 = self.fir50(frame)
        pre = {"none": self.delay_line(frame), "hpf45": self.fir45(frame), "hpf50": h50,
               "emf": self.notches(h50)}
        if self.pending_emf is not None:            # crossfade old -> new EMF notches
            pre["emf"] = (1 - _RAMP) * pre["emf"] + _RAMP * self.pending_emf(h50)
            self.notches, self.pending_emf = self.pending_emf, None

        fkey, use_rn, cap = self.routes[self.route]
        pkey = self.routes[self.prev_route][0]
        x_in = pre[fkey]
        if pkey != fkey:                             # crossfade pre-filter outputs on switch
            x_in = (1 - _RAMP) * pre[pkey] + _RAMP * pre[fkey]
            self.prev_route = self.route

        buf = (np.clip(x_in, -1, 1) * 32767.0).astype(np.float32)
        vad = _rn.rnnoise_process_frame(self.state, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        den = buf.astype(np.float64) / 32767.0

        # bypass path delayed to match RNNoise
        self.delay = np.concatenate([self.delay, x_in])
        dry_aligned, self.delay = self.delay[:FRAME], self.delay[FRAME:]

        # running SNR estimate (energy kept vs removed, ~3 s time constant)
        a = 1.0 / 300.0
        self.e_s = (1 - a) * self.e_s + a * float(np.sum(den ** 2))
        self.e_n = (1 - a) * self.e_n + a * float(np.sum((dry_aligned - den) ** 2))
        snr_est = 10 * np.log10((self.e_s + 1e-9) / (self.e_n + 1e-9))
        beta_t = float(dry_share(snr_est)) * (cap / 0.1)

        # smooth per-frame weights (one-pole, ~20 ms) to avoid steps: ten 48-sample
        # steps of y += k (target - y), written in closed form,
        # y_i = target + (y_0 - target) (1 - k)^i, i = 1..10
        w_t = 1.0 if use_rn else 0.0
        w_rn = w_t + (self.w_rn - w_t) * _DECAY
        beta = beta_t + (self.beta - beta_t) * _DECAY
        self.w_rn, self.beta = float(w_rn[-1]), float(beta[-1])
        w = np.repeat(w_rn * (1 - beta), 48)
        out = w * den + (1 - w) * dry_aligned
        self.route_log.append(self.route)
        return out.astype(np.float32)


def denoise_stream(audio: np.ndarray, **kw):
    """Run StreamingMoE over a whole signal, frame by frame, and return the
    output re-aligned to the input (for evaluation) plus the per-frame routes."""
    n = len(audio)
    total = n + OUTPUT_DELAY
    total += (-total) % FRAME
    x = np.pad(audio.astype(np.float32), (0, total - n))
    m = StreamingMoE(**kw)
    out = np.concatenate([m.process(x[i:i + FRAME]) for i in range(0, total, FRAME)])
    return out[OUTPUT_DELAY:OUTPUT_DELAY + n], np.array(m.route_log)
