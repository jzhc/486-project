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
    between two already-settled outputs (no filter start-up click).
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

from cleaning.experts import _notch_sos, estimate_buzz  # noqa: E402

SR = 48000
FRAME = 480
RNNOISE_DELAY = 960
FIR_TAPS = 1023
FIR_DELAY = (FIR_TAPS - 1) // 2          # 511 samples = 10.6 ms
OUTPUT_DELAY = RNNOISE_DELAY + FIR_DELAY
FALLBACK = -1


class _Filter:
    """Causal filter with carried state: linear-phase FIR high-pass (or a pure
    FIR_DELAY delay when hpf_hz is None), optionally followed by IIR notches."""

    def __init__(self, hpf_hz=None, notch_sos=None):
        if hpf_hz:
            self.b = firwin(FIR_TAPS, hpf_hz, fs=SR, pass_zero=False)
        else:
            self.b = np.zeros(FIR_TAPS)
            self.b[FIR_DELAY] = 1.0
        self.zf = np.zeros(FIR_TAPS - 1)
        self.sos = notch_sos
        self.zs = None if notch_sos is None else np.zeros((notch_sos.shape[0], 2))

    def __call__(self, x):
        y, self.zf = lfilter(self.b, 1.0, x, zi=self.zf)
        if self.sos is not None:
            y, self.zs = sosfilt(self.sos, y, zi=self.zs)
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
        self.filters = {"none": _Filter(None), "hpf45": _Filter(45.0),
                        "hpf50": _Filter(50.0), "emf": _Filter(50.0)}
        self.pending_emf = None          # (new filter, previous filter) for a 1-frame crossfade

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
        self.prev_pre = {k: np.zeros(FRAME) for k in self.filters}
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
        new = _Filter(50.0, _notch_sos(harm, 100.0) if harm else None)
        new(x[-SR // 2:])          # warm the new filter so it starts settled
        return new

    def _update_buzz(self):
        x = np.concatenate(list(self.raw))
        if not self.background:
            self.pending_emf = (self._build_emf_filter(x), self.filters["emf"])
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
            self.pending_emf, self._buzz_ready = (self._buzz_ready, self.filters["emf"]), None
        pre = {k: f(frame) for k, f in self.filters.items()}
        if self.pending_emf is not None:            # crossfade old -> new EMF filter
            new, _ = self.pending_emf
            ramp = np.linspace(0, 1, FRAME)
            pre["emf"] = (1 - ramp) * pre["emf"] + ramp * new(frame)
            self.filters["emf"] = new
            self.pending_emf = None

        fkey, use_rn, cap = self.routes[self.route]
        pkey = self.routes[self.prev_route][0]
        x_in = pre[fkey]
        if pkey != fkey:                             # crossfade pre-filter outputs on switch
            ramp = np.linspace(0, 1, FRAME)
            x_in = (1 - ramp) * pre[pkey] + ramp * pre[fkey]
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
        from cleaning.cleaner import dry_share
        beta_t = float(dry_share(snr_est)) * (cap / 0.1)

        # smooth per-frame weights (one-pole, ~20 ms) to avoid steps
        w_t = 1.0 if use_rn else 0.0
        out = np.empty(FRAME)
        k = 0.05
        for i0 in range(0, FRAME, 48):
            self.w_rn += k * (w_t - self.w_rn)
            self.beta += k * (beta_t - self.beta)
            w = self.w_rn * (1 - self.beta)
            out[i0:i0 + 48] = w * den[i0:i0 + 48] + (1 - w) * dry_aligned[i0:i0 + 48]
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
