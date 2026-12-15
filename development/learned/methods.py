"""
methods.py
----------
Benchmark methods for the learned experts. Load with
  python learned/run_benchmark.py --split test --tag test_learned

learned_gen_small / learned_gen_large   one generalist for every input
learned_spec_<k>                        specialist k on every input (for the 4x4 matrix)
learned_moe_oracle                      ground-truth chunk labels pick the specialist
learned_moe_manager                     Manager CNN picks the specialist; a low-confidence
                                        chunk (route() -> -1) goes to gen_small
learned_f{10,25,50}_gen_small           data-scaling runs (v2 data, fraction of external sources)
learned2_*                              the same six models trained on the v2
                                        multi-source data (checkpoints_v2/)
In both MoE variants a clean_speech chunk passes through untouched, as in the DSP MoE.
Experts run over the whole signal (GRU state never resets); the output switches
between them per 1 s chunk with a 10 ms raised-cosine crossfade.
"""

from __future__ import annotations

import os

import numpy as np

from cleaning.cleaner import CHUNK_SAMPLES, route
from benchmark import register  # eval/ is on sys.path (see run_benchmark.py)

_HERE = os.path.dirname(os.path.abspath(__file__))
_CKPT = {"learned": os.path.join(_HERE, "checkpoints"), "learned2": os.path.join(_HERE, "checkpoints_v2"),
         # data-scaling runs: v2 data with only f % of the external training sources
         **{f"learned_f{f}": os.path.join(_HERE, f"checkpoints_v2_f{f}") for f in (10, 25, 50)}}
_CACHE = {}
_XFADE = 480


def _den(name, v="learned"):
    if (v, name) not in _CACHE:
        import torch
        torch.set_num_threads(1)
        from learned.bandgain import Denoiser
        _CACHE[v, name] = Denoiser(os.path.join(_CKPT[v], f"{name}.pt"))
    return _CACHE[v, name]


def _switch(x, labels, sources):
    """Per-chunk selection between candidate outputs with short crossfades.
    sources: {label: output array}; labels: one per 1 s chunk."""
    n = len(x)
    lab = np.repeat(np.asarray(labels), CHUNK_SAMPLES)[:n]
    if len(lab) < n:
        lab = np.pad(lab, (0, n - len(lab)), mode="edge")
    win = np.hanning(_XFADE + 2)[1:-1]
    win /= win.sum()
    norm = np.convolve(np.ones(n), win, mode="same")   # < 1 within 5 ms of the ends
    out = np.zeros(n)
    for k, y in sources.items():
        m = (lab == k).astype(float)
        if m.any():
            out += np.convolve(m, win, mode="same") / norm * y
    return out.astype(np.float32)


def _moe(x, labels, v="learned"):
    labels = np.asarray(labels)
    srcs = {0: x}
    for k in (1, 2, 3, 4):
        if np.any(labels == k):
            srcs[k] = _den(f"spec_{k}", v)(x)
    if np.any(labels == -1):
        srcs[-1] = _den("gen_small", v)(x)
    return _switch(x, labels, srcs)


for _v in ("learned", "learned2"):
    register(f"{_v}_gen_small", lambda x, item, ctx, v=_v: _den("gen_small", v)(x))
    register(f"{_v}_gen_large", lambda x, item, ctx, v=_v: _den("gen_large", v)(x))
    for _k in (1, 2, 3, 4):
        register(f"{_v}_spec_{_k}", lambda x, item, ctx, k=_k, v=_v: _den(f"spec_{k}", v)(x))
    register(f"{_v}_moe_oracle", lambda x, item, ctx, v=_v: _moe(x, item.labels, v))
    register(f"{_v}_moe_manager", lambda x, item, ctx, v=_v: _moe(x, route(ctx["mgr_probs"]), v))
for _f in (10, 25, 50):
    register(f"learned_f{_f}_gen_small", lambda x, item, ctx, v=f"learned_f{_f}": _den("gen_small", v)(x))
