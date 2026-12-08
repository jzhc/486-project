"""
benchmark.py
------------
Scores denoising methods on reproducible held-out mixtures (eval/data.py) with
SI-SDR, PESQ-WB and STOI, and saves per-item scores + the run config under
results/benchmark/<tag>/.

Usage (from repo root, with the project venv):
    python eval/benchmark.py --split val --tag val_baseline \
        --methods noisy rnnoise legacy_oracle legacy_manager

    # audio lives outside git; point at the checkout that has the WAVs:
    python eval/benchmark.py --data-root /path/to/486-project ...

Methods are looked up in METHODS below. Each takes (noisy, item, ctx) and
returns a 48 kHz float32 array. "oracle" variants route with ground-truth
labels; "manager" variants route with the Manager CNN.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# raw audio (WAVs, gitignored) lives under the repo root, one level above development/
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", os.path.dirname(_ROOT))
for p in (_ROOT, _HERE, os.path.join(_ROOT, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import build_set, build_ood_set, SR  # noqa: E402
from metrics import score       # noqa: E402

FRAME = 480
CHUNK = SR


# ── shared helpers ──────────────────────────────────────────────────────────
_manager_cache = {}


def _manager():
    if "m" not in _manager_cache:
        import torch
        from cleaning.cleaner import _load_manager, MODEL_PATH, STATS_PATH
        dev = torch.device("cpu")
        model, mean, std, _ = _load_manager(MODEL_PATH, STATS_PATH, dev)
        _manager_cache["m"] = (model, mean, std, dev)
    return _manager_cache["m"]


def manager_probs(noisy: np.ndarray) -> np.ndarray:
    from cleaning.cleaner import _classify_chunk
    model, mean, std, dev = _manager()
    n = int(np.ceil(len(noisy) / CHUNK))
    return np.stack([_classify_chunk(noisy[i * CHUNK:(i + 1) * CHUNK], model, mean, std, dev)
                     for i in range(n)])


# ── methods ─────────────────────────────────────────────────────────────────
def m_noisy(x, item, ctx):
    return x


def m_rnnoise(x, item, ctx):
    from cleaning.cleaner import denoise_control
    return denoise_control(x)


def m_rnnoise_dry(x, item, ctx):
    from cleaning.cleaner import denoise_control_dry
    return denoise_control_dry(x)


def m_moe_manager_nodry(x, item, ctx):
    """Current MoE without the dry mix (previous version, for comparison)."""
    from cleaning.cleaner import route
    return _moe(x, route(ctx["mgr_probs"]), dry=None)


def m_moe_stream(x, item, ctx):
    """Causal streaming MoE (cleaning/streaming.py), output re-aligned."""
    from cleaning.streaming import denoise_stream
    return denoise_stream(x)[0]


def _legacy(x, labels):
    """Week-4 pipeline, reproduced exactly: independent 1 s chunks, one RNNoise
    instance per expert, no delay compensation, no crossfade."""
    import legacy_experts
    router = legacy_experts.build_expert_router()
    rem = len(x) % FRAME
    xp = np.pad(x, (0, FRAME - rem)) if rem else x
    out = []
    for i in range(int(np.ceil(len(xp) / CHUNK))):
        ch = xp[i * CHUNK:(i + 1) * CHUNK]
        out.append(router.denoise_chunk(ch, int(labels[min(i, len(labels) - 1)]))[: len(ch)])
    return np.concatenate(out)[: len(x)]


def m_legacy_oracle(x, item, ctx):
    return _legacy(x, item.labels)


def m_legacy_manager(x, item, ctx):
    return _legacy(x, ctx["mgr_labels"])


def _moe(x, labels, **kw):
    from cleaning.cleaner import denoise_moe
    return denoise_moe(x, labels=labels, **kw)[0]


def m_moe_oracle(x, item, ctx):
    return _moe(x, item.labels)


def m_moe_manager(x, item, ctx):
    """Manager routing, argmax only (no confidence fallback)."""
    return _moe(x, ctx["mgr_labels"])


def m_moe_manager_fb(x, item, ctx):
    """Manager routing with confidence fallback to plain RNNoise (default CLI)."""
    from cleaning.cleaner import route
    return _moe(x, route(ctx["mgr_probs"]))


def m_blind_emf(x, item, ctx):
    """Ablation: the strongest DSP expert (EMF comb + RNNoise) applied to every
    chunk with no manager. If MoE beats this, routing - not just extra DSP -
    is contributing."""
    return _moe(x, np.full(int(np.ceil(len(x) / CHUNK)), 2))


def _specgate(x, stationary, prop_decrease=1.0):
    """Classical baseline: spectral gating (noisereduce, Sainburg et al.), used
    on its own. Zero-phase STFT processing, so no lag."""
    import noisereduce as nr
    return nr.reduce_noise(y=x, sr=48000, stationary=stationary,
                           prop_decrease=prop_decrease).astype(np.float32)


def m_specgate(x, item, ctx):
    """Spectral gating with the setting chosen on validation
    (eval/sweep_specgate.py -> results/benchmark/specgate_sweep/selection.json)."""
    sel = json.load(open(os.path.join(_ROOT, "results", "benchmark", "specgate_sweep", "selection.json")))
    return _specgate(x, sel["stationary"], sel["prop_decrease"])


def m_specgate_default(x, item, ctx):
    return _specgate(x, stationary=False)


def m_moe_alt_fb(x, item, ctx):
    """MoE routed by the selected alternative classifier
    (training/manager_alt.joblib, from training/compare_classifiers.py) with its
    own confidence-fallback threshold."""
    from cleaning.cleaner import route
    p, thr = alt_manager_probs(x)
    return _moe(x, route(p, min_conf=thr))


_alt_cache = {}


def alt_manager_probs(noisy):
    import joblib
    from compare_classifiers import summary_features
    from train_manager_split import mfcc
    if "m" not in _alt_cache:
        _alt_cache["m"] = joblib.load(os.path.join(_ROOT, "training", "manager_alt.joblib"))
    d = _alt_cache["m"]
    n = int(np.ceil(len(noisy) / CHUNK))
    chunks = [np.pad(noisy[i * CHUNK:(i + 1) * CHUNK], (0, max(0, CHUNK - len(noisy[i * CHUNK:(i + 1) * CHUNK]))))
              for i in range(n)]
    F = summary_features(np.stack([mfcc(c.astype(np.float32)) for c in chunks]))
    return d["model"].predict_proba(F), d["threshold"]


METHODS = {
    "specgate": m_specgate,
    "specgate_default": m_specgate_default,
    "moe_alt_fb": m_moe_alt_fb,
    "blind_emf": m_blind_emf,
    "noisy": m_noisy,
    "rnnoise": m_rnnoise,
    "rnnoise_dry": m_rnnoise_dry,
    "moe_manager_nodry": m_moe_manager_nodry,
    "moe_stream": m_moe_stream,
    "legacy_oracle": m_legacy_oracle,
    "legacy_manager": m_legacy_manager,
    "moe_oracle": m_moe_oracle,
    "moe_manager": m_moe_manager,
    "moe_manager_fb": m_moe_manager_fb,
}


def register(name, fn):
    METHODS[name] = fn


# ── runner ──────────────────────────────────────────────────────────────────
def _run_item(args):
    item, methods, extra_module = args
    if extra_module:
        __import__(extra_module)  # lets sweep scripts register extra methods
    ctx = {}
    if any("manager" in m for m in methods):
        ctx["mgr_probs"] = manager_probs(item.noisy)
        ctx["mgr_labels"] = ctx["mgr_probs"].argmax(axis=1)
    rows = []
    for m in methods:
        t0 = time.perf_counter()
        y = METHODS[m](item.noisy, item, ctx)
        dt = time.perf_counter() - t0
        assert len(y) == len(item.clean), (m, len(y), len(item.clean))
        s = score(item.clean, y)
        row = {"item": item.name, "cls": item.cls, "snr_db": item.snr_db, "method": m,
               "rtf": dt / (len(y) / SR), **s}
        if "mgr_labels" in ctx:
            row["mgr_acc"] = float(np.mean(ctx["mgr_labels"][: len(item.labels)] == item.labels))
        rows.append(row)
    return rows


def run(methods, split="val", seed=0, data_root=None, tag=None, workers=None,
        extra_module=None, ood=False, **set_kw):
    import pandas as pd
    data_root = data_root or DATA_ROOT
    items = build_set(data_root, split=split, seed=seed, **set_kw)
    if ood:
        items = build_ood_set(data_root, split=split)
    print(f"{len(items)} items, methods={methods}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 1)) as ex:
        for r in ex.map(_run_item, [(it, methods, extra_module) for it in items]):
            rows.extend(r)
    df = pd.DataFrame(rows)
    if tag:
        out = os.path.join(_ROOT, "results", "benchmark", tag)
        os.makedirs(out, exist_ok=True)
        df.to_csv(os.path.join(out, "scores.csv"), index=False)
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump({"methods": methods, "split": split, "seed": seed,
                       "set_kw": set_kw, "extra_module": extra_module, "ood": ood}, f, indent=2)
        print(f"saved {out}")
    return df


def summarize(df):
    import pandas as pd
    pd.set_option("display.width", 200)
    names = {-3: "ood_pink", -2: "ood_babble", -1: "switching", 0: "clean_only", 1: "plane", 2: "emf", 3: "keyboard", 4: "fan"}
    df = df.copy()
    df["class"] = df["cls"].map(names)
    print("\nMean over SNRs (per class):")
    print(df.pivot_table(index="class", columns="method", values=["si_sdr", "pesq_wb", "stoi"],
                         aggfunc="mean").round(3).to_string())
    print("\nMean lag (samples) per method:", df.groupby("method")["lag"].mean().round(1).to_dict())
    if "mgr_acc" in df:
        print("Manager chunk accuracy:", df.groupby("class")["mgr_acc"].mean().round(3).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["noisy", "rnnoise", "moe_oracle", "moe_manager"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--extra-module", default=None)
    ap.add_argument("--ood", action="store_true", help="use the out-of-distribution noise set")
    a = ap.parse_args()
    summarize(run(a.methods, a.split, a.seed, a.data_root, a.tag, a.workers, a.extra_module,
                  ood=a.ood))
