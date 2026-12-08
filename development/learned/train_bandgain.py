"""
train_bandgain.py
-----------------
Trains the learned experts for the specialist-vs-generalist experiment.

Data (leak-free, same time regions as the manager, train_manager_split.py):
  train: noise 0-70 % of each recording, speech 0-2900 s and 12100-17900 s
  val:   noise 70-80 %,                  speech 6000-9000 s
  2 s sequences, SNR ~ U(-5, 20) dB, speech level ~ U(-35, -15) dBFS.
  N_TRAIN sequences per noise class, N_VAL per class; seeded.

Models (all trained with identical settings: Adam 1e-3, batch 32, STEPS
gradient updates -- a specialist cycles its smaller set more often -- and the
checkpoint with the best validation loss is kept):
  spec_<k>   H=64 (~29k params), trained only on noise class k (N_TRAIN seqs)
  gen_small  H=64 (~29k params), trained on all 4 classes (4 x N_TRAIN seqs)
  gen_large  H=128 (~107k params), all 4 classes. Parameter count close to the
             4 specialists combined (117k): tests "is the MoE gain just more
             parameters?"
Every model sees the same per-class data; the generalists see all of it.

Usage:
  python development/learned/train_bandgain.py --prepare          # build feature cache once
  python development/learned/train_bandgain.py --model spec_2     # train one model
  add --data v2 for the multi-source + augmented data (learned/data_v2.py);
  same models, same number of sequences and updates, only the data differ.
Writes development/learned/checkpoints[_v2]/<model>.pt and
development/results/learned[/v2]/history_<model>.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)
from paths import DATA_ROOT  # noqa: E402

SR = 48000
SEQ_S = 2.0
N_TRAIN, N_VAL = 1200, 150
STEPS = 9000          # same number of gradient updates for every model
EVAL_EVERY = 150
SEED = 7
NOISE = {1: "sample data/plane_ambiance_48k.wav", 2: "training/emf_static/emf_raw_48k.wav",
         3: "training/keyboard_clicks/keyboard_raw_48k.wav", 4: "sample data/fan_48k.wav"}
SPEECH = "sample data/audiobook_48k.wav"
NOISE_REGION = {"train": (0.0, 0.7), "val": (0.7, 0.8)}
SPEECH_REGIONS = {"train": [(0.0, 2900.0), (12100.0, 17900.0)], "val": [(6000.0, 9000.0)]}
DATA = "v1"


def _dirs():
    v2 = DATA == "v2"
    f = float(os.environ.get("MOE_V2_FRAC", "1"))
    sfx = f"_f{int(round(f * 100))}" if v2 and f < 1 else ""     # data-scaling runs (data_v2.py)
    return (os.path.join(_HERE, ("_cache_v2" if v2 else "_cache") + sfx),
            os.path.join(_HERE, ("checkpoints_v2" if v2 else "checkpoints") + sfx),
            os.path.join(_ROOT, "results", "learned", "v2" + sfx) if v2 else os.path.join(_ROOT, "results", "learned"))
MODELS = {"gen_small": (64, (1, 2, 3, 4)), "gen_large": (128, (1, 2, 3, 4)),
          **{f"spec_{k}": (64, (k,)) for k in (1, 2, 3, 4)}}


def _read(path, start_s, dur_s):
    x, sr = sf.read(path, start=int(start_s * SR), stop=int(start_s * SR) + int(dur_s * SR), dtype="float32")
    assert sr == SR
    return x.mean(axis=1) if x.ndim > 1 else x


def _rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9


def _make_seq(args):
    from learned.bandgain import features, ideal_gains, stft
    root, split, cls, seed, data = args
    rng = np.random.default_rng(seed)
    if data == "v2":
        from learned.data_v2 import make_pair
        s, n = make_pair(root, split, cls, SEQ_S, rng)
        s = s * (10 ** (rng.uniform(-35, -15) / 20) / _rms(s))
        n = n * (_rms(s) / (_rms(n) * 10 ** (rng.uniform(-5, 20) / 20)))
        x = s + n
        k = max(1.0, float(np.max(np.abs(x))) / 0.99)
        Xc, Xn = stft(s / k), stft(x / k)
        return features(Xn), ideal_gains(Xc, Xn), cls
    regs = SPEECH_REGIONS[split]
    lens = np.array([b - a - SEQ_S for a, b in regs])
    a, b = regs[rng.choice(len(regs), p=lens / lens.sum())]
    s = _read(os.path.join(root, SPEECH), rng.uniform(a, b - SEQ_S), SEQ_S)
    s = s * (10 ** (rng.uniform(-35, -15) / 20) / _rms(s))
    path = os.path.join(root, NOISE[cls])
    dur = sf.info(path).duration
    lo, hi = NOISE_REGION[split]
    n = _read(path, rng.uniform(lo * dur, hi * dur - SEQ_S), SEQ_S)
    n = n * (_rms(s) / (_rms(n) * 10 ** (rng.uniform(-5, 20) / 20)))
    x = s + n
    k = max(1.0, float(np.max(np.abs(x))) / 0.99)
    Xc, Xn = stft(s / k), stft(x / k)
    return features(Xn), ideal_gains(Xc, Xn), cls


def prepare(root):
    CACHE = _dirs()[0]
    os.makedirs(CACHE, exist_ok=True)
    for split, n in (("train", N_TRAIN), ("val", N_VAL)):
        jobs = [(root, split, c, SEED * 1_000_003 + (split == "val") * 77_777 + c * 100_003 + i, DATA)
                for c in (1, 2, 3, 4) for i in range(n)]
        with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
            out = list(ex.map(_make_seq, jobs, chunksize=16))
        F = np.stack([o[0] for o in out]); G = np.stack([o[1] for o in out]); y = np.array([o[2] for o in out])
        np.savez(os.path.join(CACHE, f"{split}.npz"), F=F, G=G, y=y)
        print(split, F.shape, flush=True)


def train(name):
    import pandas as pd
    import torch
    from learned.bandgain import make_model
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    CACHE, CKPT, RES = _dirs()
    hidden, classes = MODELS[name]
    tr, va = (np.load(os.path.join(CACHE, f"{s}.npz")) for s in ("train", "val"))
    mtr, mva = np.isin(tr["y"], classes), np.isin(va["y"], classes)
    Ftr, Gtr, Fva, Gva = tr["F"][mtr], tr["G"][mtr], va["F"][mva], va["G"][mva]
    mu, sd = Ftr.mean((0, 1)), Ftr.std((0, 1)) + 1e-6          # per-band, train only
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr, Ytr, Xva, Yva = t((Ftr - mu) / sd), t(Gtr), t((Fva - mu) / sd), t(Gva)
    model = make_model(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = lambda g, y: torch.mean((torch.sqrt(g + 1e-6) - torch.sqrt(y + 1e-6)) ** 2)
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, hist = 1e9, None, []
    step, tl, nb, t0 = 0, 0.0, 0, time.time()
    while step < STEPS:
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(perm) - 31, 32):
            model.train()
            b = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[b])[0], Ytr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1; step += 1
            if step % EVAL_EVERY == 0:
                model.eval()
                with torch.no_grad():
                    vl = loss_fn(model(Xva)[0], Yva).item()
                hist.append({"step": step, "train_loss": tl / nb, "val_loss": vl, "sec": time.time() - t0})
                print(f"{name} step {step:5d} train {tl / nb:.4f} val {vl:.4f}", flush=True)
                tl, nb = 0.0, 0
                if vl < best:
                    best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
            if step >= STEPS:
                break
    os.makedirs(CKPT, exist_ok=True); os.makedirs(RES, exist_ok=True)
    torch.save({"state": best_state, "hidden": hidden, "classes": classes, "feat_mean": mu, "feat_std": sd,
                "best_val_loss": best, "steps": STEPS, "data": DATA, "n_train_seqs": int(len(Xtr))}, os.path.join(CKPT, f"{name}.pt"))
    pd.DataFrame(hist).to_csv(os.path.join(RES, f"history_{name}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--data", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    DATA = a.data
    if a.prepare:
        prepare(a.data_root)
    if a.model:
        train(a.model)
