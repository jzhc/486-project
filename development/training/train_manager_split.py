"""
train_manager_split.py
----------------------
Leak-free retraining of the Manager CNN (replaces training_manager.py's
random per-chunk split, which put 1 s chunks of the SAME recording in both
train and test and gave a meaningless 100%).

Data are generated on the fly from the raw recordings, split by TIME REGION
so train, validation and test never share audio:

                     noise recording          audiobook speech (s)
    train            0-70 % of each file      0-2900, 12100-17900
    validation       70-80 %                  6000-9000
    test (eval/)     80-100 %                 9000-12000   (eval/data.py)
    (eval/ "val" split, used only for expert tuning: speech 3000-6000)

Augmentation (removes the level/SNR shortcut of the Week-4 data, where every
class had one fixed SNR and one speech level):
  * a fresh random 1 s speech excerpt and noise excerpt per chunk
  * SNR ~ U(-5, 20) dB per chunk; speech level ~ U(-35, -15) dBFS RMS
  * clean class: speech only, same level range

Architecture, MFCC settings (40 x 94, hop 512) and the scalar z-score are
unchanged, so cleaning/cleaner.py loads the new checkpoint as-is.

v2 (--data v2, 2026-12-07): same model, chunk counts and schedule, but chunks
come from learned/data_v2.py: speech 50 % audiobook / 50 % VCTK (22 train
speakers), each noise class 50 % original recording / 50 % other source
(DEMAND bus, ESC-50 typing, synthetic buzz / fan), plus reverb / mic-EQ /
noise-speed augmentation; clean-class chunks get the same reverb and EQ.
Writes training/manager_model_v2.pth + mfcc_stats_v2.npz and
results/manager_split_v2/ (the v1 checkpoint is left untouched), and also
scores the cross-source test set (unseen speakers and noise sources).
Select it at inference/benchmark time with MOE_MANAGER=v2.

Usage:
    python training/train_manager_split.py --data-root /path/to/486-project [--data v2]
Outputs:
    training/manager_model.pth, training/mfcc_stats.npz  (new manager)
    results/manager_split/{config.json, history.csv, test_confusion.csv,
                           test_acc_by_snr.csv, summary.json}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)
from paths import DATA_ROOT  # noqa: E402

SR = 48000
N_MFCC, HOP, T = 40, 512, 94
CLASSES = ["clean_speech", "plane_ambiance", "emf_static", "keyboard_clicks", "fan_hum"]
NOISE = {
    1: "sample data/plane_ambiance_48k.wav",
    2: "training/emf_static/emf_raw_48k.wav",
    3: "training/keyboard_clicks/keyboard_raw_48k.wav",
    4: "sample data/fan_48k.wav",
}
SPEECH = "sample data/audiobook_48k.wav"
NOISE_REGION = {"train": (0.0, 0.7), "val": (0.7, 0.8)}
SPEECH_REGIONS = {"train": [(0.0, 2900.0), (12100.0, 17900.0)], "val": [(6000.0, 9000.0)]}
SNR_RANGE = (-5.0, 20.0)
LEVEL_DBFS = (-35.0, -15.0)


def _read(path, start_s):
    x, sr = sf.read(path, start=int(start_s * SR), stop=int(start_s * SR) + SR, dtype="float32")
    assert sr == SR
    return x.mean(axis=1) if x.ndim > 1 else x


def _rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9


def mfcc(chunk):
    """Same features the deployed manager computes at inference."""
    from cleaning.cleaner import mfcc_features
    return mfcc_features(chunk)


def _make_chunk_v2(root, split, cls, rng):
    from learned.data_v2 import augment, other_noise, real_noise, speech
    s = speech(root, split, 1.0, rng)
    src = real_noise if rng.random() < 0.5 else other_noise
    nfn = (lambda d: np.zeros(int(d * SR) + 1, np.float32)) if cls == 0 else \
        (lambda d: src(root, cls, split, d, rng))
    s, n = augment(s, nfn, 1.0, rng)
    s = s * (10 ** (rng.uniform(*LEVEL_DBFS) / 20) / _rms(s))
    snr = float("nan")
    if cls == 0:
        x = s
    else:
        snr = rng.uniform(*SNR_RANGE)
        x = s + n * (_rms(s) / (_rms(n) * 10 ** (snr / 20)))
    x = x / max(1.0, float(np.max(np.abs(x))) / 0.99)
    return mfcc(x.astype(np.float32)), cls, snr


def _make_chunk(args):
    root, split, cls, seed, data = args
    rng = np.random.default_rng(seed)
    if data == "v2":
        return _make_chunk_v2(root, split, cls, rng)
    regions = SPEECH_REGIONS[split]
    lens = np.array([b - a - 1 for a, b in regions])
    a, b = regions[rng.choice(len(regions), p=lens / lens.sum())]
    s = _read(os.path.join(root, SPEECH), rng.uniform(a, b - 1))
    s = s * (10 ** (rng.uniform(*LEVEL_DBFS) / 20) / _rms(s))
    snr = float("nan")
    if cls == 0:
        x = s
    else:
        path = os.path.join(root, NOISE[cls])
        dur = sf.info(path).duration
        lo, hi = NOISE_REGION[split]
        n = _read(path, rng.uniform(lo * dur, hi * dur - 1))
        snr = rng.uniform(*SNR_RANGE)
        x = s + n * (_rms(s) / (_rms(n) * 10 ** (snr / 20)))
    x = x / max(1.0, float(np.max(np.abs(x))) / 0.99)
    return mfcc(x.astype(np.float32)), cls, snr


def build(root, split, per_class, seed, workers, data="v1"):
    jobs = [(root, split, c, seed * 1_000_003 + c * 100_003 + i, data)
            for c in range(5) for i in range(per_class)]
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_make_chunk, jobs, chunksize=64))
    X = np.stack([o[0] for o in out])
    y = np.array([o[1] for o in out])
    snr = np.array([o[2] for o in out])
    return X, y, snr


def _test_chunks(args):
    """1 s chunks of eval/data.py test items, with ground-truth labels."""
    item = args
    rows = []
    for i, lab in enumerate(item.labels):
        ch = item.noisy[i * SR:(i + 1) * SR]
        if len(ch) == SR:
            rows.append((mfcc(ch), int(lab), item.snr_db, item.name))
    return rows


def main():
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from cleaning.cleaner import ManagerCNN
    from data import build_set

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--per-class-train", type=int, default=3000)
    ap.add_argument("--per-class-val", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    ap.add_argument("--data", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    sfx = "_v2" if a.data == "v2" else ""

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out_dir = os.path.join(_ROOT, "results", "manager_split" + sfx)
    os.makedirs(out_dir, exist_ok=True)
    cfg = {**vars(a), "noise_region": NOISE_REGION, "speech_regions": SPEECH_REGIONS,
           "snr_range": SNR_RANGE, "level_dbfs": LEVEL_DBFS, "classes": CLASSES}
    cfg.pop("data_root")
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    print("Generating train/val chunks...", flush=True)
    Xtr, ytr, _ = build(a.data_root, "train", a.per_class_train, a.seed, a.workers, a.data)
    Xva, yva, snr_va = build(a.data_root, "val", a.per_class_val, a.seed + 1, a.workers, a.data)
    mean, std = float(Xtr.mean()), float(Xtr.std()) + 1e-9      # fit on TRAIN only
    norm = lambda X: torch.tensor((X - mean) / std, dtype=torch.float32)[:, None]

    tr = DataLoader(TensorDataset(norm(Xtr), torch.tensor(ytr)), batch_size=64, shuffle=True,
                    generator=torch.Generator().manual_seed(a.seed))
    va_x, va_y = norm(Xva), torch.tensor(yva)

    model = ManagerCNN(num_classes=5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    crit = nn.CrossEntropyLoss()
    best, best_state, hist = float("inf"), None, []
    for ep in range(1, a.epochs + 1):
        model.train()
        tl = 0.0
        for xb, yb in tr:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb)
        model.eval()
        with torch.no_grad():
            lv = model(va_x)
            vl = crit(lv, va_y).item()
            vacc = (lv.argmax(1) == va_y).float().mean().item()
        sched.step(vl)
        hist.append({"epoch": ep, "train_loss": tl / len(ytr), "val_loss": vl, "val_acc": vacc})
        print(f"epoch {ep:2d}  train {tl / len(ytr):.4f}  val {vl:.4f}  val_acc {vacc:.4f}", flush=True)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    model.load_state_dict(best_state)
    model.eval()

    torch.save(best_state, os.path.join(_ROOT, "training", f"manager_model{sfx}.pth"))
    np.savez(os.path.join(_ROOT, "training", f"mfcc_stats{sfx}.npz"), mean=mean, std=std)

    # validation accuracy by SNR (noise classes only)
    with torch.no_grad():
        pv = model(va_x).argmax(1).numpy()
        conf_va = torch.softmax(model(va_x), 1).max(1).values.numpy()
    np.save(os.path.join(out_dir, "val_conf.npy"), np.stack([pv, yva, conf_va, snr_va]))

    # held-out TEST: chunks of the eval/ test items (noise 80-100 %, speech 9000-12000 s)
    print("Scoring on eval/ test split...", flush=True)
    items = build_set(a.data_root, "test", 0)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rr in ex.map(_test_chunks, items) for r in rr]
    Xte = np.stack([r[0] for r in rows])
    yte = np.array([r[1] for r in rows])
    with torch.no_grad():
        pte = model(norm(Xte)).argmax(1).numpy()
    te = pd.DataFrame({"y": yte, "pred": pte, "snr_db": [r[2] for r in rows],
                       "item": [r[3] for r in rows]})
    te.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
    cm = pd.crosstab(te.y.map(dict(enumerate(CLASSES))), te.pred.map(dict(enumerate(CLASSES))),
                     rownames=["true"], colnames=["pred"]).reindex(index=CLASSES, columns=CLASSES,
                                                                   fill_value=0)
    cm.to_csv(os.path.join(out_dir, "test_confusion.csv"))
    single = te[~te.item.str.startswith("switching")]
    by_snr = single.assign(ok=single.y == single.pred).pivot_table(
        index="y", columns="snr_db", values="ok", aggfunc="mean", dropna=False)
    by_snr.index = [CLASSES[i] for i in by_snr.index]
    by_snr.to_csv(os.path.join(out_dir, "test_acc_by_snr.csv"))
    summary = {"val_acc": float((pv == yva).mean()), "test_acc": float((pte == yte).mean()),
               "test_acc_per_class": {CLASSES[c]: float((pte[yte == c] == c).mean()) for c in range(5)},
               "n_test_chunks": int(len(yte)), "mfcc_mean": mean, "mfcc_std": std}
    if a.data == "v2":   # cross-source test: unseen speakers and noise sources
        from learned.data_v2 import build_xsource_set
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for rr in ex.map(_test_chunks, build_xsource_set(a.data_root)) for r in rr]
        Xx, yx = np.stack([r[0] for r in rows]), np.array([r[1] for r in rows])
        with torch.no_grad():
            px = model(norm(Xx)).argmax(1).numpy()
        cmx = np.zeros((5, 5), int)
        np.add.at(cmx, (yx, px), 1)
        np.savetxt(os.path.join(out_dir, "xsource_confusion.csv"), cmx, fmt="%d", delimiter=",",
                   header="rows=true, cols=pred: " + ",".join(CLASSES))
        summary["xsource_acc"] = float((px == yx).mean())
        summary["xsource_acc_per_class"] = {CLASSES[c]: float((px[yx == c] == c).mean()) for c in range(5)}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2))
    print(cm.to_string())
    print(by_snr.round(3).to_string())


if __name__ == "__main__":
    main()
