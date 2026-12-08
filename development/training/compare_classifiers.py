"""
compare_classifiers.py
----------------------
Compares alternative manager classifiers against the deployed CNN, on exactly
the same leak-free data (train_manager_split.build with the same seeds), so the
only thing that changes is the learning algorithm.

Models
  cnn       the deployed ManagerCNN on the full 40x94 MFCC matrix (loaded, not retrained)
  logreg    multinomial logistic regression      } on 160 summary features:
  svm_rbf   RBF-kernel SVM (Platt probabilities)  }   mean + std over time of the
  rf        random forest, 300 trees              }   40 MFCCs and of their 40
  hgb       histogram gradient boosting           }   deltas (feature engineering:
  mlp       2-layer MLP (128, 64)                 }   the CNN sees time structure,
  ensemble  soft vote of rf + hgb + mlp           }   these see only statistics)

Hyperparameters (C for logreg/SVM, depth for RF, learning rate for HGB, alpha
for MLP) are chosen on the VALIDATION chunks. Selection rule for the model
plugged into the MoE (fixed in advance): highest validation accuracy among the
non-CNN models; ties (within 0.2 %) go to the faster model.

Evaluation
  * validation and held-out TEST chunk accuracy (test = eval/data.py test items)
  * SNR stress test, -10..40 dB (same chunks/seeds as eval/manager_snr_curve.py)
  * confidence fallback: threshold = largest with <= 1 % in-distribution
    validation fallback, then the share of unseen pink/babble chunks caught
  * size and single-chunk inference time (MFCC extraction excluded: shared)

Usage: python development/training/compare_classifiers.py
Writes development/results/classifier_compare/{summary.csv, snr_curve.csv,
config.json} and training/manager_alt.joblib (the selected alternative).
"""

from __future__ import annotations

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
for p in (_ROOT, _HERE, os.path.join(_ROOT, "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(_ROOT, "results", "classifier_compare")
CACHE = os.path.join(OUT, "_cache")          # gitignored: ~300 MB of MFCCs
SEED = 42
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]


def summary_features(M: np.ndarray) -> np.ndarray:
    """(n, 40, 94) or (40, 94) MFCCs -> (n, 160): mean/std over time of the
    MFCCs and of their first difference (a cheap delta)."""
    M = np.asarray(M, dtype=np.float32)
    if M.ndim == 2:
        M = M[None]
    d = np.diff(M, axis=2)
    return np.concatenate([M.mean(2), M.std(2), d.mean(2), d.std(2)], axis=1)


def _cached(name, fn):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return tuple(z[k] for k in sorted(z.files))
    out = fn()
    np.savez(path, **{f"a{i}": v for i, v in enumerate(out)})
    return out


def _stress_set(root):
    from manager_snr_curve import SNRS, PER, _chunk
    jobs = [(root, c, snr, 7_000_000 + c * 10_000 + int(snr + 50) * 100 + i)
            for c in (1, 2, 3, 4) for snr in SNRS for i in range(PER)]
    jobs += [(root, 0, np.nan, 9_000_000 + i) for i in range(PER * 2)]
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        rows = list(ex.map(_chunk, jobs, chunksize=32))
    return (np.stack([r[0] for r in rows]), np.array([r[1] for r in rows]),
            np.array([r[2] for r in rows], dtype=float))


def _test_set(root):
    from data import build_set
    from train_manager_split import _test_chunks
    items = build_set(root, "test", 0)
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        rows = [r for rr in ex.map(_test_chunks, items) for r in rr]
    return np.stack([r[0] for r in rows]), np.array([r[1] for r in rows])


def _ood_set(root):
    """1 s chunks of unseen-noise mixtures from the VALIDATION speech region."""
    from data import build_ood_set
    from train_manager_split import mfcc
    X, kind = [], []
    for it in build_ood_set(root, split="val", seed=11):
        for i in range(len(it.labels)):
            ch = it.noisy[i * 48000:(i + 1) * 48000]
            if len(ch) == 48000:
                X.append(mfcc(ch.astype(np.float32)))
                kind.append(0 if it.name.startswith("babble") else 1)
    return np.stack(X), np.array(kind)


class CNNWrap:
    """Deployed CNN with the sklearn predict_proba interface (on raw MFCCs)."""

    def __init__(self):
        import torch
        from cleaning.cleaner import ManagerCNN
        st = np.load(os.path.join(_ROOT, "training", "mfcc_stats.npz"))
        self.mean, self.std = float(st["mean"]), float(st["std"]) + 1e-9
        self.m = ManagerCNN(5)
        self.m.load_state_dict(torch.load(os.path.join(_ROOT, "training", "manager_model.pth"),
                                          map_location="cpu"))
        self.m.eval()
        self.n_params = sum(p.numel() for p in self.m.parameters())

    def predict_proba(self, M):
        import torch
        x = torch.tensor((np.asarray(M) - self.mean) / self.std, dtype=torch.float32)[:, None]
        with torch.no_grad():
            out = []
            for i in range(0, len(x), 512):
                out.append(torch.softmax(self.m(x[i:i + 512]), 1).numpy())
        return np.concatenate(out)


def _candidates():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    sc = StandardScaler
    return {
        "logreg": [make_pipeline(sc(), LogisticRegression(C=c, max_iter=3000)) for c in (0.1, 1.0, 10.0)],
        "svm_rbf": [make_pipeline(sc(), SVC(C=c, gamma="scale", probability=True, random_state=SEED))
                    for c in (1.0, 10.0)],
        "rf": [RandomForestClassifier(300, max_depth=d, n_jobs=-1, random_state=SEED) for d in (12, None)],
        "hgb": [HistGradientBoostingClassifier(learning_rate=lr, max_iter=300, random_state=SEED)
                for lr in (0.05, 0.1)],
        "mlp": [make_pipeline(sc(), MLPClassifier((128, 64), alpha=a, max_iter=300, early_stopping=True,
                                                  random_state=SEED)) for a in (1e-4, 1e-2)],
    }


def _size(model):
    """Parameter count (linear/MLP/SVM) or node count (trees)."""
    from sklearn.pipeline import Pipeline
    m = model.steps[-1][1] if isinstance(model, Pipeline) else model
    name = type(m).__name__
    if name == "LogisticRegression":
        return int(m.coef_.size + m.intercept_.size), "params"
    if name == "MLPClassifier":
        return int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_)), "params"
    if name == "SVC":
        return int(m.support_vectors_.size + m.dual_coef_.size), "params (support vectors)"
    if name == "RandomForestClassifier":
        return int(sum(e.tree_.node_count for e in m.estimators_)), "tree nodes"
    if name == "HistGradientBoostingClassifier":
        return int(sum(len(p.nodes) for it in m._predictors for p in it)), "tree nodes"
    if name == "VotingClassifier":
        return int(sum(_size(e)[0] for e in m.estimators_)), "mixed"
    return -1, "?"


def _latency_ms(model, x1, reps=200):
    """Single-chunk latency on ONE thread (a live system classifies one chunk at
    a time; thread-pool start-up would otherwise dominate the tree models)."""
    from threadpoolctl import threadpool_limits
    for est in getattr(model, "estimators_", [model]):
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1
    fn = model.predict_proba
    with threadpool_limits(1):
        return _time(fn, x1, reps)


def _time(fn, x1, reps):
    import torch
    torch.set_num_threads(1)
    fn(x1)
    t = time.perf_counter()
    for _ in range(reps):
        fn(x1)
    return 1000 * (time.perf_counter() - t) / reps


def main():
    import argparse
    import joblib
    import pandas as pd
    from sklearn.ensemble import VotingClassifier
    from train_manager_split import build

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    np.random.seed(SEED)

    print("building / loading feature caches ...", flush=True)
    w = min(10, os.cpu_count() or 1)
    Mtr, ytr, _ = _cached("train", lambda: build(a.data_root, "train", 3000, SEED, w))
    Mva, yva, snr_va = _cached("val", lambda: build(a.data_root, "val", 500, SEED + 1, w))
    Mte, yte = _cached("test", lambda: _test_set(a.data_root))
    Mst, yst, snr_st = _cached("stress", lambda: _stress_set(a.data_root))
    Mood, kood = _cached("ood_val", lambda: _ood_set(a.data_root))
    F = {k: summary_features(v) for k, v in
         dict(tr=Mtr, va=Mva, te=Mte, st=Mst, ood=Mood).items()}
    print(f"train {len(ytr)}  val {len(yva)}  test {len(yte)}  stress {len(yst)}  ood {len(kood)}")

    models, chosen_hp = {"cnn": CNNWrap()}, {}
    for name, grid in _candidates().items():
        best = None
        for m in grid:
            t0 = time.time()
            m.fit(F["tr"], ytr)
            acc = float((m.predict(F["va"]) == yva).mean())
            print(f"  {name:8s} {m.get_params().get('steps', [[None, m]])[-1][1]!s:.70s}  "
                  f"val {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if best is None or acc > best[0]:
                best = (acc, m)
        models[name] = best[1]
        chosen_hp[name] = str(best[1])
    ens = VotingClassifier([(k, models[k]) for k in ("rf", "hgb", "mlp")], voting="soft")
    ens.estimators_ = [models[k] for k in ("rf", "hgb", "mlp")]     # already fitted
    ens.le_ = __import__("sklearn.preprocessing", fromlist=["LabelEncoder"]).LabelEncoder().fit(ytr)
    ens.classes_ = ens.le_.classes_
    models["ensemble"] = ens

    rows, curves = [], []
    for name, m in models.items():
        is_cnn = name == "cnn"
        P = {k: m.predict_proba(Mx if is_cnn else F[k])
             for k, Mx in dict(va=Mva, te=Mte, st=Mst, ood=Mood).items()}
        conf_va = P["va"].max(1)
        thr = max([t for t in THRESHOLDS if (conf_va < t).mean() <= 0.01], default=THRESHOLDS[0])
        x1 = Mva[:1] if is_cnn else F["va"][:1]
        size, unit = (m.n_params, "params") if is_cnn else _size(m)
        st_ok = P["st"].argmax(1) == yst
        r = {"model": name,
             "val_acc": float((P["va"].argmax(1) == yva).mean()),
             "test_acc": float((P["te"].argmax(1) == yte).mean()),
             "stress_acc_-10_20dB": float(st_ok[(yst > 0) & (snr_st <= 20)].mean()),
             "stress_acc_25_40dB": float(st_ok[(yst > 0) & (snr_st >= 25)].mean()),
             "stress_clean_acc": float(st_ok[yst == 0].mean()),
             "fallback_threshold": thr,
             "babble_caught": float((P["ood"][kood == 0].max(1) < thr).mean()),
             "pink_caught": float((P["ood"][kood == 1].max(1) < thr).mean()),
             "size": size, "size_unit": unit,
             "infer_ms_per_chunk": _latency_ms(m, x1)}
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        for snr in sorted(set(snr_st[yst > 0])):
            sel = (yst > 0) & (snr_st == snr)
            curves.append({"model": name, "snr_db": snr, "acc": float(st_ok[sel].mean())})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "snr_curve.csv"), index=False)

    alt = df[df.model != "cnn"].sort_values(["val_acc", "infer_ms_per_chunk"], ascending=[False, True])
    top = alt.val_acc.max()
    pick = alt[alt.val_acc >= top - 0.002].sort_values("infer_ms_per_chunk").iloc[0]
    joblib.dump({"model": models[pick.model], "name": pick.model,
                 "threshold": float(pick.fallback_threshold), "features": "summary_features"},
                os.path.join(_ROOT, "training", "manager_alt.joblib"))
    json.dump({"seed": SEED, "train_chunks": int(len(ytr)), "val_chunks": int(len(yva)),
               "test_chunks": int(len(yte)), "features": "mean/std of 40 MFCCs and their first "
               "difference over the 94 frames (160 dims)", "chosen_hyperparameters": chosen_hp,
               "selected_alternative": pick.model,
               "selection_rule": "max val_acc among non-CNN; ties within 0.2% -> fastest"},
              open(os.path.join(OUT, "config.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print("selected alternative:", pick.model)


if __name__ == "__main__":
    main()
