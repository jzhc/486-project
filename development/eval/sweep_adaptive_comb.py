"""
sweep_adaptive_comb.py
----------------------
Fixed 840 Hz comb vs adaptive comb (cleaning.experts.make_adaptive_comb,
which estimates the buzz frequency from the audio) for the EMF and keyboard
experts, oracle routing.

Part A (VALIDATION split, for the expert choice): EMF and keyboard items.
Part B (TEST split, robustness only): EMF noise frequency-shifted by
resampling (x0.8, x1.15), i.e. a "different power supply". Also records how
the manager routes the shifted noise.

Usage: python eval/sweep_adaptive_comb.py --data-root /path/to/486-project
Writes results/benchmark/adaptive_comb/{val.csv, shifted_test.csv}.
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
# raw audio (WAVs, gitignored) lives under the repo root, one level above development/
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", os.path.dirname(_ROOT))
for p in (_ROOT, _HERE):
    if p not in sys.path: sys.path.insert(0, p)
from data import build_set, Mixture, mix_at_snr, _speech_segment, _read_mono, NOISE_FILES, SR  # noqa


def _variants(cls):
    from cleaning.experts import ExpertSpec, make_prefilter, make_adaptive_comb, PWM_840_FULL
    v = {"rnnoise": ExpertSpec("rn", None, dry_max=0.1 if cls != 3 else 0.0),
         "fixed840_q100": ExpertSpec("fixed", make_prefilter(50.0, PWM_840_FULL, notch_q=100.0),
                                     dry_max=0.1 if cls != 3 else 0.0),
         "adaptive_q100": ExpertSpec("adapt", make_adaptive_comb(50.0, 100.0),
                                     dry_max=0.1 if cls != 3 else 0.0)}
    if cls == 3:
        v["hpf50"] = ExpertSpec("hpf", make_prefilter(50.0), dry_max=0.0)
        v["adaptive_q100_dry"] = ExpertSpec("adapt", make_adaptive_comb(50.0, 100.0), dry_max=0.1)
    return v


def _run(args):
    item, part = args
    from cleaning.cleaner import denoise_moe, classify_chunks, route
    from cleaning.experts import build_experts
    from metrics import score
    cls = 2 if item.cls < 0 else item.cls
    rows = []
    mgr = route(classify_chunks(item.noisy)) if part == "shifted" else None
    for name, spec in _variants(cls).items():
        ex = build_experts(); ex[cls] = spec
        y = denoise_moe(item.noisy, labels=np.full(len(item.labels), cls), experts=ex)[0]
        r = {"part": part, "item": item.name, "cls": item.cls, "snr_db": item.snr_db, "variant": name,
             **score(item.clean, y, align_output=False)}
        if mgr is not None:
            r["mgr_emf_share"] = float(np.mean(mgr == 2))
            r["mgr_routes"] = ",".join(map(str, np.unique(mgr)))
        rows.append(r)
    return rows


def shifted_items(root, seed=5, factors=(0.8, 1.15), snrs=(0, 5, 10), seg_s=30.0):
    import librosa, soundfile as sf
    rng = np.random.default_rng(seed)
    path = os.path.join(root, NOISE_FILES[2][1])
    dur = sf.info(path).duration
    items = []
    for fac in factors:
        for snr in snrs:
            s = _speech_segment(root, "test", seg_s, rng)
            raw = _read_mono(path, rng.uniform(0.8 * dur, dur - seg_s * 1.3 - 1), seg_s * 1.3)
            # play back at a different rate: every frequency is multiplied by fac
            n = librosa.resample(raw, orig_sr=SR, target_sr=int(round(SR / fac)))[: len(s)]
            c, x = mix_at_snr(s, n, snr)
            items.append(Mixture(f"emf_shift{fac}_snr{snr:+d}", -10, snr, c, x, np.full(int(seg_s), 2)))
    return items


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", default=DATA_ROOT); a = ap.parse_args()
    val = [(i, "val") for i in build_set(a.data_root, "val", 0) if i.cls in (2, 3)]
    sh = [(i, "shifted") for i in shifted_items(a.data_root)]
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        df = pd.DataFrame([r for rr in ex.map(_run, val + sh) for r in rr])
    out = os.path.join(_ROOT, "results", "benchmark", "adaptive_comb"); os.makedirs(out, exist_ok=True)
    df[df.part == "val"].to_csv(os.path.join(out, "val.csv"), index=False)
    df[df.part == "shifted"].to_csv(os.path.join(out, "shifted_test.csv"), index=False)
    pd.set_option("display.width", 200)
    v = df[df.part == "val"]
    print(v.groupby(["cls", "variant"])[["si_sdr", "pesq_wb", "stoi"]].mean().round(3).to_string())
    s = df[df.part == "shifted"].copy(); s["shift"] = s.item.str.extract(r"shift([\d.]+)")
    print(s.groupby(["shift", "variant"])[["si_sdr", "pesq_wb", "stoi"]].mean().round(3).to_string())
    print("manager EMF share on shifted:", s.groupby("shift").mgr_emf_share.mean().round(2).to_dict(),
          s.groupby("shift").mgr_routes.first().to_dict())
