"""
make_demo_clips.py
------------------
Short A/B listening clips for the presentation, cut from held-out TEST items
(eval/data.py, seed 0). For each scenario writes
    deliverables/demo/<scenario>_{noisy,rnnoise,gating,learned,moe,moe_stream,clean}.wav   (48 kHz mono)
    deliverables/demo/<scenario>_routes.json   (manager route per second of the clip)
gating = spectral gating (benchmark "specgate"), learned = learned GRU experts
routed by the manager (benchmark "learned_moe_manager"), i.e. the same methods
as the "other algorithms" slide. WAVs are gitignored; rerun this script to regenerate them.

Compare all versions with the multi-track player (keys 1-7 switch track):
    python deliverables/demo/demo_player.py emf_0dB

Play two versions with the synchronized A/B visualizer (SPACE toggles):
    python deliverables/demo/ab_cmp.py deliverables/demo/emf_0dB_rnnoise.wav deliverables/demo/emf_0dB_moe.wav
"""

import argparse
import json
import os
import sys

import soundfile as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE):  # _HERE = eval/, so "import benchmark" is the shared module
    if p not in sys.path:
        sys.path.insert(0, p)
from paths import DATA_ROOT  # noqa: E402

# scenario -> (test item name, start s, length s)
SCENARIOS = {
    "emf_0dB": ("emf_static_snr+0_r0", 0, 12),        # biggest win: buzz RNNoise leaves in
    "emf_10dB": ("emf_static_snr+10_r0", 0, 12),
    "keyboard_5dB": ("keyboard_clicks_snr+5_r0", 0, 12),
    "switching": ("switching_r0", 0, 30),             # noise type changes every 5 s
    "clean_speech": ("clean_only_r0", 0, 12),         # MoE leaves clean speech untouched
}


def main():
    from data import build_set
    from cleaning.cleaner import denoise_control, denoise_moe
    from cleaning.streaming import denoise_stream
    from cleaning.cleaner import route
    import benchmark
    import learned.methods  # noqa: F401  registers learned_* into benchmark.METHODS
    M = benchmark.METHODS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()
    items = {i.name: i for i in build_set(a.data_root, "test", 0)}
    out = os.path.join(os.path.dirname(_ROOT), "deliverables", "demo")
    os.makedirs(out, exist_ok=True)
    for name, (item_name, t0, dur) in SCENARIOS.items():
        it = items[item_name]
        sl = slice(t0 * 48000, (t0 + dur) * 48000)
        moe, labels = denoise_moe(it.noisy)
        stream, _ = denoise_stream(it.noisy)          # causal, frame-by-frame version
        ctx = {"mgr_probs": benchmark.manager_probs(it.noisy)}
        gating = M["specgate"](it.noisy, it, ctx)
        learned = M["learned_moe_manager"](it.noisy, it, ctx)
        for tag, x in [("noisy", it.noisy), ("rnnoise", denoise_control(it.noisy)),
                       ("gating", gating), ("learned", learned),
                       ("moe", moe), ("moe_stream", stream), ("clean", it.clean)]:
            sf.write(os.path.join(out, f"{name}_{tag}.wav"), x[sl], 48000)
        routes = [int(v) for v in route(ctx["mgr_probs"])[t0:t0 + dur]]
        truth = [int(v) for v in it.labels[t0:t0 + dur]]
        json.dump({"routes": routes, "truth": truth}, open(os.path.join(out, f"{name}_routes.json"), "w"))
        print(f"{name}: routes {labels[t0:t0 + dur].tolist()}  truth {truth}")


if __name__ == "__main__":
    main()
