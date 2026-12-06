"""
make_demo_clips.py
------------------
Short A/B listening clips for the presentation, cut from held-out TEST items
(eval/data.py, seed 0). For each scenario writes
    deliverables/demo/<scenario>_{noisy,rnnoise,moe,moe_stream,clean}.wav   (48 kHz mono)
WAVs are gitignored; rerun this script to regenerate them.

Play two versions with the synchronized A/B visualizer (SPACE toggles):
    python deliverables/demo/ab_cmp.py deliverables/demo/emf_0dB_rnnoise.wav deliverables/demo/emf_0dB_moe.wav
"""

import argparse
import os
import sys

import soundfile as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# raw audio (WAVs, gitignored) lives under the repo root, one level above development/
DATA_ROOT = os.environ.get("MOE_DATA_ROOT", os.path.dirname(_ROOT))
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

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
        for tag, x in [("noisy", it.noisy), ("rnnoise", denoise_control(it.noisy)),
                       ("moe", moe), ("moe_stream", stream), ("clean", it.clean)]:
            sf.write(os.path.join(out, f"{name}_{tag}.wav"), x[sl], 48000)
        print(f"{name}: routes {labels[t0:t0 + dur].tolist()}")


if __name__ == "__main__":
    main()
