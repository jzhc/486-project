"""
cleaner.py
----------
Main audio I/O pipeline for the Mixture-of-Experts (MoE) Denoiser.

Modes:
  control : Baseline RNNoise (single generic neural denoiser).
  custom  : MoE Pipeline:
            1. Slices audio into 1-second chunks (matching Manager CNN training size).
            2. Manager CNN classifies the dominant acoustic environment (MFCC features).
            3. Dispatches each chunk to the specialized Expert denoiser.
            4. Runs ONE shared RNNoise over the routed, pre-filtered stream and
               applies per-route bypass / pause-gate weights (see denoise_moe).

Usage:
  python cleaning/cleaner.py --input <input.wav> --output <output.wav> --mode custom
  python cleaning/cleaner.py --input <input.wav> --output <output.wav> --mode control
"""

import os
import sys
import time
import argparse

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import librosa

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


from pyrnnoise import RNNoise


# ─────────────────────────────────────────────────────────────────────────────
# Manager CNN architecture (single definition; training/train_manager_split.py imports it)
# ─────────────────────────────────────────────────────────────────────────────
class ManagerCNN(nn.Module):
    """Lightweight CNN noise classifier."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.4):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv3(self.conv2(self.conv1(x)))
        x = self.global_pool(x).view(x.size(0), -1)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 48000
FRAME_SIZE     = 480          # 10 ms @ 48 kHz
CHUNK_SECONDS  = 1.0          # 1-second chunks matching Manager CNN
CHUNK_SAMPLES  = int(CHUNK_SECONDS * SAMPLE_RATE)  # 48,000 samples = 100 frames
N_MFCC         = 40
HOP_LENGTH     = 512

# MOE_MANAGER=v2 selects the manager trained on multi-source data
# (training/train_manager_split.py --data v2) and its own fallback threshold.
MANAGER = os.environ.get("MOE_MANAGER", "v1")
assert MANAGER in ("v1", "v2"), MANAGER
_SFX = "_v2" if MANAGER == "v2" else ""
MODEL_PATH = os.path.join(_ROOT, "training", f"manager_model{_SFX}.pth")
STATS_PATH = os.path.join(_ROOT, "training", f"mfcc_stats{_SFX}.npz")
CMAP_PATH  = os.path.join(_ROOT, "training", "class_map.txt")


def _load_class_map(path: str) -> dict[int, str]:
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return {
            int(idx): name
            for line in f if line.strip()
            for idx, name in [line.strip().split("\t")]
        }


def _load_manager(model_path: str, stats_path: str, device: torch.device):
    state = torch.load(model_path, map_location=device)
    num_classes = state["classifier.3.weight"].shape[0]
    model = ManagerCNN(num_classes=num_classes).to(device)
    model.load_state_dict(state)
    model.eval()

    stats = np.load(stats_path)
    mfcc_mean = float(stats["mean"])
    mfcc_std = float(stats["std"]) + 1e-9
    return model, mfcc_mean, mfcc_std, num_classes




def mfcc_features(chunk: np.ndarray) -> np.ndarray:
    """The manager's input: 40 x 94 MFCCs (hop 512) of one 1 s chunk, padded or
    cut to exactly 1 s. The single definition used for training, evaluation and
    inference."""
    if len(chunk) < CHUNK_SAMPLES:
        chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
    else:
        chunk = chunk[:CHUNK_SAMPLES]
    m = librosa.feature.mfcc(y=chunk, sr=SAMPLE_RATE, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    return np.pad(m, ((0, 0), (0, max(0, 94 - m.shape[1]))))[:, :94].astype(np.float32)


def _classify_chunk(chunk, model, mfcc_mean, mfcc_std, device) -> np.ndarray:
    """MFCC (40 x 94) of one 1 s chunk -> softmax class probabilities."""
    mfcc = mfcc_features(chunk)
    x = torch.tensor((mfcc - mfcc_mean) / mfcc_std, dtype=torch.float32)[None, None].to(device)
    with torch.no_grad():
        return torch.softmax(model(x)[0], 0).cpu().numpy()


def classify_chunks(audio: np.ndarray, device=None) -> np.ndarray:
    """Manager CNN class probabilities, shape (n_chunks, n_classes)."""
    device = device or torch.device("cpu")
    model, mean, std, _ = _load_manager(MODEL_PATH, STATS_PATH, device)
    n = int(np.ceil(len(audio) / CHUNK_SAMPLES))
    return np.stack([_classify_chunk(audio[i * CHUNK_SAMPLES:(i + 1) * CHUNK_SAMPLES],
                                     model, mean, std, device) for i in range(n)])


# Confidence fallback: if the manager's top softmax probability for a chunk is
# below FALLBACK_CONF, the chunk is routed to plain RNNoise (FALLBACK_LABEL)
# instead of a specialist. Specialists can hurt audio they were not designed
# for (the clean-speech passthrough does no denoising at all), so an unsure
# manager should defer to the generalist. Threshold chosen on validation by
# eval/tune_fallback.py.
FALLBACK_LABEL = -1
# Rule (eval/tune_fallback.py, validation only): largest threshold that sends
# <= 1 % of in-distribution validation chunks to the fallback. v1: 0.90. v2 is
# trained and validated on harder, more varied audio, so it is less confident
# everywhere and the same rule gives 0.45 (results/manager_split_v2/fallback_sweep.csv).
FALLBACK_CONF = 0.45 if MANAGER == "v2" else 0.90


def dry_share(snr_est_db, beta_max=0.1, lo_db=-3.0, hi_db=3.0):
    """Dry share ramps 0 -> beta_max as the estimated SNR goes lo_db -> hi_db.
    Below lo_db (heavy noise) the input is not mixed back at all."""
    return beta_max * np.clip((np.asarray(snr_est_db) - lo_db) / (hi_db - lo_db), 0.0, 1.0)


def route(probs: np.ndarray, min_conf=FALLBACK_CONF) -> np.ndarray:
    """argmax routing with confidence fallback (min_conf=None disables it)."""
    labels = probs.argmax(axis=1)
    if min_conf is not None:
        labels = np.where(probs.max(axis=1) < min_conf, FALLBACK_LABEL, labels)
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# RNNoise helper
# ─────────────────────────────────────────────────────────────────────────────
# RNNoise's output lags its input by 2 frames (960 samples = 20 ms): one frame
# of buffering plus the 50%-overlap analysis window. Both pipelines remove this
# delay so outputs are sample-aligned with the input (required for any
# mixing with an unprocessed path, and for fair SI-SDR/PESQ).
RNNOISE_DELAY = 2 * FRAME_SIZE


def _rnnoise_aligned(audio: np.ndarray):
    """Run one RNNoise instance over the whole signal.
    Returns (denoised, vad_per_frame), both aligned to the input timeline."""
    n = len(audio)
    total = n + RNNOISE_DELAY                       # extra frames flush the delay
    total += (-total) % FRAME_SIZE
    padded = np.pad(audio, (0, total - n))
    i16 = (padded * 32767.0).clip(-32768, 32767).astype(np.int16)
    vads, frames = [], []
    for vad, f in RNNoise(SAMPLE_RATE).denoise_chunk(i16[None, :]):
        vads.append(float(np.asarray(vad).ravel()[0]))
        frames.append(f[0])
    den = np.concatenate(frames).astype(np.float32) / 32767.0
    vad = np.array(vads, dtype=np.float32)
    # output frame k describes input frame k-2
    return den[RNNOISE_DELAY:RNNOISE_DELAY + n], vad[RNNOISE_DELAY // FRAME_SIZE:]


def denoise_control(audio: np.ndarray) -> np.ndarray:
    """Baseline: plain RNNoise over the whole signal (delay-compensated)."""
    assert audio.ndim == 1
    return _rnnoise_aligned(audio)[0]


def denoise_control_dry(audio: np.ndarray) -> np.ndarray:
    """Baseline + the same SNR-dependent dry mix the MoE uses (fair-comparison
    control: shows how much of the MoE gain is just the dry mix)."""
    n_chunks = int(np.ceil(len(audio) / CHUNK_SAMPLES))
    from cleaning.experts import ExpertSpec
    return denoise_moe(audio, labels=np.full(n_chunks, -1),
                       experts={-1: ExpertSpec("rnnoise", None, dry_max=0.1)})[0]


# ─────────────────────────────────────────────────────────────────────────────
# MoE pipeline
# ─────────────────────────────────────────────────────────────────────────────
def _runs(labels):
    """[(label, first_chunk, end_chunk), ...] for consecutive equal labels."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((int(labels[start]), start, i))
            start = i
    return out


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    """Moving average with edge padding (np.convolve 'same' would zero-pad and
    pull the gain toward 0 at the ends)."""
    if win <= 1:
        return x
    k = np.ones(win, dtype=np.float32) / win
    xp = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(xp, k, mode="valid")


def denoise_moe(audio: np.ndarray, labels=None, experts=None, min_conf=FALLBACK_CONF,
                context_s: float = 1.0, xfade: int = 960, gate_smooth: int = 480,
                dry="expert", return_snr: bool = False):
    """
    MoE denoiser.

    labels   : class per 1 s chunk (None -> Manager CNN). Passing ground-truth
               labels gives "oracle routing"; a constant array gives "one expert
               applied blindly" (ablation). Label -1 = plain RNNoise.
    experts  : {class: ExpertSpec}; default cleaning.experts.build_experts().
    min_conf : manager confidence below which a chunk falls back to plain
               RNNoise (only used when labels is None; None disables).
    dry      : share of the (pre-filtered) input mixed back into RNNoise routes.
               "expert" (default) = dry_share(est. SNR) capped by each expert's
               dry_max; None/0 = off; a float = constant; or a callable mapping
               the per-chunk estimated SNR (dB) to a share in [0, 1].

    Pipeline (all stages see the whole stream, not isolated 1 s chunks):
      1. Pre-filter each run of same-class chunks with its expert's zero-phase
         filter, using `context_s` of real neighbouring audio on both sides so
         filter start-up transients fall outside the run. Adjacent runs are
         crossfaded over `xfade` samples.
      2. ONE RNNoise instance denoises the pre-filtered stream (no stale
         recurrent state on route switches; delay compensated).
      3. Per-frame mix weight (RNNoise vs bypass) and pause-gate gain are built
         from the routes + VAD, smoothed over the whole stream, and applied.

    Week-4 version (eval/legacy_experts.py) processed each 1 s chunk
    independently with one RNNoise per expert. That caused: a 20 ms timeline
    jump whenever the route switched between passthrough (no delay) and an
    RNNoise expert; 20 ms of stale audio replayed from an expert's previous
    chunk on every switch; a -6 dB gain dip at every chunk edge from
    zero-padded gate smoothing; and filter restarts every second.
    """
    from cleaning.experts import build_experts

    assert audio.ndim == 1
    experts = experts or build_experts()
    n = len(audio)
    n_chunks = int(np.ceil(n / CHUNK_SAMPLES))
    labels = route(classify_chunks(audio), min_conf) if labels is None \
        else np.asarray(labels)[:n_chunks]
    assert len(labels) == n_chunks, (len(labels), n_chunks)
    ctx = int(context_s * SAMPLE_RATE)

    # 1. pre-filter by runs, with context and crossfades
    pre = np.zeros(n, dtype=np.float32)
    wsum = np.zeros(n, dtype=np.float32)
    half = xfade // 2
    for cls, c0, c1 in _runs(labels):
        s, e = c0 * CHUNK_SAMPLES, min(c1 * CHUNK_SAMPLES, n)
        fs, fe = max(0, s - half), min(n, e + half)      # region this run writes
        cs, ce = max(0, fs - ctx), min(n, fe + ctx)      # region it filters
        f = experts[cls].prefilter
        y = audio[cs:ce] if f is None else f(audio[cs:ce])
        y = y[fs - cs: fe - cs]
        w = np.ones(fe - fs, dtype=np.float32)            # linear fade in/out
        if fs < s:
            w[: s - fs + half] = np.linspace(0, 1, s - fs + half, dtype=np.float32)
        if fe > e:
            w[-(fe - e + half):] = np.linspace(1, 0, fe - e + half, dtype=np.float32)
        pre[fs:fe] += w * y
        wsum[fs:fe] += w
    pre /= np.maximum(wsum, 1e-6)

    # 2. shared RNNoise
    den, vad = _rnnoise_aligned(pre)

    # 3. routing weights + pause gate (per frame -> per sample, smoothed)
    n_frames = int(np.ceil(n / FRAME_SIZE))
    frame_cls = labels[np.minimum(np.arange(n_frames) * FRAME_SIZE // CHUNK_SAMPLES, n_chunks - 1)]
    use_rn = np.array([experts[c].use_rnnoise for c in frame_cls], dtype=np.float32)
    use_gate = np.array([experts[c].use_gate for c in frame_cls], dtype=bool)
    vad = np.pad(vad, (0, max(0, n_frames - len(vad))), mode="edge")[:n_frames]
    from cleaning.experts import GATE_VAD_THRESHOLD as T
    gate = np.where(use_gate & (vad < T), np.clip(vad / T, 0.0, 1.0), 1.0).astype(np.float32)

    # 4. optional dry/wet mix. Per-chunk SNR estimate: energy RNNoise kept vs
    # energy it removed, over a 3-chunk window.
    removed = pre - den
    es = np.array([np.sum(den[i * CHUNK_SAMPLES:(i + 1) * CHUNK_SAMPLES] ** 2) for i in range(n_chunks)])
    en = np.array([np.sum(removed[i * CHUNK_SAMPLES:(i + 1) * CHUNK_SAMPLES] ** 2) for i in range(n_chunks)])
    k = np.ones(3)
    snr_est = 10 * np.log10((np.convolve(es, k, "same") + 1e-9) / (np.convolve(en, k, "same") + 1e-9))
    if dry is None or (not callable(dry) and not isinstance(dry, str) and dry == 0):
        beta = np.zeros(n_chunks)
    elif isinstance(dry, str) and dry == "expert":
        caps = np.array([getattr(experts[c], "dry_max", 0.0) if experts[c].use_rnnoise else 0.0
                         for c in labels])
        beta = dry_share(snr_est) * (caps / 0.1)
    else:
        beta = np.clip(dry(snr_est) if callable(dry) else np.full(n_chunks, float(dry)), 0.0, 1.0)
    beta_s = _smooth(np.repeat(beta, CHUNK_SAMPLES)[:n].astype(np.float32), 4800)

    w_rn = _smooth(np.repeat(use_rn, FRAME_SIZE)[:n], xfade) * (1.0 - beta_s)
    g = _smooth(np.repeat(gate, FRAME_SIZE)[:n], gate_smooth)
    y = (g * (w_rn * den + (1.0 - w_rn) * pre)).astype(np.float32)
    return (y, labels, snr_est) if return_snr else (y, labels)


def process_audio_file(input_file: str, output_file: str, model_type: str = "control"):
    start_time = time.time()
    print(f"\nLoading '{input_file}'...")
    audio, sr = sf.read(input_file, dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sr} Hz. Resample audio first.")
    if audio.ndim > 1:
        print("  Converting stereo to mono")
        audio = audio.mean(axis=1)
    duration_s = len(audio) / SAMPLE_RATE
    print(f"Duration: {duration_s:.2f} s  |  Processing Mode: '{model_type}'")

    if model_type == "control":
        print("Processing with Baseline RNNoise (Control)...")
        out = denoise_control(audio)
    elif model_type == "custom":
        if not os.path.isfile(MODEL_PATH) or not os.path.isfile(STATS_PATH):
            raise FileNotFoundError(f"Manager weights/stats missing: {MODEL_PATH} / {STATS_PATH}")
        out, labels = denoise_moe(audio)
        class_map = _load_class_map(CMAP_PATH)
        print("\n" + "=" * 50 + "\nMoE Routing Statistics:\n" + "=" * 50)
        for c in [*sorted(class_map), FALLBACK_LABEL]:
            k = int((labels == c).sum())
            name = class_map.get(c, "fallback: plain RNNoise (low confidence)")
            print(f"  [{c:>2}] {name:<20}: {k:>4} chunks ({100.0 * k / len(labels):5.1f}%)")
        print("=" * 50)
    else:
        raise ValueError(f"Unknown mode '{model_type}'. Choose 'control' or 'custom'.")

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    sf.write(output_file, out, SAMPLE_RATE)
    elapsed = time.time() - start_time
    print(f"Done in {elapsed:.2f} s ({duration_s / elapsed:.1f}x real-time)!")
    print(f"Saved: {output_file}\n")


def _parse_args():
    p = argparse.ArgumentParser(description="Audio Denoising Pipeline (Control vs MoE Custom)")
    p.add_argument("--input", "-i", required=True, help="Input WAV file (48 kHz mono)")
    p.add_argument("--output", "-o", required=True, help="Output destination WAV path")
    p.add_argument("--mode", "-m", default="control", choices=["control", "custom"],
                   help="'control' = baseline RNNoise | 'custom' = MoE router (default: control)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    process_audio_file(args.input, args.output, args.mode)
