"""
make_figures.py
---------------
Builds every report/presentation figure from the saved result files (CSV/NPY
under results/), so figures are always reproducible from the data. Only the
spectrogram figure re-runs audio (one 30 s test item) and needs --data-root.

Usage: python eval/make_figures.py --data-root /path/to/486-project
Writes results/figures/*.png (300 dpi) and *.pdf.

Colours: validated categorical palette (dataviz skill, light mode; CVD-safe).
Every series also has its own marker/hatch so identity is never colour-only.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
from paths import DATA_ROOT  # noqa: E402

RES = os.path.join(_ROOT, "results")
MAIN_RUN, OOD_RUN = "test_v4", "test_ood_v4"   # results/benchmark/<run>/scores.csv
OUT = os.path.join(os.path.dirname(_ROOT), "deliverables", "report", "figures")
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"
STYLE = {  # method -> (label, colour, marker, hatch)
    "rnnoise": ("RNNoise (baseline)", "#257de0", "o", ""),
    "moe_manager_fb": ("MoE (ours)", "#f47230", "s", ""),
    "moe_stream": ("MoE, streaming (causal)", "#6a4ce2", "v", "xx"),
    "rnnoise_dry": ("RNNoise + dry mix (no routing)", "#257de0", "o", "\\\\"),
    "blind_emf": ("EMF expert on all audio (no routing)", "#00b894", "^", "//"),
    "legacy_oracle": ("Week-4 MoE (oracle routing)", "#f2a600", "D", ".."),
}
CLASSES = [(2, "EMF static"), (3, "Keyboard clicks"), (1, "Plane ambiance"), (4, "Fan hum")]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 300, "font.family": "DejaVu Sans",
})


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_snr_improvement():
    """SI-SDR and PESQ improvement over the noisy input vs input SNR, per class."""
    df = pd.read_csv(os.path.join(RES, "benchmark", MAIN_RUN, "scores.csv"))
    df = df[df.cls > 0]
    methods = ["legacy_oracle", "blind_emf", "rnnoise", "moe_stream", "moe_manager_fb"]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey="row")
    for row, (metric, ylab) in enumerate([("si_sdr", "ΔSI-SDR vs noisy (dB)"),
                                          ("pesq_wb", "ΔPESQ-WB vs noisy")]):
        piv = df.pivot_table(index=["cls", "snr_db"], columns="method", values=metric)
        for col, (cls, title) in enumerate(CLASSES):
            ax = axes[row, col]
            p = piv.loc[cls]
            for m in methods:
                lab, c, mk, _ = STYLE[m]
                ax.plot(p.index, p[m] - p["noisy"], color=c, marker=mk, label=lab,
                        zorder=3 if m == "moe_manager_fb" else 2,
                        ls="--" if m == "moe_stream" else "-")
            ax.axhline(0, color=MUTED, lw=0.8)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 1:
                ax.set_xlabel("Input SNR (dB)")
            ax.set_xticks([-5, 0, 5, 10, 15])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "fig_snr_improvement")


def fig_ablation():
    """Delta vs RNNoise for each condition: where does the gain come from?"""
    df = pd.read_csv(os.path.join(RES, "benchmark", MAIN_RUN, "scores.csv"))
    names = {2: "EMF", 3: "Keyboard", 1: "Plane", 4: "Fan", -1: "Switching", 0: "Clean\nspeech"}
    order = [2, 3, 1, 4, -1, 0]
    methods = ["legacy_oracle", "blind_emf", "rnnoise_dry", "moe_manager_fb"]
    g = df.groupby(["cls", "method"])[["si_sdr", "pesq_wb"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, metric, ylab in [(axes[0], "pesq_wb", "ΔPESQ-WB vs RNNoise"),
                             (axes[1], "si_sdr", "ΔSI-SDR vs RNNoise (dB)")]:
        cls_list = order if metric == "pesq_wb" else order[:-1]   # clean SI-SDR is ~infinite
        x = np.arange(len(cls_list))
        w = 0.2
        for i, m in enumerate(methods):
            lab, c, _, hatch = STYLE[m]
            vals = [g.loc[(k, m), metric] - g.loc[(k, "rnnoise"), metric] for k in cls_list]
            ax.bar(x + (i - 1.5) * (w + 0.02), vals, w, color=c, hatch=hatch, edgecolor="white",
                   linewidth=0.5, label=lab)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, [names[k] for k in cls_list], rotation=0)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    axes[1].annotate("Week-4 MoE:\n−7.0 dB (clipped)", xy=(4 - 0.33, -3.2), xytext=(2.0, -2.6),
                     fontsize=7, color=INK, va="center",
                     arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    axes[1].set_ylim(-3.5, 4.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    _save(fig, "fig_ablation")


def fig_manager():
    """(a) manager accuracy vs SNR, Week-4 vs retrained; (b) fallback threshold sweep."""
    curve = pd.read_csv(os.path.join(RES, "manager_split", "snr_curve.csv"))
    curve = curve.set_index(["model", "y"])
    snrs = [float(c) for c in curve.columns]
    fb = pd.read_csv(os.path.join(RES, "manager_split", "fallback_sweep.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for model, lab, c, mk in [("week4", "Week-4 manager (leaky split)", "#f2a600", "D"),
                              ("time_split", "Retrained (time-region split)", "#f47230", "s")]:
        m = curve.loc[model].astype(float)
        a.fill_between(snrs, m.min(), m.max(), color=c, alpha=0.18, lw=0)
        a.plot(snrs, m.mean(), color=c, marker=mk, label=lab)
    a.axvspan(-5, 20, color=GRID, alpha=0.5, lw=0)
    a.text(7.5, 0.55, "training\nSNR range", ha="center", fontsize=7, color=MUTED)
    a.set_xlabel("Input SNR (dB)")
    a.set_ylabel("Chunk accuracy (held-out)")
    a.set_title("(a) Manager accuracy vs SNR (held-out)")
    a.set_ylim(0, 1.03)
    a.legend(frameon=False, loc="lower left")
    for col, lab, c, mk in [("indist_fallback_rate", "Known noise sent to fallback", "#257de0", "o"),
                            ("pink_noise_fallback_rate", "Unseen pink noise caught", "#00b894", "^"),
                            ("babble_fallback_rate", "Unseen babble caught", "#6a4ce2", "v")]:
        b.plot(fb.threshold, fb[col], color=c, marker=mk, label=lab)
    b.axvline(0.9, color=MUTED, lw=0.8, ls="--")
    b.text(0.902, 0.5, "chosen\n0.90", fontsize=7, color=MUTED)
    b.set_xlabel("Confidence threshold")
    b.set_ylabel("Fraction of chunks → RNNoise")
    b.set_title("(b) Confidence fallback (validation data)")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    # caption note: line = mean of the 4 noise classes, band = min-max
    fig.tight_layout()
    _save(fig, "fig_manager")


def fig_ood():
    df = pd.read_csv(os.path.join(RES, "benchmark", OOD_RUN, "scores.csv"))
    g = df.groupby(["cls", "method"])[["pesq_wb", "si_sdr"]].mean()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    conds = [(-3, "Pink noise"), (-2, "Babble")]
    x = np.arange(len(conds))
    for i, (m, lab, c, hatch) in enumerate([("moe_manager", "MoE, argmax routing", "#f2a600", ".."),
                                           ("moe_manager_fb", "MoE + confidence fallback", "#f47230", "")]):
        v = [g.loc[(k, m), "pesq_wb"] - g.loc[(k, "rnnoise"), "pesq_wb"] for k, _ in conds]
        bars = ax.bar(x + (i - 0.5) * 0.36, v, 0.34, color=c, hatch=hatch, edgecolor="white", label=lab)
        for r, val in zip(bars, v):
            ax.text(r.get_x() + r.get_width() / 2, val + (0.006 if val >= 0 else -0.006),
                    f"{val:+.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=7)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [n for _, n in conds])
    ax.set_ylabel("ΔPESQ-WB vs RNNoise")
    ax.set_title("Noise types the manager never saw")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-0.24, 0.06)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_ood")


def fig_emf_spectrogram(data_root, slide=False):
    """slide=True: 3 panels (no clean reference), larger text, written to
    deliverables/presentation/ for the slides."""
    import librosa
    from data import build_set
    from cleaning.cleaner import denoise_control, denoise_moe
    item = next(i for i in build_set(data_root, "test", 0) if i.name == "emf_static_snr+0_r0")
    sl = slice(0, 6 * 48000)
    sigs = [("Noisy input (EMF static, 0 dB)", item.noisy),
            ("RNNoise", denoise_control(item.noisy)),
            ("MoE (EMF expert)", denoise_moe(item.noisy)[0]),
            ("Clean reference", item.clean)]
    if slide:
        sigs = [("Noisy input (0 dB)", sigs[0][1]), ("RNNoise", sigs[1][1]), ("MoE (EMF expert)", sigs[2][1])]
    fig, axes = plt.subplots(1, len(sigs), figsize=(6.4, 2.7) if slide else (7.2, 2.4), sharey=True)
    ref = np.max(np.abs(librosa.stft(item.noisy[sl], n_fft=4096, hop_length=512)))
    for ax, (t, x) in zip(axes, sigs):
        S = librosa.amplitude_to_db(np.abs(librosa.stft(x[sl], n_fft=4096, hop_length=512)), ref=ref)
        f = librosa.fft_frequencies(sr=48000, n_fft=4096)
        tt = librosa.frames_to_time(np.arange(S.shape[1]), sr=48000, hop_length=512)
        im = ax.pcolormesh(tt, f / 1000, S, vmin=-90, vmax=0, cmap="magma", shading="auto",
                           rasterized=True)
        ax.set_ylim(0, 8)
        ax.set_title(t, fontsize=10 if slide else 8)
        ax.set_xlabel("Time (s)")
        ax.grid(False)
    axes[0].set_ylabel("Frequency (kHz)")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("dB")
    if slide:
        out = os.path.join(os.path.dirname(OUT), "..", "presentation")
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, "emf_spectrogram_slide.png"), bbox_inches="tight", dpi=250)
        plt.close(fig)
        print("wrote slide spectrogram")
        return
    _save(fig, "fig_emf_spectrogram")


CLF_STYLE = {  # model -> (label, colour, marker); fixed categorical order, markers = secondary encoding
    "logreg": ("Logistic regression (805 params)", "#257de0", "o"),
    "cnn": ("CNN, deployed (32k params)", "#f47230", "s"),
    "svm_rbf": ("RBF SVM", "#00b894", "^"),
    "rf": ("Random forest", "#f2a600", "D"),
    "hgb": ("Gradient boosting", "#ee7fac", "v"),
    "mlp": ("MLP (29k params)", "#008a17", "P"),
}


def fig_classifiers():
    """(a) manager accuracy vs SNR per classifier (held-out stress test);
    (b) share of unseen-noise chunks each classifier sends to the fallback at its
    own threshold (<= 1 % in-distribution fallback on validation)."""
    d = os.path.join(RES, "classifier_compare")
    curve = pd.read_csv(os.path.join(d, "snr_curve.csv"))
    summ = pd.read_csv(os.path.join(d, "summary.csv")).set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    for m, (lab, c, mk) in CLF_STYLE.items():
        cm = curve[curve.model == m]
        a.plot(cm.snr_db, cm.acc, color=c, marker=mk, label=lab, lw=1.6, ms=4,
               zorder=3 if m == "cnn" else 2)
    a.axvspan(-5, 20, color=GRID, alpha=0.5, lw=0)
    a.text(7.5, 0.08, "training SNR range", ha="center", fontsize=7, color=MUTED)
    a.set_xlabel("Input SNR (dB)")
    a.set_ylabel("Chunk accuracy (held-out)")
    a.set_title("(a) Accuracy vs SNR, 4 noise classes")
    a.set_ylim(0, 1.03)
    models = list(CLF_STYLE)
    x = np.arange(len(models))
    for off, col, lab, fc, hatch in [(-0.19, "pink_caught", "Unseen pink noise", "#59636e", ""),
                                     (0.19, "babble_caught", "Unseen babble", "#c4c9cf", "///")]:
        v = summ.loc[models, col].values
        bars = b.bar(x + off, v, 0.36, color=fc, hatch=hatch, edgecolor="white", lw=0.5, label=lab)
        for r, val in zip(bars, v):
            b.text(r.get_x() + r.get_width() / 2, val + 0.015, f"{val:.0%}", ha="center", fontsize=6)
    b.set_xticks(x, ["LogReg", "CNN", "SVM", "RF", "GBoost", "MLP"])
    b.set_ylabel("Share sent to RNNoise fallback")
    b.set_title("(b) Flags noise it never saw")
    b.set_ylim(0, 1.12)
    b.grid(axis="x", visible=False)
    b.legend(frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.14))
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13), fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_classifiers")


LEARNED_RUN = "test_learned"


def fig_learned():
    """(a) SI-SDR gain over the noisy input: generalists vs routed specialists.
    (b) Specialization matrix: specialist k on noise j, relative to the same-size
    generalist (diverging scale, 0 = no better than the generalist)."""
    path = os.path.join(RES, "benchmark", LEARNED_RUN, "scores.csv")
    if not os.path.exists(path):
        print("skip fig_learned (no", path, ")")
        return
    df = pd.read_csv(path)
    m = df.pivot_table(index="cls", columns="method", values="si_sdr", aggfunc="mean")
    gain = m.sub(m["noisy"], axis=0)
    style = [("rnnoise", "RNNoise (baseline)", "#257de0", ""),
             ("learned_gen_small", "Learned generalist (29k)", "#00b894", ""),
             ("learned_gen_large", "Learned generalist, large (107k)", "#00b894", "//"),
             ("learned_moe_manager", "Learned MoE: 4 x 29k, manager-routed", "#f47230", "")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(CLASSES))
    w = 0.8 / len(style)
    for i, (meth, lab, c, h) in enumerate(style):
        v = [gain.loc[k, meth] for k, _ in CLASSES]
        a.bar(x + (i - 1.5) * w, v, w * 0.92, color=c, hatch=h, edgecolor="white", lw=0.5, label=lab)
    a.set_xticks(x, [n.split()[0] for _, n in CLASSES])
    a.set_ylabel("SI-SDR gain over noisy (dB)")
    a.set_title("(a) Specialists vs generalists, test set")
    a.grid(axis="x", visible=False)
    a.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    order = [k for k, _ in CLASSES]
    M = np.array([[m.loc[j, f"learned_spec_{k}"] - m.loc[j, "learned_gen_small"] for j in order] for k in order])
    lim = np.ceil(np.abs(M).max())
    im = b.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
    for r in range(4):
        for c in range(4):
            b.text(c, r, f"{M[r, c]:+.1f}", ha="center", va="center", fontsize=7,
                   color="white" if abs(M[r, c]) > 0.6 * lim else INK)
    short = [n.split()[0] for _, n in CLASSES]
    b.set_xticks(range(4), short)
    b.set_yticks(range(4), [f"{s} expert" for s in short])
    b.set_xlabel("Test noise")
    b.set_title("(b) Specialist minus generalist (dB)")
    b.grid(False)
    for sp in b.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, "fig_learned")


XSOURCE_RUN = "test_xsource"


def fig_data_diversity():
    """(a) SI-SDR gain over noisy on the cross-source test (unseen speakers and
    noise sources): v1 vs v2 data, and the full DSP MoE with the v2 manager.
    (b) Manager chunk accuracy on the same audio, v1 vs v2 manager."""
    path = os.path.join(RES, "benchmark", XSOURCE_RUN, "scores.csv")
    path2 = os.path.join(RES, "benchmark", XSOURCE_RUN + "_mgr2", "scores.csv")
    cms = [os.path.join(RES, "learned", "v2", "manager_confusion_xsource.csv"),
           os.path.join(RES, "manager_split_v2", "xsource_confusion.csv")]
    if not all(os.path.exists(p) for p in [path, path2, *cms]):
        print("skip fig_data_diversity")
        return
    d1, d2 = pd.read_csv(path), pd.read_csv(path2)
    d2 = d2[d2.method != "noisy"].assign(method=lambda d: d.method + "@mgr2")
    m = pd.concat([d1, d2]).pivot_table(index="cls", columns="method", values="si_sdr", aggfunc="mean")
    gain = m.sub(m["noisy"], axis=0)
    style = [("rnnoise", "RNNoise (baseline)", "#257de0", ""),
             ("learned_gen_small", "Learned 29k, v1 data (1 recording/class)", "#f2a600", ""),
             ("learned2_gen_small", "Learned 29k, v2 data (multi-source)", "#00b894", ""),
             ("learned2_gen_large", "Learned 107k, v2 data", "#00b894", "//"),
             ("moe_manager_fb", "DSP MoE, v1 manager", "#f47230", "//"),
             ("moe_manager_fb@mgr2", "DSP MoE, v2 manager", "#f47230", "")]
    cls = [(2, "EMF*"), (3, "Keyboard"), (1, "Cabin"), (4, "Fan*")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.7, 1]})
    x = np.arange(len(cls))
    w = 0.86 / len(style)
    for i, (meth, lab, c, h) in enumerate(style):
        v = [gain.loc[k, meth] for k, _ in cls]
        a.bar(x + (i - 2.5) * w, v, w * 0.92, color=c, hatch=h, edgecolor="white", lw=0.5, label=lab)
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_xticks(x, [n for _, n in cls])
    a.set_ylabel("SI-SDR gain over noisy (dB)")
    a.set_title("(a) Unseen speakers and noise sources")
    a.grid(axis="x", visible=False)
    a.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    labs = ["Clean", "Plane", "EMF*", "Keyb.", "Fan*"]
    xx = np.arange(5)
    for i, (pth, lab, c) in enumerate([(cms[0], "v1 manager (1 recording/class)", "#59636e"),
                                       (cms[1], "v2 manager (multi-source)", "#6a4ce2")]):
        cm = np.loadtxt(pth, delimiter=",")
        acc = np.diag(cm) / cm.sum(1)
        bars = b.bar(xx + (i - 0.5) * 0.38, acc, 0.36, color=c, edgecolor="white", lw=0.5, label=lab)
        for r, v in zip(bars, acc):
            b.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", fontsize=5.5)
    b.set_xticks(xx, labs)
    b.set_ylim(0, 1.12)
    b.set_ylabel("Chunk accuracy")
    b.set_title("(b) Manager on the same audio")
    b.grid(axis="x", visible=False)
    b.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.text(0.01, -0.04, "* EMF and fan test noise is synthetic (held-out seeds); cabin = DEMAND car interior; "
             "keyboard = ESC-50 fold 5; speech = 6 unseen VCTK speakers.", fontsize=6, color=MUTED)
    fig.tight_layout()
    _save(fig, "fig_data_diversity")

def fig_data_scaling():
    """Cross-source SI-SDR of the 29k learned generalist vs the share of external
    training sources (0 % = v1: one recording per class). Same data volume
    (4,800 sequences) and updates at every point; only source variety changes."""
    path = os.path.join(RES, "learned", "data_scaling.csv")
    if not os.path.exists(path):
        print("skip fig_data_scaling")
        return
    d = pd.read_csv(path)
    d = d[d.metric == "si_sdr"]
    fr = sorted(d.frac_pct.unique())
    xs = np.arange(len(fr))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    series = [("emf", "EMF*", "#00b894", "^"), ("keyb", "Keyboard", "#f47230", "s"),
              ("plane", "Cabin", "#257de0", "o"), ("fan", "Fan*", "#f2a600", "D")]
    x = d[d.test == "xsource"].pivot(index="frac_pct", columns="class", values="value").loc[fr]
    for c, lab, col, mk in series:
        a.plot(xs, x[c], color=col, marker=mk, label=lab)
    a.set_xticks(xs, [f"{f}%" for f in fr])
    a.set_xlabel("Share of external training sources")
    a.set_ylabel("SI-SDR (dB)")
    a.set_title("(a) Unseen speakers / sources, per class")
    a.legend(frameon=False, fontsize=6.5, loc="lower right")
    for test, lab, col, ls in (("xsource", "Unseen speakers / sources", "#6a4ce2", "-"),
                                ("standard", "Original recordings (test region)", "#59636e", "--")):
        y = d[(d.test == test) & (d["class"] == "mean")].set_index("frac_pct").loc[fr, "value"]
        b.plot(xs, y, color=col, ls=ls, marker="o", label=lab)
    b.set_xticks(xs, [f"{f}%" for f in fr])
    b.set_xlabel("Share of external training sources")
    b.set_ylabel("Mean SI-SDR over 4 noises (dB)")
    b.set_title("(b) Mean: gains saturate after 10 %")
    b.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.text(0.01, -0.04, "Learned 29k generalist; 4,800 training sequences and 9,000 updates at every point. "
             "0 % = one recording per class (v1). * synthetic test noise.", fontsize=6, color=MUTED)
    fig.tight_layout()
    _save(fig, "fig_data_scaling")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()
    fig_snr_improvement()
    fig_ablation()
    fig_manager()
    fig_ood()
    fig_classifiers()
    fig_learned()
    fig_data_diversity()
    fig_data_scaling()
    fig_emf_spectrogram(a.data_root)
    fig_emf_spectrogram(a.data_root, slide=True)
