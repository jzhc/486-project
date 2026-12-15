# MoE Audio Routing for RNNoise (CSS 486 project)

A lightweight **Mixture-of-Experts** speech denoiser. A small CNN "manager"
labels every 1 s of 48 kHz audio by noise type (clean speech, plane cabin,
EMF/SMPS static, keyboard clicks, fan hum) and routes it to a specialised
"expert": a zero-phase DSP pre-filter in front of one shared, pretrained
RNNoise. When the manager is unsure, it falls back to plain RNNoise. A small,
SNR-dependent share of the input is mixed back in to undo RNNoise's
over-suppression at high SNR. A causal streaming version runs live from a
microphone with ~41 ms algorithmic latency.

**Headline result** (held-out test set, mean over −5…15 dB SNR): against plain
RNNoise, EMF static improves by +3.5 dB SI-SDR and +0.52 PESQ-WB (up to +4.9 dB
at low SNR), plane by +0.7 dB / +0.13 PESQ, keyboard by +0.6 dB and fan by
+0.3 dB. Clean speech is left untouched (PESQ 4.64 vs 3.81). MoE is ≥ RNNoise
on SI-SDR in every class × SNR cell. The causal streaming version is within
~1 dB of offline. Six manager classifiers were compared (CNN, logistic
regression, SVM, random forest, gradient boosting, MLP): all route known noise
equally well, but the CNN flags unseen noise far better. A tuned classical
spectral-gating denoiser stays 3–5 dB behind RNNoise. On a **cross-source test**
(unseen speakers and noise sources), models trained on one recording per noise
type fail; retrained on varied public + synthetic data (`MOE_MANAGER=v2`), the
MoE beats RNNoise in every cross-source class. Full tables:
[`development/results/benchmark/RESULTS.md`](development/results/benchmark/RESULTS.md).
Figures: [`deliverables/report/figures/`](deliverables/report/figures/).

---

## 1. Tech specs

| | |
|---|---|
| Developed on | Apple M3 Pro, macOS 27, CPU only (no GPU needed) |
| Python | 3.12 (venv `rnnoise_env/`) |
| Key packages | torch 2.14, librosa 1.0, numpy 2.5, scipy 1.18, pyrnnoise 0.4.5, pesq, pystoi, pandas, matplotlib, pygame, sounddevice (live demo) |
| Audio format | **48 kHz mono** WAV everywhere (RNNoise only works at 48 kHz) |
| Runtime | CLI denoiser ~16× real time (5-min file in ~18 s); full test benchmark ~1–2 min on 8 cores |

## 2. Setup

```bash
python3.12 -m venv rnnoise_env
source rnnoise_env/bin/activate
pip install -r requirements.txt
```

## 3. Data

All audio lives in **`dataset/`** (48 kHz mono WAV). Audio is not in git; see
[`dataset/README.md`](dataset/README.md) for every file, its source, licence,
duration and the split definitions, and `dataset/MANIFEST.csv` for sizes and
checksums. Our own recordings and the real-world clips are in the submission
zip. The audiobook (1.7 GB, someone else's recording) is not redistributed:
download the audio of <https://www.youtube.com/watch?v=W9U43te3ZFw> and run
`python development/tools/convert_to_48k.py audiobook.mp3 dataset/speech/audiobook_48k.wav`
(expected length 17901.5 s, see `MANIFEST.csv`). A different download/decoder
can change the samples slightly, so re-run scores may differ in the last decimals.

| Path | Content |
|---|---|
| `dataset/speech/audiobook_48k.wav` | clean speech: *The Great Gatsby* (F. Scott Fitzgerald, public-domain text), human-read audiobook by the YouTube channel Nolan Reads, <https://www.youtube.com/watch?v=W9U43te3ZFw>, ~5 h |
| `dataset/noise/*.wav` | our 4 noise recordings: plane cabin (YouTube, Ambient Scenes: <https://www.youtube.com/watch?v=RVSRn5OWxzQ>), EMF/SMPS buzz, mechanical keyboard, fan hum (self-recorded), 5–7 min each |
| `dataset/real_world/*.wav` | two real noisy clips with no clean reference (driving, street interview) |
| `dataset/external/` | VCTK subset, ESC-50, DEMAND, fetched by `python development/tools/data_prep/fetch_external.py` (~4.7 GB) |

All training and test mixtures are generated **in memory from these files plus
a seed**, so no mixture files are stored. Splits are by time region of each
recording (and by speaker / clip for the public data), never by random chunk:

| | Our noise | Audiobook speech |
|---|---|---|
| Manager train | 0–70 % | 0–2900 s, 12100–17900 s |
| Manager validation | 70–80 % | 6000–9000 s |
| Expert tuning ("val") | 0–80 % | 3000–6000 s |
| **Test** | **80–100 %** | **9000–12000 s** |
| **Cross-source test** | public / synthetic noise only | 6 held-out VCTK speakers |

If the dataset lives elsewhere, set `export MOE_DATA_ROOT=/path/containing/dataset`
or pass `--data-root`. File locations are defined once, in `development/paths.py`.

![setup](deliverables/screenshots/01_setup.png)

### Submission zip

`python development/tools/build_submission_zip.py` writes `dist/MoE_RNNoise_submission.zip`
(~345 MB): all code, docs, results, report and presentation, plus our own recordings
(`dataset/noise/`, `dataset/real_world/`). The 1.7 GB audiobook is left out unless you add
`--with-audiobook`; get it from the download link above. The public data in `dataset/external/`
is re-downloaded with `fetch_external.py`. Paths inside the zip match this repo, so the code
runs as soon as it is unzipped. The script first prints a checklist: missing PDF or screenshots,
and placeholder markers left in the report or READMEs.

## 4. Denoise a file (CLI)

```bash
python development/cleaning/cleaner.py -i input.wav -o out_moe.wav -m custom    # MoE
python development/cleaning/cleaner.py -i input.wav -o out_rnnoise.wav -m control  # baseline RNNoise
```
`custom` prints which expert each chunk was routed to.
![CLI](deliverables/screenshots/02_cli_moe.png)

### Live microphone (streaming)

To test on another computer, copy only `deliverables/live_mode/` and follow
its README. In this repo:

```bash
python development/cleaning/live.py --list-devices          # find your mic / headphones
python development/cleaning/live.py                          # MoE, mic -> headphones
python development/cleaning/live.py --mode rnnoise           # plain RNNoise, for A/B
python development/cleaning/live.py --record live_out.wav --seconds 30
```
Use headphones (speakers feed back into the mic). The current route and the
CPU load per 10 ms block are printed twice a second. Latency: 10 ms frame +
10.6 ms linear-phase FIR + 20 ms RNNoise ≈ 41 ms, plus the sound card's buffer.
A noise change is picked up after 1.0–1.5 s. In code:
`from cleaning.streaming import StreamingMoE; m = StreamingMoE(background=True); y = m.process(frame_480)`.
![live mode](deliverables/screenshots/06_live.png)

## 5. Reproduce every result

Run from the repo root, in this order. Each step writes CSV/JSON (+ config) under `development/results/`.

| Step | Command | Output |
|---|---|---|
| 1. Train manager | `python development/training/train_manager_split.py` | `development/training/manager_model.pth`, `development/results/manager_split/` |
| 2. Manager stress test | `python development/eval/manager_snr_curve.py` | `development/results/manager_split/snr_curve.csv` |
| 3. Fallback threshold | `python development/eval/tune_fallback.py` | `development/results/manager_split/fallback_sweep.csv` |
| 4. Expert selection (val) | `python development/eval/sweep_experts.py` and `python development/eval/sweep_emf_notch.py` | `development/results/benchmark/expert_sweep/`, `emf_notch_sweep/` |
| 4b. Dry-mix / adaptive-comb / post-filter sweeps (val) | `python development/eval/sweep_dry.py`, `python development/eval/sweep_adaptive_comb.py`, `python development/eval/sweep_stationary.py` | `development/results/benchmark/{dry_sweep,adaptive_comb,stationary_sweep}/` |
| 5. Main benchmark (test) | `python development/eval/benchmark.py --split test --tag test_v4 --methods noisy rnnoise rnnoise_dry blind_emf legacy_oracle moe_oracle moe_manager_nodry moe_manager_fb moe_stream moe_alt_fb specgate` | `development/results/benchmark/test_v4/scores.csv` |
| 6. Unseen-noise benchmark | `python development/eval/benchmark.py --split test --ood --tag test_ood_v4 --methods noisy rnnoise moe_manager moe_manager_fb moe_stream moe_alt_fb specgate` | `development/results/benchmark/test_ood_v4/` |
| 7. Real-world clips | `python development/eval/ood_real.py` | `development/results/ood_real/summary.csv` + output WAVs in `deliverables/demo/real_world/` |
| 7b. Classifier comparison (6 models) | `python development/training/compare_classifiers.py` | `development/results/classifier_compare/`, `development/training/manager_alt.joblib` |
| 7c. Second-algorithm benchmarks | `python development/eval/sweep_specgate.py`, then `python development/eval/benchmark.py --split test --tag test_alg2 --methods moe_alt_fb specgate specgate_default` (and `--ood --tag test_ood_alg2 --methods moe_alt_fb specgate`) | `development/results/benchmark/{specgate_sweep,test_alg2,test_ood_alg2}/` |
| 7d. Learned experts (specialists vs generalists) | `python development/learned/train_bandgain.py --prepare`, then `--model X` for X in `gen_small gen_large spec_1 spec_2 spec_3 spec_4` (independent; can run in parallel), then `python development/learned/run_benchmark.py --split test --tag test_learned` | `development/learned/checkpoints/`, `development/results/learned/`, `development/results/benchmark/test_learned/` |
| 7e. Multi-source data + cross-source test | `python development/tools/data_prep/fetch_external.py` (downloads VCTK subset, ESC-50, DEMAND into `external/`, ~4.7 GB), `python development/learned/train_bandgain.py --prepare --data v2`, then `--data v2 --model X` for the six models, then `python development/learned/run_benchmark.py --set xsource --split test --tag test_xsource --methods ...` (see `config.json` in that folder) | `development/learned/checkpoints_v2/`, `development/results/learned/v2/`, `development/results/benchmark/{test_xsource,test_learned_v2}/` |
| 7f. Manager on v2 data | `python development/training/train_manager_split.py --data v2`, `MOE_MANAGER=v2 python development/eval/tune_fallback.py`, then the benchmarks with `MOE_MANAGER=v2` (tags `test_xsource_mgr2`, `test_mgr2`, `test_ood_mgr2`) | `development/training/manager_model_v2.pth`, `development/results/manager_split_v2/` |
| 7g. Data-scaling curve | for f in 0.1 0.25 0.5: `MOE_V2_FRAC=$f python development/learned/train_bandgain.py --prepare --data v2` then `... --data v2 --model gen_small`; then `python development/learned/run_benchmark.py --set xsource --split test --tag test_xsource_scaling --methods noisy learned_f10_gen_small learned_f25_gen_small learned_f50_gen_small` (and `--tag test_scaling` without `--set`) | `development/learned/checkpoints_v2_f*/`, `development/results/learned/data_scaling.csv` |
| 8. Figures | `python development/eval/make_figures.py` | `deliverables/report/figures/` |
| 9. Demo clips | `python development/eval/make_demo_clips.py` | `deliverables/demo/*.wav` |

Seeds are fixed (data seed 0, training seed 42), so reruns reproduce the saved numbers.

![benchmark output](deliverables/screenshots/03_benchmark.png)
![figures](deliverables/screenshots/04_figures.png)
Steps 4–6 do not depend on step 1 if you keep the committed checkpoint.

Set `MOE_MANAGER=v2` to use the manager trained on multi-source data (CLI and benchmark; default v1).

Benchmark methods: `noisy` (input), `rnnoise` (baseline), `rnnoise_dry` (RNNoise + the same dry mix; fairer
baseline), `blind_emf` (EMF expert applied to everything, no manager; ablation), `legacy_oracle` (Week-4
pipeline), `moe_oracle` (ground-truth routing), `moe_manager` (manager, argmax), `moe_manager_nodry`
(no dry mix), `moe_manager_fb` (manager + confidence fallback; what the CLI uses), `moe_stream` (causal
streaming version), `moe_alt_fb` (MoE routed by the logistic-regression manager), `specgate` /
`specgate_default` (classical spectral gating on its own, tuned / library defaults); via `learned/run_benchmark.py`: `learned_gen_small`, `learned_gen_large`, `learned_spec_1..4`, `learned_moe_oracle`, `learned_moe_manager` (learned band-gain GRU experts).

Metrics: SI-SDR at 48 kHz; PESQ wideband after resampling to 16 kHz; STOI (pystoi).
RNNoise's 20 ms output delay is compensated inside the pipeline; the scorer
also checks the lag (reported as `lag`, should be 0).

## 6. A/B listening tool

```bash
python deliverables/demo/ab_cmp.py deliverables/demo/emf_0dB_rnnoise.wav deliverables/demo/emf_0dB_moe.wav
```
SPACE toggles A/B, P pauses, ←/→ seek 5 s, +/− zoom.
![A/B player](deliverables/screenshots/05_ab_player.png)

## 7. Repository layout

The repo has two top-level folders: `development/` holds the code, models and
raw results; `deliverables/` holds what gets handed in or demoed.

```
README.md, CHANGELOG.md, CLAUDE.md, requirements.txt
dataset/        README.md + MANIFEST.csv (audio gitignored; see section 3)
development/
  cleaning/     cleaner.py (CLI, offline MoE), experts.py, streaming.py (causal MoE), live.py (mic demo)
  training/     train_manager_split.py, compare_classifiers.py, manager_model.pth, mfcc_stats.npz
  eval/         data.py, metrics.py, benchmark.py, sweeps, make_figures.py, make_demo_clips.py
  learned/      band-gain GRU experts: bandgain.py, train_bandgain.py, data_v2.py (multi-source data), methods.py, run_benchmark.py, checkpoints[_v2]/
  results/      benchmark/ (scores + configs, RESULTS.md), manager_split/, ood_real/
  tools/        ab_cmp.py (A/B player), convert_to_48k.py, build_live_package.py
  legacy/       Week-4 scripts and features, kept for reference (see legacy/README.md)
  paths.py      DATA_ROOT ($MOE_DATA_ROOT or repo root): where scripts look for raw audio
deliverables/
  report/       final_report.tex, references.bib, figures/ (generated)
  demo/         A/B clips (generated, gitignored) + ab_cmp.py
  live_mode/    self-contained live-mic package (generated; see its README)
  presentation/ slides
  screenshots/  README screenshots (checklist in its README)
```

| Path | Purpose |
|---|---|
| `development/cleaning/cleaner.py` | CLI; manager inference; `denoise_control` and `denoise_moe` (one shared RNNoise, run-wise zero-phase pre-filters with context + crossfades, confidence fallback, dry mix) |
| `development/cleaning/experts.py` | Expert table with the reasons for each choice; adaptive buzz estimator (`estimate_buzz`) |
| `development/cleaning/streaming.py` | Causal frame-by-frame MoE (`StreamingMoE`, `denoise_stream`); latency budget in its docstring |
| `development/cleaning/live.py` | Live mic → headphones demo (sounddevice) |
| `development/training/train_manager_split.py` | Current manager training (time-region split, SNR/level augmentation) |
| `development/legacy/week4/` | Week-4 pipeline (`training_manager.py`, `extract_features.py`, `mix_noise.py`, ...), kept for reference; its random per-chunk split was leaky |
| `development/eval/legacy_experts.py` | Frozen Week-4 experts for before/after comparison |
| `development/tools/build_live_package.py` | Regenerates `deliverables/live_mode/` from the development code |
| `CHANGELOG.md` | Dated log of changes and results (AI-assisted work disclosed there) |

Audio lives only in `dataset/` (see section 3); the code finds it through
`development/paths.py` and `MOE_DATA_ROOT` (default: repo root).

## 8. Known limitations

- Our own data: one speaker and one recording session per noise type. The
  cross-source test adds 6 unseen speakers and other devices for keyboard and
  cabin noise, but its EMF and fan noise is synthetic.
- The v1 manager (default) fails on new speakers/devices (71 %); the v2
  manager (`MOE_MANAGER=v2`) reaches 91 % but its fallback catches little babble.
- The streaming version reacts to a noise change after 1.0–1.5 s and starts
  on the RNNoise fallback for the first second. Live microphone mode works in
  brief tests, but there was no time for a systematic evaluation in real noisy
  rooms; all streaming numbers come from files, timed frame by frame.
- Babble (other talkers) defeats both RNNoise and the MoE.
