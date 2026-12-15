# CLAUDE.md — MoE Audio Routing for RNNoise (486 Project)

Read this file before you do anything else in this repo.

## Research question

Can a Mixture-of-Experts (MoE) routing system do better than the generalist
RNNoise baseline on specific noise types? The goal is better noise
reduction while keeping speech fidelity the same or better.

- **Control:** plain RNNoise through the `pyrnnoise` package.
- **Treatment:** a lightweight "manager" classifier labels each chunk of
  incoming audio by noise type. The chunk then goes to a specialized
  "expert" denoiser for that type.
- **Deliverable:** a working pipeline, a quantitative comparison against the
  baseline, a final report, and a presentation (class project, weekly reports).

## Current state (as of end of Week 4)

**Data**
- Clean speech comes from open-source corpora.
- Noise sources:
  - plane ambiance (from YouTube)
  - mechanical keyboard (self-recorded)
  - EMF/SMPS interference (self-recorded)
  - fan hum (self-recorded)
- The manager has 5 classes. The reports name only 4 noise types. Check in
  the code whether the 5th class is clean/no-noise and record it here.
- All audio is resampled to **48 kHz mono**.
- Speech and noise are mixed at true dB-scaled SNRs. Keyboard levels were
  recalibrated to realistic values.

**Manager**
- A PyTorch CNN on 40-band MFCCs, computed per 1.0 s chunk.
- It reports 100% test accuracy on all 5 classes. See *Validity risks*.

**Routing engine**
- Chunk-level (1.0 s) routing. It runs at about 17× real time (under 18 s
  for a 5-minute file).

**Experts known so far**
- Zero-phase filtering with `scipy.signal.filtfilt`, which replaced forward
  IIR filters. The goal was to keep F0 and the warmth of speech.
- A high-order zero-phase harmonic comb filter for SMPS PWM buzz: 840 Hz
  and its harmonics, up to about 18.5 kHz.
- Not yet documented: whether experts are RNNoise + post-filter, separately
  trained RNNoise models, or pure DSP. Find out from the code and record it.

**Tooling**
- A Pygame A/B visualizer with synchronized playback and waveforms.
  Sample-rate locking and channel flanging bugs are fixed.
- `test_io.py` is the original frame-by-frame I/O pipeline.

## Hard constraints

- RNNoise only works on **48 kHz** input: 480-sample (10 ms) frames. Any
  other rate fails or gives garbage. Assert the sample rate at every entry
  point.
- Keep the baseline and the MoE path on the **same** preprocessing and test
  files. Otherwise the comparison is invalid.
- Never overwrite raw recordings. Generated mixtures must be reproducible
  from a seed and a config.

## Week 5 milestones (current plan)

1. **Multi-SNR benchmark.** Sweep −5 dB to +15 dB. Report:
   - manager accuracy per class and per SNR
   - PESQ, STOI, and SI-SDR improvement, MoE vs RNNoise baseline
2. **Out-of-distribution test.** Run real-world audio the model never saw
   (vehicle footage, street interviews). Report what the manager predicts
   and how output quality holds up.
3. **Streaming prototype.** Ring buffer with overlap-add crossfading, for
   live mic input without artifacts at block boundaries.
4. **Packaging.**
   - Clean up the repo and remove diagnostic scripts.
   - Document the architecture, the CLI, and the results for the final
     report.

## Validity risks — address these, don't paper over them

- **100% accuracy is a red flag.** Most likely cause: chunks from the same
  source recording ended up in both train and test. Split by **source
  recording**, not by chunk, then re-measure. Also check accuracy at low SNR
  and on overlapping noise types.
- **Ablation is missing.** If MoE wins, is it the *routing* or just the
  *extra DSP*? Run all three:
  - RNNoise
  - RNNoise + all experts applied blindly (no manager)
  - full MoE
  - Add oracle routing (ground-truth labels) to bound the manager's
    contribution.
- **Metric caveats:**
  - PESQ supports only 8 kHz and 16 kHz. Resample to 16 kHz and use
    wideband mode.
  - `pystoi` resamples internally.
  - SI-SDR can be computed at 48 kHz.
  - Report per-class and per-SNR numbers, not only a global mean.
- **Earlier claim to correct.** Week 4 says "objective metrics" confirmed
  that MoE beats the baseline. Week 5 is when PESQ/STOI/SI-SDR get added.
  Find out which metrics were actually used and correct the claim if needed.
- **Scope drift.** The original framing was "sudden, erratic noises". Plane,
  fan, and EMF are mostly stationary; only keyboard is transient. Either
  re-frame in the report or add transient classes (door slam, dog bark,
  clap).

## Streaming gotchas

- `filtfilt` is **non-causal**: it needs the whole block, both forward and
  backward. In streaming it costs at least one block of latency. Choose one:
  - block-wise filtfilt with overlap-add, accepting the latency
  - a causal linear-phase FIR (constant group delay)
  - an accepted causal IIR

  Write down the latency budget.
- 1.0 s manager chunks against 10 ms RNNoise frames means routing lags by up
  to 1 s. Consider:
  - a sliding classification window with hysteresis or a confidence
    threshold
  - crossfading between experts when the route changes, to avoid clicks

## How to work here

1. **Explore first.** Map the repo and fill in the *Repo map* section below:
   entry points, data dirs, model checkpoints, configs, the CLI.
2. Use the project's Python venv. Add new dependencies to the requirements
   file. Likely needed: `pesq`, `pystoi`.
3. Keep diffs small and reviewable. Explain non-obvious DSP or ML changes in
   a comment or in the commit message.
4. Ask before deleting data, checkpoints, or large files, and before changing
   the train/test split definition.
5. Fix random seeds, and save every experiment config together with its
   results (CSV or JSON) under a results directory. Tables and plots for the
   report get generated from those files.
6. Append a short dated entry to `CHANGELOG.md` for each session: what
   changed, why, and its results. The user writes weekly reports from it and
   discloses AI-tool use.
7. The user is a CompE student building skill in DSP and embedded work. When
   a design decision has real trade-offs (causal vs zero-phase, chunk size,
   classifier features), lay out the options and reasoning before
   implementing.

## Repo map

**Layout (2026-12-07):** code lives in `development/`, hand-in material in `deliverables/`, audio in `dataset/`
(gitignored audio; `dataset/README.md` + `MANIFEST.csv` tracked). `dataset/` holds hard links to the raw files at their
old working paths (`sample data/`, `training/<noise>/`, `results/<clip>/`, `misc/`), built by
`development/tools/data_prep/organize_dataset.py`; downloads in `dataset/external/`. All file locations are defined once in
`development/paths.py` (relative to `DATA_ROOT` = `$MOE_DATA_ROOT` or the repo root). Only `development/legacy/` still uses old paths.

Filled in 2026-12-06. `*.wav`/`*.mp3` and `rnnoise_env/` are gitignored, so
the audio exists only in the main checkout, not in git or worktrees.

| Path | Purpose |
|------|---------|
| `development/cleaning/cleaner.py` | **CLI entry point.** `python development/cleaning/cleaner.py -i in.wav -o out.wav -m control\|custom`. `control` = plain RNNoise; `custom` = MoE. Single definition of `ManagerCNN` and of the MFCC features (`mfcc_features`), used by training, eval and inference. Asserts 48 kHz. Also exposes `denoise_control(audio)` and `denoise_moe(audio, labels=None)` (one shared RNNoise, delay-compensated). |
| `development/cleaning/experts.py` | Expert specs (`ExpertSpec`: pre-filter, RNNoise on/off, gate on/off, `dry_max`) + `build_experts()`; `estimate_buzz` / `make_adaptive_comb` (EMF expert finds its own buzz f0). |
| `development/cleaning/streaming.py` | Causal streaming MoE (`StreamingMoE.process(480 samples)`, `denoise_stream`). Linear-phase FIR HPF, causal notches, 2-decision hysteresis, background buzz thread. ~41 ms latency; budget in docstring. |
| `development/cleaning/live.py` | Live mic demo via `sounddevice` (`--mode moe|rnnoise|bypass`, `--record`). Not yet tried with a real mic. |
| `development/eval/` | Benchmark harness: `data.py` (seeded val/test mixtures), `metrics.py` (SI-SDR, PESQ-WB, STOI), `benchmark.py` (runner + ablations), `sweep_experts.py` / `sweep_emf_notch.py` (validation-only tuning), `legacy_experts.py` (frozen Week-4 experts), `sweep_dry.py` / `sweep_adaptive_comb.py` / `sweep_stationary.py` (v3 selection), `ood_real.py`, `make_figures.py`, `make_demo_clips.py`. Current test run: `results/benchmark/test_v4/` (+ `test_ood_v4/`). Data come from `DATA_ROOT` in `development/paths.py` (`$MOE_DATA_ROOT` or repo root); override with `--data-root`. |
| `development/results/benchmark/` | Saved scores + configs; `RESULTS.md` has the report tables. |
| `deliverables/report/figures/` | Report figures from `development/eval/make_figures.py`. |
| `deliverables/demo/` | A/B clips from `development/eval/make_demo_clips.py` (gitignored WAVs) + `ab_cmp.py`. |
| `deliverables/live_mode/` | Self-contained live-mic package, generated by `development/tools/build_live_package.py`. Never edit by hand. |
| `deliverables/report/` | Final paper draft (`final_report.tex`, `references.bib`). |
| `README.md` | Setup + reproduction commands (course deliverable). |
| `requirements.txt` | Dependencies (incl. `pesq`, `pystoi`, `pandas`). |
| `development/legacy/week4/mix_noise.py` | Mixes speech + noise at one fixed SNR per class (`CLASS_CONFIGS`). Deterministic, no seed needed. |
| `development/legacy/week4/extract_features.py` | 1 s chunks → 40×94 MFCCs (hop 512). Writes `X_features.npy`, `y_labels.npy`, `mfcc_stats.npz` (one **global scalar** mean/std, fit on all data incl. test), `class_map.txt`. |
| `development/training/train_manager_split.py` | **Current** manager training: time-region split, random SNR/level augmentation. Results in `development/results/manager_split/`. |
| `development/learned/` | Learned experts (2026-12-07 (c)): `bandgain.py` (32-band GRU band-gain model, STFT 960/480), `train_bandgain.py` (`--prepare` cache in `learned/_cache/`, gitignored; `--model gen_small|gen_large|spec_1..4`, equal 9k-update budget), `methods.py` + `run_benchmark.py` (registers `learned_*` methods into the shared harness). Checkpoints in `learned/checkpoints/`, results `results/learned/`, `results/benchmark/test_learned/`. |
| `development/learned/data_v2.py`, `development/tools/data_prep/fetch_external.py` | v2 multi-source data (2026-12-07 (d)): VCTK/ESC-50/DEMAND in `$DATA_ROOT/external/` (gitignored, main checkout only) + synthetic EMF/fan + augmentation; `build_xsource_set` = cross-source test (unseen speakers/sources). `train_bandgain.py --data v2` → `learned/checkpoints_v2/`. |
| `development/training/compare_classifiers.py` | Second-algorithm study: CNN vs logreg/SVM/RF/GBoost/MLP/ensemble on the same leak-free chunks (160 MFCC summary features). Writes `results/classifier_compare/` and `training/manager_alt.joblib` (selected: logreg). Feature cache in `results/classifier_compare/_cache/` (gitignored). |
| `development/legacy/week4/training_manager.py` | (Superseded, leaky) Week-4 trainer of the ManagerCNN (3 conv + BN, ~32.5k params, 20 epochs, bs 32). Random per-chunk 80/20 split, seed 42 for the split only. |
| `development/training/manager_model.pth`, `mfcc_stats.npz`, `class_map.txt` | Committed checkpoint (`*_week4.*` = old checkpoint, used by `eval/manager_snr_curve.py`). Week-4 `X_features.npy` / `y_labels.npy` are in `development/legacy/week4/`. |
| `training/report_audit.py` *(untracked, repo root; not moved)* | Generates the midterm figure. Uses a **different, smaller CNN** (2 conv, no BN, 4,965 params, 10 epochs) than the deployed model. |
| `training/report_assets/` *(untracked, repo root; not moved)* | Midterm LaTeX, bib, `fig_manager_results.png`. |
| `training/audiobook_plane/` (repo root, audio) | `clean_speech_5min.wav`, `training_mix_1.wav`. `imagefy.py` (obsolete) moved to `development/legacy/week4/`. |
| `training/{emf_static,keyboard_clicks,fan_hum}/` (repo root, audio only) | Raw noise recordings + training mixes; `keyboard_clicks/test_*.wav` are scratch comparisons. |
| `sample data/` | `audiobook_48k.wav` (1.7 GB source), plane/fan noise (audio only; its scripts moved to `development/tools/data_prep/`). |
| `development/tools/` | `ab_cmp.py` (A/B player, single copy), `convert_to_48k.py`, `build_live_package.py`. Old `cut_5m.py` / `merge.py` are in `development/legacy/week4/data_prep/`. |
| `results/test_{emf,fan,keyboard}_{control,custom}.wav` *(untracked)* | 5-min outputs; same length as the training mixes, so probably processed from **training data**. |
| `results/{driving,street interview}/` | OOD clips (`noisy_input.wav`, `cleaned_output.wav` from Nov 1, i.e. pre-MoE). Audio only. |

| `misc/` *(untracked)* | Original mp3s (audiobook, plane). |
| `rnnoise_env/` | Python 3.12 venv: torch 2.14, librosa 1.0, pyrnnoise 0.4.5. **No `pesq`/`pystoi`.** `pesq`, `pystoi`, `pandas` installed 2026-12-06. |

`test_io.py` (mentioned above) is no longer in the repo.

## Answers found in the code

- **5th class:** class 0 = `clean_speech` (no noise), routed to a passthrough.
- **Experts are DSP pre-filter + the one pretrained RNNoise** (no retrained
  models). Current table and why: docstring of `cleaning/experts.py`,
  `CHANGELOG.md` 2026-12-06.
- **"Objective metrics" claim:** there is no PESQ/STOI/SI-SDR or any metric
  code in the repo. The midterm's quality claims rest on listening tests and
  spectral inspection. Correct the claim.

## Known issues (2026-12-06)

- **Manager and new sources** (2026-12-07 (d)/(e)): v1 manager 71 % chunk accuracy on the cross-source test (clean speech of new speakers 25 %). v2 manager (`--data v2`, `training/manager_model_v2.pth`, `MOE_MANAGER=v2`, fallback 0.45) reaches 90.6 % and is identical on the standard test, but its fallback catches little babble. v1 is still the default; switching the default is the user's call.

- Manager: retrained leak-free 2026-12-06 (`training/train_manager_split.py`,
  time-region split). Still one recording session per noise class, so it is
  not tested across devices/sessions. `training_manager.py` is the old leaky
  script; do not use it.
- Midterm numbers (4,965 params, 0.216 ms, 99.33%) are from
  `report_audit.py`'s smaller model, not the deployed ~32.5k-param model.
- v3 pipeline (2026-12-06 (d)): SNR-adaptive dry mix (`cleaner.dry_share`) and adaptive EMF comb. Ablation shows blind adaptive comb is nearly as good as MoE on noisy audio; routing's value is mostly clean-speech protection and per-class dry mix. State this honestly in the report.
- Fixed 2026-12-06: chunk-boundary bugs, stale RNNoise state, missing delay
  compensation, harmful keyboard/powerline notches (see CHANGELOG.md).

## Open questions for the user

- Is real-time streaming a required deliverable, or a stretch goal?
- What is the final report and presentation due date?
- OK to change the train/test split (time-block split now, new recordings later)?
