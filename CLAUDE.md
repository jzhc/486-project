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

Filled in 2026-12-06. `*.wav`/`*.mp3` and `rnnoise_env/` are gitignored, so
the audio exists only in the main checkout, not in git or worktrees.

| Path | Purpose |
|------|---------|
| `cleaning/cleaner.py` | **CLI entry point.** `python cleaning/cleaner.py -i in.wav -o out.wav -m control\|custom`. `control` = plain RNNoise; `custom` = MoE. Contains a copy of `ManagerCNN` (must match `training/training_manager.py`). Asserts 48 kHz. Also exposes `denoise_control(audio)` and `denoise_moe(audio, labels=None)` (one shared RNNoise, delay-compensated). |
| `cleaning/experts.py` | Expert specs (`ExpertSpec`: pre-filter, RNNoise on/off, gate on/off) + `build_experts()`. |
| `eval/` | Benchmark harness: `data.py` (seeded val/test mixtures), `metrics.py` (SI-SDR, PESQ-WB, STOI), `benchmark.py` (runner + ablations), `sweep_experts.py` / `sweep_emf_notch.py` (validation-only tuning), `legacy_experts.py` (frozen Week-4 experts). Run with `--data-root` pointing at the checkout that holds the WAVs. |
| `results/benchmark/` | Saved scores + configs; `RESULTS.md` has the report tables. |
| `requirements.txt` | Dependencies (incl. `pesq`, `pystoi`, `pandas`). |
| `training/mix_noise.py` | Mixes speech + noise at one fixed SNR per class (`CLASS_CONFIGS`). Deterministic, no seed needed. |
| `training/extract_features.py` | 1 s chunks → 40×94 MFCCs (hop 512). Writes `X_features.npy`, `y_labels.npy`, `mfcc_stats.npz` (one **global scalar** mean/std, fit on all data incl. test), `class_map.txt`. |
| `training/train_manager_split.py` | **Current** manager training: time-region split, random SNR/level augmentation. Results in `results/manager_split/`. |
| `training/training_manager.py` | (Superseded, leaky) Week-4 trainer of the ManagerCNN (3 conv + BN, ~32.5k params, 20 epochs, bs 32). Random per-chunk 80/20 split, seed 42 for the split only. |
| `training/manager_model.pth`, `mfcc_stats.npz`, `class_map.txt`, `X_features.npy`, `y_labels.npy` | Committed checkpoint and features. |
| `training/report_audit.py` *(untracked)* | Generates the midterm figure. Uses a **different, smaller CNN** (2 conv, no BN, 4,965 params, 10 epochs) than the deployed model. |
| `training/report_assets/` *(untracked)* | Midterm LaTeX, bib, `fig_manager_results.png`. |
| `training/audiobook_plane/` | `clean_speech_5min.wav` (the only speech source), `training_mix_1.wav`, `imagefy.py` (obsolete 2-class feature extractor), `ab_cmp.py`. |
| `training/{emf_static,keyboard_clicks,fan_hum}/` | Raw noise recordings + training mixes; `keyboard_clicks/test_*.wav` are scratch comparisons. |
| `sample data/` | `audiobook_48k.wav` (1.7 GB source), plane/fan noise, `cut_5m.py`, `merge.py` (superseded by `mix_noise.py`). |
| `audio-convert/convert.py` | One-off librosa resample to 48 kHz (hardcoded filenames). |
| `results/test_{emf,fan,keyboard}_{control,custom}.wav` *(untracked)* | 5-min outputs; same length as the training mixes, so probably processed from **training data**. |
| `results/{driving,street interview}/` | OOD clips (`noisy_input.wav`, `cleaned_output.wav` from Nov 1, i.e. pre-MoE) + identical copies of `ab_cmp.py`. |
| `*/ab_cmp.py` | Pygame A/B visualizer (3 identical copies; only default filenames differ). |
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

- Manager: retrained leak-free 2026-12-06 (`training/train_manager_split.py`,
  time-region split). Still one recording session per noise class, so it is
  not tested across devices/sessions. `training_manager.py` is the old leaky
  script; do not use it.
- Midterm numbers (4,965 params, 0.216 ms, 99.33%) are from
  `report_audit.py`'s smaller model, not the deployed ~32.5k-param model.
- Fixed 2026-12-06: chunk-boundary bugs, stale RNNoise state, missing delay
  compensation, harmful keyboard/powerline notches (see CHANGELOG.md).

## Open questions for the user

- Is real-time streaming a required deliverable, or a stretch goal?
- What is the final report and presentation due date?
- OK to change the train/test split (time-block split now, new recordings later)?
