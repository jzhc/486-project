# Changelog

## 2026-12-07 (g) — Submission layout: one dataset folder, README screenshots plan
AI-assisted (Claude Code).

- **`dataset/`**: all audio in one place (speech, noise, real-world clips, original mp3s, Week-4 mixes, public downloads), built by `development/tools/data_prep/organize_dataset.py` with hard links. The originals are untouched and still at their old paths; no extra disk space is used. `dataset/README.md` (sources, licences, splits) and `MANIFEST.csv` (size, duration, SHA-256) are tracked; the audio is not.
- **`development/paths.py`** defines every data file once. `eval/data.py`, `training/train_manager_split.py`, `learned/train_bandgain.py`, `learned/data_v2.py`, `eval/ood_real.py` and `tools/data_prep/fetch_external.py` read from it. Only `legacy/` still uses the old paths.
- **Check:** the standard test, the cross-source test and a v2 training sequence regenerate bit-identically from the new paths (max |diff| 0.0).
- `eval/ood_real.py` now writes its output WAVs to `deliverables/demo/real_world/` instead of next to the inputs.
- README: new data section, screenshot slots (`deliverables/screenshots/`, with a checklist of commands), cross-source results and limitations. Live package regenerated.
- Report: contribution (4), public data in the Data section, reproducibility paragraph, a draft AI-use paragraph for the author to rewrite.

## 2026-12-07 (f) — Data-scaling curve + paper section on cross-source results
AI-assisted (Claude Code). No new downloads.

- `MOE_V2_FRAC` (learned/data_v2.py, train_bandgain.py) keeps only a share of the external training sources; the 29k generalist was retrained at 10/25/50 % (same 4,800 sequences, 9,000 updates). Results: `results/learned/data_scaling.csv`, `results/benchmark/test_xsource_scaling/`, `test_scaling/`; figure `fig_data_scaling`.
- Cross-source mean SI-SDR: 0 % (v1) 6.84 → 10 % 10.05 → 25 % 10.18 → 50 % 10.22 → 100 % 10.36 dB. Leaving the single-recording regime gives almost all of the gain; only keyboard (real, varied clips) keeps rising to 50 %. Original-test mean drops 0.4 dB once and stays flat.
- Paper: new subsection "Generalization to unseen speakers and noise sources" (table, `fig_data_diversity`, `fig_data_scaling`), abstract/limitations/conclusion sentences, VCTK/ESC-50/DEMAND citations. Not compiled locally (no TeX); braces and environments balance.

## 2026-12-07 (e) — Manager retrained on multi-source data
AI-assisted (Claude Code).

- `training/train_manager_split.py --data v2`: same CNN and schedule, chunks from `learned/data_v2.py` (VCTK + audiobook speech, real + other-source noise, reverb/EQ/speed augmentation, also on clean-class chunks). Writes `training/manager_model_v2.pth`, `mfcc_stats_v2.npz`, `results/manager_split_v2/` (incl. cross-source confusion). The v1 checkpoint is unchanged and still the default.
- `cleaning/cleaner.py`: `MOE_MANAGER=v2` selects the v2 checkpoint and its own fallback threshold. Benchmark, CLI and tuning use the same setting.
- **Fallback threshold re-selected** (`eval/tune_fallback.py`, validation only, same ≤ 1 % rule, grid extended down to 0.3): 0.45 for v2. With v1's 0.90 the v2 manager sent 13 % of in-distribution chunks to RNNoise and lowered clean-speech SI-SDR on the standard test; that run was discarded.
- **Results:**
  - Manager cross-source accuracy 71 % → 90.6 % (clean speech of new speakers 25 % → 92 %; keyboard 83 % → 76 %). Validation accuracy is now 94.6 % on varied audio instead of ~100 % on the same recordings.
  - DSP MoE on cross-source audio: EMF 8.51 → 11.24 dB, cabin 12.36 → 13.12, keyboard 11.83 → 12.50, clean PESQ 3.13 → 4.24. It now beats RNNoise in every cross-source class.
  - Standard test is identical to v1.
  - Cost: the fallback catches less babble (validation 7 % vs 39 %); babble SI-SDR 1.14 → 0.67 dB (RNNoise −0.66).
- Figure `fig_data_diversity` now shows both managers.

## 2026-12-07 (d) — Multi-source data (VCTK, ESC-50, DEMAND, synthetic) and a cross-source test
AI-assisted (Claude Code). Motivation: every model so far saw one speaker and one ~5 min recording per noise, and was tested on later parts of the same recordings.

- **Downloads** (`development/tools/data_prep/fetch_external.py`, into `$DATA_ROOT/external/`, gitignored, 4.7 GB incl. zips): VCTK 0.92 (30 speakers × 80 sentences, read out of the 11.7 GB zip with HTTP range requests), ESC-50, DEMAND 48 kHz TBUS/TCAR/OOFFICE/PCAFETER. New dependency `remotezip`.
- **v2 data** (`development/learned/data_v2.py`): audiobook + VCTK speech; each noise class 50 % original recording / 50 % other source (DEMAND bus; ESC-50 typing; synthetic SMPS buzz; synthetic fan); augmentation with reverb, mic EQ tilt and noise speed change. Same number of sequences and updates as v1. Trainer flag `--data v2`; checkpoints `development/learned/checkpoints_v2/`.
- **Cross-source test set** (`build_xsource_set`, `run_benchmark.py --set xsource`): unseen VCTK speakers + unseen noise sources (DEMAND car, ESC-50 fold 5, held-out synthetic seeds). Results `results/benchmark/test_xsource/`, `test_learned_v2/`.
- **Results** (SI-SDR, mean −5…15 dB):
  - v1 learned models collapse on new sources (EMF/keyboard/fan only +0.4…1.7 dB over the input; v1 MoE fan −4.3 dB *below* the input).
  - v2 recovers +3.5…5.2 dB on those classes, costing 0.2–0.6 dB on the original-recording test.
  - Manager accuracy on cross-source audio: 71 % (clean speech of new speakers 25 %). Its 100 % was a same-recording result.
  - v2 specialists with oracle routing beat the v2 generalist on EMF/keyboard/fan by +0.3…0.7 dB, but not on cabin (−1.0); with the real manager the gain mostly disappears. The 107k generalist is the best learned model on new sources.
  - RNNoise remains the most robust at −5/0 dB; learned v2 wins from 10 dB up; the DSP MoE is ≥ RNNoise in every cross-source class.
- Figure `fig_data_diversity`; RESULTS.md section. Paper not updated yet (on hold per user).
- Caveat: EMF and fan cross-source noise is synthetic.

## 2026-12-07 (c) — Learned experts: specialists vs generalists
AI-assisted (Claude Code). Adds a learned version of the MoE, to test whether *learned* specialization helps and whether it is just more parameters.

- **Model** (`development/learned/bandgain.py`): a small RNNoise-style band-gain GRU (32 mel bands, 960/480 STFT, ideal-band-gain target, MSE on sqrt gains).
- **Training** (`development/learned/train_bandgain.py`): 2 s mixtures from the train time regions only (1200 per noise), validation from the manager-val regions, seed 7. Six models, each with the same 9,000 Adam updates and best-validation checkpoint: `gen_small` (29k params, all noises), `gen_large` (107k, all noises; ≈ the 4 specialists' combined 117k), `spec_1..4` (29k, one noise each). Checkpoints in `development/learned/checkpoints/` (~1 MB total), histories in `development/results/learned/`.
- **Benchmark** (`development/learned/methods.py`, `run_benchmark.py`; results `results/benchmark/test_learned/`): same seeded test set and metrics as every other method.
  - Learned MoE (manager-routed specialists) vs same-size generalist: wins 37/40 single-noise items, but only +0.08…+0.22 dB SI-SDR; −0.16 dB on switching audio.
  - vs the 107k generalist: ≈ tie on keyboard/fan, +0.12 dB on EMF/plane. Most of the specialist edge is parameter count.
  - Specialization matrix: specialists are +0.1…0.2 dB on their own noise and −1…−12 dB on others.
  - All learned models beat RNNoise on average (+0.9…1.8 dB) but lose at −5/0 dB; the DSP MoE stays best at low SNR and on EMF (12.60 vs 10.26 dB).
- Bug caught during the run: crossfade weights lost mass in the first/last 5 ms, so "pass-through" clean items scored 48 dB instead of exact; fixed by normalizing the weights.
- New figure `fig_learned` (make_figures.py), RESULTS.md section, paper subsection + table + abstract/conclusion sentences, GRU citation.
- Not done (time): unseen-noise test of the learned models, streaming versions, hyperparameter tuning.

## 2026-12-07 (b) — Streaming compute cut + code cleanup
AI-assisted (Claude Code). No change to any offline result.

- **Streaming compute** (`cleaning/streaming.py`): the per-frame cost went from 0.92 to 0.77 ms per 10 ms frame (one M3 Pro core, frames back to back).
  - The 50 Hz FIR is computed once and shared: the EMF notches run on its output.
  - The bypass path is a delay line instead of a 1023-tap convolution.
  - The weight smoothing is vectorised.
  - RNNoise itself is 0.49 ms of the 0.77 ms. That is the floor for this wrapper; an earlier estimate of 0.05 ms was a measurement mistake (re-fed an already-silenced buffer).
- **Bug fix found by the check:** the old streaming EMF-filter update fed the current frame twice when warming the new filter. Streaming EMF improved 11.68 → 11.93 dB / 2.55 → 2.57 PESQ, and switching 10.28 → 10.30 dB. All other streaming classes are bit-identical.
- **Cleanup:**
  - One MFCC implementation (`cleaner.mfcc_features`) for training, eval and inference.
  - One `DATA_ROOT` definition (`development/paths.py`) instead of 14 copies.
  - Week-4 scripts and features moved to `development/legacy/week4/` (with a README).
  - Removed unused `torchvision`, `torchaudio` and `thop` from requirements.
  - The pause gate was kept: `eval/sweep_experts.py` still uses it to reproduce the reported "no effect" result.
- **Check:** full test and unseen-noise benchmarks re-run (`test_v4/`, `test_ood_v4/`). Every method is bit-identical to `test_v3/`, `test_alg2/` and their OOD runs, except `moe_stream` (bug fix above).
- Figures, demo clips and `deliverables/live_mode/` regenerated.

## 2026-12-07 — Second algorithms: manager classifier comparison + classical denoising baseline
AI-assisted (Claude Code). Course requirement: try at least two algorithms and compare them.

- **Classifier comparison** (`development/training/compare_classifiers.py`): logistic regression, RBF SVM, random forest, gradient boosting, MLP and a soft-vote ensemble, on exactly the CNN's leak-free training chunks. Inputs are 160 engineered features (mean/std of MFCCs and their deltas); hyperparameters were chosen on validation.
  - **Accuracy:** every model is ≥ 98.7 % accurate in −10…20 dB. Logistic regression (805 params) reaches 99.56 % val vs the CNN's 99.68 %.
  - **Unseen noise:** the CNN flags 39 % of unseen babble at the 1 % fallback threshold; the others flag 4–16 %.
  - **End to end:** MoE routed by logistic regression (`moe_alt_fb`) scores identically to the CNN-routed MoE on known noise and on pink noise. The CNN is kept for its better out-of-distribution detection.
- **Classical denoising baseline** (`eval/sweep_specgate.py`; methods `specgate`, `specgate_default`): spectral gating (noisereduce) on its own.
  - At library defaults it is worse than the noisy input. Tuned on validation (stationary, 75 %), it improves PESQ over the input but stays 3–5 dB SI-SDR behind RNNoise.
  - It is the best method on unseen babble, because it changes the signal least.
- **DeepFilterNet:** not installable (no prebuilt package; building needs Rust). Noted in the paper as future work.
- **Docs:** new figure `fig_classifiers`; new sections in RESULTS.md and the paper (classifier table, figure, classical-baseline subsection, new references); README reproduction steps 7b/7c.

## 2026-12-06 (e) — Repo split into development/ and deliverables/
AI-assisted (Claude Code). No algorithm or result changes.

- `development/`: all code, models and raw results (`cleaning/`, `training/`, `eval/`, `results/`, `tools/`).
- `deliverables/`: `report/` (paper + generated figures), `demo/` (A/B clips + player), `live_mode/` (self-contained live-mic package, regenerated by `development/tools/build_live_package.py`).
- Raw audio was **not moved**: it stays under the repo root at its old paths. Scripts default to `DATA_ROOT` = `$MOE_DATA_ROOT` or the repo root.
- Removed: two duplicate copies of `ab_cmp.py` (one kept in `development/tools/`, one copy in `deliverables/demo/`), tracked `__pycache__/` and `.DS_Store` files.
- Check: re-ran the test benchmark (RNNoise + MoE) under the new layout; every per-item score is identical to `test_v3`. The live package was run from an isolated copy outside the repo.

## 2026-12-06 (d) — Dry mix, adaptive EMF comb, streaming + live mode (pipeline v3)
AI-assisted (Claude Code). All choices made on the validation split; test run `results/benchmark/test_v3/`.

- **SNR-adaptive dry mix** (`cleaner.dry_share`, `ExpertSpec.dry_max`): output = (1−b)·RNNoise + b·(pre-filtered input). b ramps 0 → 0.1 as the estimated chunk SNR goes −3 → +3 dB. Fixes RNNoise's over-suppression at high SNR. Keyboard keeps b = 0 (dry mix cost PESQ on validation). Sweep: `eval/sweep_dry.py` → `dry_sweep/`.
- **Adaptive EMF comb** (`experts.estimate_buzz`, `make_adaptive_comb`): the EMF expert finds the buzz fundamental from the audio (harmonic-sum search on a Welch PSD) instead of assuming 840 Hz, and notches only harmonics ≥ 10 dB above the floor. Ties the fixed comb on validation; on test EMF frequency-shifted ×0.8/×1.15 it gets 13.16 dB / 2.78 PESQ vs 12.39 / 2.34 for the fixed comb (`eval/sweep_adaptive_comb.py`).
- **Tried and rejected:** Wiener post-filter after RNNoise (≤ +0.05 dB), RNNoise twice (−2.6 to −2.9 dB) (`eval/sweep_stationary.py`).
- **Streaming version** (`cleaning/streaming.py`): causal, 10 ms frames, ~41 ms algorithmic latency. A causal IIR high-pass wrecked speech phase (clean speech 7 dB SI-SDR against itself), so the high-pass is a 1023-tap linear-phase FIR. Manager every 0.5 s on the trailing 1 s with 2-decision hysteresis. Buzz estimate runs on a background thread; manager/librosa warmed up in the constructor. Timing: mean 2.8 ms per 10 ms frame, max 14 ms.
- **Live demo** (`cleaning/live.py`, adds `sounddevice` to requirements): mic → headphones with MoE / RNNoise / bypass modes. Not yet tested with a real mic.
- **Benchmark:** new methods `rnnoise_dry` (fairer baseline), `moe_manager_nodry`, `moe_stream`.
- **Results (test, mean over −5…15 dB, MoE vs RNNoise):** EMF +3.49 dB / +0.52 PESQ (v2: +2.9 / +0.44); plane +0.69 / +0.13 (v2: +0.38 / +0.03); fan +0.28 / 0.00 (v2: tie); keyboard +0.60 / +0.02 (unchanged); switching 11.01 dB / 2.45 (v2: 10.82 / 2.37). Streaming: EMF 11.68 / 2.55, beats RNNoise in every class.
- **Honest ablation finding:** because the adaptive comb only notches tones it finds, applying the EMF expert to all audio ("blind") nearly matches MoE on noisy audio and has higher SI-SDR on keyboard/plane. Routing's measurable value: clean speech (PESQ 4.64 vs 4.17), keyboard PESQ, switching audio.
- Figures and demo clips regenerated from v3 (demo now includes `*_moe_stream.wav`). RESULTS.md, README.md rewritten for v3.

## 2026-12-06 (c) — Confidence fallback, unseen-noise tests, figures, demo, README, paper draft
AI-assisted (Claude Code).

- **Confidence fallback** (`cleaning/cleaner.py`): chunks whose top manager probability is < 0.90 go to plain RNNoise. Threshold chosen by `eval/tune_fallback.py` on validation (largest with <= 1 % in-distribution fallback; 0.9 %). The CLI now uses it by default.
- **Unseen-noise test set** (`eval/data.py build_ood_set`): pink noise and 5-talker babble. Test: pink PESQ-WB vs RNNoise −0.198 without fallback → −0.015 with it. Babble defeats every method (RNNoise output is worse than its input). On known noise the fallback changes no score (`test_final_fallback/`).
- **Real-world clips** (`eval/ood_real.py`): routing stats for the driving / street-interview recordings, plus new output WAVs (`out_rnnoise_v2.wav`, `out_moe_v2.wav`) written next to the inputs. Street interview: 57 % of chunks fall back.
- **Figures** (`eval/make_figures.py` → `results/figures/`): SNR improvement curves, routing ablation, manager stress test + fallback sweep, unseen-noise bars, EMF spectrogram. Generated from saved CSVs; palette validated for colour-vision deficiency.
- **Demo clips** (`eval/make_demo_clips.py` → `results/demo/`, gitignored): EMF 0/10 dB, keyboard 5 dB, switching, clean speech; noisy / RNNoise / MoE / clean versions of each.
- **README.md**: setup, data layout, splits, one command per result, A/B tool. Replaces the one-line README.
- **report/final_report.tex + references.bib**: full final-paper draft (ACM sigconf) built from the results. Needs the author's own revision, screenshots, and an AI-use statement.
- Measured: manager CNN 0.36 ms + MFCC 1.4 ms per 1 s chunk (one core), 32,485 params, 9.6 MMACs.

## 2026-12-06 (b) — Leak-free manager retraining
AI-assisted (Claude Code). Approved by user: change of train/test split definition.

- New `training/train_manager_split.py`: train/val/test split by *time region* of each recording (noise 0-70 / 70-80 / 80-100 %; audiobook speech in disjoint regions). Fresh random 1 s excerpts per chunk, SNR ~ U(-5, 20) dB, speech level ~ U(-35, -15) dBFS, MFCC z-score fit on train only. 15k train / 2.5k val chunks, 30 epochs, seed 42, same CNN architecture.
- `training/manager_model.pth` / `mfcc_stats.npz` replaced; Week-4 versions kept as `*_week4.*`. `training_manager.py` marked superseded.
- Results: val 99.7 %, test 100 % (1,320 held-out chunks, -5..15 dB). Stress test (`eval/manager_snr_curve.py`): >= 98 % for every class from -10 to 20 dB; degrades at 25+ dB, erring almost only toward clean_speech. Week-4 manager on the same chunks: 35-50 % at 20 dB, and confused noise classes with each other.
- MoE with the retrained manager now equals oracle routing on every test item (`results/benchmark/test_final_manager_v2/`), removing the earlier "manager-routed scores are optimistic" caveat.
- Remaining limitation: test noise is a later part of the same recording session, not a new session/device.

## 2026-12-06 — Evaluation harness, routing-pipeline fixes, expert re-selection
Work done with Claude Code (AI-assisted); numbers below are from `eval/` runs saved in `results/benchmark/`.

**Added**
- `eval/` benchmark: reproducible held-out mixtures from seed + config (`data.py`), SI-SDR / PESQ-WB (16 kHz) / STOI (`metrics.py`), runner (`benchmark.py`), validation-only sweeps (`sweep_experts.py`, `sweep_emf_notch.py`). `eval/legacy_experts.py` is a frozen copy of the Week-4 experts for before/after comparison.
- `requirements.txt` (adds `pesq`, `pystoi`, `pandas`).
- Ablations: plain RNNoise, one expert applied blindly (no manager), oracle routing, manager routing.

**Fixed (Week-4 MoE pipeline bugs found by the harness)**
- Timeline jump on route changes: passthrough had 0 delay, RNNoise experts 20 ms (960 samples). Now RNNoise delay is compensated in both control and MoE outputs.
- Stale RNNoise state: each expert had its own RNNoise, so switching to an expert replayed ~20 ms of audio from that expert's previous chunk. Now one shared RNNoise runs over the whole stream.
- Gate smoothing used zero-padded `np.convolve(mode="same")` per 1 s chunk, which dipped gain to 0.5 at every chunk edge. Smoothing now runs over the whole stream with edge padding.
- Zero-phase filters restarted every 1 s. Now each run of same-class chunks is filtered with 1 s of real context on each side, and runs are crossfaded (20 ms).
- Effect (validation, switching audio): SI-SDR 1.73 -> 10.63 dB (RNNoise 10.17), STOI 0.889 -> 0.950.

**Changed experts (chosen on validation split only; rule in `results/benchmark/expert_sweep/selection.json`)**
- Keyboard: desk-EMF notch comb removed (it cut speech harmonics; -0.75 dB vs RNNoise) -> 50 Hz HPF + RNNoise.
- Fan: no candidate beat RNNoise -> falls back to plain RNNoise.
- EMF: dropped 60/120/180 Hz notches, comb Q 35 -> 100 (+1.7 dB SI-SDR on validation).
- Pause gate disabled everywhere: no measurable effect. Spectral gating (noisereduce) and HPSS pre-stages were tested and rejected (large SI-SDR losses).
- Disclosure: the EMF Q sweep was motivated by seeing EMF lose SI-SDR at high SNR in a first test-split run; the Q value itself was chosen on validation only.

**Results (test split, mean over -5..15 dB, MoE-manager vs RNNoise)**
- EMF +2.9 dB SI-SDR, +0.42 PESQ, +0.027 STOI; keyboard +0.6 dB; plane +0.4 dB; fan tie; clean speech PESQ 4.64 vs 3.81; switching +1.0 dB, +0.17 PESQ. MoE >= RNNoise on SI-SDR in every class x SNR cell. Full tables: `results/benchmark/RESULTS.md`.

**Known limitations / not done**
- Manager not retrained in this entry (done in entry (b) above).
- Single speaker (one audiobook narrator) in train, val and test.
- The midterm's 99.33% / 4,965-parameter figures come from `training/report_audit.py`'s smaller model, not the deployed one.
