# Changelog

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
- Manager not retrained; its training noise overlaps the test noise region, so manager-routed scores are optimistic (oracle scores are not). Retraining on a time-split needs sign-off (changes the train/test split).
- Single speaker (one audiobook narrator) in train, val and test.
- The midterm's 99.33% / 4,965-parameter figures come from `training/report_audit.py`'s smaller model, not the deployed one.
