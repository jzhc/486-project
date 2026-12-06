# Demo clips

Short A/B clips cut from held-out test items. Each scenario has five versions:

| suffix | content |
|---|---|
| `_noisy` | input |
| `_rnnoise` | plain RNNoise (baseline) |
| `_moe` | MoE, offline |
| `_moe_stream` | MoE, causal streaming version |
| `_clean` | clean reference |

Scenarios:

| scenario | content |
|---|---|
| `emf_0dB`, `emf_10dB` | power-supply buzz, the biggest win |
| `keyboard_5dB` | mechanical keyboard |
| `switching` | noise type changes every 5 s |
| `clean_speech` | clean speech; the MoE leaves it untouched |

The WAVs are gitignored. Regenerate them from the repo root:

```bash
python development/eval/make_demo_clips.py
```

Synchronized A/B player (SPACE toggles A/B, P pauses, ←/→ seek 5 s, +/− zoom):

```bash
python deliverables/demo/ab_cmp.py deliverables/demo/emf_0dB_rnnoise.wav deliverables/demo/emf_0dB_moe.wav
```
