# Demo clips

Short clips cut from held-out test items. Each scenario has seven versions:

| key | suffix | content |
|---|---|---|
| 1 | `_noisy` | input |
| 2 | `_rnnoise` | plain RNNoise (baseline) |
| 3 | `_gating` | spectral gating (classical) |
| 4 | `_learned` | learned GRU experts, routed by the manager |
| 5 | `_moe` | MoE (ours), offline |
| 6 | `_moe_stream` | MoE, causal streaming version |
| 7 | `_clean` | clean reference |

`<scenario>_routes.json` holds the manager's route for each second.

Scenarios (SI-SDR in dB of the clip itself: RNNoise / learned / MoE):

| scenario | content | RNNoise | learned | MoE |
|---|---|---|---|---|
| `emf_0dB` | power-supply buzz, **best demo** | 6.1 | 6.4 | 10.8 |
| `emf_10dB` | power-supply buzz, milder | – | – | – |
| `keyboard_5dB` | mechanical keyboard | 10.5 | 10.1 | 11.2 |
| `switching` | noise type changes every 5 s (shows routing) | 9.6 | 10.2 | 10.8 |
| `clean_speech` | clean speech; the MoE leaves it untouched | – | – | – |

The WAVs are gitignored. Regenerate them from the repo root (about 2 min):

```bash
MOE_DATA_ROOT=/path/to/486-project python development/eval/make_demo_clips.py
```

## Multi-track player (for the recording)

```bash
python deliverables/demo/demo_player.py emf_0dB
```

It shows the spectrogram of the track you hear, at the same position, plus
the manager's decision per second. Keys: 1-7 switch track, SPACE toggles the
last two, P pause, R restart, Left/Right seek 2 s, ESC quit.

Suggested 40 s recording (macOS: Cmd+Shift+5, "Record Selected Portion",
Options ▸ Microphone: None; system audio needs a loopback device such as
BlackHole, or record the narration over it afterwards):

1. `emf_0dB`, key **1** (noisy, 4 s): the horizontal lines are the buzz.
2. Key **2** (RNNoise, 6 s): speech is cleaner, but the lines and the hum remain.
3. Key **5** (MoE, 6 s): the lines are gone; the route strip shows "EMF".
4. Keys **3**, **4** (gating, learned GRU, 4 s each): other algorithms for comparison.
5. Optional: `switching`, key **5**: the route strip follows the noise type
   every 5 s.

The original two-track A/B player is still available:

```bash
python deliverables/demo/ab_cmp.py deliverables/demo/emf_0dB_rnnoise.wav deliverables/demo/emf_0dB_moe.wav
```
