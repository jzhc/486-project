# Screenshots for the main README

Take these on your machine (Cmd-Shift-4, then Space to capture one window) and save
them here with exactly these names; the README already links to them.

| File | What to capture | Command |
|---|---|---|
| `01_setup.png` | terminal after installing requirements | `pip install -r requirements.txt` |
| `02_cli_moe.png` | terminal output of the MoE CLI (per-chunk routing) | `python development/cleaning/cleaner.py -i dataset/real_world/street_interview.wav -o out_moe.wav -m custom` |
| `03_benchmark.png` | summary table printed by the benchmark | `python development/eval/benchmark.py --split test --methods noisy rnnoise moe_manager_fb` |
| `04_figures.png` | Finder/preview of `deliverables/report/figures/` after `make_figures.py` | `python development/eval/make_figures.py` |
| `05_ab_player.png` | the A/B listening window | `python deliverables/demo/ab_cmp.py deliverables/demo/emf_0dB_rnnoise.wav deliverables/demo/emf_0dB_moe.wav` |
| `06_live.png` | live mode printing route and CPU load | `python development/cleaning/live.py` |
