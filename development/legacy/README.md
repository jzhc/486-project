# Legacy (Week 4) code — kept for reference, not used by the current pipeline

| File | What it was | Why it was replaced |
|---|---|---|
| `week4/mix_noise.py` | Mixed speech + noise at one fixed SNR per class | Every class had one SNR and one speech level, which gave the classifier a shortcut |
| `week4/extract_features.py` | 1 s chunks → MFCCs (`X_features.npy`, `y_labels.npy`); normalization fit on all data | Statistics were fit on test data too |
| `week4/training_manager.py` | Trained the CNN on a **random per-chunk** 80/20 split | Chunks of the same recording landed in both train and test, giving a meaningless 100 % |
| `week4/imagefy.py` | First 2-class feature extractor | Superseded by the 5-class pipeline |
| `week4/data_prep/` | `cut_5m.py`, `merge.py`: one-off audio cutting/merging | Superseded by in-memory mixing in `development/eval/data.py` |

The current pipeline is `development/training/train_manager_split.py`
(leak-free time-region split) and `development/eval/`. These scripts use the
old relative paths and are not expected to run as-is. The Week-4 checkpoint
used for before/after comparisons stays in `development/training/*_week4.*`,
and the frozen Week-4 experts are in `development/eval/legacy_experts.py`.


Note (2026-12-07): these scripts still use the original working paths (`sample data/`, `training/<noise>/`). Those files still exist there; `dataset/` holds hard links to the same files (see `dataset/README.md`).
