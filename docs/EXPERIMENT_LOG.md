# Experiment log

One row per run you may cite. Never edit old rows; add a correction row.

| ID | Date | Git commit | Config | Seed | Data (tier, n images, splits) | Result (farm-level first) | Notes |
|---|---|---|---|---|---|---|---|
| E000 | | | configs/default.yaml | 0 | Tier 0 synthetic | pipeline check only | **not a field result** |
| E001 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=1.000, Test INT8 F1=92.78%, Shift F1=91.06%, Lat=0.172ms | tilecnn_nano (14k params, 32KB). Bit-exact golden ✓ |
| E002 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=0.983, Test INT8 F1=94.16%, Shift F1=94.52%, Lat=0.185ms | tilecnn_small (29k params, 51.7KB). **Best shift robustness. Recommended edge target.** INT8 drop=−0.27pp. Bit-exact golden ✓ |
| E003 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=1.000, Test INT8 F1=92.61%, Shift F1=77.89%, Lat=0.204ms | tilecnn_base (50k params, 75.6KB). Original architecture. Bit-exact golden ✓ |
| E004 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=0.992, Test INT8 F1=94.95%, Shift F1=77.70%, Lat=0.289ms | tilecnn_wide (107k params, 140.4KB). Best in-domain F1 but poor shift robustness. Bit-exact golden ✓ |
| E005 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=0.950, Test INT8 F1=94.11%, Shift F1=90.77%, Lat=0.265ms | tilecnn_k5 (54k params, 79.1KB). 5×5 depthwise. Good shift. Bit-exact golden ✓ |
| E006 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=1.000, Test INT8 F1=92.75%, Shift F1=84.24%, Lat=0.197ms | tilecnn_deep (71k params, 102.2KB). 5-stage deeper net. Bit-exact golden ✓ |
| E007 | 2026-12-01 | pending | scripts/train_hybrid.py | 42 | External Enset leaves (500 BW / 499 Healthy, 70/15/15) + Synthetic context | ExtLeaf INT8 Acc=81.67%, EXW-AUC=0.894, SynTest F1=93.97%, Lat=0.189ms | Stage-1 hybrid tilecnn_small (40 ep, ReduceLROnPlateau, INT8 drop=1.00pp). Bit-exact golden ✓. **Pretraining only (close-up leaves)** |
| E008 | 2026-12-01 | pending | scripts/train_hybrid.py | 42 | External Enset leaves (500 BW / 499 Healthy, 70/15/15) + Synthetic context | ExtLeaf INT8 Acc=81.67%, EXW-AUC=0.883, SynTest F1=93.77%, SynShift F1=74.42%, Lat=0.259ms | Stage-1 hybrid tilecnn_k5 (36 ep, INT8 drop=0.33pp). Bit-exact golden ✓. Best background balance on real sample1.png (66 Healthy / 51 EXW) |
| E009 | 2026-12-01 | pending | scripts/train_hybrid.py | 42 | External Enset leaves (500 BW / 499 Healthy, 70/15/15) + Synthetic context | ExtLeaf INT8 Acc=79.00%, EXW-AUC=0.852, SynTest F1=90.85%, SynShift F1=74.61%, Lat=0.155ms | Stage-1 hybrid tilecnn_nano (40 ep, INT8 drop=-2.00pp). Bit-exact golden ✓ |
