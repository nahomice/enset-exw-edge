# results/

Git-ignored except this file. Folder naming:

| Folder | Created by |
|---|---|
| `smoke/` | `make smoke` with `configs/default.yaml` (synthetic) |
| `smoke_tiny/` | `configs/smoke_test.yaml` |
| `real/` | `configs/real_data.yaml` |
| `ablation/<tag>/` | `scripts/run_ablation.sh` |
| `f_series/` | frozen F-series arms A0–A3 (input to `scripts/audit_sensitivity.py`) |
| `sensitivity_audit/` | `scripts/audit_sensitivity.py` (A3 vs real_v1 validation comparison) |
| `leaf_l1/` | `scripts/train_leaf_l1.py` (three-seed leaf-only control) |
| `v3_strong/` | `scripts/train_npy.py --data-dir data/data_npy_v3 --train.aug strong` |
| `b7_v2/` | `scripts/run_b7_parity.py --out results/b7_v2` (corrected proxy-site replay) |

Inside a run folder: `model_seed*.keras`, `history_seed*.json`, `model_seed*_int8.tflite`, `report.json`,
`farm_scores_<split>.csv`, `figures/heatmaps_*.png`, `fpga_export/`.

Keep the small things you cite (report.json, figures) by copying them to `docs/figures/` and logging the run in
`docs/EXPERIMENT_LOG.md`.
