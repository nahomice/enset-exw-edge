"""Export FPGA golden test vectors for the tilecnn_small INT8 model."""

from pathlib import Path

import numpy as np

from exw.export import export_hw

tflite_path = Path("results/models_comparison/small/model_seed0_int8.tflite")
out_dir = Path("results/models_comparison/small/fpga_export")

X = np.load("data/data_npy/tiles/test_X.npy")[:64]  # 64 tiles sufficient for golden vectors

spec = export_hw(tflite_path.read_bytes(), X, out_dir)
print(f"Exported {len(spec['layers'])} layers to {out_dir}")
print("Files generated:")
for f in sorted(out_dir.iterdir()):
    print(f"  {f.name}  ({f.stat().st_size} bytes)")
