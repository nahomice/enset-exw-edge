#!/usr/bin/env python
"""Step 4: export weights, requantization constants and golden test vectors for the FPGA project.

Reads configured tile archives or .npy arrays from --tiles-npy and writes hardware
memory files plus SHA-256 checksums for every exported vector.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from exw.config import add_cli, load_config
from exw.data.dataset import load_tiles
from exw.data.guard import assert_not_real_test_path
from exw.export import export_hw


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ap = add_cli(argparse.ArgumentParser())
ap.add_argument("--seed", type=int, default=None)
ap.add_argument(
    "--tiles-npy",
    help="Directory containing tiles/<split>_X.npy (default: configured NPZ archive)",
)
ap.add_argument(
    "--split",
    default="test",
    choices=["val", "test"],
    help="Split to export (default: test)",
)
ap.add_argument(
    "--model",
    default=None,
    help="Path to .tflite model file (default: results_dir/model_seed{seed}_int8.tflite)",
)
a = ap.parse_args()
cfg = load_config(a.config, a.overrides)
seed = cfg["train"]["seeds"][0] if a.seed is None else a.seed

split = a.split
if a.tiles_npy:
    path = Path(a.tiles_npy) / 'tiles' / f'{split}_X.npy'
    assert_not_real_test_path(path, role='export tiles')
    X = np.load(path, allow_pickle=False)
else:
    path = Path(cfg['paths']['tiles_dir']) / f'{split}.npz'
    assert_not_real_test_path(path, role='export tiles')
    X = load_tiles(path)['X']

res = Path(cfg["paths"]["results_dir"])
assert_not_real_test_path(res / 'fpga_export', role='export output')
model_path = Path(a.model) if a.model else res / f"model_seed{seed}_int8.tflite"
spec = export_hw(model_path.read_bytes(), X, res / "fpga_export")

# Write checksums for all exported files
checksums = {}
for f in sorted(res.glob("fpga_export/**/*")):
    if f.is_file() and f.name != 'checksums.sha256':
        checksums[f.relative_to(res).as_posix()] = sha256_file(f)
checksums_path = res / "fpga_export" / "checksums.sha256"
with checksums_path.open("w") as fh:
    for name in sorted(checksums):
        fh.write(f"{checksums[name]}  {name}\n")

print(f"exported {len(spec['layers'])} layers to {res / 'fpga_export'}")
print(f"wrote {len(checksums)} checksums to {checksums_path}")
print(f"split={split}, tiles={len(X)}, seed={seed}")
