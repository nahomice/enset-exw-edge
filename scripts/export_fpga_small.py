"""Export FPGA golden test vectors for the tilecnn_small INT8 model."""

import argparse
from pathlib import Path

import numpy as np

from exw.export import export_hw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tflite",
        default="results/senescence_hardened_models/small/model_seed42_int8.tflite",
    )
    ap.add_argument(
        "--out",
        default="results/senescence_hardened_models/small/fpga_export",
    )
    a = ap.parse_args()

    tflite_path = Path(a.tflite)
    out_dir = Path(a.out)

    X = np.load("data/data_npy/tiles/test_X.npy")[:64]  # 64 tiles sufficient for golden vectors

    spec = export_hw(tflite_path.read_bytes(), X, out_dir)
    print(f"Exported {len(spec['layers'])} layers to {out_dir}")
    print("Files generated:")
    for f in sorted(out_dir.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
