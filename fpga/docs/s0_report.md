# S0 — reference export, 2026-12-21

Generated on Windows with repo Python 3.13.1, NumPy 2.5.5 and TensorFlow 2.21.0
(`scripts/check_env.py`). Base `0f3fc58` plus the S0 change. Interim model:
`results/bakeoff/CB12/model.tflite`, control seed 0, SHA-256
`00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6`.
The run report, model and Android asset hashes match. See [layer table](layer_table.md)
and [memory contract](interface_spec.md). No training or board measurements.

From the repo root, using `.venv/Scripts/python.exe`:

- `scripts/export_hw_files.py --all`: PASS. `fpga/sim/vectors/manifest.json` contains
  12 layers and 52 parameter/config memories. Large vectors, parameters and app model are local.
- `scripts/export_hw_files.py --all --check`: PASS on serial retry. Seed 0, synthetic cache
  `results/f_series/synthetic.npz`, 86 samples per class without replacement plus black,
  white, noise, checkerboard and saturation. First pixel of the saturation pattern:
  channel 11 before clamp 1241, after 127. All 263 inputs matched `BUILTIN_REF` at
  all 3,156 layer outputs and all 263 logit vectors, zero mismatches. This is Python parity.
- `-m pytest -q tests/test_hw_export.py tests/test_golden.py`: 10 passed, 41 warnings.
  The first concurrent check/test attempts timed out. Focused Ruff passed after an import fix.
- `Get-FileHash -Algorithm SHA256`: parameter manifest
  `8a6e267e9046e2710477e8e2c5cfaedb5acf246399ca6ac530dfe41a08db62ed`;
  `fpga/sim/out/golden/vectors.json` `4520072624738b82503790fbf6065e0b10339a7f2287d1ee1fa58fd049f6a877`.

Gate G1: review these formats and layer data before arithmetic RTL work.
