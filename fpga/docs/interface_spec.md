# Accelerator interface (proposal -- finalise together with the RTL)

## Data format
- Tile: 96 x 96 x 3, int8 = pixel - 128, row-major, channel-last (HWC). 27 648 bytes.
- Output: 3 int8 logits (class order: EXW-suspect, other condition, healthy/background). Output scale and zero point are in
  `fpga/sim/vectors/manifest.json` (last layer `output_scale`, `output_zp`). Softmax and the farm decision stay on the ARM/phone.

## S0 memory contract — tilecnn-s0-v1

From repo root: `.\.venv\Scripts\python.exe scripts/export_hw_files.py --all`.
For replacement weights append `--model "results/<run>/model.tflite"`. Repeat with
`--check` to regenerate in memory and compare every byte. Use `--all` for releases.
The default is CB12. The Android asset is a byte copy. The manifest is written last.

Under `fpga/sim/vectors/`, read `layer_order` in order. `L00` is the first compute op;
shape plumbing is excluded. Files are ASCII lowercase hex, no prefix, one two's-complement
word per LF, high nibble first. No binary byte order in text; binary words are little-endian.
Use `$readmemh` with the listed widths. File hashes cover the exact bytes including LFs.

| File per layer | Word | Address order (last index fastest) |
|---|---|---|
| `weights_Lnn.mem` | signed 8 | conv OHWI, depthwise 1HWO, FC OI |
| `bias_Lnn.mem` | signed 32 | output channel |
| `mult_Lnn.mem` | signed 32 | golden Q31 multiplier per output channel |
| `shift_Lnn.mem` | signed 32 | signed golden shift per output channel |
| `config_Lnn.mem` | signed 32 | input zp, output zp, lower clamp, upper clamp |

Pool and reshape have config only. Weights are symmetric. Read all activation offsets and
clamps from the export. `pad_tblr` means top, bottom, left, right; fill with the input zp.
Positive shift means left shift before double rounding; negative means right shift after
high multiply. FC uses a single rounding of the product with exponent `31 - shift`.

`fpga/sim/out/golden/vectors.json` records the model hash, source hash, seed, per-tile
provenance and hashes. Read `tile_NNN_input.mem`, `tile_NNN_Lnn.mem` and
`tile_NNN_logits.mem` as signed 8-bit words in row-major order, no header. `inputs.bin`
and `logits.bin` concatenate the same signed bytes in index order; no row padding.
The tile ID is zero-based, minimum three digits. See `layer_table.md` for tensor lengths.

## Arithmetic contract (must equal `exw.golden`)
| Layer | Accumulate | Requantize | Clamp |
|---|---|---|---|
| conv / depthwise | `sum (x - zp_in) * w + bias`, int32 | multiply-high with doubling + rounding shift (double rounding) | ReLU6 range in int8 domain |
| avg pool 6x6 | sum of 36 signed int8, int32 | `sign(acc) * ((abs(acc) + 18) // 36)`, ties away from zero | int8 |
| FC | `sum (x - zp_in) * w + bias`, int32 | single rounding | none (-128..127) |

Padding: SAME; padded positions contribute zero after zero-point subtraction.

## Registers
See `fpga/hps/driver/fpga_regs.h` (base 0xFF200000, lightweight HPS-to-FPGA bridge).

## Acceptance tests (in order)
1. `tb_requantize` and `tb_mac_unit`: PASS.
2. Each layer equals `out/golden/tile_NNN_Lnn.mem` for every tile in the manifest.
3. All manifest vectors: bit-exact logits and class decisions. A larger 1000-tile run remains a separate target.
4. On the board: ARM-read logits equal the golden logits for the same tiles.
