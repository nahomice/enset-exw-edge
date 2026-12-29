# Accelerator interface (proposal -- finalise together with the RTL)

## Data format
- Tile: 96 x 96 x 3, int8 = pixel - 128, row-major, channel-last (HWC). 27 648 bytes.
- Output: 3 int8 logits (class order: EXW-suspect, other condition, healthy/background). Output scale and zero point are in
  `fpga/sim/vectors/manifest.json` (last layer `output_scale`, `output_zp`). Softmax and the farm decision stay on the ARM/phone.

## S0 memory contract — tilecnn-s0-v1

From repo root: `.\.venv\Scripts\python.exe scripts/export_hw_files.py --all`.
For replacement weights append `--model "results/<run>/model.tflite"`. Repeat with
`--check` to regenerate model-derived memories/table in memory and compare them
against disk, and to validate the existing golden-vector index hash and staged
Android model. It does not rerun golden inference; use `--all` to rebuild vectors
for releases.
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

### Avalon-MM platform adapter (`fpga/rtl/tilecnn_mm.sv`)

`tilecnn_mm.sv` wraps `tilecnn_top` for a single-clock Platform Designer system.
Its 3-bit CSR word address (4-byte offsets 0,4,8,12,16,20,24) matches the byte
offsets above: version, control, status, source address, tile count, destination
address, cycle count. It uses a 32-bit Avalon-MM master with byte addresses, one
outstanding read and no bursts. Source/destination addresses must be 4-byte
aligned; the count must be 1..4095; overflow and overlapping input/output ranges
are rejected at start. Each input tile is 27,648 bytes (96x96x3 signed HWC);
each output tile is 4 bytes with three signed logits in the low bytes and a zero
pad byte. Busy time includes memory stalls.

This wrapper passed a synthetic two-tile testbench (`tb_tilecnn_mm`, variable read
latency and wait states) in Verilator. It is **not yet integrated in Platform
Designer**, not memory/DMA-coherency tested and not run on the DE1-SoC; the HPS
driver remains untested on hardware.

## Acceptance tests (in order)
1. `tb_requantize` and `tb_mac_unit`: PASS.
2. Each layer equals `out/golden/tile_NNN_Lnn.mem` for every tile in the manifest.
3. All manifest vectors: bit-exact logits and class decisions. A larger 1000-tile run remains a separate target.
4. On the board: ARM-read logits equal the golden logits for the same tiles.
