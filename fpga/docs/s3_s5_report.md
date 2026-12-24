# S3–S5 — Layer engines, full network simulation, and C baseline, 2026-12-24

Approved Gate G2 architecture: **Option A** (`P = 8` shared `mac_unit` array,
1 shared double-buffered `requantize` unit, asymmetric ping-pong SRAM
`36,864 B + 73,728 B`, compact `int8` shift ROM), weight-agnostic against S0
(`fpga/sim/vectors/manifest.json`, interim model `CB12`, SHA-256
`00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6`).

All cycle counts below are **RTL simulation cycles** from ModelSim Starter
Edition 10.5b; no Quartus synthesis, Fmax, power, or board measurement has
been run (pending Gate G3 / DE1-SoC manual pin verification).

## Files created or changed
- **S3 (Layer engines & ROM packing):**
  - `scripts/pack_hw_roms.py`: packs S0 `.mem` weights/biases/mults/shifts/configs
    into `P=8` banked ROMs under ignored `fpga/sim/out/roms_p8/` (`6,020` weight
    bytes/lane, `93` bias words/lane, `744` mult/shift channels, `12` config words).
  - `fpga/rtl/conv_engine.sv`: shared `P=8` MAC + double-buffered `requantize`
    engine for `CONV_2D 3x3` (mode 0), `CONV_2D 1x1` (mode 1), `DEPTHWISE_CONV_2D 3x3`
    (mode 2), and `FULLY_CONNECTED` (mode 3, single rounding).
  - `fpga/rtl/avgpool_fc.sv`: `AVERAGE_POOL_2D` unit (`6x6` exact reciprocal
    `(mag * 3641) >> 17` + general restoring divider fallback), round half away
    from zero.
  - `fpga/tb/tb_layers.sv`: self-checking per-layer bench against
    `fpga/sim/out/golden/tile_000_*.mem` with downstream `out_ready` stalls.
- **S4 (Top-level & regression):**
  - `fpga/rtl/tilecnn_top.sv`: streaming `96x96x3` int8 tile loader, asymmetric
    Bank A (`36,864 B`) / Bank B (`73,728 B`) ping-pong SRAM, layer sequencer
    (`L00..L11`), 3-logit output, `done` flag, and 32-bit cycle counter.
  - `fpga/tb/tb_tilecnn_top.sv`: end-to-end self-checking bench (`+TILES=` / `+RANGE=`).
  - `scripts/run_fpga_regression.py` & `Makefile`: batch `vlog`/`vsim` runner
    writing `fpga/sim/out/report.json` (`make sim`, `make sim-requant`,
    `make sim-layers`, `make sim-top`, `make pack-roms`, `make c-golden`).
- **S5 (ARM baseline & HPS driver):**
  - `fpga/hps/arm_baseline/golden_c/golden_infer.c`: plain C99 integer reference
    reading `fpga/sim/vectors/*.mem` directly.
  - `fpga/hps/driver/fpga_regs.h`, `fpga/hps/driver/run_batch.c`: Linux `/dev/mem`
    HPS lightweight-bridge driver (marked **UNTESTED ON HARDWARE**).

## Commands run and results
- `.\.venv\Scripts\python.exe scripts\pack_hw_roms.py`: PASS (`P=8`, `6020 w/lane`, `93 b/lane`, `744 ch`, `shift_range=[-11, 0]`).
- `.\.venv\Scripts\python.exe scripts\run_fpga_regression.py --suite all --tile 000 --stall 1 --tiles 0,258,259,260,261,262`:
  PASS (`fpga/sim/out/report.json`, `passed=True`, `vlog` 0 errors / 0 warnings, ModelSim 10.5b):
  - `tb_requantize`: `PASS (200048 vectors: 100024 double, 100024 single; stalls=28736 bubbles=18788; 0 mismatches)`
  - `tb_mac_unit`: `PASS (100416 vectors: 405 load_bias, 100011 mac; stalls=6103 bubbles=10540; 0 mismatches)`
  - `tb_layers`: `PASS (tile_000: 11 layers, 244483 output bytes, 0 mismatches)`
  - `tb_tilecnn_top`: `PASS (6 tiles, 0 mismatches, 0 class disagreements; RTL simulation cycles min=873799 max=873799 avg=873799)`
    (`tile_000` + all 5 corner tiles `all_zero`, `all_255`, `noise`, `checkerboard`, `saturation`).
- `golden_infer.exe` (`gcc -O2 -Wall -Wextra`): `PASS (263 tiles, 0 mismatches, 0 class disagreements)`.
- `run_batch.c` (`gcc -O2 -Wall -Wextra -fsyntax-only`): compiled cleanly (hardware execution pending DE1-SoC Linux).

## Not verified here
- `tb_tilecnn_top` over all `263` golden tiles in ModelSim Starter Edition
  (each tile takes ~2.7 minutes in Starter Edition, so `6` representative tiles
  including all `5` corner cases were run in `16m13s`; full `263`-tile RTL run
  can be invoked via `+RANGE=0:262` or chunked batches).
- Quartus Prime synthesis, ALM/DSP/M10K counts, Fmax, and on-board DE1-SoC run
  (gated behind Gate G3 and DE1-SoC manual pin verification).
