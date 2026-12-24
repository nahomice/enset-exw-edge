# S1 — arithmetic units and ModelSim verification, 2026-12-24

Base commit `6bbf58a` (already contained rewritten handshaked `mac_unit.sv`,
`requantize.sv`, `src/exw/s1_vectors.py`, and `scripts/make_requant_vectors.py`).
This stage restores self-checking testbenches matching the valid/ready RTL
interfaces, hardens `fpga/sim/run_sim.do` to propagate failures with exit code 1,
generates deterministic S1 fixtures, and verifies both positive and negative paths
in ModelSim - Intel FPGA Edition 10.5b (`C:\intelFPGA\18.1\modelsim_ase\win32aloem\vsim.exe`).

No synthesis, Fmax, power, or board measurements were performed.

## Files created or changed
- `fpga/tb/tb_requantize.sv`: self-checking scoreboard testbench for the 3-stage
  pipelined `requantize.sv` (backpressure stalls, upstream bubbles, synchronous
  reset flush while stalled, strict hex/header/row-count validation, both rounding modes).
- `fpga/tb/tb_mac_unit.sv`: self-checking scoreboard testbench for the 1-cycle
  `mac_unit.sv` (`load_bias` + MAC accumulation, stall/bubble/reset-flush checks,
  strict hex/header/row-count validation).
- `fpga/sim/run_sim.do`: compiles RTL + TBs with `vlog -sv`, runs both benches via
  `exec vsim -c -onfinish stop`, writes logs under `fpga/sim/out/`, and exits `1`
  unless both report `PASS` with `# Errors: 0` and no `** Fatal:`.
- `fpga/docs/s1_report.md`: this report.

## Commands run and results
From repo root, using `.venv/Scripts/python.exe`:
- `scripts/make_requant_vectors.py` (seed 0, `n=100000`): PASS.
  Generated under ignored `fpga/sim/out/s1/`:
  - `requant.mem`: 200,048 rows (24 directed + 100,000 random per rounding mode),
    SHA-256 `f9f4b97b40bf3f812bec8e542efa808abf2c7a6d6c5f1c979bfa6565413d0788`.
  - `mac.mem`: 100,416 rows (16 directed + 400 random loads x 250 MAC products),
    SHA-256 `e9853668b2dc6811cef77234452ed3d857524cf887890239f8efcb2e3fea80b3`.
  - `s1.json`: SHA-256 `bddee98807a85e9c108a3939dad06627c04b0c1ab074b85fc0636923cea8cf35`.

From `fpga/sim`:
- `vsim -c -do run_sim.do`: PASS (`EXITCODE=0`, `vlog` 0 errors / 0 warnings):
  - `tb_requantize`: `PASS (200048 vectors: 100024 double, 100024 single; stalls=28736 bubbles=18788; 0 mismatches)` (5s elapsed).
  - `tb_mac_unit`: `PASS (100416 vectors: 405 load_bias, 100011 mac; stalls=6103 bubbles=10540; 0 mismatches)` (2s elapsed).
- Negative failure-path check (temporary harness running `vsim -c -do run_sim.do`
  with `EXW_RQ_VEC` / `EXW_MAC_VEC` overrides): 12/12 returned exit code `1`:
  - `tb_requantize`: missing file, empty file, invalid header (`zzzzzzzz`), truncated file (49 rows), malformed row (`abcd`), corrupted expected output byte (`row=0 rtl=86 golden=80`).
  - `tb_mac_unit`: missing file, empty file, invalid header (`00000001`), truncated file (19 rows), malformed row (`1234`), corrupted expected output byte (`row=0 rtl=-2147483648 golden=-2147483647`).

## Not verified here
- RTL timing, DSP/ALM/M10K inference, and Quartus compilation (gated behind G2 and G3).
- Full-layer engines (`conv_engine.sv`, `avgpool_fc.sv`) and `tilecnn_top.sv` (S3/S4).
