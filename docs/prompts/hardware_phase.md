# HARDWARE PHASE PROMPT (FPGA + HPS + Android)

Save as `docs/prompts/hardware_phase.md`. Read `PROJECT_BRIEF.md` first (sections 0, 2, 6, 7, 11). This file adds the detailed plan. If the two conflict, stop and ask me. This phase is **hardware and phone only**: do not train, tune, or touch data/raw/real_enset_test/. Do not change the model architecture, the golden model semantics or BatchNorm momentum.

---

## A. Start-up (do this first, then continue without waiting)

1. Run `python scripts/check_env.py`, `pytest -q`, `ruff check .`, `python scripts/verify_test_set.py`. Report in 5 lines.
2. Ask me these five things in ONE message, then carry on with everything that does not depend on the answers:
   - Is Quartus Prime installed? If yes, which folder and which edition (Lite, Standard, Pro) and version?
   - Do I have the DE1-SoC board in hand now, and is it powered and connected over USB-Blaster?
   - Please attach the Terasic DE1-SoC User Manual (pin tables are needed; you must not guess pins).
   - What power-measurement equipment is available (USB power meter, DC inline meter, none)?
   - Android: is Android Studio with the SDK installed, and do I have the Galaxy A13 with USB debugging enabled?
3. **Simulation-only track starts immediately** (stages S0 to S5 below). It needs only the repo and the existing ModelSim (C:\intelFPGA\18.1\modelsim_ase\win32aloem\vsim.exe, ModelSim Altera Starter Edition 10.5b). Note that the Starter Edition can be slow on large designs; if a regression exceeds 15 minutes, tell me and suggest alternatives (verify before assuming: Verilator or Icarus for pure-RTL parts).

## B. The deployment target (frozen)

- Model: the 49,827-parameter TileCNN, control recipe, full-integer INT8 (see brief section 2). Weights will change later when the data study finishes, so **the hardware must be weight-agnostic**: every weight, bias, multiplier, shift and zero point is loaded from exported files, never hard-coded.
- Interim reference weights: the control model from the bake-off (state exactly which file and its SHA-256). Re-exporting later must be one command.
- Source of truth for integer semantics: `src/exw/golden.py` and `tests/test_golden.py`. Port the behaviour, including padding, rounding (double rounding for conv and depthwise, single rounding for the final FC), saturation and zero-point handling. Do not re-derive from TFLite documentation.

## C. Stage plan with acceptance tests

Work through the stages in order. After each stage, write a short report and commit (small commits, diff first, no push). **Gate = stop and wait for my approval.**

### S0. Reference export and layer table (no RTL yet)
- Write `scripts/make_layer_table.py` that reads the exported `.tflite` and the golden model and generates `fpga/docs/layer_table.md` automatically: for each compute op: type, input and output shape, kernel, stride, padding mode and exact padding amounts, channels, input zero point and scale, per-channel weight scales, output zero point and scale, requantization multiplier and shift per channel, MAC count, weight bytes, bias bytes, output buffer bytes. No hand-copied numbers.
- Write `scripts/export_hw_files.py` (or extend `export_hw`) producing, in `fpga/sim/vectors/`: `weights_<layer>.mem`, `bias_<layer>.mem`, `mult_<layer>.mem`, `shift_<layer>.mem`, plus a `manifest.json` (model hash, layer order, format, endianness, radix). Document the format in `fpga/docs/interface_spec.md`.
- Write `scripts/make_golden_vectors.py`: choose at least 256 tiles (stratified over the three classes, plus corner cases: all-zero, all-255, random noise, checkerboard, a saturating pattern) and save per-tile inputs and the golden output of EVERY layer (use `forward_int8(..., return_all=True)`), plus final logits. Fixed seed, saved hashes.
- **Gate G1:** show me `layer_table.md` and the file formats.

### S1. Arithmetic units (`requantize.sv`, `mac_unit.sv`)
- Review the existing files against golden.py. Fix or rewrite as needed.
- Testbenches `tb_requantize.sv` and `tb_mac_unit.sv`: vectors from `make_requant_vectors.py` (at least 100,000 random plus hand-written corners: ties, negative values, maximum and minimum accumulators, extreme multipliers and shifts, saturation both sides) for BOTH rounding modes (double and single).
- Accept when mismatches = 0 and the testbench prints `PASS` with the vector count. A testbench that cannot fail (no comparison, or only prints) is not acceptable.

### S2. Micro-architecture proposal (document only)
Write `fpga/docs/microarchitecture.md` with: block diagram (ASCII or Mermaid), dataflow per layer type, parallelism parameter `P`, buffer plan (ping-pong activation buffers, weight ROMs), memory map, control FSM, latency per layer in cycles as a formula in `P`, estimated total cycles per tile, and the estimated resources (label every estimate "estimate"). Compare at least two options (for example layer-serial with one shared MAC array, versus separate engines per layer type) and recommend one. List risks.
- **Gate G2:** I approve the architecture before you write the conv engine.

### S3. Layer engines (one at a time)
In this order: standard conv1 (3x3, stride 2), depthwise 3x3 (stride 1 and 2), pointwise 1x1, then average pool 6x6 and the final fully connected layer. For each: RTL, self-checking testbench with a golden file, and reports for every layer's output.
- Accept when the output of every layer is **bit-identical** to the golden intermediate output for all 256 vectors, including edge padding for stride 2.
- Every module header must state: function, parameters, interface (valid/ready), latency, and the golden reference it matches.

### S4. Full network in simulation (`tilecnn_top.sv`)
- Stream one tile in, get three int8 logits out, with a done flag. Self-checking testbench over all golden vectors.
- Accept when logits are identical to golden for every vector and the arg-max decision matches. Report cycles per tile from simulation, labelled "RTL simulation cycles" (not hardware latency).
- Add `make sim`, `make sim-requant`, `make sim-top`, and a regression runner `scripts/run_fpga_regression.py` that compiles with vlog, runs vsim in batch mode, parses PASS/FAIL, and writes `fpga/sim/out/report.json`. Record the simulator version in the report.

### S5. Software reference for the ARM baseline (no board needed)
- Write a plain C implementation of the same integer inference (`fpga/hps/arm_baseline/golden_c/`) that reads the same `.mem` files. Compile it with gcc on the PC and test it against the Python golden vectors (zero mismatches required). This becomes the "ARM INT8" baseline once cross-compiled for the board, and it is a second independent implementation of the golden model.
- Write the HPS driver sources (`fpga/hps/driver/fpga_regs.h`, `run_batch.c`) to match `interface_spec.md`. Mark them "UNTESTED ON HARDWARE" in the header until stage H6.

### Hardware-dependent stages (only after my answers in section A)
- **H0 Toolchain check:** locate Quartus, record version, edition, Cyclone V (5CSEMA5F31C6) support in `fpga/docs/toolchain_check.md`. Run the HLS toy test only if the HLS compiler exists; otherwise record "HLS not available" and the decision is SystemVerilog. Do not spend more than one session on HLS.
- **H4 Synthesis (Gate G3: ask me before the first compile):** create the Quartus project, compile `tilecnn_top` with a minimal top, and produce `fpga/docs/synthesis_report.md` copied from the real Quartus reports only: ALMs, registers, M10K, DSP blocks, Fmax at each timing corner, number of warnings and critical warnings. Replace the estimates in `resource_budget.md` with these numbers.
- **Pins:** use ONLY pin assignments taken from the DE1-SoC User Manual that I attach. If the manual is not available, leave the pin assignments as TODO and tell me. The existing `.qsf` pin numbers were written from memory and are untrusted.
- **H5/H6 On-board bring-up (Gate G4: I must be present):** program the board, write one tile, read the logits, compare with golden; then a batch. Stop if any mismatch appears and report it before debugging.
- **H7 Benchmark:** follow brief section 6.6 exactly. Log every run in `fpga/docs/benchmark_log.csv`. Any number without a measurement record is forbidden.

## D. Android track (in parallel, only if the SDK is available)

1. Build the project in `android/` (`gradlew assembleDebug`, `gradlew test`). Report errors honestly.
2. Write a Python script that emits the reference tile coordinates and tile checksums for a set of test scenes, and a JUnit test in Kotlin that must match them exactly (same stride, edge handling, resize and colour order).
3. Put the `.tflite` file into the app assets from the same export as the FPGA reference (same SHA-256 recorded in the app's build info).
4. Parity test: run the app's classifier on the golden tiles on the phone or emulator and compare class decisions with the Python TFLite and golden decisions. Allowed difference: optimized kernels may differ by up to 2 LSB in logits; report the number of class-decision disagreements.
5. Benchmark harness: warm-up runs, then at least 30 timed runs; record device, Android version, thread count, delegate, charging state, screen state, and temperature notes. Do not report numbers unless measured on the device.

## E. Engineering rules for this phase

- Synthesizable SystemVerilog only in `fpga/rtl/`; testbench constructs only in `fpga/tb/`. Synchronous reset, no latches, no `initial` blocks for logic except memory init for simulation, parameterised widths, valid/ready handshakes.
- Every testbench is self-checking, deterministic (fixed seeds), prints a final `PASS` or `FAIL` line with counts, and returns a non-zero exit status on failure.
- One stage per commit. Commit messages say what was verified and how. No large binary files; vector files that are small may be committed, big ones go in `fpga/sim/out/` (ignored).
- Never claim "verified" without naming the test, the number of vectors and the result.
- If you find a discrepancy in golden.py, do not fix it silently: show me the failing case and stop.
- Windows paths contain spaces: quote them. Always use the repo `.venv` interpreter.

## F. Report format after every stage

1. What I did (3 lines max). 2. Files created or changed. 3. Commands run and their results (PASS/FAIL counts). 4. What I did not do or could not verify. 5. What I need from you.

## G. Things you must never do

Invent a resource number, a timing number, a power number or a pin number. Report simulation cycles as hardware latency. Weaken a testbench to make it pass. Skip a gate. Run training, evaluation on real data, or anything on the locked test set.
