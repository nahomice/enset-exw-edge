# Project plan and milestones

Mid-year defense = **simulation results**. Week numbers count from the start of implementation; map them to calendar
dates once the defense date is fixed. **[EDIT: defense date]**

| Milestone | Target | Deliverable (checkable) | Status |
|---|---|---|---|
| **M0 Repo and pipeline** | week 1-2 | repo, synthetic data, tiling, grouped splits, tile CNN, INT8, golden model, passing tests | code done; 65 core + 12 Android benchmark-host Python tests pass, `ruff check src tests scripts android` clean (2026-12-29) |
| **M1 Data request** | week 1-4 | message sent to EAA / partner offices; first Tier-1 healthy/background photos from field edge; capture protocol agreed | open; 59 private photos exist, but new batch audit quarantines all 69 candidates pending expert review |
| **M2 Simulation results** | week 4-8 | FP32 vs INT8 on synthetic + any real tiles; golden == TFLite reference; heat maps; lab-CPU latency; param/ops count | simulation pipeline and logs complete for synthetic/exploratory tiers; independent real cohort still absent |
| **M3 FPGA simulation** | week 6-12 | RTL for conv/depthwise/pool/FC; ModelSim/Questa testbench reproduces golden test vectors; resource estimate | SystemVerilog implemented; Verilator 263/263 tiles, 0 mismatches; isolated Quartus meets 50 MHz; virtual pins only |
| **M4 Mid-year defense** | week 12 | slides, demo (heat map on a scene), honest limits slide | in progress; see `DEFENSE_CHECKLIST.md` for verified evidence and gaps |
| M5 Phone app | after defense | Android app on Samsung Galaxy A13, TFLite INT8, tile loop + overlay | v0.4.0 `real_v1` seed 0: 95.3% accuracy on the 300-scene synthetic audit; 11 JVM tests, lint 0 errors, 263-tile emulator parity (max 1 LSB), and both gallery examples verified on API 37; release signing and physical A13 benchmark pending |
| M6 Board and energy | after defense | DE1-SoC runs: ARM INT8 baseline, FPGA accelerator, inline DC meter energy | pending hardware; Avalon-MM adapter passed a 2-tile bench only |
| M7 User needs study | in parallel | short interviews with agricultural office staff (who uses it, what output they need) | open; response log has no interviews |

## Decisions still open
1. **Resolved — SystemVerilog.** The RTL path is implemented and verified in
   simulation (263 tiles, 0 mismatches) and meets 50 MHz in an isolated Quartus
   trial. HLS is not being pursued.
2. **Real data source and permission** (EAA / partners): who owns the images, labeling expert, ethics/permission.
3. **Tile size vs plant size:** choose 96 px only after seeing independent real photos and expert labels (see DATA_PROTOCOL).
4. **QAT** only if INT8 loses more than 2 percentage points macro-F1 (`quant.max_drop_pp`).
   Current synthetic CB12/V3 drops are within budget; recheck on the confirmed real cohort.

## Division of work (suggested, edit)
- Nahom: data pipeline, training, quantization, evaluation, phone benchmark.
- Yoseph: FPGA design from the golden model, DE1-SoC baselines, energy measurement.
- Both: data collection requests, reviews of each other's pull requests, defense slides.
