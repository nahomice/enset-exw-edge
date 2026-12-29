# Mid-year defense checklist (simulation results)

Show only what is true and checkable.

> **Evidence snapshot — 2026-12-29.** Available for the defense: data-leakage
> corrections and quarantine of all 69 unconfirmed batch candidates; V3
> five-style synthetic report (`val_shift` farm sensitivity 9/15, specificity
> 25/25); 77 Python tests (65 core + 12 Android benchmark-host checks); 263/263
> Verilator tiles with 0 mismatches; isolated 50 MHz Quartus pass; corrected B7
> and A3/`real_v1` sensitivity audit (exploratory only); Android v0.4.0 with
> 95.3% accuracy on 300 generated scenes and 11 passing JVM tests,
> 0 lint errors / 38 warnings, emulator parity on 263 tiles (max 1 LSB, 0 >2 LSB,
> 0 class disagreements), EXIF check, and 4 emulator/device instrumentation cases
> (3 pass, 1 physical-only skip); full offline UI walkthrough completed on API 37.
> Still unavailable and must be marked pending: independently labelled real
> validation, physical Galaxy A13 and DE1-SoC measurements, user interviews,
> and final defense slides. Do not present `real_v1`, B7 or synthetic numbers as
> field-accuracy estimates; emulator timing is not a phone benchmark.

- [ ] Problem and users: agricultural office staff / extension workers (not farmers directly), wide-view photo, flag areas.
- [ ] Pipeline diagram: tiles -> INT8 CNN -> heat map -> risk score.
- [ ] Data honesty slide: Tier 0 synthetic vs real; what is NOT claimed.
- [ ] Leakage controls: grouped splits, train-only calibration, validation-only threshold.
- [ ] Model: shipped Android `real_v1` seed 0 (`tilecnn_base`, 49,827 parameters, 77,384 bytes, SHA-256 `2982b5d7…e14a8aa`), ops list, family comparison table.
- [ ] FP32 vs INT8 table (macro-F1, farm sens/spec with CI) -- labelled synthetic.
- [ ] Golden model == TFLite reference: 0 mismatches over N tiles; +-2 LSB for optimized kernels.
- [ ] Heat-map demo figure (`results/.../figures`); phone app walkthrough (photo -> overlay -> risk -> local history) with physical A13 benchmark clearly marked pending.
- [ ] Lab-CPU latency per tile and per image (FP32 vs INT8); phone and board numbers marked "planned".
- [ ] FPGA: RTL simulation passes the exported test vectors (if M3 reached); resource estimate for Cyclone V.
- [ ] Limitations and next steps: real data, QAT if needed, phone app, board energy.
- [ ] Likely questions rehearsed: why not just a phone? why FPGA? what if no real data? cost? who uses it?
