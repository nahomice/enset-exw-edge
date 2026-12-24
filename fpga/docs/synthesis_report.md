# H4 — Quartus Prime synthesis report (`tilecnn_top`, 2026-12-24)

Compiled `tilecnn_top` (`P = 8`, `ROM_DIR = "../sim/out/roms_p8"`) with
**Quartus Prime Lite Edition 18.1.0 Build 625** targeting Cyclone V
`5CSEMA5F31C6` (`quartus_sh --flow compile enset_exw`).
All I/O except `clk` are marked `VIRTUAL_PIN ON` in `fpga/quartus/enset_exw.qsf`
until pin assignments are taken from the Terasic DE1-SoC User Manual.
No board programming or hardware measurement was performed.

## Resource utilization (copied from `enset_exw.fit.summary` / `enset_exw.flow.rpt`)

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| Logic utilization (ALMs) | 1,932 | 32,070 | 6 % |
| Total registers | 1,254 | — | — |
| Total block memory bits | 1,323,584 | 4,065,280 | 33 % |
| Total RAM Blocks (M10K) | 212 | 397 | 53 % |
| Total DSP Blocks | 24 | 87 | 28 % |
| Total pins / virtual pins | 1 / 70 | 457 | < 1 % |
| Total PLLs / DLLs | 0 / 0 | 6 / 4 | 0 % |

## Timing analysis (copied from `enset_exw.sta.rpt` / `enset_exw.sta.summary`)

Clock constraint: `create_clock -name clk -period 20.000 [get_ports clk]` (`50.00 MHz`).

| Timing corner | Fmax / Restricted Fmax | Setup slack (ns) | Setup TNS (ns) | Hold slack (ns) | Min pulse width slack (ns) |
|---|---|---:|---:|---:|---:|
| Slow 1100mV 85C Model | **33.89 MHz** / 33.89 MHz | -9.510 | -111.316 | 0.228 | 8.845 |
| Slow 1100mV 0C Model | **33.62 MHz** / 33.62 MHz | -9.746 | -134.435 | 0.216 | 8.794 |
| Fast 1100mV 85C Model | — | 2.890 | 0.000 | 0.131 | 8.796 |
| Fast 1100mV 0C Model | — | 4.126 | 0.000 | 0.120 | 8.787 |

- **Critical warning count:** 3 across the flow (`1` in Fitter: `169085` unpinned `clk`
  with virtual I/O; `2` in Timing Analyzer: `332148` timing requirements not met
  at `50 MHz` in Slow 85C and Slow 0C corners).
- **Warnings:** 77 total reported by `quartus_sh` (including 4 in Fitter, 1 in
  Assembler, 3 in Timing Analyzer; 0 errors).
- **Notes:** Slow-corner Fmax is `33.89 MHz` (85C) / `33.62 MHz` (0C), matching
  Risk #2 in `microarchitecture.md` (combinational `high_mul` + `round_away` +
  clamp in stage 3 of `requantize.sv`, plus `64-bit` multiply). Either running at
  `<= 33 MHz` or adding 1 pipeline register before `round_away` in `requantize.sv`
  is needed to close `50 MHz` timing.

## Build times (`enset_exw.flow.rpt`)
- Analysis & Synthesis: `00:01:27`
- Fitter: `00:05:15`
- Assembler: `00:00:46` (`enset_exw.sof` generated, 6,690,368 B, local only)
- Timing Analyzer: `00:00:51`
- Total flow: `00:08:19` (`0` errors)
