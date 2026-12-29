# Resource budget (Cyclone V 5CSEMA5F31C6)

Device limits: **verify from the Terasic DE1-SoC datasheet and Intel device handbook** before quoting. The proposal used
about 85 K LE (32 070 ALMs), 87 DSP blocks and about 4 450 Kb of embedded memory.

## Model needs (from the golden model)
| Item | Value | How computed |
|---|---|---|
| Keras parameters | 49,827 | `results/bakeoff/CB12/report.json` |
| INT8 weights / int32 biases | 46,880 / 2,956 bytes | `layer_table.md` (BN folded) |
| Largest activation map | 48 x 48 x 32 = 73 728 bytes | after the first pointwise layer |
| MACs per tile | 6,336,768 | `layer_table.md`; one input per depthwise tap, includes FC |

## Quartus results (fill after every compile)
| Date | Commit | MAC lanes | Fmax (MHz) | ALMs | DSP | M10K bits | Cycles/tile (sim) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-24 | H4 (`tilecnn_top`, pre-pipeline) | 8 | 33.89 (Slow 85C) / 33.62 (Slow 0C) | 1,932 / 32,070 (6%) | 24 / 87 (28%) | 1,323,584 (212 / 397 M10K, 53%) | 873,799 | Quartus 18.1 Lite, `5CSEMA5F31C6`, virtual pins; fails 50 MHz Slow setup (`-9.510 ns`) |
| 2026-12-27 | `adfbbc3`, 6-stage requantizer + 16-word config | 8 | 54.12 (Slow 85C) / 53.44 (Slow 0C) | 1,790 / 32,070 (6%) | 24 / 87 (28%) | 1,323,704 (213 / 397 M10K, 54%) | 873,829 (Verilator, 263 tiles) | Quartus 18.1 Lite, `5CSEMA5F31C6`, virtual pins; 50 MHz met: worst setup `+1.286 ns`, worst hold `+0.123 ns`; expected unconstrained-pin warning only; not board-tested |
