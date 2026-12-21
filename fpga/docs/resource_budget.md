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
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |
