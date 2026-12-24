# S2 — TileCNN accelerator micro-architecture proposal (Gate G2)

Status: **APPROVED at Gate G2 (2026-12-24): Option A (`P = 8`, 1 shared double-buffered `requantize`, asymmetric ping-pong `36,864 B + 73,728 B`, compact `int8` shift ROM).**
Target: Terasic DE1-SoC (`5CSEMA5F31C6`, Cyclone V SoC). Reference graph: S0 export
`fpga/sim/vectors/manifest.json` (interim model `CB12`, SHA-256
`00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6`).
Integer specification: `src/exw/golden.py` and verified S1 blocks (`mac_unit.sv`,
`requantize.sv`).

All cycle counts, latency/throughput figures, and ALM/DSP/M10K numbers below are
**estimates** derived analytically from `manifest.json`; no synthesis, Fmax, power,
or board measurement has been run. Device limits referenced from
[resource_budget.md](resource_budget.md) (~85 K LE / 32,070 ALMs, 87 DSP blocks,
~4,450 Kb embedded RAM) remain to be verified against the DE1-SoC datasheet,
Intel Cyclone V handbook, and Quartus reports at Gate G3.

## 1. Architecture comparison

| Criterion | **Option A (Recommended): Layer-serial shared `P`-lane MAC array** | **Option B: Separate engines per layer type** |
|---|---|---|
| Engines | One parameterized `P`-lane MAC array (`CONV_2D 3x3`, `DW 3x3`, `CONV_2D 1x1`, `FC`), 1 shared double-buffered `requantize`, 1 small `AVGPOOL 6x6` accumulator | Dedicated engines: `CONV 3x3` (`P=8`), `DW 3x3` (`P=4`), `PW 1x1` (`P=8`), `AVGPOOL` (`1`), `FC` (`3`) |
| MAC lanes | `P` (recommended **`P = 8`**) | `23` (`8 + 4 + 8 + 3`, estimate) |
| `requantize` units | `1` shared (double-buffered, hidden when `P <= 9`) | `4` (one per compute engine, unless arbitrated) |
| Activation SRAM | Ping-pong **Bank A (`36,864 B`) + Bank B (`73,728 B`) = `110,592 B`** | Serial: same `110,592 B`; pipelined across tiles: `272,131 B` raw (`213` M10K floor, estimate) |
| Parameter ROM | Single banked set (`48,160 B` padded weights @ `P=8` + bias/mult/shift/cfg) | Same bytes, split across 4 separate ROM interfaces + routing muxes |
| Estimated cycles/tile (serial) | **`832,689`** (double-buffered, `P=8`, estimate); `924,100` conservative (`OH=4`, estimate) | `918,913` (serial, `P_dw=4`, estimate) |
| Inter-tile pipelined bottleneck | Not applicable (layer-serial) | **`607,104`** (PW stage `L02+L04+L06+L08`, estimate; 2.46× more activation SRAM needed) |
| Verification / RTL risk | Low: one datapath verified across all 12 layers via golden vectors | High: 5 engines, 4x testbench effort, complex inter-engine handshakes |

**Recommendation: Option A (`P = 8`) with 1 shared double-buffered `requantize` unit.**
Because all 10 MAC layers satisfy `dot_len >= 9 >= P = 8` (minimum dot length is
`3×3 = 9` in depthwise layers `L01/L03/L05/L07`), draining `8` finished accumulators
into a single `requantize` instance at 1/cycle is completely overlapped with the next
output group's MAC cycles. That saves 7 × (`32×32`) multipliers compared to replicating
`requantize` per lane, while preserving `~95%` theoretical MAC utilization (estimate)
and fitting comfortably in on-chip SRAM.

## 2. Block diagram (Option A, `P = 8`)

```mermaid
flowchart LR
  IN["Tile Input Stream\n(int8, 96x96x3)"] --> BANKA["Ping-Pong SRAM\nBank A: 36,864 B"]
  subgraph CORE["tilecnn_top (weight-agnostic, parameterized P)"]
    CTRL["Layer Sequencer FSM\n(config_L00..L11)"]
    BANKA <--> LB["3-Row Line Buffer\n(max 4,608 B, SAME pad)"]
    BANKB["Ping-Pong SRAM\nBank B: 73,728 B"] <--> LB
    LB --> MAC["P=8 mac_unit Lanes\n(S1, 1-cycle, int32 acc)"]
    WROM["Banked Weight ROM\n(8 lanes, 48,160 B pad)"] --> MAC
    BROM["Bias ROM\n(744x32b padded)"] --> MAC
    MAC --> ACCBUF["Double-Buffered\nAccumulator Latch (P x 32b)"]
    ACCBUF --> RQ["Shared requantize\n(S1, 3-stage, double/single)"]
    MROM["Mult + Shift ROM\n(744x32b + 744x8b)"] --> RQ
    BANKA --> POOL["AVGPOOL 6x6 Unit\n(sum 36, round half-away)"]
    BANKB --> POOL
    POOL --> BANKA
    CTRL --> LB
    CTRL --> MAC
    CTRL --> RQ
    CTRL --> POOL
  end
  RQ --> BANKA
  RQ --> BANKB
  RQ --> OUT["3 x int8 Logits\n(done flag, cycle counter)"]
```

## 3. Dataflow per layer type

All layers match `exw.golden.GoldenModel` (`fpga/docs/interface_spec.md`):

- **`L00` (`CONV_2D 3×3`, stride 2, `SAME` pad `0/1/0/1`, `3→16`):** Reads `96×96×3`
  from Bank A (`input_zp = 0`) through the 3-row line buffer. For each output `(ho, wo)`
  and channel group `g ∈ [0, ceil(Cout/P)-1]`, `load_bias` initializes all `P` lanes,
  then `3×3×3 = 27` MAC cycles broadcast one input byte (or `input_zp` on padded taps,
  contributing zero after subtraction) to all `P` lanes with lane-specific weights.
  Outputs write to Bank B with `double` rounding and clamp from `config_L00.mem`.
- **`L01, L03, L05, L07` (`DEPTHWISE_CONV_2D 3×3`, stride 1 or 2, `16/32/64/128`):**
  Reads `P` adjacent channels simultaneously for each window tap (line buffer and
  banks packed as `P`-byte words for `Cin` divisible by `P`). Each lane `p` receives
  its own activation channel `g·P + p` and its own `3×3` filter (`9` MAC cycles after
  `load_bias`). `double` rounding.
- **`L02, L04, L06, L08` (`CONV_2D 1×1`, stride 1, `VALID`, `16→32`, `32→64`, `64→128`,
  `128→256`):** Bypasses the 3-row line buffer. Broadcasts each input channel `c ∈ [0, Cin-1]`
  to all `P` lanes (`Cin` MAC cycles after `load_bias`). `double` rounding.
- **`L09` (`AVERAGE_POOL_2D 6×6`, `256` ch):** Reads 36 signed `int8` samples per
  channel from Bank B into a 32-bit adder, computes `sign(acc) * ((|acc| + 18) // 36)`
  (exact round-half-away-from-zero matching `golden.py`), and writes 256 bytes to Bank A.
  Uses a small shift-add or constant-reciprocal/exact-compare circuit (no divider IP).
- **`L10` (`RESHAPE`):** Zero-copy view of the 256-byte pooled vector in Bank A.
- **`L11` (`FULLY_CONNECTED 256→3`):** Runs on the same `P`-lane MAC array (`1` group,
  `3` active lanes, `5` masked/padded lanes), `256` MAC cycles after `load_bias`, then
  drains the 3 active lanes through `requantize` with `single_round = 1` and clamp
  `[-128, 127]` into the 3 output logit registers.

## 4. Buffer and ROM plan (from `manifest.json`, `P = 8`)

### Ping-pong activation SRAM (even/odd bank assignment)

| Tensor | Bytes | Assigned bank |
|---|---:|---|
| Input (`96×96×3`) | 27,648 | Bank A |
| `L00` out (`48×48×16`) | 36,864 | Bank B |
| `L01` out (`48×48×16`) | 36,864 | Bank A |
| `L02` out (`48×48×32`) | **73,728** | Bank B (peak) |
| `L03` out (`24×24×32`) | 18,432 | Bank A |
| `L04` out (`24×24×64`) | 36,864 | Bank B |
| `L05` out (`12×12×64`) | 9,216 | Bank A |
| `L06` out (`12×12×128`) | 18,432 | Bank B |
| `L07` out (`6×6×128`) | 4,608 | Bank A |
| `L08` out (`6×6×256`) | 9,216 | Bank B |
| `L09` / `L10` out (`256`) | 256 | Bank A (in-place reshape) |
| `L11` out (`3` logits) | 3 | Output registers |

Asymmetric ping-pong: **Bank A = 36,864 B**, **Bank B = 73,728 B** (**110,592 B**
total vs `147,456 B` for symmetric `2 × 73,728 B`, saving `36,864 B`).
For `L00` (`Cin = 3`, not divisible by `8`), Bank A supports byte-addressed reads
(or packs 3 bytes per pixel within the same 27,648 B footprint); for `L01..L09`,
channels are multiples of `8` and addressed as `P`-byte (`64-bit`) words so depthwise
layers read all `8` channels in 1 cycle.

### Line buffer (for `k = 3` layers)

| Layer | Input `(H×W×C)` | `2×W×C` (B) | `3×W×C` (B) |
|---|---|---:|---:|
| `L00` | `96×96×3` | 576 | 864 |
| `L01` | `48×48×16` | 1,536 | 2,304 |
| `L03` | `48×48×32` | 3,072 | **4,608** |
| `L05` | `24×24×64` | 3,072 | **4,608** |
| `L07` | `12×12×128` | 3,072 | **4,608** |

A 3-row rotating line buffer sized to **`4,608 B`** covers every `3×3` layer.

### Parameter ROMs (weight-agnostic, loaded from `fpga/sim/vectors/*.mem`)

- Raw model totals (`manifest.json`): `46,880 B` weights (`L08` alone is `32,768 B`,
  or `69.9%`), `2,956 B` biases (`739` channels × 4 B), `2,956 B` multipliers,
  `2,956 B` shifts (`192 B` layer configs). Total raw: **`55,940 B`**.
- Padded for `P = 8` banking (`L11` rounds `3 → 8` channels):
  - Weights: `48,160 B` (`+1,280 B` padding = `5 × 256 B` in `L11`), `6,020 B`/lane.
  - Channels: `744` padded (`93`/lane).
  - Biases: `744 × 4 B = 2,976 B` (`372 B`/lane).
  - Multipliers: `744 × 4 B = 2,976 B` (shared, read 1/cycle by shared `requantize`).
  - Shifts: exported as `int32` (`2,976 B`); all 739 S0 shifts lie in `[-11, -5]`,
    fitting signed `int8` (`744 B`) — storing `int8` inside ROM saves 3 M10K blocks
    (estimate) while keeping range `[-31, 31]` (or `[-128, 127]`) for future retrains.

## 5. Control FSM and register map

```
IDLE -> LOAD_TILE -> RUN_LAYER(L00..L08) -> RUN_POOL(L09) -> RUN_FC(L11) -> DONE -> IDLE
```

- `SOFT_RESET` or `!rst_n` returns synchronously to `IDLE` and clears `busy`, `done`,
  `error`, and the cycle counter.
- `tilecnn_top` exposes a streaming tile input (`in_valid`/`in_data`, with `in_ready`
  added in S3/S4), `start`, `busy`, `done`, `logits[3]`, and a 32-bit cycle counter.
- The HPS lightweight bridge register map (`0xFF200000`, `fpga/hps/driver/fpga_regs.h`)
  remains unchanged (`VERSION 0x00`, `CTRL 0x04`, `STATUS 0x08`, `TILE_ADDR 0x0C`,
  `N_TILES 0x10`, `OUT_ADDR 0x14`, `CYCLES 0x18`). `TILE_ADDR`/`OUT_ADDR`/`N_TILES`
  are implemented when the Platform Designer DMA wrapper is built (post-S4).

## 6. Latency formulas and cycle estimates

For `CONV_2D` (`Ho×Wo`, `Cin→Cout`, kernel `Kh×Kw`) and `DEPTHWISE_CONV_2D` (`dot = Kh×Kw`,
otherwise `dot = Cin×Kh×Kw`), let `g = ceil(Cout / P)`.

- **Double-buffered shared `requantize` (estimate):**
  `C_mac(L) = Ho · Wo · ceil(Cout / P) · max(dot + 1, P) + 16`
- **Conservative un-overlapped (`OH = 4` per group, estimate):**
  `C_cons(L) = Ho · Wo · ceil(Cout / P) · (dot + 4)`
- **`AVERAGE_POOL_2D` (`L09`, serial 1 ch, estimate):** `256 · (36 + 2) + 16 = 9,744` cycles (`9,728` without FSM overhead).
- **`RESHAPE` (`L10`):** `0` cycles.
- **`FULLY_CONNECTED` (`L11`, `dot = 256`, `Cout = 3`):** `ceil(3 / P) · max(257, P) + 16` (`273` cycles for `P >= 3`).

### Scaling across `P` (Option A, double-buffered, **estimates**)

| `P` | Cycles/tile (est.) | Est. @ 50 MHz | Est. @ 100 MHz | MAC eff. (est.) | Padded weights (B) |
|---:|---:|---:|---:|---:|---:|
| 1 | 6,590,899 | 131.82 ms (7.6 tile/s) | 65.91 ms (15.2 tile/s) | 96.1% | 46,880 |
| 4 | 1,655,217 | 33.10 ms (30.2 tile/s) | 16.55 ms (60.4 tile/s) | 95.7% | 47,136 |
| **8** | **832,689** | **16.65 ms (60.0 tile/s)** | **8.33 ms (120.1 tile/s)** | **95.1%** | **48,160** |
| 16 | 447,345 | 8.95 ms (111.8 tile/s) | 4.47 ms (223.5 tile/s) | 88.5% | 50,208 |

At `P = 16`, efficiency drops from `95.1%` to `88.5%` because depthwise `dot + 1 = 10 < 16`
stalls the single shared `requantize` unit for `6` cycles per output pixel-group.

### Per-layer breakdown at `P = 8` (**estimates**)

| ID | Op | `g` | `px` | `dot` | DB cycles (est., excl. +16) | Conservative `OH=4` (est.) | % of total (DB) |
|---|---|---:|---:|---:|---:|---:|---:|
| L00 | CONV_2D 3×3/2 | 2 | 2,304 | 27 | 129,024 | 142,848 | 15.5% |
| L01 | DEPTHWISE 3×3/1 | 2 | 2,304 | 9 | 46,080 | 59,904 | 5.5% |
| L02 | CONV_2D 1×1 | 4 | 2,304 | 16 | 156,672 | 184,320 | 18.8% |
| L03 | DEPTHWISE 3×3/2 | 4 | 576 | 9 | 23,040 | 29,952 | 2.8% |
| L04 | CONV_2D 1×1 | 8 | 576 | 32 | 152,064 | 165,888 | 18.3% |
| L05 | DEPTHWISE 3×3/2 | 8 | 144 | 9 | 11,520 | 14,976 | 1.4% |
| L06 | CONV_2D 1×1 | 16 | 144 | 64 | 149,760 | 156,672 | 18.0% |
| L07 | DEPTHWISE 3×3/2 | 16 | 36 | 9 | 5,760 | 7,488 | 0.7% |
| L08 | CONV_2D 1×1 | 32 | 36 | 128 | 148,608 | 152,064 | 17.8% |
| L09 | AVGPOOL 6×6 | — | 256 | 36 | 9,728 | 9,728 | 1.2% |
| L10 | RESHAPE | — | — | — | 0 | 0 | 0.0% |
| L11 | FC 256→3 | 1 | 1 | 256 | 257 | 260 | 0.0% |
| **Total** | | | | | **832,513** (+176 FSM = **832,689**) | **924,100** | **100.0%** |

## 7. Resource estimates (Option A, `P = 8`, **all values are estimates**)

| Resource | Estimate | Basis |
|---|---:|---|
| On-chip bits (raw) | ~1,360,448 bits (int8 shift) / ~1,378,304 bits (int32 shift) | `48,160` W + `2,976` B + `2,976` M + `744`/`2,976` S + `110,592` A/B + `4,608` linebuf |
| M10K blocks (raw floor, 10,240 b/blk) | ~133 M10K (est.) | Ideal bit packing ignoring port-width rounding |
| M10K blocks (`1024×8` / `1024×32` simple banking) | ~174 M10K (est.) | `48` W + `8` B + `4` M + `1` S (int8) + `36` Bank A + `72` Bank B + `5` linebuf |
| DSP blocks (18×18 / 9×9 modes) | ~10–14 DSP (est.) | `8` × (`9×8`) MAC lanes + `1` × (`32×32`) `requantize` multiplier (verify in Quartus) |
| ALMs (control, linebuf mux, pooling, rounding) | ~2,500–5,000 ALMs (est.) | Rough pre-synthesis range; replace with Quartus fitter output at G3 |

Note: `174` M10K blocks (`~1.74 Mb` capacity) is well below the proposal's `~4.45 Mb`
budget in `resource_budget.md`, leaving headroom for HPS FIFOs and wider `2×73,728 B`
symmetry (`+36` M10K) if simpler addressing is preferred. Exact Cyclone V M10K count
and utilization will be read from the Quartus report at G3.

## 8. Risks and mitigations

1. **Unverified device/board documentation:** Device limits are from the proposal and
   `enset_exw.qsf` pin locations are untrusted until the DE1-SoC User Manual is supplied.
   *Mitigation:* keep S2–S5 simulation-only; do not program the board before verifying pins.
2. **Stage-3 timing in `requantize.sv`:** Combinational `high_mul` + `round_away` + clamp
   may limit Fmax below `100 MHz` on Cyclone V `-C6`. *Mitigation:* target `50 MHz` first
   at G3; insert one pipeline register before `round_away` only if timing fails.
3. **ModelSim Starter Edition regression time:** `263` tiles × `~833k` cycles (`~219M`
   cycles) can be slow in Starter Edition. *Mitigation:* S3 verifies every layer across all
   `263` tiles via standalone per-layer benches where fast, and S4 runs timed subsets /
   reports exact simulated tile count and cycles (labeled "RTL simulation cycles").
4. **Weight replacement after data study:** `CB12` weights are interim. *Mitigation:*
   all weights/biases/mults/shifts/configs load from `.mem` files (`interface_spec.md`);
   store shifts as signed 8-bit covering `[-31, 31]` (or raw `int32` if preferred).
5. **DMA / HPS overhead not modeled:** Cycle estimates above cover compute only inside
   `tilecnn_top`, excluding DDR3 transfer and HPS control overhead. *Mitigation:* record
   both compute cycles (`EXW_REG_CYCLES`) and end-to-end wall-clock time at H7.

## Gate G2 decision requested

Please approve before starting Stage S3 (`conv_engine.sv`):
1. **Option A (`P = 8` shared MAC array + 1 shared double-buffered `requantize`)**, or a different `P` (`4` / `16`) / Option B?
2. **Asymmetric ping-pong** (`Bank A = 36,864 B`, `Bank B = 73,728 B`) and **compact `int8` shift ROM** (`[-128, 127]`, covering `[-31, 31]`), vs symmetric `2 × 73,728 B` / raw `int32` shift ROM?
