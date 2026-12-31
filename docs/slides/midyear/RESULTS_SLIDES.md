# Mid-year defense — results slides

**Offline Enset Xanthomonas Wilt Screening and INT8 FPGA Implementation**

### 1 · Start with the inspection decision

![Inspection pipeline](../../figures/midyear/00-system.png)

96 × 96 tiles at stride 48 → three logits → region overlay → proportion marked. The goal is to prioritize inspection. The proportion marked is not an infection probability.

### 2 · Synthetic results: strong test numbers, real sensitivity to style

![V3 fixed cutoff results](../../figures/midyear/10-v3-scenes.png)

At the same frozen cutoff, the V3 synthetic model found 14/15 standard-test positives, 15/15 shifted-test positives, and 9/15 shaded shifted-validation positives. The latter has a Wilson 95% interval of 35.7–80.2%; its site-bootstrap interval is 18.2–100%. Only these generated cohorts have construction labels.

### 3 · Real photos: many flags and very few usable positives

![Wide-view and composite flagging](../../figures/midyear/23-real-wide.png)

**Exploratory: `ai_draft` wide-view labels and `folder_label` crop labels.** All 59 real wide views were replayed with three synthetic-trained controls. Among the 39 non-conflicting presumed-healthy photos, 78/117 model–image pairs were flagged. One photo was a draft suspect and no wide-view positive has expert confirmation. The positive/negative composite scene test flagged every model–scene pair; its fixed cutoff did not separate the classes. The five-fold wide-view gate is blocked by unresolved capture assignments and label conflicts.

### 4 · Source-disjoint leaf testing: transfer is asymmetric

![Cross-host leaf transfer](../../figures/midyear/21-real-leaf.png)

**Exploratory: `folder_label`.** Three-seed Enset→Enset image AUC was 0.882 [0.836, 0.919]; Enset→banana was 0.486 [0.418, 0.557]. The split keeps source/pHash groups intact. Leaf discrimination cannot establish wide-view performance.

### 5 · INT8 RTL verification and timing

![Quartus timing and utilization](../../figures/midyear/19-quartus.png)

CB12 golden/reference, C99 and Verilator outputs matched on 512 real tiles. The smaller, isolated P=8 trial matched on all 263 synthetic fixtures and ran in 624,893 simulated cycles per tile; the CB12 archive ran in 873,829 cycles. The virtual-pin CB12 build met the 50 MHz timing constraint. These are simulation and synthesis results; board latency and energy are unmeasured.

### 6 · Final evaluation gates

Independent labels and capture provenance, then the single [preregistered locked evaluation](../../final_eval_plan.md). Verify the correct DE1-SoC board manual before assigning pins and measuring matched end-to-end latency and energy. See the [full report](../../MIDYEAR_DEFENSE.md) for training curves, all confidence intervals, methods, and replay failures.
