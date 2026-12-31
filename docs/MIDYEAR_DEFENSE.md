# Mid-Year Defense Report

**Offline Enset Xanthomonas Wilt Screening and INT8 FPGA Implementation**

**BSc Thesis · Addis Ababa University**  
School of Electrical and Computer Engineering · CTBE  
**Students:** Nahom Wondale Habtamu and Yoseph Alene Abegaz  
**Advisor:** Dr. Biniam T. Gebru  
**Evidence through December 31, 2026**

## Executive summary

This project investigates whether a compact convolutional neural network can prioritize regions for expert inspection in wide-view enset photos and whether its integer inference can be reproduced on a resource-constrained FPGA. The mid-year work produced a reproducible synthetic data pipeline, six trained network variants, transfer and hard-negative experiments, a byte-exact integer reference, and a SystemVerilog accelerator verified in simulation. The design targets the Cyclone V on the Terasic DE1-SoC.

| Contribution | Evidence at mid-year |
|---|---|
| Data and evaluation | V3 contains five rendered styles and 60 disjoint synthetic sites. Sites are assigned before tiles are extracted. Separate validation and test shift splits expose style sensitivity. |
| Matched model comparison | On V3 shifted test, `small` averaged **90.89%** INT8 tile macro-F1 and `base` **91.78%** across three matched seeds. The paired difference was **−0.89 pp** (95% CI −4.88 to +3.61). |
| Exploratory real-image behavior | All **59** usable wide-view photos were scored by three synthetic-only controls. They flagged **78/117** model–image pairs for non-conflicting presumed-healthy photos. The only wide-view positive was a **draft suspect**, not a confirmed case. |
| Real leaf and composite tests | Group-held-out leaf AUC was **0.882** for enset→enset and **0.486** for enset→banana. A1 flagged all tested real-texture composites, including every non-target control. |
| Scene-level behavior | The V3 `base` run flagged **14/15** positive test scenes and **15/15** shifted-test positives; the separate shifted validation style exposed **6 misses out of 15**. |
| Integer agreement | The archived CB12 model matched the TFLite reference on **3,156 Python layer-output checks**. Verilator matched **263/263 end-to-end tiles** and **64,299,029 intermediate bytes**. |
| FPGA timing | The initial compile missed 50 MHz. The pipelined build met the target with a worst reported setup slack of **+1.286 ns** and used **213 of 397 M10K blocks**. This was an isolated virtual-pin Quartus compile. |

Results on actual photos are **exploratory, ai_draft/folder_label** results. An independently expert-labelled wide-view field cohort and board-level latency and energy measurements are still needed. Reported CPU timing, RTL cycle counts, and Quartus timing estimates are distinct measurements.

### Contents

1. [Problem, objectives and progress](#1-problem-objectives-and-progress)
2. [Data, grouping and preprocessing](#2-data-grouping-and-preprocessing)
3. [Model design, training and baseline comparison](#3-model-design-training-and-baseline-comparison)
4. [Controlled recipe and V3 synthetic evaluation](#4-controlled-recipe-and-v3-synthetic-evaluation)
5. [Transfer, false alerts and localization](#5-transfer-false-alerts-and-localization)
6. [Integer quantization and golden reference](#6-integer-quantization-and-golden-reference)
7. [FPGA microarchitecture](#7-fpga-microarchitecture)
8. [RTL verification and Quartus results](#8-rtl-verification-and-quartus-results)
9. [Conclusions and final-defense plan](#9-conclusions-and-final-defense-plan)
10. [Evidence and reproduction](#appendix-evidence-and-reproduction)

## 1. Problem, objectives and progress

Enset is an important crop in Ethiopia. The project focuses on screening wide-view photos for a visual signal worth investigating. Several plants may appear together with soil, shadows, weeds, natural leaf aging, and other conditions. A close-up leaf classifier alone does not answer whether a wide scene should be flagged or show where an expert should look. The intended workflow is to help agricultural office staff or extension workers prioritize inspection.

![Research pipeline from a wide-view scene to an inspection flag](figures/midyear/00-system.png)

*Figure 1. Research pipeline. The score is the share of tiles marked at an operating point; it is not a per-farm probability of infection.*

### Research objectives

1. Create a repeatable data, tiling, training, and evaluation pipeline with controls against near-duplicate and site leakage.
2. Compare small CNN designs on accuracy, shifted appearance, and deployment cost. Evaluate both tile classification and scene-level inspection flags.
3. Convert a trained model to full integer inference, formalize its numerical contract, and check agreement with a software reference.
4. Implement an FPGA architecture that fits the Cyclone V resource budget and verify arithmetic, layers, complete inference, and the bus interface in simulation.

| Stage | Main outcome |
|---|---|
| Initial bring-up | Synthetic renderer, coarse box labels, grouped splits, training pipeline and heat-map aggregation. |
| Baseline sweep | Nano, small, base, wide, k5 and deep variants; compared FP32, INT8, shifted appearance, footprint and CPU timing. |
| Transfer experiments | Added external leaf data, soil/landscape negatives and senescence examples. Followed with controlled recipe and F-series ablations. |
| Evaluation corrections | Added split-audit tests, isolated the final real holdout, corrected B7 replay, and ran independent-style V3 tests and the leaf-only control. |
| Hardware evidence | Frozen S0 integer export; arithmetic engines and top-level RTL; complete Verilator replay; two-tile bus test; timing closure in Quartus. |

## 2. Data, grouping and preprocessing

### 2.1 Evidence tiers

| Tier or cohort | Role | Mid-year limit |
|---|---|---|
| Tier 0 synthetic scenes | Known generator labels, repeatable appearance shifts, evaluation and hardware vectors. | The generator simplifies real symptoms, plant geometry, clutter and camera behavior. |
| External leaf pools | Develop and compare leaf-level transfer; evaluate Enset and banana separately. | Close-up, within-source leaf discrimination does not establish wide-view performance. Historical exposure limits independence for some pools. |
| Exploratory real negatives and look-alikes | Probe false alerts and train selected negative-only extensions. | Historic labels are provisional or AI-drafted; the replay is small and clustered by capture site. |
| Reserved real wide-view set | Held for final evaluation once experimental choices and expert labels are ready. | 22 checksum-protected photos; labels were unfilled for this report. No accuracy is reported from this set. |

R0 screened 3,914 paths, retaining 3,281 byte-unique real photos in 3,065 near-duplicate components. None matched the 22 locked originals by SHA-256 or the preregistered pHash rule. Training membership was documented for 2,481 of the unique photos. The inventory, expert sheets and per-image reports stay in private local storage; this report publishes aggregate results.

| Real-photo source | Enset | Banana | Unknown host | Total unique |
|---|---:|---:|---:|---:|
| Usable wide views | 1 draft suspect | 58 presumed healthy | 0 | 59 |
| Close views | 500 folder positives, 499 healthy | 813 folder positives, 219 healthy, 318 other | 1 suspect, 3 healthy, 3 other | 2,356 |
| Background images | 0 | 0 | 825 | 825 |
| Other / unknown view | 1 | 31 | 9 | 41 |

Host assignments are inferred from source metadata. A folder positive is not an expert-confirmed wide-view case. **There are zero documented expert-confirmed real wide-view positives.**

### 2.2 Synthetic scenes and split discipline

The renderer varies soil, foliage, brightness, blur, scene layout, age and severity cues, and includes background distractors. Views from a farm share plant locations, layout and style. Splitting after tiling would put visually overlapping patches in both training and evaluation. Instead, the site is assigned before tiling, with checks for farm/site disjointness. V3 deliberately separates a cool, shaded validation style from the bright, soft-contrast shifted test style. An audit found that V2 placed site 4 in both training and shifted validation; V3 is the grouped replacement. The older and newer runs are not matched augmentation trials.

![V3 site counts and class imbalance by split](figures/midyear/01-data.png)

*Figure 2. V3 contains 24 training, 6 validation, 12 shifted-validation, 6 test and 12 shifted-test sites. The retained tile sets contain 3,000 training tiles and 1,500 per evaluation split.*

| V3 tile split | EXW-suspect | Other condition | Healthy / background |
|---|---:|---:|---:|
| Training | 355 | 369 | 2,276 |
| Validation | 55 | 24 | 1,421 |
| Shifted validation | 62 | 39 | 1,399 |
| Test | 54 | 46 | 1,400 |
| Shifted test | 91 | 38 | 1,371 |

### 2.3 Tile labels and scene aggregation

- **Tiling:** the reference pipeline uses 96 × 96 RGB tiles at 48-pixel stride. The 960 × 720 reference scene yields 19 columns × 14 rows, or 266 tiles. Edge tiles are clamped inside the image.
- **Labels:** a tile inherits a boxed class when the overlap meets the 50% rule; EXW takes priority. The 10%–50% ambiguous band is ignored. Remaining tiles of boxed scenes become healthy/background. Unboxed scenes supply scene-level evaluation, rather than inferred tile supervision.
- **Scoring:** softmax converts logits to class probabilities; tiles with `P(EXW) ≥ t` are marked. The scene score is `R = marked tiles / all tiles`; adjacent marks can be summarized as four-connected clusters. A scene is flagged when its risk satisfies the chosen scene cutoff. In V3 the comparator is `R ≥ τ`.
- **Evaluation:** tile macro-F1 gives equal weight to the classes and is more informative than accuracy on background-heavy data. Scene sensitivity counts detected positives; specificity counts correctly cleared negatives. ROC-AUC describes ranking across cutoffs. Threshold-specific accuracy and AUC answer different questions. When interval estimates are available, report the relevant grouping unit and denominator.

A distant or partly hidden affected plant may never occupy enough of any tile to get a positive training label. Overlap makes localization smoother but introduces tile dependence. Neither an impressive tile count nor a high tile accuracy substitutes for independent farms.

## 3. Model design, training and baseline comparison

### 3.1 Architecture and training

The base TileCNN uses a stride-2 stem followed by four depthwise-separable stages, average pooling, and three output logits for EXW-suspect, other condition, and healthy/background. Depthwise `3×3` operations learn spatial features without a dense cross-channel kernel; pointwise `1×1` convolutions mix channels. Variants change width, depth or kernel size. The design budget is below 200,000 parameters. Training uses supervised cross-entropy, class weighting, and validation-based checkpoint selection; the controlled CB experiments use Adam, batch size 64, a maximum of 25 epochs and patience 5 on validation loss. The actual recipe, seed and augmentation settings are preserved per run.

![Train and validation loss curves for all six original architectures](figures/midyear/02-family-loss.png)

*Figure 3. Six archived seed-0 loss histories on a shared axis. Per-epoch class predictions were not retained for these archived runs.*

![Matched V3 per-epoch validation macro-F1, EXW recall, accuracy and majority baseline](figures/midyear/03-training-details.png)

*Figure 4. Matched V3 seed-0 validation curves share a score axis. The majority-class accuracy line shows why accuracy alone can look strong when target tiles are scarce. The selected epoch minimizes validation loss.*

### 3.2 Original synthetic architecture sweep

| Model | Parameters | FP32 test tile macro-F1 | INT8 test tile macro-F1 | INT8 shifted tile macro-F1 | INT8 test / shift scene AUC |
|---|---:|---:|---:|---:|---:|
| Nano | 14,035 | 92.78% | 92.78% | 91.06% | 1.000 / 0.917 |
| Small | 29,483 | 93.89% | 94.16% | **94.52%** | 0.983 / 1.000 |
| Base | 49,827 | 93.09% | 92.61% | 77.89% | 1.000 / 0.892 |
| Wide | 107,379 | 95.19% | **94.95%** | 77.70% | 0.992 / 0.808 |
| K5 | 53,667 | 94.11% | 94.11% | 90.77% | 0.950 / 1.000 |
| Deep | 70,539 | 92.98% | 92.75% | 84.24% | 1.000 / 0.917 |

![Tile macro-F1 and scene ROC-AUC across six original model variants](figures/midyear/05-family-quality.png)

*Figure 5. Original synthetic sweep, seed 0. Both axes are truncated to expose differences; the exact values are in the table. Tile macro-F1 and scene ROC-AUC use different prediction units.*

![INT8 model sizes and CPU latency from the original architecture sweep](figures/midyear/06-family-cost.png)

*Figure 6. Recorded INT8 model sizes and lab CPU timing per tile. The original small model occupied 51.7 KB and ran in about 0.185 ms per tile in that saved benchmark. Do not compare these values directly with RTL cycles or the separate V3 run’s CPU timing.*

**Interpretation.** The original sweep is historical, not a robustness ranking. In the matched three-seed V3 comparison below, `small` was competitive with `base`; the confidence interval does not establish superiority.

| Matched V3 shifted-test INT8 macro-F1 | Mean | Sample SD | 95% site + seed bootstrap |
|---|---:|---:|---:|
| Nano | 79.14% | 22.54 pp | 53.91–93.70% |
| Small | 90.89% | 1.44 pp | 86.26–93.86% |
| Base | 91.78% | 1.93 pp | 87.31–94.84% |
| K5 | 75.51% | 23.16 pp | 51.40–90.85% |

The paired small-minus-base mean was −0.89 pp [−4.88, +3.61] pp, passing the preregistered small-width hardware trial criterion. Nano and k5 each selected epoch 1 on one seed and showed much larger spread; those runs are retained.

## 4. Controlled recipe and V3 synthetic evaluation

### 4.1 Controlled recipe comparison (CB)

The CB experiment fixed the architecture, data partitions and INT8 verification method. It used 3,000 training tiles, 1,500 validation tiles, 1,500 separate shifted-validation tiles, and 24 scenes in a synthetic farm-validation cache. It varied brightness, contrast, channel gain, class weights, learning rate and weight decay. It screened 11 recipes at seed 42, then confirmed the control and two shortlisted recipes on seeds 0, 1 and 2. Screening used the weaker of standard and shifted INT8 validation macro-F1, with recall at the cap as a tiebreaker. The screen seed was excluded from confirmation. The protocol called for a positive lower paired confidence bound and a gain at least as large as the seed spread before claiming improvement.

![Single-seed screened recipes versus three-seed confirmation intervals](figures/midyear/08-bakeoff.png)

*Figure 7. The single-seed screen shortlisted decay (CB10, 93.90% weaker-domain macro-F1) and square-root class weighting (CB07, 93.31%) against the control screen (92.29%). The right panel shows three-seed shifted-validation macro-F1 with grouped 95% bootstrap intervals.*

| Confirmation recipe | Standard INT8 validation F1 | Shifted INT8 validation F1 | Interpretation |
|---|---:|---:|---|
| Control | 92.83% | 90.06% | Reference for pairing. |
| Decay | 91.64% | 83.89% | Positive single-seed screen result did not replicate in the mean. |
| Square-root weighting | 94.15% | 88.79% | Higher mean in-domain F1 did not establish a shifted gain. |

![Training and validation loss for controlled, F-series and real-negative runs](figures/midyear/04-ablation-loss.png)

*Figure 8. Archived loss histories share a common scale. Dotted lines show saved checkpoints when available. Per-epoch class predictions were not stored for these historical fits; the new runs in Figures 4 and 25 supply those curves without inventing old values.*

The confirmation did not establish a reproducible improvement under the stated rule. CB12, the seed-0 control, is the frozen FPGA export. It is not identified as the best model for field images. The ablation results preserve failed hypotheses and seed sensitivity, both important when deciding what to retest.

### 4.2 V3 tile evaluation: strong augmentation on one seed

The V3 experiment reran the base model after enforcing the grouped splits and fixing an augmentation batch-shape defect. The INT8 results below use three-way tile argmax. The saved report compares the same checkpoint before and after conversion.

| Synthetic tile split | FP32 macro-F1 | INT8 macro-F1 | INT8 EXW recall | INT8 EXW precision | INT8 EXW ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Validation | 94.70% | 95.21% | 94.55% | 82.54% | 0.9976 |
| Shifted validation | 81.71% | 81.71% | 56.45% | 87.50% | 0.9736 |
| Test | 93.28% | 93.52% | 88.89% | 75.00% | 0.9954 |
| Shifted test | 93.09% | 93.24% | 91.21% | 76.85% | 0.9891 |

![V3 tile metrics and shifted test confusion matrix](figures/midyear/09-v3-tiles.png)

*Figure 9. INT8 preserves the aggregate FP32 result on these synthetic splits. The shifted-test confusion matrix counts 83/91 correct EXW tiles and 25 healthy/background tiles classified as EXW; color intensity is row-normalized.*

FP32 and reference INT8 predicted different classes on **2/1,500** validation, **0/1,500** shifted validation, **1/1,500** test and **1/1,500** shifted-test tiles.

### 4.3 Scene-level screening at a validation-selected cutoff

The V3 scene evaluator flags tiles at `P(EXW) ≥ 0.50`, then chooses the scene threshold on standard validation. The frozen scene cutoff is `0.04887218045`, equivalent to **13 of 266 tiles** at this image size. The rule is applied unchanged below. Each evaluation split shown has 40 scenes. Views can share a farm, so these are scene counts, not independent-farm sample sizes.

| Synthetic split | TP | FN | TN | FP | Sensitivity | Specificity | Scene ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shifted validation | 9 | 6 | 25 | 0 | **60.0%** | 100.0% | 0.9813 |
| Test | 14 | 1 | 25 | 0 | 93.3% | 100.0% | 1.0000 |
| Shifted test | 15 | 0 | 24 | 1 | 100.0% | 96.0% | 1.0000 |

![V3 sensitivity and specificity with per-scene risk dots and frozen cutoff](figures/midyear/10-v3-scenes.png)

*Figure 10. The gap between high scene ROC-AUC and lower recall at a fixed cutoff is clearest on shifted validation. The dots use the rounded risks in the archived report; confusion counts use the unrounded scores.*

| Split | Sensitivity: site bootstrap / Wilson 95% | Specificity: site bootstrap / Wilson 95% |
|---|---|---|
| Shifted validation | 18.2–100% / 35.7–80.2% | 100–100% / 86.7–100% |
| Test | 82.4–100% / 70.2–98.8% | 100–100% / 86.7–100% |
| Shifted test | 100–100% / 79.6–100% | 86.4–100% / 80.5–99.3% |

Site bootstrap preserves repeated views by resampling sites. Wilson assumes individual scenes and is reported as a secondary descriptive interval. A degenerate empirical bootstrap interval indicates that the resampled sites contained no observed errors for that endpoint; it does not imply certainty. Figure 22 in the appendix shows the sensitivity/specificity curves around the frozen cutoff.

![Three synthetic V3 examples and INT8 heat overlays: flag, miss, and false alarm](figures/midyear/11-synthetic-heatmaps.png)

*Figure 11. Purposefully selected synthetic examples, recomputed from the saved V3 INT8 model. Left: correctly flagged positive, 18/266 marked. Center: missed positive, 11/266. Right: false alarm, exactly 13/266, at the inclusive cutoff. Red represents the average EXW probability over covering tiles. These examples explain failure modes; they are not a representative accuracy sample.*

**What V3 establishes.** The pipeline maintained comparable FP32/INT8 performance and detected most positives in two synthetic test splits at the frozen cutoff. It also missed six shaded-style positives in shifted validation. The study uses one seed and has no matched V1/V2 comparison, so it does not isolate the effect of augmentation or establish robustness on real farms.

## 5. Transfer, false alerts and localization

**Real-photo evidence in this section is exploratory, ai_draft or folder_label.** Only synthetic and composite metrics use their known construction labels as ground truth for the given experiment.

### 5.1 Early hybrid and hard-negative training

Initial leaf transfer added close-up images to synthetic context. The first pool contained 999 examples (500 bacterial-wilt labelled, 499 healthy); the expanded pool contained 2,287 examples across wilt, healthy, and a look-alike class. Later hard-negative runs added soil, generated backgrounds, and senescent leaf appearances to address non-target responses. The protocol and evaluated data change between stages, so this sequence is useful for engineering diagnosis rather than causal before-and-after estimates.

![Selected hybrid and hard-negative runs: training and validation loss](figures/midyear/20-early-loss.png)

*Figure 12. Historical transfer training curves use a shared loss scale. Epoch counts differ because checkpoints and stopping were selected within each run; per-epoch class metrics were not archived.*

![Hybrid leaf scores, synthetic shift and hard negative false positive rates](figures/midyear/07-early-transfer.png)

*Figure 13. External-leaf accuracy and synthetic shifted tile macro-F1 are separate metrics. The right panel shows measured soil and senescence false positives for the specified development sets. Senescence was evaluated only for G4.*

The expanded hybrid k5 run reported 78.86% external-leaf accuracy and 90.20% synthetic shifted F1. G3 `small` flagged 1/204 held-out soil tiles (0.49%) and k5 2/204 (0.98%); both G4 variants were 0/204. Both variants of G3 and G4 returned 0/400 target classifications on the archived generated landscape checks. G4 k5 and G4 small flagged 5/200 (2.50%) and 18/200 (9.00%) of senescence tiles respectively. The same-image fine-tuning check had 30/30 healthy-background validation tiles and supplies no EXW recall estimate.

### 5.2 F-series cumulative data ablation

The twelve F-series slots fix the base architecture and cover three seeds per arm. Transitive perceptual-hash groups and scene proxies separate training from the study’s evaluation partitions; synthetic composite parents come from train only. Historical exposure and incomplete species records limit claims about external independence. There was no real landscape coverage in this study.

| Arm | Training addition | Shifted synthetic EXW recall at 1% calibration cap | Enset leaf AUC | Banana leaf AUC |
|---|---|---:|---:|---:|
| A0 · F01–03 | Synthetic control (CB12–14 reused) | .735 [.472, .928] | .570 [.433, .706] | .625 [.528, .710] |
| A1 · F04–06 | A0 plus leaf data | .735 [.590, .859] | .865 [.805, .914] | .844 [.792, .890] |
| A2 · F07–09 | A1 plus groupA and soil negatives | .502 [.312, .693] | .783 [.709, .848] | .801 [.734, .861] |
| A3 · F10–12 | A2 plus leaf-on-soil composites and landscape proxies | .548 [.319, .790] | .833 [.758, .903] | .824 [.755, .884] |

![F series shifted recall and Enset and banana AUC with grouped intervals](figures/midyear/12-f-series.png)

*Figure 14. Three-seed INT8 means with grouped 95% bootstrap intervals conditional on frozen cutoffs. The 1% cap is chosen on synthetic validation and transferred to the shift domain; it does not force 1% false positives on the shifted images or the leaf pools.*

Adding leaves improved within-source leaf ROC-AUC over the synthetic-only control. Adding more negatives reduced exploratory alerts but lowered mean shifted synthetic recall relative to A1. The experiment did not establish a shifted-recall gain from A3 over A2. A within-source prior-only classifier has AUC 0.5 where both classes are present; soil and groupA do not provide both classes for AUC.

### 5.3 Leaf-only control and corrected false-alert replay

L1 fit a leaf-only model on exactly 1,827 grouped training leaves. Enset and banana validation sets contained 200 and 256 images, respectively. Over three seeds, Enset AUC was 0.8254–0.8790 and banana AUC 0.7922–0.8675. The validation sets informed stopping and are not independent tests of a finalized model.

The B7 replay originally compared signed logits with a probability cutoff; that run was discarded. The corrected replay applies the frozen thresholds to dequantized softmax outputs from SHA-verified tiles. Two views with training exposure were removed from **every** arm, leaving six views at one proxy site. Results aggregate three seeds by two provisional three-image cohorts, so each bar has nine model–image pairs but only three distinct photos.

![Leaf-only validation AUC and corrected B7 false alert replay](figures/midyear/13-l1-b7.png)

*Figure 15. Left: L1 leaf validation AUC (truncated scale). Right: B7 corrected replay. The A2/A3 bars are zero on these particular views. With no confirmed positive scenes and only one proxy site, B7 cannot estimate field sensitivity or specificity.*

S4 found **zero** exact, direct pHash-near, raw-site or archive-capture-proxy overlaps with B7 in each of A2/A3 slots F07–F12. This certifies archived proxies only; it does not authenticate physical sites.

### All 59 usable real wide views, three frozen controls (R1-DESC-01)

The all-image five-fold gate failed: 25 of the 59 views lacked an assigned capture component, 19 had conflicting labels, and 41 had at least one of these issues. Instead, three independently seeded **synthetic-only** CB models scored every usable real wide-view photo with their archived synthetic operating points. This is a descriptive replay. The private outputs record R, marked tiles, total tiles and connected clusters for all 177 model–image pairs.

| Provisional cohort | Unique photos | Pairs above scene cutoff | Interpretation |
|---|---:|---:|---|
| Non-conflicting presumed healthy | 39 | 78/117 | Frequent flagging on presumed-healthy photos. |
| Conflicting presumed healthy | 19 | 35/57 | Labels need review before interpretation. |
| One draft EXW suspect | 1 | 3/3 | Three scores on one photo; no sensitivity estimate. |
| Known-group presumed-healthy subset (six capture groups) | 18 | 40/54 | 74.1% flagged; grouped 95% CI **50.0–90.0%**. |

### Source-disjoint real leaf testing and cross-host transfer (R2-01)

The held-out groups contain 257 banana test files (162 folder positives) and 200 enset files (100 folder positives). Train and test source groups cannot overlap. Each direction uses three fresh nano checkpoint seeds. Each image score is the mean of five crop scores; 95% intervals resample complete source/pHash groups, preserving the fitted seeds.

| Source → test host | Tile/crop AUC (95% CI) | Image AUC (95% CI) |
|---|---:|---:|
| Banana → banana | .722 [.670, .771], 1,285 crops | .741 [.686, .795], 257 photos |
| Banana → enset | .663 [.607, .715], 1,000 crops | .673 [.612, .730], 200 photos |
| Enset → banana | .486 [.424, .551], 1,285 crops | .486 [.418, .557], 257 photos |
| Enset → enset | .854 [.811, .890], 1,000 crops | .882 [.836, .919], 200 photos |

These within-pool AUCs do not justify substituting one host for another. The uncertainty is conditional on the selected sources and models, and the tested transfer conflates host and source differences.

### Real-texture composites (R3-01)

On 18 real background photos from six capture groups, build target-crop, other-crop and healthy-crop scenes with matching paste sizes and positions, using held-out leaf source groups. At the three frozen A1 cutoffs the models flagged **54/54** target pairs and **108/108** non-target pairs: composite sensitivity 100%, specificity **0%**. Two-way background/leaf group intervals were [100,100]% and [0,0]% from 1,998 usable draws, because every model–scene pair was flagged. This is failure to discriminate at the fixed cutoff on these composites, not a field estimate.

### 5.4 Sensitivity to adding real healthy negatives

The `real_v1` extension adds real healthy negatives to the A3-style training pool. The sensitivity audit used saved reports and paired bootstrap draws across three seeds, holding each backend’s recorded operating point fixed. At the primary 1% threshold protocol, `real_v1` reduced Enset-leaf false-positive rate by **24.00 percentage points** [−49.46, −4.13] but reduced Enset-leaf recall by **23.00 points** [−32.72, −13.62]. Soil false positives also decreased by a point estimate of 2.80 points, with an upper confidence limit of zero. Shifted synthetic changes were uncertain. That is a trade-off between clearing negatives and retaining positives, not a blanket improvement.

![Paired real v1 minus A3 recall and false positive differences](figures/midyear/14-sensitivity.png)

*Figure 16. Positive recall change is favorable; negative false-positive-rate change is favorable. Intervals crossing zero do not establish a directional change. Neither cutoff was refit using these comparisons.*

Threshold-free, matched A3 → real_v1 AUC was .986 → .976 on synthetic validation, .959 → .980 on shifted validation, .833 → .805 on Enset leaves, and .824 → .836 on banana leaves. All four paired difference intervals crossed zero. On Enset leaves, the AUC change was −2.87 pp [−9.54, +3.69], while the 1%-cap recall moved −23.00 pp. Ranking and the effect of a transferred cutoff are distinct.

### 5.5 Visual review (V01)

V01 is a separate desktop localization experiment, not part of the FPGA classifier. An ExtraTrees appearance localizer used 96 procedural training scenes and 24 procedural validation scenes before a 48-scene holdout. It measures visible cues using generated appearance masks: pixel intersection-over-union, fraction of markers centered on the matching mask, and fraction of positive scenes with a matching marker. For example, broad discoloration produced 19/23 matching markers and a matching marker in 19/21 positive scenes. Seven of twelve background-only scenes received a marker; two received a discoloration marker. The green reference was often segmented but only marked correctly in 14/36 positive scenes.

![Procedural visual localization scores and background-only marker counts](figures/midyear/15-visual.png)

*Figure 17. Procedural visual inspection evidence and failure modes. A supported appearance marker helps inspect a region; its presence or absence is not an EXW label.*

## 6. Integer quantization and golden reference

1. Train the model in FP32. Fold batch normalization through the conversion path, calibrate activations from **training** examples, and export fixed batch-size-one INT8 input and output. The CB protocol used 300 calibration tiles.
2. Convert RGB bytes to signed input with `q = pixel − 128` (input scale `1/128`, zero point `0`). Use symmetric per-output-channel signed weights, per-tensor activation quantization, and signed INT32 bias and accumulation. Accumulate the centered activation products plus bias, then requantize, add the output zero point and clamp.
3. Reproduce the TFLite **reference** rounding rules in NumPy. For CB12, convolutions use the double-rounding requantization path, the final fully connected layer uses the single-rounding path, and the integer average pool rounds ties away from zero. The reshape is a view.
4. Export layer configurations, weights, bias, multipliers, shifts, and test vectors. Verify bit-exact reference agreement before comparing each hardware stage. Optimized CPU kernels are evaluated separately because their integer outputs can differ by a few LSBs.

| Integer evidence | Recorded result |
|---|---|
| V3 synthetic quantization loss | INT8 had 93.52% test macro-F1 vs. FP32’s 93.28%; no degradation on this split. Optimized-kernel peak difference: 1 LSB. |
| F-series reference agreement | Golden matched the reference on 158,952 tile evaluations; this count aggregates runs, not unique farms. Optimized kernels reached 4 LSB for F04 and 3 for F12; F05 banana macro-F1 dropped 2.65 points. |
| S0 frozen export (CB12) | 263 fixtures: 86 per class plus black, white, noise, checkerboard and saturation. Exact match on all 3,156 Python layer-output checks and 263 output logit vectors. |

The design allows exact software/hardware equivalence to be checked even if the classifier makes a wrong prediction. Numerical correctness makes the result reproducible; disease discrimination is evaluated separately. The CB12 export is bound to SHA-256 `00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6`.

**Real-tile parity, R4-01.** A separate 512-tile fixture took 32 enset wide tiles, 160 banana wide tiles, 160 enset close tiles and 160 banana close tiles. NumPy golden and TFLite reference matched across 6,144 layer checks; C99 and P=8 Verilator full-network outputs matched on 512/512 tiles. Verilator verified 5,632 compute layers and 125,175,296 intermediate bytes. The optimized lab CPU differed by 1 LSB on 147/512 tiles; the separate device-runner check differed by 1 LSB on 126/512. Both optimized runs changed one argmax, and the device runner **failed** the strict zero-difference requirement. These figures are numerical parity checks, not classification accuracy.

## 7. FPGA microarchitecture

The target part is the Cyclone V `5CSEMA5F31C6`. The approved Option A uses eight shared MAC lanes (`P=8`), one shared pipelined requantizer, an integer pooling path and asymmetric ping-pong activation storage. The layer sequencer reads the packed configuration and iterates across the network. A shared datapath reduced duplicated arithmetic and made the equivalence test easier to maintain compared with separate engines per layer type. The more parallel Option B was an analysis alternative, not a measured design.

![Logical flow of the P8 shared RTL accelerator](figures/midyear/16-hw-flow.png)

*Figure 18. Simplified logical dataflow. The sequencer alternates the banks after each layer; pooling and reshape have their own paths, and the classifier tail returns three signed logits.*

### Workload and on-chip storage

| Item | Frozen CB12 export |
|---|---:|
| Input tile | 96 × 96 × 3 = 27,648 signed bytes |
| Arithmetic layers / reshape view | 11 / 1 |
| MACs per tile in FPGA layer table | 6,336,768 (padded taps counted; pooling additions excluded) |
| Weight bytes / bias bytes | 46,880 / 2,956 before lane padding |
| SRAM bank A / B | 36,864 / 73,728 bytes |
| Total SRAM for activations | 110,592 bytes, a 36,864-byte saving versus two peak-sized banks |
| Highest individual activation | `L02`, 48 × 48 × 32 = 73,728 bytes |

![CB12 MAC operations and activation size by FPGA layer](figures/midyear/17-layer-cost.png)

*Figure 19. The four pointwise convolutions dominate the MAC count, while early spatial layers set the peak storage. The reshape’s plotted output size is its logical view, not a second buffer.*

The `tilecnn_top` streaming controller exposes tile ingestion, logits, completion and cycle count. The Avalon-MM wrapper adds register-based transport and exercises stall behavior. A C99 integer reference and an HPS-side Linux driver were written as baselines for future board work. The driver was syntax-checked, while actual Lightweight Bridge and DDR integration are pending hardware validation.

## 8. RTL verification and Quartus results

### 8.1 Verification from units to full network

| Check | Scope | Result |
|---|---|---|
| ModelSim requantizer | 200,048 directed and random vectors across single and double rounding, with stalls, bubbles and reset. | Zero mismatches. |
| ModelSim MAC | 100,416 vectors including bias load, accumulation, stalls and bubbles. | Zero mismatches. |
| Bench negative paths | Missing, empty, truncated, malformed or intentionally corrupt data. | All 12 negative cases failed as expected. |
| Early ModelSim top | Six end-to-end inputs including five corner patterns. | All logits matched; 873,799 simulated cycles per tile. |
| C99 reference | 263 frozen input tiles. | Zero mismatches or class disagreements on host. |
| Final Verilator regression | 263 checksum-verified test inputs, 2,893 layer checks, 64,299,029 intermediate bytes and full-network comparison. | Zero mismatches and class disagreements; every tile took 873,829 cycles in simulation. |
| Avalon-MM Verilator exercise | Two tiles, 2,306 response wait states. | Passed in 1,805,270 simulated cycles. |

![RTL test coverage by type and analytic versus simulated tile cycles](figures/midyear/18-verification.png)

*Figure 20. Verification counts on a log scale use different units and must not be added together. The 873,829-cycle observed value sits between the 832,689-cycle nominal model and 924,100-cycle conservative estimate.*

The observed cycle count is about 4.9% above the nominal analytical estimate. At an **assumed** 50 MHz this corresponds to about **17.48 ms per tile** (about **57.2 tiles/s**) for the simulated top-level interval, including its tile input stream. The estimate excludes external bus and software overhead. No physical speedup or energy conclusion follows.

**Isolated small-width integer implementation (S1-RTL-01).** The seed-0 `small` trial passed all **263 synthetic fixtures**, 2,893 compute-layer checks and 53,072,085 intermediate-byte comparisons with zero deviations; NumPy and TFLite reference also agreed on 3,156 layer outputs. The trial took **624,893 simulated cycles per tile** versus CB12's **873,829**, a reduction of about **28.5% in simulated cycles**. The narrower ROM/schedule descriptors were generated in a separate build. The small trial has no independently measured Quartus clock or board latency.

### Same-model CPU timing and P-scaling

CB12 base INT8 on the Intel i7-1165G7, one thread, 12 timed passes over all 263 S0 tiles: the optimized median was **0.1547 ms/tile** [95% pass-bootstrap CI .1543–.1549], p95 .1817 ms; the reference median was **7.6719 ms/tile** [7.4884–8.2563], p95 11.294 ms. The CPU timer encloses invocation after input loading, whereas the 873,829-cycle RTL timing includes the tile input stream. Neither comparison is a measured board speedup.

| P | Scheduled cycles/tile | DSP scenario | M10K packed-bank scenario |
|---|---:|---:|---:|
| 8 | 873,829 (anchored to RTL) | 24 | 213 |
| 16 | 508,069 estimated | 28 estimated | 213 estimated |
| 24 | 495,973 estimated | 32 estimated | 195 estimated |

The schedule rounds output channels by lane group, allows a shared requantization stage to limit issue, and retains the P8 residual. Resource columns are hypothetical packing estimates, not validated fits. No quick P16 Quartus run was used because the current RTL has P8-specific ROM offsets/memory sizes. The local DE1 manual is for Cyclone II; pin assignments remain stopped until the correct **DE1-SoC Cyclone V** manual is supplied.

### 8.2 Timing closure and resource use

The earlier Quartus run failed its 20 ns (50 MHz) timing constraint at both slow corners. The later pipelined requantization path and configuration alignment met the constraint while maintaining exact network results. All external signals except the clock used virtual I/O for this trial; the clock pin was not constrained to a physical pin location. This is the gate for future board integration, rather than a board sign-off.

| Quartus 18.1 / Cyclone V | Dec 24 pre-pipeline | Dec 27 pipelined trial |
|---|---:|---:|
| Slow 85 °C Fmax | 33.89 MHz | **54.12 MHz** |
| Slow 0 °C Fmax | 33.62 MHz | **53.44 MHz** |
| Worst setup slack at 50 MHz | −9.746 ns | **+1.286 ns** |
| Worst hold slack | +0.120 ns | **+0.123 ns** |
| ALMs | 1,932 / 32,070 | 1,790 / 32,070 |
| Registers | 1,254 | 1,402 |
| DSP blocks | 24 / 87 | 24 / 87 |
| M10K blocks | 212 / 397 | 213 / 397 |
| Embedded memory bits | 1,323,584 | 1,323,704 / 4,065,280 |

![Quartus pre- and post-pipeline Fmax and logic/DSP/memory resource utilization](figures/midyear/19-quartus.png)

*Figure 21. Slow-corner timing before and after the pipeline change. M10K block utilization is approximately 54% despite using about 33% of available memory bits, so block packing is the more constrained memory measure in this build.*

## 9. Conclusions and final-defense plan

### Conclusions supported by the evidence

- **Evaluation design matters as much as the model score.** A strong synthetic tile ranking does not guarantee a good scene decision at one frozen threshold. The six shaded validation misses illustrate the limitation directly.
- **A useful background model requires diverse negatives.** Leaf transfer improved within-source rankings, while negative-focused training reduced some exploratory alerts at a cost to recall. The report retains the false alarms, misses and results that did not replicate.
- **The FPGA implementation reproduces the reference.** The golden specification, unit vectors, layer snapshots, complete tile replay and bus simulation establish functional agreement in the tested conditions. The isolated compile passed 50 MHz; the board remains the next integration milestone.

| Next milestone | Acceptance evidence |
|---|---|
| Independent data readiness | Obtain permission and expert-confirmed positives, negatives and look-alikes from multiple sites. Verify site/duplicate isolation and freeze the protocol before evaluating. |
| Screening validation | Report scene and farm-grouped recall, specificity, false alarms and intervals at a preselected operating point; stratify by lighting, range and plant size. Keep the locked set for one final evaluation. |
| Hardware integration | Verify physical pins and reset/clocking, connect Platform Designer/HPS/DDR, and compare board outputs to the frozen golden vectors through the actual bus. |
| End-to-end benchmark | Measure tile and batch latency plus energy under a documented fixed workload, including I/O and software overhead where relevant. Compare against a matched CPU/HPS baseline. |
| Final defense | Present which stakeholders were consulted, field limitations, failed as well as successful cases, and any changes required for repeatable use. |

**Suggested oral focus:** Start with the pipeline (Figure 1), then show the model trade-off (Figure 5), one correct flag, miss and false alarm (Figure 11), the full verification coverage (Figure 20), and the timing closure (Figure 21). Keep learning curves, grouped intervals and resource details available for questions.

## Appendix: Evidence and reproduction

| Evidence group | Primary source |
|---|---|
| Data contract and protected split | [Data protocol](DATA_PROTOCOL.md), [`configs/default.yaml`](../configs/default.yaml), V3 summary and site groups in `data/data_npy_v3/`. |
| Training and architecture sweep | `results/models_comparison/comparison_summary.json`, per-model `history_seed0.json`; [experiment log](EXPERIMENT_LOG.md). |
| Transfer and hard negatives | Archived JSON summaries under `results/hybrid_models*`, `results/soil_landscape_models/` and `results/senescence_hardened_models/`; experiment log E007–E016. |
| CB and V3 | `results/bakeoff/CB*/report.json`, `comparison.json`, `results/v3_strong/base/report.json`. |
| L1, F-series, B7, sensitivity and V01 | `results/leaf_l1/`, `results/f_series/summary.json`, `results/b7_v2/b7_results.json`, `results/sensitivity_audit/summary.json`, `results/visual_review_v1/holdout.json`. |
| FPGA integer reference | [S0 export report](../fpga/docs/s0_report.md), [layer table](../fpga/docs/layer_table.md), [memory and interface contract](../fpga/docs/interface_spec.md). |
| FPGA architecture and simulation | [Architecture proposal](../fpga/docs/microarchitecture.md), [S1 arithmetic](../fpga/docs/s1_report.md), [S3–S5 implementation](../fpga/docs/s3_s5_report.md), `fpga/sim/out/full_p8/report.json` and `bridge_p8_mm/report.json`. |
| FPGA timing and resources | [Original synthesis report](../fpga/docs/synthesis_report.md), [before-and-after resource budget](../fpga/docs/resource_budget.md). |

### Rebuild the figures

From the repository root in the project Python environment:

```text
python scripts/make_midyear_figures.py
```

The script uses saved public-safe summaries and locally generated V3 scenes, replays the three synthetic images, and writes 25 PNGs under `docs/figures/midyear/`. The Git-ignored study artifacts need to be available locally. The report uses saved outcomes and does not require retraining. The protected wide-view plan is in [R5-01](final_eval_plan.md). B8 sheets and a blank expert review CSV are local at `results/next_phase/b8_review/` (69 sheets covering 3,281 unique photographs). The 59-image replay has one JSON file per image and a private `wide_photo_atlas.pdf` in `results/next_phase/r1_descriptive/`.

![V3 synthetic scene sensitivity and specificity as the cutoff changes](figures/midyear/22-scene-cutoffs.png)

*Figure 22. Descriptive cutoff sweeps; the indicated frozen operating point was chosen before these evaluations.*

![Leaf image AUC for both within-host and cross-host directions](figures/midyear/21-real-leaf.png)

*Figure 23. Real leaf image results with source/pHash-group intervals. Folder labels are provisional; each test photo contributes one aggregate score per seed.*

![Flagged real wide-view pairs and real-texture composite pairs](figures/midyear/23-real-wide.png)

*Figure 24. Real wide-view replay and composite stress test. Bars show model–image pairs, not independent sampling units or field accuracy.*

![Epoch-level scores for both host-specific leaf training runs](figures/midyear/24-real-training.png)

*Figure 25. Folder-labelled source-host training runs show per-epoch macro-F1, recall and accuracy. Validation shares the source-host label mixture; held-out target groups never select a checkpoint.*

Useful check commands, with their saved inputs and tools available:

```text
python scripts/verify_test_set.py
python -m pytest -q
python scripts/export_hw_files.py --all --check
python scripts/run_verilator.py --jobs 2 --run full_p8
python scripts/run_verilator.py --bridge-only --run bridge_p8_mm
```

The report itself does not open the final holdout images or regenerate its labels. The [experiment log](EXPERIMENT_LOG.md) remains the record of original protocols, corrections, artifact locations, and limitations.
