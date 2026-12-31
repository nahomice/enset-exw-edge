# Experiment log

One row per run you may cite. Never edit old rows; add a correction row.

| ID | Date | Git commit | Config | Seed | Data (tier, n images, splits) | Result (farm-level first) | Notes |
|---|---|---|---|---|---|---|---|
| E000 | | | configs/default.yaml | 0 | Tier 0 synthetic | pipeline check only | **not a field result** |
| E001 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=1.000, Test INT8 F1=92.78%, Shift F1=91.06%, Lat=0.172ms | tilecnn_nano (14k params, 32KB). Bit-exact golden ✓ |
| E002 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=0.983, Test INT8 F1=94.16%, Shift F1=94.52%, Lat=0.185ms | tilecnn_small (29k params, 51.7KB). **Best shift robustness. Recommended edge target.** INT8 drop=−0.27pp. Bit-exact golden ✓ |
| E003 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=1.000, Test INT8 F1=92.61%, Shift F1=77.89%, Lat=0.204ms | tilecnn_base (50k params, 75.6KB). Original architecture. Bit-exact golden ✓ |
| E004 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=0.992, Test INT8 F1=94.95%, Shift F1=77.70%, Lat=0.289ms | tilecnn_wide (107k params, 140.4KB). Best in-domain F1 but poor shift robustness. Bit-exact golden ✓ |
| E005 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=0.950, Test INT8 F1=94.11%, Shift F1=90.77%, Lat=0.265ms | tilecnn_k5 (54k params, 79.1KB). 5×5 depthwise. Good shift. Bit-exact golden ✓ |
| E006 | 2026-11-29 | pending | configs/default.yaml | 0 | Tier 0 synthetic (.npy, 128×128 tiles, 70/15/15 split) | Farm AUC=1.000, Test INT8 F1=92.75%, Shift F1=84.24%, Lat=0.197ms | tilecnn_deep (71k params, 102.2KB). 5-stage deeper net. Bit-exact golden ✓ |
| E007 | 2026-12-01 | pending | scripts/train_hybrid.py | 42 | External Enset leaves (500 BW / 499 Healthy, 70/15/15) + Synthetic context | ExtLeaf INT8 Acc=81.67%, EXW-AUC=0.894, SynTest F1=93.97%, Lat=0.189ms | Stage-1 hybrid tilecnn_small (40 ep, ReduceLROnPlateau, INT8 drop=1.00pp). Bit-exact golden ✓. **Pretraining only (close-up leaves)** |
| E008 | 2026-12-01 | pending | scripts/train_hybrid.py | 42 | External Enset leaves (500 BW / 499 Healthy, 70/15/15) + Synthetic context | ExtLeaf INT8 Acc=81.67%, EXW-AUC=0.883, SynTest F1=93.77%, SynShift F1=74.42%, Lat=0.259ms | Stage-1 hybrid tilecnn_k5 (36 ep, INT8 drop=0.33pp). Bit-exact golden ✓. Best background balance on real sample1.png (66 Healthy / 51 EXW) |
| E009 | 2026-12-01 | pending | scripts/train_hybrid.py | 42 | External Enset leaves (500 BW / 499 Healthy, 70/15/15) + Synthetic context | ExtLeaf INT8 Acc=79.00%, EXW-AUC=0.852, SynTest F1=90.85%, SynShift F1=74.61%, Lat=0.155ms | Stage-1 hybrid tilecnn_nano (40 ep, INT8 drop=-2.00pp). Bit-exact golden ✓ |
| E010 | 2026-12-05 | pending | scripts/train_soil_landscape.py | 42 | Leaves (999) + Kaggle Soil (1,378 across 8 types) + Procedural sky/hills/dry-grass + Leaf-on-Soil + Syn context (70/15/15) | LeafAcc=81.00%, LeafAUC=0.897, **Soil-EXW-FPR=0.98%**, **Land-EXW-FPR=0.00%**, SynF1=88.69%, Lat=0.248ms | Stage-1.5 background-hardened tilecnn_k5 (19 ep). Bit-exact golden ✓. Visually eliminates bottom-right bare soil false alarms on sample1.png |
| E011 | 2026-12-05 | pending | scripts/train_soil_landscape.py | 42 | Leaves (999) + Kaggle Soil (1,378 across 8 types) + Procedural sky/hills/dry-grass + Leaf-on-Soil + Syn context (70/15/15) | LeafAcc=80.67%, LeafAUC=0.891, **Soil-EXW-FPR=0.49%**, **Land-EXW-FPR=0.00%**, SynF1=88.25%, Lat=0.168ms | Stage-1.5 background-hardened tilecnn_small (37 ep). Bit-exact golden ✓. Best soil false-positive rejection (1/204 unseen soil tiles) |
| E012 | 2026-12-05 | pending | scripts/train_soil_landscape.py | 42 | Gen 3 + Natural Senescence Hard Negatives (900 tr / 160 va / 200 te papery margins & dry trunk sheaths) | LeafAcc=82.67%, LeafAUC=0.901, **SoilFP=0.00%**, **LandFP=0.00%**, **SenFP=2.50%**, SynF1=85.72%, Lat=0.258ms | Gen 4 senescence-hardened tilecnn_k5 (32 ep). Bit-exact golden ✓. 0% Soil/Land FP on held-out tests |
| E013 | 2026-12-05 | pending | scripts/train_soil_landscape.py | 42 | Gen 3 + Natural Senescence Hard Negatives (900 tr / 160 va / 200 te papery margins & dry trunk sheaths) | LeafAcc=82.33%, **LeafAUC=0.911**, **SoilFP=0.00%**, **LandFP=0.00%**, **SenFP=9.00%**, SynF1=87.43%, Lat=0.174ms | Gen 4 senescence-hardened tilecnn_small (24 ep). Bit-exact golden ✓. **Best sample1.png localization (72 Healthy/BG, 45 EXW, 35.9% filtered risk)** |
| E014 | 2026-12-10 | pending | scripts/train_hybrid.py | 42 | External leaves 2,287 (1,314 BW / 320 Segatoka=OTHER / 653 Healthy) + Synthetic context (70/15/15) | ExtLeaf INT8 Acc=74.93%, EXW-AUC=0.858, SynTest F1=93.05%, SynShift F1=74.32%, Lat=0.209ms | Stage-1 hybrid tilecnn_nano, 40 ep, INT8 drop=0.15pp. Bit-exact golden ✓. Expanded leaf set (new 814 BW + 320 Segatoka + 154 Healthy) |
| E015 | 2026-12-10 | pending | scripts/train_hybrid.py | 42 | External leaves 2,287 (1,314 BW / 320 Segatoka=OTHER / 653 Healthy) + Synthetic context (70/15/15) | ExtLeaf INT8 Acc=76.53%, EXW-AUC=0.867, SynTest F1=93.28%, SynShift F1=76.39%, Lat=0.203ms | Stage-1 hybrid tilecnn_small, 40 ep, INT8 drop=-0.15pp. Bit-exact golden ✓ |
| E016 | 2026-12-10 | pending | scripts/train_hybrid.py | 42 | External leaves 2,287 (1,314 BW / 320 Segatoka=OTHER / 653 Healthy) + Synthetic context (70/15/15) | ExtLeaf INT8 Acc=78.86%, EXW-AUC=0.880, SynTest F1=92.38%, **SynShift F1=90.20%**, Lat=0.568ms | Stage-1 hybrid tilecnn_k5, early stop 35 ep (best 25), INT8 drop=0.58pp. Bit-exact golden ✓. Best leaf metrics + shift robustness of the three |

## CB — controlled recipe comparison, preregistered 2026-12-20

Base `e52c645` plus local study files; hashes and counts in `results/bakeoff/manifest.json`.
Config key below = `configs/experiments/bakeoff.yaml` recipe over defaults and `configs/default.yaml`.
Source A, Tier 0 only. Train 3,000 tiles; val and new val_shift 1,500 each; separate farm_val 24 scenes.
Base TileCNN 96/48, 49,827 parameters, BN 0.9; Adam, batch 64, up to 25 epochs, patience 5 on val loss.
Calibrate on 300 train tiles; check INT8 ops, exact golden vs reference, optimized <=2 LSB,
and <=2 pp macro-F1 drop per domain. Results: `results/bakeoff/CBxx/report.json`.
Rank eligible challengers by lower of the two INT8 macro-F1s, then lower recall at the cap, then listed order.
Cap: 1% of non-EXW tiles, exclude boundary ties, per validation domain. Also transfer the val cut unchanged.
Farm risk cut from synthetic farm_val only. No test splits. Budget: 11 screens + control and top two
on seeds 0/1/2. Paired site bootstrap (2,000 draws, 95%, require all classes), also resample seeds
for confirmation. Require positive paired lower bound and gain >= larger seed range for any improvement.
Commands with repo Python: `scripts/bakeoff.py prepare`, `scripts/bakeoff.py run 1 1`, `scripts/bakeoff.py run 2 11`.
Source B: alert rate on presumed-healthy images (ai_draft, banana?) pending historical usage records;
`scripts/audit_bakeoff_usage.py` found 34 groupA candidates, none cleared. Exploratory only.

| Run | Config key | Seed | Hypothesis |
|---|---|---:|---|
| CB01 | control | 42 | Reference recipe establishes the paired baseline. |
| CB02 | bright | 42 | Wider exposure jitter improves low-light recall. |
| CB03 | contrast | 42 | Contrast jitter reduces reliance on scene contrast. |
| CB04 | gain | 42 | Channel jitter improves robustness to white balance. |
| CB05 | mild | 42 | Moderate combined jitter preserves class colour cues. |
| CB06 | strong | 42 | Strong combined jitter improves worst-domain F1. |
| CB07 | sqrt | 42 | Softer class weighting reduces background confusion. |
| CB08 | strong_sqrt | 42 | Softer weighting offsets strong jitter's precision cost. |
| CB09 | low_lr | 42 | Smaller updates improve validation stability. |
| CB10 | decay | 42 | Decoupled weight decay improves generalization. |
| CB11 | strong_low_lr | 42 | Smaller steps stabilize strong jitter. |

### Confirmation preregistration — 2026-12-20

`scripts/bakeoff.py run 2 11` selected decay (CB10, weaker F1 0.93895) and sqrt
(CB07, 0.93306). CB01 control: 0.92291. CB10 transferred tile FPR 0.01191.
Same config keys and protocol. Repo Python: `scripts/bakeoff.py run 12 20`, then `scripts/bakeoff.py summary`.
Screen seed excluded from confirmation. Stop after CB20.

| Run | Config key | Seed | Hypothesis |
|---|---|---:|---|
| CB12 | control | 0 | Measure paired baseline and seed variation. |
| CB13 | control | 1 | Measure paired baseline and seed variation. |
| CB14 | control | 2 | Measure paired baseline and seed variation. |
| CB15 | decay | 0 | Weight decay improves weaker-domain F1 beyond seed spread. |
| CB16 | decay | 1 | Weight decay improves weaker-domain F1 beyond seed spread. |
| CB17 | decay | 2 | Weight decay improves weaker-domain F1 beyond seed spread. |
| CB18 | sqrt | 0 | Softer weights improve weaker-domain F1 beyond seed spread. |
| CB19 | sqrt | 1 | Softer weights improve weaker-domain F1 beyond seed spread. |
| CB20 | sqrt | 2 | Softer weights improve weaker-domain F1 beyond seed spread. |

## F-series — preregistration, 2026-12-20

**internal ablation, no claim of lifetime independence**

Base e52c645 plus local study files. Config `configs/experiments/f_series.yaml`.
Question: how do cumulative data additions change within-source discrimination and alerting?
Held out means absent from every F training and calibration set. Prior groupA exposure unknown;
leaf pools used historically and subsequently expanded. Exclude SWEB, both samples and locked test.
Split seed 42: group transitive pHash distance <=4; hold out about 20% of leaf groups per
origin/class and one third of groupA pseudo-sites and soil subfolder proxies. Quarantine ambiguous
origins and cross-source conflicts. No real landscape coverage. Report banana and enset separately.
Reuse synthetic val, val_shift and farm_val. Freeze CB control (96/48, BN 0.9, 49,827 parameters,
Adam, val-loss stopping, train-only INT8 calibration). Verify archived A0 training fingerprints,
model hashes and seeds before reuse; otherwise train within that slot. Twelve slots including A0.
One resized example per leaf and soil file; groupA RGB long side 960, all overlapping tiles.
A3 only: one 80px leaf-on-soil patch per training leaf, one sky/hill proxy per training soil.
All generated parents must be in train. Save exact IDs, groups and hashes per run.
Primary: INT8 EXW recall and achieved tile FPR at the synthetic-val 1% cap (5% secondary).
Transfer each backend's frozen cut to all domains; farm risk cut from synthetic farm_val at
target sensitivity 0.90. Report alert rate on presumed-healthy images (ai_draft, banana?).
Report macro-F1 over supported classes, within-source EXW AUC (undefined for single-class sets),
source-only train class priors with global train fallback, FP32 vs INT8 and exact golden parity.
Use paired group/seed bootstrap (2,000 draws, 95% intervals conditional on frozen cutoffs).
No improvement claim below the larger seed range or if paired CI includes zero.
Repo Python: `scripts/f_series.py prepare`, `scripts/f_series.py run FIRST LAST`, `scripts/f_series.py summary`.

| Run | Arm | Seed | Hypothesis |
|---|---|---:|---|
| F01 | A0 | 0 | Synthetic control measures baseline transfer. |
| F02 | A0 | 1 | Synthetic control measures baseline transfer. |
| F03 | A0 | 2 | Synthetic control measures baseline transfer. |
| F04 | A1 | 0 | Adding leaves improves within-origin leaf AUC. |
| F05 | A1 | 1 | Adding leaves improves within-origin leaf AUC. |
| F06 | A1 | 2 | Adding leaves improves within-origin leaf AUC. |
| F07 | A2 | 0 | Adding real groupA and soil negatives reduces image alerts. |
| F08 | A2 | 1 | Adding real groupA and soil negatives reduces image alerts. |
| F09 | A2 | 2 | Adding real groupA and soil negatives reduces image alerts. |
| F10 | A3 | 0 | Adding composites and synthetic landscapes improves shifted recall. |
| F11 | A3 | 1 | Adding composites and synthetic landscapes improves shifted recall. |
| F12 | A3 | 2 | Adding composites and synthetic landscapes improves shifted recall. |

### F split amendment — 2026-12-20, before any F slot

**internal ablation, no claim of lifetime independence**

The first proposal held out 737/825 soil files and 6/8 groupA validation images came
from S08 (archived manifest: `results/f_series_initial/data/manifests/all_sources.csv`).
Use counts only. Preserve the number of whole groups per stratum. For groupA and soil,
minimize distance from one third of eligible images held out. For groupA allow at most
50% from any one pseudo-site. Take the first minimum in seed-42 shuffled combination
order; stop if infeasible. Keep leaf and synthetic memberships. Rebuild A3 from training
parents and verify the revised manifest before scoring.

### F01–F12 outcomes — 2026-12-20

**internal ablation, no claim of lifetime independence**

Local `results/f_series/` at base e52c645, revised `freeze.json` SHA-256
`4170b90ceb4ebd854a9526a25cc5bb50ff98bea6e49d3b3fc7378d31250a7c96`.
Repo Python `scripts/f_series.py run` ranges `1 3`, `4 6`, `7 9`, `10 12`, then
`scripts/f_series.py summary`. A0 reused CB12–CB14. Each Fxx directory has
`started.json`, `train.csv`, `val.csv`, `report.json`, predictions and bootstrap draws.
Source: `summary.json`, seeds 0/1/2. Reference INT8 means at the synthetic-val 1% cap;
brackets are paired group/seed 95% bootstrap intervals conditional on frozen thresholds.

| Slots | Arm | Shift EXW recall | Enset leaf AUC | Banana leaf AUC |
|---|---|---|---|---|
| F01–03 | A0 | .735 [.472,.928] | .570 [.433,.706] | .625 [.528,.710] |
| F04–06 | A1 | .735 [.590,.859] | .865 [.805,.914] | .844 [.792,.890] |
| F07–09 | A2 | .502 [.312,.693] | .783 [.709,.848] | .801 [.734,.861] |
| F10–12 | A3 | .548 [.319,.790] | .833 [.758,.903] | .824 [.755,.884] |

Exploratory alert rate on presumed-healthy images (ai_draft, banana?): A0 .722 [.333,1],
A1 1 [1,1], A2 .139 [0,.333], A3 .222 [0,.704]. Only 12 images from 3 pseudo-sites;
prior exposure unknown. No real landscape coverage. Leaf origins inferred; historical use.
Within-source prior-only AUC .5 where both classes exist. Soil and groupA lack positives.
Golden matched reference on all 158,952 tile evaluations. Optimized differences exceeded
2 LSB for F04 (4) and F12 (3). F05 banana macro-F1 fell 2.65 pp on quantization.
Conclusion: A1 improved leaf AUC; A2 reduced exploratory alerts at a cost to shift recall;
A3 did not demonstrate a shift-recall gain over A2. Budget exhausted.

### Sample1 visual demo — 2026-12-20

**internal ablation, no claim of lifetime independence**

`python scripts/demo_sample1_a2.py`, base e52c645 + local files. Excluded web_demo
raw:103; frozen A2 F07–09, seeds 0/1/2, primary synthetic-validation cutoffs.
`results/real_samples/sample1_a2.json` and `.png`: FP32 flagged 129/179/93 tiles;
reference INT8 and golden flagged 128/178/93 of 266, with identical integer logits.
All three requested inspection. Broad hillside responses; no ground truth or AUC
from this image. Visualization only; no fitting, tuning or model selection.

### V01 — automated visual review, preregistered 2026-12-20

**internal ablation, no claim of lifetime independence**

Question: can a desktop localizer place useful inspection marks on visible leaf cues?
Base fab5f1a plus local files. One ExtraTrees fit, seed 42, `configs/experiments/visual_review.yaml`.
Train on 96 rendered scenes with verified F07 training soil textures. Independent procedural
validation (24 scenes) for pixel F0.5 cutoffs, then 48 held-out procedural scenes. One in four
scenes is background-only. Score mask IoU and marker-center hits by cue, background-only
marks and 95% scene-bootstrap intervals. Generated appearance masks are not EXW labels.
Freeze before demo. Keep A2 F07–F09 scores and synthetic-val cutoffs independent of marks.
Exclude sample1, sample2, SWEB and locked data from development. No field accuracy claim.
Repo Python: `scripts/visual_review.py fit`, then `scripts/visual_review.py review --image data/raw/sample1.png`.

### V01 outcomes — 2026-12-20

**internal ablation, no claim of lifetime independence**

One desktop ExtraTrees fit. `results/visual_review_v1/frozen.json` records seed 42,
code hashes, model SHA-256 and cutoffs. See `scenes.json` for generated-scene hashes
and the F07 training soil parents. No real plants were annotated for training.
`holdout.json`: 48 independent procedural scenes, 2,000 scene-bootstrap draws.

| Appearance | Pixel IoU | Marker on matching mask [95% CI] | Scenes with correct mark / positive scenes |
|---|---:|---|---:|
| Patchy margin | .292 | 21/31 [.500, .829] | 21/24 |
| Broad discoloration | .478 | 19/23 [.667, .960] | 19/21 |
| Green reference | .812 | 14/31 [.276, .636] | 14/36 |

Of 12 background-only scenes, 7 had any marker; 2 had a discoloration marker.
Excluded web_demo raw:103 (`reviews/9f11188c7e0f2d37/review.json`): one upright green
marker; both discoloration callouts missed. `scripts/visual_evidence.py` displays all
saved cue pixels before marker selection. The independent A2 FP32, INT8 and golden
decisions requested inspection for F07–F09; zero reference/golden logit mismatches.
Conclusion: partial visual localization on the demo; field localization accuracy unknown.

### B7 — Real false-alarm test (R1), preregistered 2026-12-20

Question: How many false-alarm tiles do the F-series models flag on presumed-healthy real wide-view images when using synthetic-validation-only thresholds?

Internal ablation, no claim of lifetime independence.

Models: A0 (F01-F03), A1 (F04-F06), A2 (F07-F09), A3 (F10-F12), plus CB control (CB12-CB14), seeds 0/1/2.
Test set: 8 real images from `data/raw/real_farm/labels.csv` — IDs 2, 27, 28, 29, 30, 31, 32, 41.
Image IDs 27–29 were AI-drafted as other_condition (dry/tattered leaves); IDs 2, 30–32, 41 are presumed healthy (not confirmed).
Threshold: per-model tile_prob_threshold from synthetic validation split (val), chosen at 1% non-EXW tile FPR cap. Read from each model's report.json. Never chosen from the 8 real images.
Evaluation path: full-integer INT8 via golden NumPy model (BUILTIN_REF equivalent). No optimized TFLite kernels.
Tiling: 96×96 tiles, stride 48, same preprocessing as training.
Metrics per image per model: N tiles, flagged tiles, risk R = flagged/N, number of 4-connected flagged clusters, saved heat map image.
IDs 27–29 reported in a separate table from IDs 2, 30–32, 41.
Bootstrap CIs reported per capture group (S08 has 6 of 8 images, ~3 independent groups); intervals indicative only.
No training, no tuning, no threshold selection from real data. Labels are ai_draft; result is exploratory, never field accuracy.
Commands: `python scripts/run_b7_parity.py --model-dir results/f_series --images data/raw/real_farm/labels.csv --ids 2,27,28,29,30,31,32,41 --out results/b7_real_alert` (and CB equivalents).

| Run | Arm | Seed | Hypothesis |
|---|---|---:|---|
| B7-A0-0 | A0 | 0 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A0-1 | A0 | 1 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A0-2 | A0 | 2 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A1-0 | A1 | 0 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A1-1 | A1 | 1 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A1-2 | A1 | 2 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A2-0 | A2 | 0 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A2-1 | A2 | 1 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A2-2 | A2 | 2 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A3-0 | A3 | 0 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A3-1 | A3 | 1 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-A3-2 | A3 | 2 | Alert rate on presumed-healthy real images is low (<5%) |
| B7-CB-0 | control | 0 | Synthetic-only baseline alert rate for comparison |
| B7-CB-1 | control | 1 | Synthetic-only baseline alert rate for comparison |
| B7-CB-2 | control | 2 | Synthetic-only baseline alert rate for comparison |

## 2026-12-27 — corrected development protocol (working tree based on 284df13)

- **L1**: leaf-only base TileCNN control, seeds 0/1/2, up to 25 epochs with
  validation-loss stopping, train-only calibration. Use exactly the existing
  F-series grouped leaf partitions (1,827 train; 200 Enset and 256 banana
  validation; one resized input per file). This replaces the incomplete random
  four-crop script. Compare within-source EXW AUC and supported-class macro-F1;
  these validation images informed stopping. No independent test claim.
- **B7 amendment**: the original results array was empty. Discard prior heatmaps:
  raw signed logits were compared with a probability cutoff. Exclude IDs 2 and 41
  across all arms because they occur in F07 and F10 training. Keep 27–29 and
  30–32 separately as historical exploratory views. Use the original F-series
  SHA-verified input tiles (EXIF-corrected long side 960); apply each F report's
  1% synthetic-validation cut to dequantized softmax scores. A0 already reuses
  CB12–14. Report per-image alerts and clusters. With one proxy site, a grouped
  confidence interval cannot measure between-site uncertainty.
- **Sensitivity audit**: compare A3 and real_v1 across all three seeds at the
  already frozen 1% and 5% synthetic-validation caps, including achieved leaf
  false-positive rate. Use saved results only. Do not select a new cutoff from
  these measurements.

### L1 outcomes — 2026-12-27

**internal ablation, no claim of lifetime independence**

`scripts/train_leaf_l1.py` completed all three seeds on the frozen F-series leaf
partitions (1,827 training images; 200 Enset and 256 banana validation images).
Validation loss chose stopping; the validation images therefore informed the
reported numbers and are not an independent test.

| Seed | Epochs | Enset AUC | Banana AUC | Enset macro-F1 | Banana macro-F1 |
|---|---:|---:|---:|---:|---:|
| 0 | 13 | .8254 | .8128 | .7525 | .6535 |
| 1 | 23 | .8561 | .8675 | .7778 | .7110 |
| 2 | 15 | .8790 | .7922 | .7850 | .6606 |

Artifacts: `results/leaf_l1/seed_{0,1,2}/report.json`. This is a leaf-only
control, not a candidate for the farm-wide system.

### V3 synthetic, strong augmentation — 2026-12-27

**synthetic only; no field claim**

`data/data_npy_v3` has five rendered styles and 60 disjoint sites (train 24,
val 6, val_shift 12, test 6, test_shift 12). V1 still passes the new group/site
check; V2 fails on site 4 (`train` versus `val_shift`). The old strong
augmentation batch-shape defect was fixed and covered by
`tests/test_npy_regression.py`.

One seed (`base`, seed 0, up to 25 epochs, stopped after 13) completed at
`results/v3_strong/base/report.json`. Reference INT8 tile metrics at the
argmax decision:

| Tile split | Macro-F1 | EXW recall | EXW precision | EXW AUC |
|---|---:|---:|---:|---:|
| val | .9521 | .9455 | .8254 | .9976 |
| val_shift | .8171 | .5645 | .8750 | .9736 |
| test | .9352 | .8889 | .7500 | .9954 |
| test_shift | .9324 | .9121 | .7685 | .9891 |

At the frozen synthetic-validation farm cutoff, `val_shift` sensitivity was
9/15 with specificity 25/25; `test` was 14/15 with specificity 25/25;
`test_shift` was 15/15 with specificity 24/25 (one false alarm). Golden/model
agreement was bit-exact and optimized-kernel maximum difference was 1 LSB.
There is no matched V1/V2 comparison, so this run does not establish an
augmentation effect. The 6/15 `val_shift` misses limit any robustness claim.

### B7 corrected outcomes — 2026-12-27

**internal exploratory view; labels not expert-confirmed; one proxy site**

`scripts/run_b7_parity.py --out results/b7_v2` completed 12 models (A0–A3,
three seeds) on six eligible views from `real_farm`: IDs 27–29 are AI-drafted
`other_condition`; IDs 30–32 are `presumed_healthy`. IDs 2 and 41 were excluded
because they are in F-series training. All comparisons used SHA-verified input
tiles, each candidate model's frozen 1%-cap probability cutoff, and dequantized
softmax output. Alerts are out of 18 model-image pairs per arm:

| Arm | Other-condition alerts | Presumed-healthy alerts |
|---|---:|---:|
| A0 (F01–03) | 8/9 | 6/9 |
| A1 (F04–06) | 9/9 | 9/9 |
| A2 (F07–09) | 0/9 | 0/9 |
| A3 (F10–12) | 0/9 | 0/9 |

Artifacts: `results/b7_v2/b7_results.json` and 72 heatmaps. A2 and A3 remained
silent on these six views. This is **not** an estimate of real false-positive
or false-negative rate: the healthy labels are unconfirmed, there are nearly no
independent capture groups, and no real EXW-positive wide-view image is present.

### A3 versus real_v1 sensitivity audit — 2026-12-27

**paired validation comparison; conditional on frozen cutoffs**

`scripts/audit_sensitivity.py` used saved reports, predictions, models and
seed-paired bootstrap draws only. No threshold was refit. Intervals are paired
three-seed/group bootstrap 95% intervals; `A3` and `real_v1` use the same
bootstrap resampling plan within each seed. Differences are `real_v1 - A3`
in percentage points.

| Domain / metric | Cap | A3 | real_v1 | Delta pp [95% CI] |
|---|---:|---:|---:|---|
| val EXW recall | 1% | 80.60 | 79.10 | -1.49 [-14.45, 14.58] |
| val EXW recall | 5% | 95.52 | 96.52 | +1.00 [-1.23, 3.79] |
| val_shift EXW recall | 1% | 54.79 | 52.05 | -2.74 [-26.67, 16.00] |
| val_shift EXW recall | 5% | 75.34 | 82.19 | +6.85 [-4.55, 20.78] |
| Enset leaf EXW recall | 1% | 89.33 | 66.33 | -23.00 [-32.72, -13.62] |
| Enset leaf EXW recall | 5% | 97.33 | 91.67 | -5.67 [-11.00, -1.32] |
| Enset leaf FPR | 1% | 47.33 | 23.33 | -24.00 [-49.46, -4.13] |
| Soil background FPR | 1% | 2.96 | 0.16 | -2.80 [-7.01, 0.00] |
| Soil background FPR | 5% | 8.10 | 1.40 | -6.70 [-20.00, -0.36] |

Artifacts: `results/sensitivity_audit/summary.json`,
`results/sensitivity_audit/operating_points.png`. `real_v1` reduced Enset-leaf
recall and Enset-leaf false positives; synthetic-shift differences are
uncertain. These findings do not validate real-data deployment, and `real_v1`
remains quarantined pending an independent confirmed cohort.

### RTL and timing sign-off — 2026-12-27

**simulation only; virtual FPGA pins**

- Verilator 5.020 on WSL completed all 263 SHA-verified tiles:
  `64,299,029` layer-comparison bytes across `2,893` layer checks and 263
  end-to-end runs, all with `873,829` cycles and zero mismatches or class
  disagreements. Report: `fpga/sim/out/full_p8/report.json`.
- Isolated 50 MHz Quartus 18.1 trial after the 16-word config-memory alignment:
  Slow 85C `54.12 MHz`, Slow 0C `53.44 MHz`; worst setup slack `+1.286 ns`,
  worst hold `+0.123 ns`; 1,790 ALMs, 1,402 registers, 213 M10K blocks,
  1,323,704 memory bits, 24 DSPs. Fitter and Timing Analyzer completed
  successfully; only the expected unconstrained-pin critical warning remains.
  This is not a board measurement.
- Avalon-MM adapter `fpga/rtl/tilecnn_mm.sv` passed a synthetic two-tile bus
  test (`tb_tilecnn_mm`): 2,306 response wait states, 1,805,270 cycles, zero
  mismatches. Platform Designer integration, DDR addressing and HPS driver
  operation remain untested on hardware.

### Android full build and emulator check — 2026-12-27

See `android/parity/D1.md`. Clean build of `assembleDebug`,
`assembleRelease`, `assembleDebugAndroidTest` and `test` passed; the debug,
release and debug-test APKs were produced. Debug and release assets match
CB12 (`00301c55…638f3e6`). Seven unit tests passed in each of debug and
release variants. `lintDebug` passed with three warnings (deprecated
`android.media.ExifInterface`, missing backup rules, missing application icon).
On an API 37 x86_64 emulator, three of four connected tests passed and
`physicalPhoneOnly` was skipped. No physical Galaxy A13 was connected, so
latency/energy measurements remain pending.

### Android small-model app, parity and emulator UI — 2026-12-29

**emulator and simulation evidence only; no physical-phone or field claim**

- `scripts/export_android_model.py --check` passed for
  `results/models_comparison/small/model_seed0_int8.tflite`: `tilecnn_small`, seed 0,
  29,483 parameters, 52,912 bytes, SHA-256
  `4781d760dd7359fbd3d5afcbb60efbf867c3bfafd93449d5883c0135369a45db`; 263 fixtures,
  3,156 layer checks, 0 mismatches. `OperatingPoint` binds only this SHA to tile
  `P >= 0.50` and strict `R > 0.05`; an unknown SHA yields heatmap-only mode.
- `SceneRgb.fit` keeps photos with long side `<= 1920` at native resolution and
  downscales larger photos to long side 1920 (no upscaling); the frozen 960
  `resize` stays for regression. Python/Kotlin tiler fixture: 10 scenes, 1,938
  coordinates, 47 SHA checks (`android/parity/D2.md`).
- `assembleDebug`, `assembleRelease`, `assembleDebugAndroidTest`,
  `testDebugUnitTest` (8 tests: 3 Tiler, 2 OperatingPoint, 3 SceneRgb) and
  `lintDebug` (0 errors, 38 warnings) passed. Debug and unsigned release APKs
  contain the STORED 52,912-byte small model with the SHA above; no INTERNET
  permission is declared. Full APK hashes are in `android/parity/D1.md`.
- `run_parity.py --serial emulator-5554` passed on the API 37 x86_64 emulator
  (`sdk_gphone64_x86_64`, CPU with XNNPACK requested, 2 threads):
  `GoldenParityTest` `OK (2 tests)`; all 263 tiles had maximum absolute difference
  1 LSB, 0 outside 2 LSB, 0 argmax disagreements; all eight EXIF orientations
  passed; `--recheck` passed. A full instrumentation run reported 4 cases,
  3 passed and the physical-phone-only benchmark skipped as designed
  (`android/parity/D4.md`).
- `run_phone --avd Medium_Phone_API_37.0` passed `BenchmarkInputsTest`
  (`OK (1 test)`, 35.0 s instrumentation time) for 64 tiles and three 266-tile
  scenes; the 12 host benchmark tests passed, for 77 Python tests total
  (65 core + 12 benchmark host; `android/benchmark/D5.md`).
- The offline UI was walked through on the API 37 emulator: Home empty/recent,
  Scan, Processing, Result heatmap with Original toggle (legend hidden in
  Original), History list/reload/clear/empty and About. On `sample1.png`
  (`651 x 471` px) the app showed 117 tiles, 19/117 flagged (`16.2%`), 6 clusters
  and `10.7 s`. That time is an emulator wall-clock example, not a phone benchmark.
- Still pending: physical Galaxy A13 parity/latency/battery, independent field
  labels and any field-accuracy claim, and release signing.

### Android v0.4.0 whole-photo screening audit — 2026-12-29

The previous `tilecnn_small` build marked 220/266 tiles (82.7%) on the supplied
synthetic healthy scene and 120/266 (45.1%) on the EXW-cue scene. The development
comparison screened 16 saved INT8 models on 100 independently generated farms
across five styles, with a paired saturation stress test (×1.35). The two
supplied scenes were used as development regressions only. The unmodified
small-model rule cleared 50/50 negatives at native color and 21/50 under stress.

The exported profile is `real_v1_s0_scene_v1`, using the archived `real_v1`
seed-0 model. On the inference copy only, it adjusts sampled mean saturation
toward 0.46, limiting upward gain to 1.35. Tiles are marked at `P >= 0.60`;
the app suggests inspection at strict `R > 0.025`. The first 200-farm audit
of the earlier, down-only normalization got 183/200 correct but missed 16/99
positives. That finding informed the gain change. The shipped profile was
then evaluated on another 300 freshly generated farms (one view per farm;
149 positive, 151 negative), with no real holdout opened.

| Final synthetic audit (CPU, packaged INT8 profile) | Correct | Flagged positives | Correctly cleared negatives |
|---|---:|---:|---:|
| Native colors | 286/300 (95.3%) | 135/149 (90.6%) | 151/151 (100%) |
| Paired saturation ×1.35 | 287/300 (95.7%) | 136/149 (91.3%) | 151/151 (100%) |

The native shaded style had 24/30 positive recall. The second row uses the
same farms under a color shift and is not another independent sample. Accuracy
is binary whole-photo agreement on this generator and class mix, not disease
diagnostic accuracy. On the API 37 emulator, the healthy example was below
the inspection cutoff at 4/266 (1.5%); the EXW-cue example was above it at
20/266 (7.5%). Tile parity was within 1 LSB on all 263 fixtures.

Reproduce from the repository root with `scripts/export_android_model.py
--check` and `scripts/compare_android_scenes.py --final-audit` in the project
Python environment. The experiment requires no real photos. The older
development screen can be replayed with `--development <example-directory>`.

## Next phase preregistration — 2026-12-30

All earlier entries remain historical. No AI-generated label may be promoted to an expert label.
Locked originals may be read only by R0's checksum/pHash exclusion step; they are not inputs to
training, calibration, model/threshold selection, parity, contact sheets, or preview inference.

| ID | Question and data / split | Operating point and outcomes | Uncertainty / gate |
|---|---|---|---|
| R0-01 | What local real photos and potentially independent wide-view groups exist? Inventory raw originals, raw duplicates, real-batch copies, and external photographs; exclude generated derivatives and non-photo rasters. Exclusion-only comparison to the 22 locked checksums and EXIF-oriented 64-bit pHash (Hamming ≤4), including transitive duplicate links. Prefer existing capture metadata; unidentified captures remain unresolved, not invented singleton farms. Audit training membership against all F slot manifests and the real_v1 manifest/report exclusions. | No classification cutoff. Counts by source/view, host, draft/folder class, unique SHA, and pHash group. Keep unknowns and metadata conflicts visible, and preserve weak-label provenance. | Inventory census, no CI. Historical membership means *documented in these manifests*, not lifetime independence. |
| R1-GATE-01 | Can all usable non-locked wide views be partitioned into five nonempty capture-group folds? Merge duplicates/capture/site aliases conservatively. Require a defensible group for every eligible view; no tile or view-level fallback. | No predictions in gate. Record group counts, missing/conflicting groups and class coverage. A subsequent grouped CV uses 3 matched seeds and CB/A1/A2/A3-style fits from scratch with real ancestors of each outer fold removed before feature generation. Primary synthetic-val 1% non-target cap and synthetic farm validation R cut; no inner-real threshold in this round. | If the gate passes, use 2,000 capture-group bootstrap draws on out-of-fold predictions conditional on folds/models. Report per-image risk, marked tiles and 4-connected clusters, and flagged share on presumed healthy; report missing positive class support. |
| S4-01 | Did any A2/A3 archived training file share a capture group with corrected B7 views 27–32? Join freeze lineage and raw metadata, audit SHA/pHash, source capture proxy, and raw site/farm separately. | No score threshold; report intersection counts by slot and distinguish file disjointness from capture disjointness. | Census, no CI. Do not rerate historical B7 as independent if overlap exists. |
| H1-01 | What is single-thread batch-1 CPU invoke latency for **CB12 base INT8**? Frozen 263 S0 synthetic fixtures, fixed order; preallocate, set each tile before timing, 2 warm-up passes and 12 timed passes for optimized CPU and BUILTIN_REF. | Median, p95 and MAD in ms/tile; hardware cycle conversion at assumed 50 MHz is explicitly simulated. No classification cutoff. | 2,000 bootstrap resamples of whole timed passes for median latency; describes repeatability on this host only. |
| H2-01 | How do CB12 P=8/16/24 scale analytically? Use archived layer shapes and published P=8 fit as reference. | Lane-rounded MAC schedule plus shared requantizer occupancy and P=8 residual overhead, nominal DSP lane packing and M10K banking estimates. No classification cutoff. P=16 synthesis only if current datapath addressing/packing support it without redesign. | No sampling CI for deterministic estimate; report assumptions and distinguish Fitter output. |
| H3-01 | Is the authoritative manual for the actual DE1-SoC Cyclone V available? Check document board/part identity before assigning pins. | No timing or classification threshold; only verified documents can inform pins. | STOP before any board work if the correct manual is absent. No pin guesswork. |

### R0-01 / R1-GATE-01 / S4-01 outcomes

Command: `python scripts/audit_real_manifest.py`. `data/real_manifest.csv` contains 3,914
paths, 3,281 byte-unique photos and 3,065 transitive pHash groups. 2,481 unique photos
have documented F-series or real_v1 training membership. No non-locked file matched the
22 locked fingerprints at the fixed radius. Host assignments are inferred from source
metadata. The 59 byte-unique usable wide views have 58 presumed-healthy drafts and one
draft EXW suspect; zero expert-confirmed wide-view positives are evidenced. There are
34 grouped views in nine capture components, with 25 unassigned, 19 with conflicting
labels and 41 in the union. The all-image R1 gate failed; no folds were fabricated or
models claimed as out-of-fold. S4 found zero exact, direct pHash-near, archived capture
proxy or raw site matches for B7 in each of F07 through F12. This is archive/proxy-level
evidence and does not establish independent physical capture sites. Census: no CI.

H3-01: the local `DE1_UserManual_v1017.pdf` identifies the old DE1/Cyclone II, not the
DE1-SoC Cyclone V. The correct attached manual is absent. Board work and pin assignments stopped.

### Follow-on protocols preregistered before execution

| ID | Design | Threshold, results, uncertainty |
|---|---|---|
| R2-01 | Real leaf, folder labels only; use the exact-deduplicated R0 manifest with unambiguous inferred hosts, remove cross-host and contradictory pHash groups, and freeze one 5-fold stratified grouped split per host (fold 0 test, fold 1 validation, other folds train). Train a fresh nano TileCNN for each of four directions (two within-host and two cross-host), seeds 0/1/2, 8 epochs, matched recipe. Use one resized training tile per source; use five 96px tiles from a 144px resize for each eval source, keeping all tiles of a file together. | Select on source-host validation loss only; evaluate all seeds; score P(EXW) and image-mean P(EXW), cutoff 0.5 for binary confusion/accuracy, report AUC by host. 2,000 joint source/pHash-group bootstrap draws for mean AUC conditional on split/fits; label broad host transfer as exploratory. |
| R3-01 | Fixed A1 reference INT8 seeds 0/1/2 on real-texture composites only: healthy draft wide backgrounds with assigned groups and no conflict/history relation to A1, and archived F-series held-out leaf folders in no A1 training pHash group. For each of 24 backgrounds selected by group round-robin, paste one each EXW/other/healthy crop (same size and position per background) with deterministic feathering. Require ≥5 background groups and ≥8 independent held-out leaf groups per class. | Each A1 model uses its archived synthetic-validation 1% tile/farm cut. Per-seed and average EXW sensitivity and non-EXW specificity (composite labels only); 2,000 paired background-group × leaf-group bootstrap draws; report any coverage failure. |
| R4-01 | Sample 512 real tiles without replacement by wide/close × inferred host, seed 42, take spread across source files and expand wide views only as needed; original files must match the R0 checksum. Frozen CB12 shared across all backends; 500+ is parity evidence, not accuracy. | Compare raw logits and, where available, intermediate activations. Exactly zero C99/RTL/reference-to-golden mismatches required; report optimized/Android LSB histogram and class differences separately against exact zero as requested. No prediction threshold or CI. |
| B8-01 / R5-01 | QA all R0 photos; report duplicate, conflict and missing capture counts; contact sheets for each unique photo, show existing draft boxes only with no diagnosis inferred; keep all images and box coordinates local. Freeze final evaluation protocol before any locked predictions. | No model cutoff for labeling QA and no CI for inventory. Expert labels required before the one-time untouched locked evaluation. |
| S1-01 / S2-01 | V3 frozen train/val/val_shift/test/test_shift, one strong recipe and three matched seeds across nano/small/base/k5, maximum 25 epochs with patience 5. Save per-epoch val macro-F1/EXW recall and majority baseline. Use mixture-matched validation only for newly fitted real/composite variants. Do not invent per-epoch predictions for archive-only histories. | Three-seed mean and sample SD; pair resampled seed plus site for macro-F1 CIs. Small is competitive only if mean shifted-test INT8 F1 is within 2 pp of base and the paired 95% lower bound vs. base exceeds −5 pp; only then run isolated S0/RTL. |
| S3-01 | Replay saved V3 FP32/INT8 on four archived tile splits, join scene IDs to V3 site metadata for three reported scene splits, and read A3/real_v1 archived matched within-source AUC and G3/G4 denominators. | Use archived inclusive scene cut; sweep scene risk thresholds descriptively only. Report Wilson intervals by scene, separate 2,000 site-bootstrap draws, exact argmax disagreement denominators. A3 vs real_v1 ranking from frozen evaluation only: use saved group/seed draws when comparable, no new threshold. |

R2-01 clarification before fitting: train six models (two source hosts × three seeds),
each evaluated in both fixed target directions. This yields twelve evaluations on paired
checkpoints without redundantly refitting an identical source-host recipe.

R3-01 amendment before any composite rendering/predictions: if fewer than 24 eligible
unique background pHash groups exist, use all eligible groups/images up to 24, require
at least 12 backgrounds and the original five capture-group minimum. Match class
counts within each background and report the observed denominator.

### 2026-12-31 — interrupted jobs and unchanged-protocol resumption

R3-01 initially exceeded the foreground tool's 680 s limit before producing a summary.
Retry in a persistent process; checkpoint each complete background and verify saved
parent identities on resumption. S1-01 finished four seed-0 fits, then stopped during
seed 1. Resume the missing architecture/seed slots only and archive any incomplete
outputs. No recipe, data, threshold, endpoint or CI change in either retry.

R4-01 Android attempt stopped before inference at the model checksum check after
streaming bytes through ADB shell stdin on Windows. Retry via binary ADB sync and
app-private copy, with both digests enforced and temporary copies removed. No
fixture, runtime options, or zero-mismatch criterion changed.

**R1-DESC-01 — preregistered supplement (not R1 CV).** Question: what does the
synthetic-only frozen CB control actually mark on all 59 byte-unique usable wide
views, including uncertain labels and unknown capture groups? No refit or split;
evaluate archived CB seeds 0/1/2 (F01–03) whose training ancestry is synthetic
only. Verify R0 file digests; EXIF-correct RGB, long side 960, 96/48 tiling.
Use each seed's already archived synthetic-val 1% tile and farm cut; per-image
R, tile denominator/count and connected clusters. Aggregate separately for
non-conflicting presumed healthy, conflicting presumed healthy, and draft
suspect; present exploratory conditional 95% intervals only for non-conflicting
presumed healthy with documented capture groups (2,000 whole-group draws,
paired seeds). No sensitivity estimate from the lone draft suspect. No inference
on locked data and no resulting change to model or threshold.

R1-DESC-01 resumed: F01–03 reference reused CB12–14 artifacts rather than local
copies of the INT8 files. Resolve each to the original CB artifact only if its
hash matches the F report. Save a complete per-image checkpoint before proceeding.

S1-01 evaluation retry: checkpoint each site-bootstrap split, shifted test first.
S3-01 retry: for cut sweeps recover exact counts by rounding archived risks ×266
(risk was stored to three decimals, enough for 266 tiles). Verify dimensions, both
endpoints against reference reruns and all frozen confusion counts. Tile disagreement
still uses fresh FP32/INT8 logits. This is a runtime change, not a new cutoff or metric.

### Next-phase outcomes — real image and hardware

| ID | Evidence and command | Outcome |
|---|---|---|
| R1-DESC-01 | `python scripts/replay_real_wide.py` | 177 seed–image rows for 59 photographs. Marked above the scene cutoff: 78/117 non-conflicting presumed-healthy, 35/57 conflicting presumed-healthy, 3/3 for one draft suspect. Six documented capture groups: 40/54 flagged (74.1%, clustered 95% CI 50.0–90.0%). This is a descriptive replay, not R1 CV or field accuracy. |
| R2-01 | `python scripts/real_leaf_transfer.py` (run through `scripts/run_next_phase_training.py all`) | Group-held-out image AUC (three seeds): banana→banana .741 [.686,.795], banana→enset .673 [.612,.730], enset→banana .486 [.418,.557], enset→enset .882 [.836,.919]. Banana 257 test files, 162 folder positives; enset 200, 100 folder positives. See `results/next_phase/r2/summary.json` for five-crop results and exact confusion counts. |
| R3-01 | `python scripts/real_texture_composites.py` | 18 backgrounds from six groups × three label variants × three archived A1 models. 54/54 positive and 108/108 non-target model–scene pairs flagged. Sensitivity 100% and specificity 0%; observed two-way percentile intervals degenerate to [100,100]% and [0,0]%. The outcomes expose a failed operating point on these composites. |
| R4-01 | `python scripts/real_fixture_parity.py`; `gcc -O2 -std=c99 fpga/hps/arm_baseline/golden_c/golden_infer.c -o results/next_phase/r4/golden_c`; `results/next_phase/r4/golden_c fpga/sim/vectors results/next_phase/r4/out/golden/inputs.bin results/next_phase/r4/out/golden/logits.bin 512`; `python3 scripts/run_verilator.py --jobs 3 --run r4_real_512 --fixtures results/next_phase/r4`; `python scripts/run_local_real_android.py --serial emulator-5554` | Reference, C99 and RTL matched golden for 512 tiles. Verilator: 5,632 layer comparisons, 125,175,296 bytes and 873,829 cycles/tile. Optimized host: 147/512 at max 1 LSB; Android: 126/512 at max 1 LSB. Both changed one argmax (tile 334). **Strict Android exactness failed.** |
| H1-01 | `python scripts/bench_cb12.py` | i7-1165G7 optimized single-thread median .1547 ms/tile [95% .1543,.1549]; reference 7.6719 [7.4884,8.2563]. At a hypothetical 50 MHz, the recorded RTL interval translates to 17.4766 ms, with different transport scope. No measured speedup. |
| H2-01 | Same command, schedule and packing scenarios | P=8/16/24 nominal cycles 873,829/508,069/495,973; estimated DSP 24/28/32 and packed-bank M10K 213/213/195. These are scenario estimates. `tilecnn_top` has fixed 744-entry requant stores and uses log2(P) shifts and low-bit lane addressing, and the P8 channel/ROM assumptions are not verified at P16 or P24. Quick Quartus was deferred rather than compiling an unverified alternate datapath. |
| B8-01 | `python scripts/make_expert_review.py` | 69 private review sheets, 3,281 unique photos, one existing draft box, 77 review flags. Expert fields left blank. |

R5-01: [frozen final plan](final_eval_plan.md). **STOP before any locked inference**
until expert labels are supplied. Board work is stopped independently at H3-01.

**S1-RTL-01 preregistration.** S1 shifted-test pairing meets the competitive gate
(small − base −0.89 pp with CI [−4.88,+3.61] pp). Verify the fixed seed-0 small
model using S0's 263 synthetic fixtures (258 stratified cached inputs and five
corner fixtures). Generate isolated P=8 ROM and top/layer descriptors to match
its narrower channels; use the same arithmetic and benchmarks. Exact reference,
every RTL checked layer and all three logits must match with zero mismatches.
No classification cutoff or metric CI; report exact counts and all simulated cycles.

### Next-phase outcomes — synthetic and alternate-width RTL

`python scripts/run_next_phase_training.py s1` completed 12 matched fits;
`python scripts/next_phase_stats.py s1` replayed both backends and wrote paired
site/seed intervals and counts in `results/next_phase/s1/paired_summary.json`.
Shifted-test INT8 macro-F1 mean ± seed SD (paired site/seed percentile interval):
nano 79.14 ± 22.54% [53.91,93.70], small 90.89 ± 1.44% [86.26,93.86],
base 91.78 ± 1.93% [87.31,94.84], k5 75.51 ± 23.16% [51.40,90.85].
One nano and one k5 run selected epoch 1 and remain included. Small passed
the trigger relative to base (−0.89 pp [−4.88,+3.61]); no superiority claim.
Epoch history files record macro-F1, EXW recall, training-majority baseline
and checkpoint for all new fits. Archived class curves cannot be reconstructed
without epoch checkpoints; keep historical loss curves on shared scales.

`python scripts/next_phase_stats.py s3` wrote Wilson and site-bootstrap intervals,
cutoff sweeps, distractor denominators, and all four original V3 tile comparisons
in `results/next_phase/s3_summary.json`: FP32/INT8 disagreements 2, 0, 1, 1
out of 1,500 each for val, val_shift, test, test_shift. Paired leaf AUC change
(real_v1 − A3) was −2.87 pp [−9.54,+3.69] for enset and +1.24 pp [−4.42,+7.32]
for banana. Recovered risks match the archived confusion counts. No refit.

S1-RTL-01: `python scripts/export_small_rtl_trial.py` passed 3,156 exact Python
reference layer checks. `python3 scripts/run_verilator.py --jobs 3 --run s1_small_263
--fixtures results/next_phase/s1_small` passed all 263 tiles, 2,893 compute checks
and 53,072,085 comparison bytes with zero mismatches. All runs took 624,893
simulated cycles. The isolated trial did not replace CB12 or establish timing.

R1-VIZ-01 presentation-only protocol: render all 59 existing checkpointed R1-DESC-01
wide views in deterministic manifest order with their saved three-seed risk, tile
counts, clusters and inspection flags. No rerun, new cutoff, label edit or endpoint;
intervals are those of R1-DESC-01. Keep the PDF, paths and identifying photos private.

R1-VIZ-01 outcome: `python scripts/make_private_wide_atlas.py` rendered 59 photos
and all 177 saved predictions across 10 pages. Verified the atlas, the 23-page
aggregate report with 25 embedded figures, and the 3,281 blank expert review
rows. `python -m pytest -q`: 65 passed; Ruff and the release guard passed.
