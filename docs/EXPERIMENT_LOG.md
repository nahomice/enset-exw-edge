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
