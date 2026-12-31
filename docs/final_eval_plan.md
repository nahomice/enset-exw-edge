# R5-01 — Preregistered locked wide-view evaluation

**Status: STOP — awaiting independent expert labels. No locked-image model scores have been generated.**

## Frozen primary analysis

- **Question:** How does the reference implementation discriminate expert-labelled EXW-positive and non-EXW wide-view images at a preselected inspection operating point?
- **Model:** archived CB12 base INT8, SHA-256 `00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6`, TFLite `BUILTIN_REF`, batch one. This is the existing hardware reference, not a winner selected on the holdout. Use the one model for the primary evaluation.
- **Fixed preprocessing:** EXIF-correct RGB, bilinear resize to 960 pixels on the long side, 96 × 96 tiles at stride 48, clamped edge coverage, signed input `pixel−128`, dequantized softmax over three logits. All images use the same rules. Report too-small or unreadable images as technical exclusions with count and reason.
- **Fixed thresholds:** F01/CB12's archived INT8 synthetic-validation 1% non-EXW tile cap (`P(EXW) ≥ 0.1349959969520569`) and synthetic farm-validation cutoff (`R ≥ 0.08646616541353383`). `R` is the fraction of marked tiles. The cutoff is not an estimate of field false-positive rate.
- **Data/split:** one evaluation on the immutable 22-file `data/raw/real_enset_test/` cohort, after verification of original checksums and signed-off labels for all files. SHA and pHash comparisons performed in R0 were for exclusion only; no training, threshold or parity selections may use locked inputs.

## Release gate and measurements

1. Independent experts review the originals without predictions, record EXW vs other vs healthy vs indeterminate, evidence of diagnosis, and physical capture group (site/farm/session); save approved labels separately from the provisional review manifest. AI does not write expert status. Resolve disagreements before any inference, or retain indeterminate. Do not assign fake singleton capture groups.
2. Freeze the exact labelled manifest and checksum it with the model, rule and executable revision. Require both confirmed positive and confirmed non-EXW images for two-class metrics; otherwise record which statistics are undefined. Unlabelled/indeterminate cases are listed with reasons, excluded from primary sensitivity/specificity, and never silently turned into negatives.
3. Run inference once after the gate. Save a private per-image table with true status, risk, inspection decision, marked and total tiles, and four-connected cluster count. Report TP/FN/FP/TN, sensitivity, specificity and ROC-AUC of `R`, plus counts and excluded cases. If experts provide boxes, show overlap and selected localization failures descriptively; do not use boxes to change scale, cutoff, or inference. Report CPU, Android and RTL parity separately on authorized non-locked batches only.
4. Report scene-level 95% Wilson intervals for sensitivity and specificity alongside primary 2,000 whole-capture-group bootstrap percentile intervals (seed 42) for sensitivity, specificity and AUC. Report how many draws contained the required classes. If fewer than two documented independent capture groups support an endpoint, report no group interval for that endpoint. Small or degenerate intervals do not imply generalization. No stratified subgroup claim when sample sizes are inadequate.
5. Write the one result entry under a new outcome ID. Tests of revised models, size changes, or threshold tuning must use only separate development data and a new future holdout.
