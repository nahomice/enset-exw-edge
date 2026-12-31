# docs/slides/

Defense decks (Beamer `.tex` + `.pdf`). Keep one folder per defense: `midyear/`, `final/`.

The [mid-year defense report](../MIDYEAR_DEFENSE.md) collects training curves, evaluation
plots, and FPGA verification and synthesis results. A [print-ready PDF](../MIDYEAR_DEFENSE.pdf)
is available alongside the source.
The [results slides](midyear/RESULTS_SLIDES.md) provide a shorter set of visuals and talking points.

Mid-year storyline (simulation results), 10-12 minutes:
1. Problem and users (agricultural offices; wide-view photos; flag areas for inspection).
2. System: scene scoring pipeline and INT8 FPGA implementation.
3. Data: Tier 0 synthetic; wide-view and leaf results exploratory, with `ai_draft` or `folder_label` provenance. The protected holdout awaits expert labels.
4. Pipeline: tiles -> INT8 CNN -> heat map -> risk score; leakage controls.
5. Model and INT8: ~50 k parameters, ops, golden model bit-exact with TFLite reference.
6. Results: identify synthetic metrics, real wide-view replay, host transfer, and real-texture composites as separate experiments; show both flags and misses.
7. FPGA verification: golden/reference, C99 and Verilator byte agreement; initial versus pipelined timing; lab CPU invoke baseline and estimated cycle conversion. No physical speedup claim.
8. Plan to final defense, risks, questions.

Use `docs/RESULTS_TEMPLATE.md` for the numbers and `docs/DEFENSE_CHECKLIST.md` before presenting.
