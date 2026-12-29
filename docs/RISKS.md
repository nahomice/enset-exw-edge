# Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|
| R1 | No real wide-view EXW images in time | high | high | 59 private local photos exist, but they have no independent expert-confirmed cohort; all 69 latest-batch candidates are quarantined; request new EAA/partner data; keep Tier-0 claims separate | both | open |
| R2 | Plants too small in the photo for the tile size | medium | high | capture protocol (distance, resolution); tile-size ablation X1; notebook 02 to check | Nahom | open |
| R3 | Intel HLS unavailable for Cyclone V on 23.1 | medium | medium | resolved by implementing and verifying SystemVerilog; HLS not pursued | Yoseph | closed |
| R4 | FPGA design does not fit or is slower than the ARM/phone | medium | medium | isolated Quartus meets 50 MHz at 6% ALMs; measure on board before speed/energy claims | Yoseph | mitigated in simulation; board pending |
| R5 | INT8 loses more than 2 pp | low | medium | more calibration tiles, then QAT; current synthetic CB12/V3 drops are within budget | Nahom | watch |
| R6 | Look-alikes (other diseases, drought, weeds) cause false alarms | high | high | "other condition" class, healthy-farm images, farm-level threshold on validation | Nahom | open |
| R7 | Domain shift between farms/phones | high | high | grouped splits, held-out site/style test, multiple phones if possible | Nahom | open |
| R8 | Data permission or labelling expert unavailable | medium | high | permission record (`data/schema/permission_template.md`) before collecting | both | open |
| R9 | Board or toolchain access limited (lab hours, licence) | medium | medium | simulate first; book lab time early | Yoseph | open |
| R10 | Private photos or derived datasets enter Git history | low | high | private-by-default `.gitignore`, `scripts/check_release.py` + CI guard, no push of recovery ref; 59 local photos verified | both | guarded |
| R11 | Leakage or conflicting labels in new real batches | high | high | `src/exw/data/development.py` quarantines historical/excluded/conflicting/missing rows; require new independent confirmed cohort before training | Nahom | guarded; real cohort blocked |
| R12 | Android app settings drift from the audited profile or get confused with FPGA CB12 export | medium | high | Android-only export; Gradle checks manifest/model SHA and JVM tests verify the runtime profile matches the manifest; unknown model/profile pairs show heatmap only; 263-tile emulator parity | both | guarded on emulator; physical parity pending |
| R13 | Screening output is read as a diagnosis or field-accuracy claim | medium | high | UI uses "Inspection suggested" plus limitation/privacy text and explicit "not a diagnosis" result wording; docs separate synthetic/exploratory evidence; field labels still absent | both | open; keep wording audited |
