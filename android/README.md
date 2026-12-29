# android/ — EXW Scout (offline field screening)

Android app targeting the Samsung Galaxy A13 (Android 12; minSdk 26, compile/target SDK 34),
verified on an API 37 x86_64 emulator. It screens a wide-view enset photo entirely on the
device: pick or take a photo, preprocess it, run the INT8 `tilecnn_base` TFLite model over
96 x 96 tiles (stride 48), and review the heat map, risk score, flagged tiles, clusters and
top-three tile crops. Version `0.4.0` (versionCode `4`).

The app declares **no INTERNET permission**. It uses the system camera/gallery pickers,
stores scan history only in app-private storage (`filesDir`) and uploads nothing. It is a
screening aid for expert inspection, not a diagnosis.

## Model and decision profile
- Model: `results/real_v1/seed_0/model.tflite` — `tilecnn_base`, 49,827 parameters,
  77,384 bytes, SHA-256 `2982b5d703c9e8616b878d373942476df3cfb278e715b0d285891835ae14a8aa`.
- Exact fixture regeneration: `scripts/export_android_model.py` (append `--check` to verify
  without writing). It stages the APK asset and Android-only model manifest, 263-tile
  parity vectors and benchmark assets under `android/parity/golden/`. FPGA/CB12 export files
  are deliberately left untouched.
- Preprocessing: `SceneRgb.fit` keeps photos with long side `<= 1920` at native resolution
  (never upscaling) and downscales larger photos to long side 1920 with PIL-compatible
  bilinear resampling. `SceneRgb.LONG_SIDE = 960` remains only as the frozen F-series
  regression profile used by the tiler fixture tests.
- The `real_v1_s0_scene_v1` profile adjusts saturation toward a sampled mean of `0.46`
  with maximum gain `1.35` on the inference copy only. It marks tiles at `P >= 0.60`
  and suggests inspection when strictly more than `2.5%` of tiles are marked.
  History uses the stored SHA and profile to keep old results on their original rule.
  Unknown model/profile pairs get a heatmap without an automatic verdict.
- CPU audit of the packaged model and rule on 300 fresh synthetic farms: **95.3%** photo
  accuracy, **90.6%** positive recall (135/149) and **151/151** negatives correctly cleared.
  The shaded style had 80% recall. These measurements do not estimate real-world accuracy.

## Screens and local storage
- `Home`: offline hero, start-scan button, latest-scan card, how-it-works, model card.
- `Scan`: viewfinder tips plus system camera and gallery pickers.
- `Processing`: progress while decoding, tiling and scoring; cancel and error states.
- `Result`: heatmap with legend, Original/Heatmap toggle (legend hidden on Original), verdict
  card, risk/tile/cluster/time metrics, top-three tile crops, rule note, rerun/done actions.
- `History`: app-private saved scans newest first; reopen a scan, clear with confirmation,
  and an empty state.
- `About`: model provenance and SHA, decision rule, limitations, privacy, clear-history
  control. Bottom navigation: Home, Scan, History, About. The app bar shows the screen
  title, subtitle and an `OFFLINE` indicator.

## Source layout
```
android/
  app/
    build.gradle.kts                   validates parity/golden/manifest.json and stages fixtures
    src/main/AndroidManifest.xml       no INTERNET permission
    src/main/java/et/edu/aau/exw/
      MainActivity.kt                  multi-screen UI, worker inference, history, result
      SceneRgb.kt, PhotoDecoder.kt     EXIF-aware decode, native/capped resize, signed tiles
      Tiler.kt, TileClassifier.kt      shared grid, INT8 TFLite input/output dequantization
      RiskScorer.kt, HeatmapOverlay.kt risk R, 4-connected clusters, red probability overlay
      OperatingPoint.kt                SHA-bound tile/farm decision profile
      ScanRecord.kt, HistoryStore.kt   persisted scan records and local JSON history
    src/main/res/                      screen layouts, items, drawables, colors, theme, strings
    src/main/assets/                   staged model_int8.tflite (git-ignored)
    src/test/java/...                  11 JVM tests (Tiler, OperatingPoint, SceneRgb)
    src/androidTest/java/...           GoldenParityTest, BenchmarkInputsTest, PhoneBenchmarkTest
  benchmark/                           D5 workload/measurement harness, host tests and log
  parity/                              D1-D4 reports, golden fixtures and run_parity.py
```

## Build, parity and benchmark checks
From the repo root, regenerate/verify the Android model and fixtures:
```powershell
.\.venv\Scripts\python.exe scripts/export_android_model.py --check
```
From `android/`, with JDK 17+ and `ANDROID_HOME` pointing at the local SDK:
```powershell
$env:ANDROID_HOME = "C:\Users\Nahom W\AppData\Local\Android\Sdk"
.\gradlew.bat :app:assembleDebug :app:assembleRelease :app:assembleDebugAndroidTest `
    :app:testDebugUnitTest :app:lintDebug --console=plain
```
`app-release-unsigned.apk` is unsigned until a signing key is configured. The current
debug build passes 11 JVM tests and `lintDebug` with 0 errors and 38 warnings.

Automated emulator checks (run from the repo root; see [D4](parity/D4.md) and
[D5](benchmark/D5.md) for details):
```powershell
.\.venv\Scripts\python.exe android/parity/run_parity.py --serial emulator-5554
.\.venv\Scripts\python.exe android/parity/run_parity.py --recheck
.\.venv\Scripts\python.exe -m android.benchmark.run_phone --check
.\.venv\Scripts\python.exe -m android.benchmark.run_phone --avd Medium_Phone_API_37.0
```
`GoldenParityTest` checks all 263 fixtures against the NumPy golden logits and EXIF corner
order; `BenchmarkInputsTest` reconstructs the 64 benchmark tiles and three 266-tile scenes.
The default instrumentation suite has 4 cases: 3 pass and `PhoneBenchmarkTest` is skipped
until a physical phone is attached. Manual UI flows were verified on the API 37 x86_64
emulator (Home empty/recent, Scan, Processing, Result Heatmap/Original, History
list/reload/clear/empty, About). On v0.4.0, the gallery workflow returned **4/266 (1.5%)**
for the synthetic healthy scene (below cutoff) and **20/266 (7.5%)** for the EXW-cue
scene (above cutoff). These two scenes were used in development, not in the 300-farm audit.
