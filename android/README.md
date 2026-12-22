# android/ (Samsung Galaxy A13, Android 12)

Primary field device. The app picks a wide-view photo, tiles it (96 x 96, stride 48), runs the INT8 `.tflite` with
TensorFlow Lite, and shows the heat map, risk score R and "flag for expert inspection". It has **no internet
permission** by design.

```
android/
  settings.gradle.kts, build.gradle.kts, gradle.properties
  app/
    build.gradle.kts                      dependencies (TensorFlow Lite 2.14, AppCompat), noCompress for .tflite
    src/main/AndroidManifest.xml
    src/main/java/et/edu/aau/exw/
      Tiler.kt             same tile grid as exw.data.tiling
      TileClassifier.kt    INT8 inference, input/output (de)quantization, softmax
      RiskScorer.kt        risk R and 4-connected clusters, same as exw.infer.heatmap
      HeatmapOverlay.kt    red probability overlay
      MainActivity.kt      photo picker + background analysis + result text
    src/main/res/          layout, strings, theme
    src/main/assets/       put model_int8.tflite here (git-ignored)
    src/test/java/...      JUnit tests (grid parity with Python, clusters)
  benchmark/               protocol + log for latency and battery measurements
  parity/                  synthetic fixture checks and stage reports D1–D4
```

## Build and check
1. From the repo root use repo Python to run `scripts/export_hw_files.py --all` and
   `android/benchmark/make_inputs.py`. This stages the model, manifest and test fixtures.
2. With the SDK configured, run `.\gradlew.bat assembleDebug assembleDebugAndroidTest test`
   from `android/`. The build checks the model hash against the FPGA manifest.
3. Follow [classifier parity](parity/D4.md) and [phone benchmarking](benchmark/D5.md).
   `OperatingPoint.kt` binds synthetic-validation cutoffs to the model hash. Unknown
   hashes show only the heatmap.
