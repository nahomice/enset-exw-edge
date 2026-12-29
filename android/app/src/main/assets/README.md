# assets/

`model_int8.tflite` is staged by `scripts/export_android_model.py` from
`results/real_v1/seed_0/model.tflite` — `tilecnn_base`, 49,827 parameters, 77,384 bytes,
SHA-256 `2982b5d703c9e8616b878d373942476df3cfb278e715b0d285891835ae14a8aa`.
The asset is git-ignored. The manifest and `BuildConfig` identify the exact bytes and
the `real_v1_s0_scene_v1` decision profile.

From the repo root, `.\.venv\Scripts\python.exe scripts\export_android_model.py --check`
verifies the staged asset and the Android-only parity fixtures. Do not copy the archived CB12
FPGA model here: the FPGA export intentionally remains CB12.
