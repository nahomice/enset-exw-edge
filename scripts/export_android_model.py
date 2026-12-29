"""Stage the Android app model and generate its independent Android test fixtures.

The app ships the real_v1 seed-0 INT8 model with a synthetic scene development
profile. FPGA evidence stays tied to the archived CB12 bit-exact export; this
script deliberately writes only Android files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from make_golden_vectors import inputs as fixture_inputs  # noqa: E402

from exw.config import load_config  # noqa: E402
from exw.data.tiling import extract_tiles, tile_grid  # noqa: E402
from exw.golden import GoldenModel  # noqa: E402

REAL_V1_MODEL = ROOT / "results/real_v1/seed_0/model.tflite"
SMALL_MODEL = ROOT / "results/models_comparison/small/model_seed0_int8.tflite"
DEFAULT_MODEL = REAL_V1_MODEL
PROFILES = {
    str(REAL_V1_MODEL.resolve()): {
        "profile": "real_v1_s0_scene_v1",
        "name": "tilecnn_base",
        "params": 49827,
        "seed": 0,
        "sha256": "2982b5d703c9e8616b878d373942476df3cfb278e715b0d285891835ae14a8aa",
        "tile": 0.60,
        "farm": 0.025,
        "mean_saturation_cap": 0.46,
        "max_gain": 1.35,
    },
    str(SMALL_MODEL.resolve()): {
        "profile": "legacy_small",
        "name": "tilecnn_small",
        "params": 29483,
        "seed": 0,
        "sha256": "4781d760dd7359fbd3d5afcbb60efbf867c3bfafd93449d5883c0135369a45db",
        "tile": 0.5,
        "farm": 0.05,
        "mean_saturation_cap": None,
        "max_gain": 1.0,
    },
}
ASSET = ROOT / "android/app/src/main/assets/model_int8.tflite"
OUT = ROOT / "android/parity/golden"
COMPUTE = ("CONV_2D", "DEPTHWISE_CONV_2D", "AVERAGE_POOL_2D", "RESHAPE", "FULLY_CONNECTED")
PLUMBING = {"SHAPE", "STRIDED_SLICE", "PACK", "DELEGATE"}
TILE_COUNT = 64
SCENE_COUNT = 3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def model_info(path):
    path = path.absolute()
    check(path.resolve() == path and path.suffix == ".tflite", "Expected a local .tflite model path")
    profile = PROFILES.get(str(path.resolve()))
    check(profile is not None, f"No explicit Android operating point for {path}")
    blob = path.read_bytes()
    check(sha(blob) == profile["sha256"], f"Unexpected model bytes for {path}")
    report_path = path.with_name("report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    check(report.get("seed") == profile["seed"], "Unexpected model seed")
    if path == REAL_V1_MODEL:
        check(report.get("id") == "real_v1_s0" and report.get("int8_sha256") == profile["sha256"]
              and report["train"]["params"] == profile["params"],
              "Unexpected real_v1 provenance")
    tile = report.get("tile", {})
    if tile:
        metrics = {
            "val_int8_macro_f1": tile.get("val", {}).get("int8", {}).get("macro_f1"),
            "test_int8_macro_f1": tile.get("test", {}).get("int8", {}).get("macro_f1"),
            "test_shift_int8_macro_f1": tile.get("test_shift", {}).get("int8", {}).get("macro_f1"),
        }
    else:
        domains = report.get("domains", {})
        metrics = {
            f"{domain}_int8_macro_f1": domains.get(domain, {})
            .get("int8", {})
            .get("metrics", {})
            .get("macro_f1", {})
            .get("point")
            for domain in ("val", "val_shift", "enset", "banana")
        }
    rel = path.relative_to(ROOT).as_posix()
    info = {
        "source": rel,
        "profile": profile["profile"],
        "model_name": profile["name"],
        "seed": profile["seed"],
        "params": profile["params"],
        "model_sha256": profile["sha256"],
        "model_bytes": len(blob),
        "metrics": metrics,
        "decision": {
            "mean_saturation_cap": profile["mean_saturation_cap"],
            "max_gain": profile["max_gain"],
            "tile_threshold": profile["tile"],
            "farm_threshold": profile["farm"],
            "rule": (
                f"tile flagged when P(EXW) >= {profile['tile']:.6f}; "
                f"inspection suggested when R > {profile['farm']:.6f}"
            ),
            "source": (
                "scripts/compare_android_scenes.py --development / --check-muted"
                if path == REAL_V1_MODEL else "diagnostic demo profile"
            ),
        },
    }
    return blob, info


def reference_interpreter(blob):
    import tensorflow as tf

    ref = tf.lite.Interpreter(
        model_content=blob,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    ref.allocate_tensors()
    return ref


def validate_io(ref, blob):
    in_details = ref.get_input_details()
    out_details = ref.get_output_details()
    check(len(in_details) == 1 and len(out_details) == 1, "Expected one input and one output tensor")
    inp, out = in_details[0], out_details[0]
    check(list(inp["shape"]) == [1, 96, 96, 3] and inp["dtype"] == np.int8, "Expected 1x96x96x3 INT8 input")
    check(list(out["shape"]) == [1, 3] and out["dtype"] == np.int8, "Expected 1x3 INT8 output")
    check(tuple(float(x) for x in inp["quantization"]) == (1.0 / 128.0, 0.0), "Expected pixel-128 input")
    ops = ref._get_ops_details()
    unexpected = {op["op_name"] for op in ops} - set(COMPUTE) - PLUMBING
    check(not unexpected, f"Unexpected TFLite ops: {sorted(unexpected)}")
    compute_ops = [op for op in ops if op["op_name"] in COMPUTE]
    check(compute_ops, "No compute layers found")
    return inp, out, compute_ops


def compare_fixture(blob, ref, inp, out, compute_ops, golden, items):
    records, all_inputs, all_logits = [], bytearray(), bytearray()
    checks = 0
    for i, (tile, item) in enumerate(items):
        tag = f"tile_{i:03d}"
        logits, activations = golden.forward_int8(tile, return_all=True)
        check(len(activations) == len(compute_ops) == golden.n_layers,
              "Golden and TFLite compute layer counts differ")
        ref.set_tensor(inp["index"], tile[None])
        ref.invoke()
        for layer_index, (expected, op) in enumerate(zip(activations, compute_ops, strict=True)):
            actual = np.asarray(ref.get_tensor(op["outputs"][0]))
            if actual.shape != expected.shape:
                actual = actual.reshape(expected.shape)
            if not np.array_equal(actual, expected):
                at = tuple(int(x) for x in np.argwhere(actual != expected)[0])
                raise ValueError(
                    f"{tag} layer {layer_index} {op['op_name']} differs at {at}: "
                    f"golden={expected[at]} tflite={actual[at]}"
                )
            checks += 1
        actual_logits = np.asarray(ref.get_tensor(out["index"]))[0]
        if not np.array_equal(actual_logits, logits.reshape(-1)):
            raise ValueError(f"{tag} logits differ: golden={logits.tolist()} tflite={actual_logits.tolist()}")
        all_inputs.extend(tile.tobytes())
        all_logits.extend(logits.astype(np.int8).tobytes())
        record = {"id": tag, **item, "logits": logits.astype(int).tolist(), "argmax": int(logits.argmax())}
        records.append(record)
    return records, bytes(all_inputs), bytes(all_logits), checks


def reconstruct(tiles, height, width, size, stride):
    ys, xs = tile_grid(height, width, size, stride)
    check(tiles.dtype == np.uint8 and tiles.shape == (len(ys) * len(xs), size, size, 3),
          "Wrong scene tile layout")
    rgb = np.zeros((height, width, 3), np.uint8)
    for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
        rgb[y:y + size, x:x + size] = tiles[i]
    check(np.array_equal(extract_tiles(rgb, size, stride)[0], tiles),
          "Overlapping tiles disagree or are out of order")
    return rgb


def benchmark_assets(inputs_bytes, model_sha):
    cache_path = ROOT / "results/f_series/farm_val.npz"
    freeze_path = ROOT / "results/f_series/freeze.json"
    check(cache_path.is_file() and freeze_path.is_file(), "Missing frozen synthetic farm validation cache")
    expected = json.loads(freeze_path.read_text(encoding="utf-8"))["sha256"]["results/f_series/farm_val.npz"]
    cache_bytes = cache_path.read_bytes()
    check(sha(cache_bytes) == expected, "Synthetic farm validation cache hash mismatch")
    cfg = load_config(ROOT / "configs/default.yaml")
    height, width = cfg["synthetic"]["height"], cfg["synthetic"]["width"]
    size, stride = cfg["tiles"]["size"], cfg["tiles"]["stride"]
    packed = inputs_bytes
    check(len(packed) >= TILE_COUNT * size * size * 3, "Not enough fixture inputs for the benchmark")
    prefix = packed[:TILE_COUNT * size * size * 3]
    scenes, raw = [], bytearray()
    with np.load(cache_path, allow_pickle=False) as cache:
        lengths, ids = cache["lengths"], cache["ids"]
        check(len(ids) >= SCENE_COUNT and np.all(cache["origin"] == "synthetic")
              and all(str(i).startswith("syn:farm_val:") for i in ids), "Non-synthetic farm cache")
        tiles = cache["X"][:sum(lengths[:SCENE_COUNT])]
        offset = 0
        for i in range(SCENE_COUNT):
            n = int(lengths[i])
            batch = tiles[offset:offset + n]
            rgb = reconstruct(batch, height, width, size, stride)
            raw.extend(rgb.tobytes())
            scenes.append({
                "id": str(ids[i]),
                "count": n,
                "rgb_sha256": sha(rgb.tobytes()),
                "tiles_sha256": sha((batch.astype(np.int16) - 128).astype(np.int8).tobytes()),
            })
            offset += n
    spec = {
        "schema": "exw-phone-v1",
        "model_sha256": model_sha,
        "cache_sha256": expected,
        "input_sha256": sha(packed),
        "first_tiles": TILE_COUNT,
        "prefix_sha256": sha(prefix),
        "scenes_sha256": sha(bytes(raw)),
        "width": width,
        "height": height,
        "tile_size": size,
        "stride": stride,
        "scenes": scenes,
    }
    return spec, bytes(raw)


def build(model_path):
    blob, info = model_info(model_path)
    ref = reference_interpreter(blob)
    inp, out, compute_ops = validate_io(ref, blob)
    golden = GoldenModel(blob)
    items, source_sha = fixture_inputs(golden, 0, 86)
    records, all_inputs, all_logits, checks = compare_fixture(
        blob, ref, inp, out, compute_ops, golden, items
    )
    model_sha = sha(blob)
    packed = {"inputs.bin": all_inputs, "logits.bin": all_logits}
    vectors = {
        "schema": "exw-android-vectors-v1",
        "model_sha256": model_sha,
        "source": "results/f_series/synthetic.npz",
        "source_sha256": source_sha,
        "seed": 0,
        "per_class": 86,
        "count": len(records),
        "interpreter": "BUILTIN_REF",
        "mismatches": 0,
        "golden": "exw.golden.GoldenModel bit-exact on every layer for every fixture",
        "layer_order": [f"L{i:02d}" for i in range(golden.n_layers)],
        "layer_checks": checks,
        "packed_sha256": {name: sha(data) for name, data in packed.items()},
        "tiles": records,
    }
    vectors_bytes = json_bytes(vectors)
    bench_spec, bench_raw = benchmark_assets(all_inputs, model_sha)
    bench_index_bytes = json_bytes(bench_spec)
    manifest = {
        "schema": "exw-android-model-v1",
        **info,
        "input": {"shape": [1, 96, 96, 3], "dtype": "int8", "scale": 1.0 / 128.0, "zero_point": 0},
        "vectors": {
            "index": "vectors.json",
            "sha256": sha(vectors_bytes),
            "count": len(records),
            "seed": 0,
        },
        "benchmark": {
            "index": "bench_index.json",
            "sha256": sha(bench_index_bytes),
        },
    }
    files = {
        OUT / "inputs.bin": all_inputs,
        OUT / "logits.bin": all_logits,
        OUT / "vectors.json": vectors_bytes,
        OUT / "manifest.json": json_bytes(manifest),
        OUT / "bench_scenes.rgb": bench_raw,
        OUT / "bench_index.json": bench_index_bytes,
        ASSET: blob,
    }
    return files, vectors, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--check", action="store_true", help="verify staged Android files without writing")
    args = parser.parse_args()
    files, vectors, manifest = build(Path(args.model))
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
        ASSET.parent.mkdir(parents=True, exist_ok=True)
        for path, data in files.items():
            path.write_bytes(data)
    for path, data in files.items():
        check(path.is_file(), f"Missing generated Android file: {path}")
        check(path.read_bytes() == data, f"Stale Android file: {path}")
    packed = {name: len(files[OUT / name]) for name in ("inputs.bin", "logits.bin")}
    print(
        f"{'PASS' if args.check else 'EXPORT'} Android model {manifest['model_name']} "
        f"{manifest['model_sha256']} params={manifest['params']} bytes={manifest['model_bytes']}"
    )
    print(f"fixtures={vectors['count']} layer_checks={vectors['layer_checks']} mismatches=0 "
          f"packed={packed} source={manifest['source']}")
    print(f"staged asset={ASSET.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
