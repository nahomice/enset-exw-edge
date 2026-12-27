#!/usr/bin/env python
"""Train, evaluate, and benchmark edge tile CNN architectures from the .npy dataset.

Usage:
    python scripts/train_npy.py --model all --epochs 25 --out results/models_comparison
    python scripts/train_npy.py --model base --out results/npy_run
    python scripts/train_npy.py --model nano,base,wide,k5 --epochs 30

Hardware constraints:
    - Target: Edge mobile (TFLite INT8) & FPGA accelerator (Cyclone V SystemVerilog RTL).
    - Operator set: CONV_2D, DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, RESHAPE, FULLY_CONNECTED (ReLU6 fused).
    - Parameter budget: < 200,000 parameters.
    - Bit-exact NumPy golden model validation for RTL compliance.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from exw.config import add_cli, load_config
from exw.constants import N_CLASSES
from exw.data.guard import assert_not_real_test_path
from exw.data.splits import verify_npy_splits
from exw.models import model_summary_dict

SPLITS = ("train", "val", "test", "test_shift")


# ---------------------------------------------------------------- 2. loading
def load_tiles_npy(root: Path, split: str, limit: int | None = None, seed: int = 0) -> dict:
    d = root / "tiles"
    X, y = np.load(d / f"{split}_X.npy"), np.load(d / f"{split}_y.npy")
    ids = np.load(d / f"{split}_image_id.npy")
    if limit and len(y) > limit:
        rng = np.random.default_rng(seed)
        per_class = max(1, limit // N_CLASSES)
        chosen = []
        for c in range(N_CLASSES):
            idx = np.where(y == c)[0]
            if len(idx) > 0:
                chosen.append(rng.choice(idx, min(len(idx), per_class), replace=False))
        idx = np.sort(np.concatenate(chosen))
        X, y, ids = X[idx], y[idx], ids[idx]
    return dict(X=X, y=y, image_id=ids)


# ---------------------------------------------------------------- 3. sanity checks
def check_data(data: dict, size: int) -> None:
    print(f"{'split':11s}{'tiles':>7s}{'EXW':>7s}{'other':>7s}{'healthy':>9s}")
    sites = {}
    for sp, d in data.items():
        assert d["X"].dtype == np.uint8 and d["X"].shape[1:] == (size, size, 3), (
            f"{sp}: bad tile array {d['X'].shape}"
        )
        assert set(np.unique(d["y"])) <= set(range(N_CLASSES)), (
            f"{sp}: labels outside 0..{N_CLASSES - 1}"
        )
        c = np.bincount(d["y"], minlength=N_CLASSES)
        print(f"{sp:11s}{len(d['y']):7d}{c[0]:7d}{c[1]:7d}{c[2]:9d}")
        sites[sp] = {str(i).split("_")[1] for i in d["image_id"] if str(i).startswith("syn_")}
    assert (np.bincount(data["train"]["y"], minlength=N_CLASSES) > 0).all(), (
        "a class is missing from train"
    )
    names = list(sites)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = sites[a] & sites[b]
            assert not both, f"LEAKAGE: sites {sorted(both)[:5]} are in both {a} and {b}"
    print(
        "checks passed: shapes, dtype, labels, all classes in train, no site shared between splits"
    )


def pp(x: float) -> str:
    return f"{100 * x:5.1f}"


def print_tile_table(name: str, res: dict) -> None:
    for model, m in res.items():
        pc = " ".join(
            f"{k}: R={pp(v['recall'])} P={pp(v['precision'])}" for k, v in m["per_class"].items()
        )
        print(
            f"  {name:11s}{model:6s} acc={pp(m['accuracy'])} macro-F1={pp(m['macro_f1'])} EXW-AUC={m['exw_auc']:.3f} | {pc}"
        )


# ---------------------------------------------------------------- 8. farm level
def farm_level(predictor, root: Path, cfg: dict) -> dict:
    from exw.eval.metrics import choose_threshold, farm_metrics
    from exw.infer.heatmap import score_image

    sc = root / "scenes"
    risks = {}
    for sp in ("val", "val_shift", "test", "test_shift"):
        if not (sc / f"{sp}_X.npy").exists():
            continue
        X, y = np.load(sc / f"{sp}_X.npy", mmap_mode="r"), np.load(sc / f"{sp}_y_farm.npy")
        r = [
            score_image(
                predictor,
                np.asarray(img),
                cfg["tiles"]["size"],
                cfg["tiles"]["stride"],
                cfg["farm"]["tile_prob_threshold"],
            )["risk"]
            for img in X
        ]
        risks[sp] = (np.array(r), (y == 2).astype(int))
    out = {}
    thr = None
    if "val" in risks:
        thr = choose_threshold(*risks["val"])
        out["threshold"] = thr
    for sp, (r, y) in risks.items():
        if sp == "val":
            continue
        auc = float(roc_auc_score(y, r)) if 0 < y.sum() < len(y) else float("nan")
        out[sp] = dict(
            n_scenes=len(y),
            auc=auc,
            risk_exw=r[y == 1].round(3).tolist(),
            risk_other=r[y == 0].round(3).tolist(),
        )
        if thr is not None:
            out[sp].update(farm_metrics(r, y, thr))
        print(
            f"  farm {sp:10s} scenes={len(y):3d} AUC={auc:.3f}  mean risk EXW={r[y == 1].mean():.3f} other={r[y == 0].mean():.3f}"
        )
    return out


# ---------------------------------------------------------------- latency benchmark
def benchmark_latency(tflite_predictor, tiles: np.ndarray, n_runs: int = 50) -> float:
    """Benchmark per-tile inference latency in milliseconds."""
    sub = tiles[: min(len(tiles), n_runs)]
    # Warmup
    _ = tflite_predictor.logits(sub[:4])
    t0 = time.perf_counter()
    _ = tflite_predictor.logits(sub)
    elapsed = time.perf_counter() - t0
    return round((elapsed / len(sub)) * 1000.0, 3)


# ---------------------------------------------------------------- single model pipeline
def train_and_eval_model(
    model_name: str,
    cfg: dict,
    data: dict,
    root: Path,
    out: Path,
    seed: int,
    golden_tiles: int = 32,
    aug: str = "none",
) -> dict:
    import tensorflow as tf

    from exw.infer.predictors import GoldenPredictor, KerasPredictor, TflitePredictor
    from exw.pipeline import calibration_tiles, save_json, tile_eval
    from exw.quantize import convert_int8, run_int8
    from exw.train import train_one

    out.mkdir(parents=True, exist_ok=True)
    print("\n=======================================================")
    print(f" TRAINING MODEL: {model_name.upper()} (seed={seed})")
    print("=======================================================")

    # 4. Train FP32
    info = train_one(
        cfg, data["train"], data["val"], seed, out, model_name=model_name, aug=aug
    )
    keras_path = out / f"model_seed{seed}.keras"
    model = tf.keras.models.load_model(keras_path)
    summary = model_summary_dict(model)
    print(
        f"  Model: {model_name} ({model.name}) | Params: {summary['n_params']:,} | MACs: {summary['macs']:,} | MFLOPs: {summary['mflops']}"
    )
    print(
        f"  Trained {info['epochs_run']} epochs | final val_acc={info['val_acc'][-1]:.3f} | val_loss={info['val_loss'][-1]:.4f}"
    )

    # 5. FP32 Evaluation
    fp32 = KerasPredictor(model)
    report = dict(
        model_name=model_name,
        seed=seed,
        summary=summary,
        train=info,
        tile={},
    )
    print("  FP32 tile evaluation:")
    for sp in sorted(data.keys() - {'train'}):
        report["tile"][sp] = tile_eval({"fp32": fp32}, data[sp])
        print_tile_table(sp, report["tile"][sp])

    # 6. INT8 Conversion
    print("  INT8 conversion (calibration on TRAIN only):")
    tflite_path = out / f"model_seed{seed}_int8.tflite"
    blob = convert_int8(
        model,
        calibration_tiles(cfg, data["train"], seed),
        tflite_path,
        model_name=model_name,
    )
    int8_ref = TflitePredictor(blob, True)
    int8_opt = TflitePredictor(blob, False)
    tflite_size_kb = round(len(blob) / 1024.0, 1)
    print(f"    INT8 model binary: {tflite_size_kb} KB")

    # 7. Golden Model Verification
    sub_golden = data["test"]["X"][:golden_tiles]
    gold = GoldenPredictor(blob).g.forward_tiles(sub_golden)
    exact = bool((gold == run_int8(int8_ref.it, sub_golden)).all())
    lsb = int(np.abs(run_int8(int8_opt.it, sub_golden).astype(int) - gold.astype(int)).max())
    print(f"    Golden NumPy vs TFLite BUILTIN_REF bit-exact: {exact}")
    print(f"    Optimized kernel (XNNPACK) max difference: {lsb} LSB")
    assert exact, f"Golden model bit-exact assertion failed on {model_name}!"

    # 8. INT8 Tile & Farm Evaluation
    print("  INT8 tile evaluation:")
    for sp in sorted(data.keys() - {'train'}):
        r = tile_eval({"int8": int8_ref}, data[sp])
        report["tile"][sp].update(r)
        print_tile_table(sp, r)

    drop = 100.0 * (
        report["tile"]["test"]["fp32"]["macro_f1"] - report["tile"]["test"]["int8"]["macro_f1"]
    )
    report["int8_macro_f1_drop_pp"] = round(drop, 3)
    report["tflite_size_kb"] = tflite_size_kb
    report["golden_bit_exact"] = exact
    report["optimized_kernel_max_lsb_diff"] = lsb

    # Latency Benchmark
    latency_ms = benchmark_latency(int8_opt, data["test"]["X"])
    report["int8_latency_ms_per_tile"] = latency_ms
    print(f"    INT8 Test Macro-F1 drop: {drop:.2f} pp")
    print(f"    INT8 Latency: {latency_ms:.3f} ms/tile")

    # Farm Evaluation
    print("  Farm-level evaluation:")
    report["farm_int8"] = farm_level(int8_ref, root, cfg)

    # Save individual report
    save_json(report, out / "report.json")
    print(f"  Saved report to {out / 'report.json'}")
    return report


def main() -> None:
    ap = add_cli(
        argparse.ArgumentParser(
            description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
        )
    )
    ap.add_argument("--data-dir", default="data/data_npy")
    ap.add_argument("--out", default="results/models_comparison")
    ap.add_argument("--model", default="all", help="model name or comma-separated list, or 'all'")
    ap.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    ap.add_argument("--patience", type=int, default=None, help="override early stopping patience")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--golden-tiles", type=int, default=32, help="number of tiles for bit-exact test"
    )
    ap.add_argument(
        "--train.aug",
        dest="train_aug",
        default="none",
        choices=["none", "strong"],
        help="training augmentation strength (default: none)",
    )
    ap.add_argument("--max-train", type=int, default=None, help="debug: limit training tiles")
    a = ap.parse_args()
    t0 = time.time()

    # 1. Config & setup
    cfg = load_config(a.config, a.overrides)
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.patience is not None:
        cfg["train"]["patience"] = a.patience

    root, base_out = Path(a.data_dir), Path(a.out)
    assert_not_real_test_path(root, role="train/val data_dir")
    assert_not_real_test_path(base_out, role='model output')
    verify_npy_splits(root)
    base_out.mkdir(parents=True, exist_ok=True)

    # Determine models to train
    if a.model.lower().strip() == "all":
        models_to_train = ["nano", "small", "base", "wide", "k5", "deep"]
    else:
        models_to_train = [m.strip().lower() for m in a.model.split(",") if m.strip()]

    print(f"[1] Models to train: {models_to_train}")
    print(
        f"    Epochs: {cfg['train']['epochs']} | EarlyStopping patience: {cfg['train']['patience']}"
    )
    print(f"    Data dir: {root} | Base output dir: {base_out}")

    # 2. Load dataset
    print("[2] Loading dataset...")
    data = {
        sp: load_tiles_npy(root, sp, a.max_train if sp == "train" else None, a.seed)
        for sp in SPLITS
    }
    if (root / 'tiles/val_shift_X.npy').is_file():
        data['val_shift'] = load_tiles_npy(root, 'val_shift')
    print(f"    Loaded {sum(len(d['y']) for d in data.values())} tiles across splits")

    # 3. Sanity checks
    print("[3] Performing sanity checks...")
    check_data(data, cfg["tiles"]["size"])

    # Run training loop across models
    comparison_results = []
    for model_name in models_to_train:
        m_out = base_out / model_name
        rep = train_and_eval_model(
            model_name=model_name,
            cfg=cfg,
            data=data,
            root=root,
            out=m_out,
            seed=a.seed,
            golden_tiles=a.golden_tiles,
            aug=a.train_aug,
        )

        test_fp32_f1 = rep["tile"]["test"]["fp32"]["macro_f1"]
        test_int8_f1 = rep["tile"]["test"]["int8"]["macro_f1"]
        test_shift_int8_f1 = rep["tile"]["test_shift"]["int8"]["macro_f1"]
        farm_auc = rep["farm_int8"].get("test", {}).get("auc", float("nan"))
        farm_shift_auc = rep["farm_int8"].get("test_shift", {}).get("auc", float("nan"))

        row = {
            "model": model_name,
            "params": rep["summary"]["n_params"],
            "mflops": rep["summary"]["mflops"],
            "int8_kb": rep["tflite_size_kb"],
            "epochs": rep["train"]["epochs_run"],
            "val_acc": round(rep["train"]["val_acc"][-1] * 100, 2),
            "test_fp32_f1": round(test_fp32_f1 * 100, 2),
            "test_int8_f1": round(test_int8_f1 * 100, 2),
            "int8_drop_pp": round(rep["int8_macro_f1_drop_pp"], 2),
            "shift_int8_f1": round(test_shift_int8_f1 * 100, 2),
            "farm_auc": round(farm_auc, 3),
            "farm_shift_auc": round(farm_shift_auc, 3),
            "latency_ms": rep["int8_latency_ms_per_tile"],
            "bit_exact": rep["golden_bit_exact"],
        }
        comparison_results.append(row)

    # Save summary report
    summary_path = base_out / "comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(comparison_results, f, indent=2)

    # Print comparative markdown table
    print("\n" + "=" * 100)
    print(" MODEL COMPARISON SUMMARY ON ENSET EXW DATASET")
    print("=" * 100)
    header = (
        f"| {'Model':<8} | {'Params':>7} | {'MFLOPs':>7} | {'Size(KB)':>8} | {'Epochs':>6} "
        f"| {'ValAcc%':>7} | {'TestFP32':>8} | {'TestINT8':>8} | {'Drop(pp)':>8} "
        f"| {'ShiftF1':>7} | {'FarmAUC':>7} | {'Lat(ms)':>7} | {'Golden':>6} |"
    )
    sep = "|" + "|".join(["-" * (len(col) + 2) for col in header.split("|")[1:-1]]) + "|"
    print(header)
    print(sep)
    for r in comparison_results:
        print(
            f"| {r['model']:<8} | {r['params']:>7,d} | {r['mflops']:>7.2f} | {r['int8_kb']:>8.1f} | {r['epochs']:>6d} "
            f"| {r['val_acc']:>7.2f} | {r['test_fp32_f1']:>8.2f} | {r['test_int8_f1']:>8.2f} | {r['int8_drop_pp']:>8.2f} "
            f"| {r['shift_int8_f1']:>7.2f} | {r['farm_auc']:>7.3f} | {r['latency_ms']:>7.3f} | {'PASS' if r['bit_exact'] else 'FAIL':>6} |"
        )
    print("=" * 100)
    print(f"Total time elapsed: {time.time() - t0:.1f} seconds")
    print(f"Comparison report saved to: {summary_path}\n")


if __name__ == "__main__":
    main()
