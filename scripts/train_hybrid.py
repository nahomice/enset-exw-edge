#!/usr/bin/env python
"""Stage-1 Hybrid Training: External Enset Leaf Dataset + Synthetic Farm Context.

Builds a leakage-free split over `data/external/{Bacterial-Wilt,Segatoka,Healthy}` (splitting
by original image BEFORE scale-matched multi-crop generation), combines those real
leaf tiles with synthetic context tiles (`other_condition` + `healthy_background` +
synthetic `exw`), trains edge CNN architectures for a thorough epoch schedule with
ReduceLROnPlateau, converts to INT8 TFLite, verifies bit-exact NumPy GoldenModel
parity, and evaluates separately on:
  1) Held-out external real leaf test images (real symptom discrimination)
  2) Held-out synthetic & domain-shift tiles + scenes (context retention)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

import exw  # noqa: F401 -- configures KERAS_HOME / MPLCONFIGDIR before TF import
from exw.config import add_cli, load_config
from exw.constants import EXW, HEALTHY, N_CLASSES, OTHER
from exw.data.guard import assert_not_real_test_path
from exw.models import get_model, list_models, model_summary_dict, preprocess


def split_external_files(ext_dir: Path, seed: int = 42) -> dict[str, list[tuple[Path, int]]]:
    """Split external leaf images 70/15/15 by source file BEFORE generating crops."""
    rng = np.random.default_rng(seed)
    class_dirs = [("Bacterial-Wilt", EXW), ("Segatoka", OTHER), ("Healthy", HEALTHY)]
    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    for folder, label in class_dirs:
        files = sorted((ext_dir / folder).glob("*.jpg"))
        assert len(files) > 0, f"No .jpg images found in {ext_dir / folder}"
        idx = np.arange(len(files))
        rng.shuffle(idx)
        n = len(files)
        n_val = max(1, round(n * 0.15))
        n_test = max(1, round(n * 0.15))
        n_train = n - n_val - n_test

        for i in idx[:n_train]:
            splits["train"].append((files[i], label))
        for i in idx[n_train : n_train + n_val]:
            splits["val"].append((files[i], label))
        for i in idx[n_train + n_val :]:
            splits["test"].append((files[i], label))

    return splits


def extract_scale_matched_tiles(
    items: list[tuple[Path, int]],
    tile_size: int = 96,
    is_train: bool = True,
    crops_per_train_img: int = 4,
    seed: int = 42,
) -> dict:
    """Resize whole 500x500 leaves (and multi-scale large crops on train) down to tile_size."""
    rng = np.random.default_rng(seed)
    xs, ys, ids = [], [], []

    for path, label in items:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            min_side = min(w, h)

            # 1. Whole-image downsampled view (matches whole-plant / branch canopy scale)
            full_tile = np.asarray(
                im.resize((tile_size, tile_size), Image.Resampling.BILINEAR), np.uint8
            )
            xs.append(full_tile)
            ys.append(label)
            ids.append(f"ext_{path.stem}")

            if is_train and crops_per_train_img > 1:
                # Multi-scale large sub-views (65% to 92% of image side) -> resized to 96x96
                for _ in range(crops_per_train_img - 1):
                    crop_side = int(rng.uniform(0.65, 0.92) * min_side)
                    x0 = int(rng.integers(0, max(1, w - crop_side + 1)))
                    y0 = int(rng.integers(0, max(1, h - crop_side + 1)))
                    sub = im.crop((x0, y0, x0 + crop_side, y0 + crop_side)).resize(
                        (tile_size, tile_size), Image.Resampling.BILINEAR
                    )
                    xs.append(np.asarray(sub, np.uint8))
                    ys.append(label)
                    ids.append(f"ext_{path.stem}")
            elif not is_train:
                # Eval: also include one deterministic central 75% crop for robust val/test eval
                crop_side = int(0.75 * min_side)
                x0 = (w - crop_side) // 2
                y0 = (h - crop_side) // 2
                sub = im.crop((x0, y0, x0 + crop_side, y0 + crop_side)).resize(
                    (tile_size, tile_size), Image.Resampling.BILINEAR
                )
                xs.append(np.asarray(sub, np.uint8))
                ys.append(label)
                ids.append(f"ext_{path.stem}")

    return dict(
        X=np.stack(xs),
        y=np.array(ys, dtype=np.int64),
        image_id=np.array(ids),
    )


def sample_synthetic_context(
    syn_dir: Path, split: str, max_per_class: dict[int, int], seed: int = 42
) -> dict:
    """Sample synthetic tiles to preserve background (soil/grass) and other_condition awareness."""
    tdir = syn_dir / "tiles"
    X = np.load(tdir / f"{split}_X.npy")
    y = np.load(tdir / f"{split}_y.npy")
    ids = np.load(tdir / f"{split}_image_id.npy")

    rng = np.random.default_rng(seed)
    chosen = []
    for cls, limit in max_per_class.items():
        if limit <= 0:
            continue
        idx = np.where(y == cls)[0]
        if len(idx) > limit:
            idx = rng.choice(idx, size=limit, replace=False)
        chosen.append(idx)

    sel = np.sort(np.concatenate(chosen))
    return dict(X=X[sel], y=y[sel], image_id=ids[sel])


def merge_dicts(a: dict, b: dict) -> dict:
    return dict(
        X=np.concatenate([a["X"], b["X"]], axis=0),
        y=np.concatenate([a["y"], b["y"]], axis=0),
        image_id=np.concatenate([a["image_id"], b["image_id"]], axis=0),
    )


def _augment_hybrid(x, y, w):
    """Training augmentation tailored for leaves and wide-view tiles (preserves hue/yellowing)."""
    import tensorflow as tf

    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    x = tf.image.rot90(x, k=k)
    x = x + tf.random.normal(tf.shape(x), 0.0, 0.02)
    x = tf.image.random_brightness(x, 0.07)
    x = tf.image.random_contrast(x, 0.88, 1.12)
    return tf.clip_by_value(x, -1.0, 0.9922), y, w


def train_hybrid_model(
    model_name: str,
    cfg: dict,
    data: dict,
    syn_root: Path,
    out: Path,
    epochs: int,
    patience: int,
    lr: float,
    seed: int,
) -> dict:
    import tensorflow as tf

    from exw.eval.metrics import choose_threshold, farm_metrics
    from exw.infer.heatmap import score_image
    from exw.infer.predictors import GoldenPredictor, KerasPredictor, TflitePredictor
    from exw.models.tilecnn import count_params, estimate_macs
    from exw.pipeline import calibration_tiles, save_json, tile_eval
    from exw.quantize import convert_int8, run_int8
    from exw.train import class_weights

    out.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)

    assert model_name in list_models(), f"Unknown model: {model_name}"
    tile_size = cfg["tiles"]["size"]
    model = get_model(model_name, size=tile_size)
    n_params = count_params(model)
    macs = estimate_macs(model)
    assert n_params < cfg["model"]["max_params"], f"{n_params} exceeds budget"

    tr, va = data["train"], data["val"]
    cw = class_weights(tr["y"])
    batch = cfg["train"]["batch_size"]

    def make_ds(d: dict, weights: dict, is_train: bool):
        sw = np.array([weights[int(c)] for c in d["y"]], np.float32)
        ds = tf.data.Dataset.from_tensor_slices((preprocess(d["X"]), d["y"].astype(np.int32), sw))
        if is_train:
            ds = ds.shuffle(len(d["y"]), seed=seed, reshuffle_each_iteration=True).map(
                _augment_hybrid, num_parallel_calls=tf.data.AUTOTUNE
            )
        return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(3, patience // 2), min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
    ]

    print("\n=======================================================")
    print(f" HYBRID TRAINING: {model_name.upper()} | params={n_params:,} | epochs={epochs}")
    print("=======================================================")

    t0 = time.time()
    hist = model.fit(
        make_ds(tr, cw, True),
        validation_data=make_ds(va, {i: 1.0 for i in range(N_CLASSES)}, False),
        epochs=epochs,
        verbose=2,
        callbacks=callbacks,
    )
    train_sec = round(time.time() - t0, 1)
    model.save(out / f"model_seed{seed}.keras")

    info = dict(
        model_name=model.name,
        seed=seed,
        n_params=n_params,
        macs=macs,
        class_weights=cw,
        epochs_run=len(hist.history["loss"]),
        train_seconds=train_sec,
        train_loss=[float(v) for v in hist.history["loss"]],
        train_acc=[float(v) for v in hist.history.get("accuracy", [])],
        val_loss=[float(v) for v in hist.history["val_loss"]],
        val_acc=[float(v) for v in hist.history["val_accuracy"]],
    )

    # FP32 Eval
    fp32 = KerasPredictor(model)
    summary = model_summary_dict(model)
    report = dict(model_name=model_name, seed=seed, summary=summary, train=info, tile={})

    eval_splits = ("ext_test", "val", "syn_test", "syn_shift")
    for sp in eval_splits:
        report["tile"][sp] = tile_eval({"fp32": fp32}, data[sp])

    # INT8 Quantization (calibrate on hybrid TRAIN tiles only)
    tflite_path = out / f"model_seed{seed}_int8.tflite"
    blob = convert_int8(model, calibration_tiles(cfg, tr, seed), tflite_path, model_name=model_name)
    int8_ref = TflitePredictor(blob, True)
    int8_opt = TflitePredictor(blob, False)
    tflite_kb = round(len(blob) / 1024.0, 1)

    # Bit-exact golden check (test on both external and synthetic tiles)
    sub_golden = np.concatenate([data["ext_test"]["X"][:16], data["syn_test"]["X"][:16]], axis=0)
    gold = GoldenPredictor(blob).g.forward_tiles(sub_golden)
    exact = bool((gold == run_int8(int8_ref.it, sub_golden)).all())
    lsb = int(np.abs(run_int8(int8_opt.it, sub_golden).astype(int) - gold.astype(int)).max())
    assert exact, f"Golden bit-exact check failed for {model_name}!"

    for sp in eval_splits:
        report["tile"][sp].update(tile_eval({"int8": int8_ref}, data[sp]))

    # Latency benchmark
    sub_lat = data["ext_test"]["X"][:50]
    _ = int8_opt.logits(sub_lat[:4])
    tl0 = time.perf_counter()
    _ = int8_opt.logits(sub_lat)
    lat_ms = round(((time.perf_counter() - tl0) / len(sub_lat)) * 1000.0, 3)

    # Synthetic farm-level context check
    sc_dir = syn_root / "scenes"
    farm_res = {}
    if (sc_dir / "val_X.npy").exists():
        risks = {}
        for sp in ("val", "test", "test_shift"):
            if not (sc_dir / f"{sp}_X.npy").exists():
                continue
            X_sc = np.load(sc_dir / f"{sp}_X.npy", mmap_mode="r")
            y_sc = np.load(sc_dir / f"{sp}_y_farm.npy")
            r = [
                score_image(
                    int8_ref,
                    np.asarray(im),
                    tile_size,
                    cfg["tiles"]["stride"],
                    cfg["farm"]["tile_prob_threshold"],
                )["risk"]
                for im in X_sc
            ]
            risks[sp] = (np.array(r), (y_sc == 2).astype(int))
        thr = choose_threshold(*risks["val"])
        farm_res["threshold"] = thr
        for sp, (r, y) in risks.items():
            if sp == "val":
                continue
            auc = float(roc_auc_score(y, r)) if 0 < y.sum() < len(y) else float("nan")
            m = farm_metrics(r, y, thr)
            m["auc"] = auc
            farm_res[sp] = m

    ext_fp32_acc = report["tile"]["ext_test"]["fp32"]["accuracy"]
    ext_int8_acc = report["tile"]["ext_test"]["int8"]["accuracy"]
    ext_int8_exw_auc = report["tile"]["ext_test"]["int8"]["exw_auc"]
    ext_drop_pp = round(100.0 * (ext_fp32_acc - ext_int8_acc), 2)

    report.update(
        tflite_size_kb=tflite_kb,
        golden_bit_exact=exact,
        optimized_kernel_max_lsb_diff=lsb,
        int8_latency_ms_per_tile=lat_ms,
        ext_int8_acc_drop_pp=ext_drop_pp,
        farm_int8=farm_res,
    )
    save_json(report, out / "report.json")

    print(
        f"  [{model_name}] Done in {train_sec}s ({info['epochs_run']} ep) | "
        f"ExtLeaf INT8 Acc={100 * ext_int8_acc:.2f}% EXW-AUC={ext_int8_exw_auc:.3f} (drop={ext_drop_pp:.2f}pp) | "
        f"SynTest F1={100 * report['tile']['syn_test']['int8']['macro_f1']:.2f}% | "
        f"SynFarmAUC={farm_res.get('test', {}).get('auc', float('nan')):.3f} | "
        f"Golden={'PASS' if exact else 'FAIL'}"
    )
    return report


def main() -> None:
    ap = add_cli(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--ext-dir", default="data/external")
    ap.add_argument("--syn-dir", default="data/data_npy")
    ap.add_argument("--out", default="results/hybrid_models")
    ap.add_argument("--model", default="small,nano", help="Comma-separated models to train")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = load_config(a.config, a.overrides)
    tile_size = cfg["tiles"]["size"]
    ext_dir, syn_dir, base_out = Path(a.ext_dir), Path(a.syn_dir), Path(a.out)
    assert_not_real_test_path(ext_dir, role="hybrid training external dir")
    assert_not_real_test_path(syn_dir, role="hybrid training synthetic dir")
    base_out.mkdir(parents=True, exist_ok=True)

    print("[1] Splitting external leaf images strictly before cropping/resizing...")
    ext_splits = split_external_files(ext_dir, seed=a.seed)
    for sp, items in ext_splits.items():
        n_exw = sum(1 for _, lab in items if lab == EXW)
        n_ot = sum(1 for _, lab in items if lab == OTHER)
        n_hl = sum(1 for _, lab in items if lab == HEALTHY)
        print(
            f"    external {sp:5s}: {len(items)} source images "
            f"(Bacterial-Wilt={n_exw}, Segatoka={n_ot}, Healthy={n_hl})"
        )

    # Verify zero file overlap between splits
    tr_paths = {p for p, _ in ext_splits["train"]}
    va_paths = {p for p, _ in ext_splits["val"]}
    te_paths = {p for p, _ in ext_splits["test"]}
    assert not (tr_paths & va_paths) and not (tr_paths & te_paths) and not (va_paths & te_paths)

    print("[2] Extracting scale-matched external tiles & sampling synthetic context...")
    ext_train = extract_scale_matched_tiles(
        ext_splits["train"], tile_size, is_train=True, crops_per_train_img=4, seed=a.seed
    )
    ext_val = extract_scale_matched_tiles(ext_splits["val"], tile_size, is_train=False, seed=a.seed)
    ext_test = extract_scale_matched_tiles(
        ext_splits["test"], tile_size, is_train=False, seed=a.seed
    )

    # Synthetic context: preserve OTHER (other stress) + HEALTHY background (soil/dry grass) + small synthetic EXW anchor
    syn_train = sample_synthetic_context(
        syn_dir, "train", {EXW: 400, OTHER: 1000, HEALTHY: 1400}, seed=a.seed
    )
    syn_val = sample_synthetic_context(
        syn_dir, "val", {EXW: 200, OTHER: 400, HEALTHY: 400}, seed=a.seed
    )
    syn_test = sample_synthetic_context(
        syn_dir, "test", {EXW: 500, OTHER: 500, HEALTHY: 500}, seed=a.seed
    )
    syn_shift = sample_synthetic_context(
        syn_dir, "test_shift", {EXW: 500, OTHER: 500, HEALTHY: 500}, seed=a.seed
    )

    hybrid_train = merge_dicts(ext_train, syn_train)
    hybrid_val = merge_dicts(ext_val, syn_val)

    for name, d in [
        ("hybrid_train", hybrid_train),
        ("hybrid_val", hybrid_val),
        ("ext_test", ext_test),
        ("syn_test", syn_test),
    ]:
        c = np.bincount(d["y"], minlength=N_CLASSES)
        print(f"    {name:12s}: {len(d['y']):5d} tiles (EXW={c[0]}, OTHER={c[1]}, HEALTHY={c[2]})")

    data = {
        "train": hybrid_train,
        "val": hybrid_val,
        "ext_test": ext_test,
        "syn_test": syn_test,
        "syn_shift": syn_shift,
    }

    models = [m.strip().lower() for m in a.model.split(",") if m.strip()]
    summary_rows = []
    for m in models:
        rep = train_hybrid_model(
            model_name=m,
            cfg=cfg,
            data=data,
            syn_root=syn_dir,
            out=base_out / m,
            epochs=a.epochs,
            patience=a.patience,
            lr=a.lr,
            seed=a.seed,
        )
        summary_rows.append(
            {
                "model": m,
                "params": rep["summary"]["n_params"],
                "int8_kb": rep["tflite_size_kb"],
                "epochs": rep["train"]["epochs_run"],
                "ext_test_int8_acc": round(rep["tile"]["ext_test"]["int8"]["accuracy"] * 100, 2),
                "ext_test_exw_auc": round(rep["tile"]["ext_test"]["int8"]["exw_auc"], 4),
                "ext_int8_drop_pp": rep["ext_int8_acc_drop_pp"],
                "syn_test_int8_f1": round(rep["tile"]["syn_test"]["int8"]["macro_f1"] * 100, 2),
                "syn_shift_int8_f1": round(rep["tile"]["syn_shift"]["int8"]["macro_f1"] * 100, 2),
                "syn_farm_auc": round(rep["farm_int8"].get("test", {}).get("auc", float("nan")), 3),
                "latency_ms": rep["int8_latency_ms_per_tile"],
                "bit_exact": rep["golden_bit_exact"],
            }
        )

    with open(base_out / "hybrid_summary.json", "w") as f:
        json.dump(summary_rows, f, indent=2)

    print("\nHYBRID PRETRAINING SUMMARY:")
    for r in summary_rows:
        print(r)


if __name__ == "__main__":
    main()
