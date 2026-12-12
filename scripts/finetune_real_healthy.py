#!/usr/bin/env python
"""Fine-tune the hardened INT8 edge tile CNN with the real fully-healthy wide-view image.

`data/raw/sample2-helathy.png` is a fully-healthy Enset farm scene. The production
models currently flag many of its tiles as EXW-suspect (false positives), so we
continue-train the existing hardened model on:

  1. tiles cropped from the real healthy image (spatially split train/val with a
     gap between the regions so overlapping crops never leak across the split),
  2. a class-balanced replay sample from the synthetic dataset (so EXW / other
     discrimination is not forgotten).

The FP32 model is then re-quantized to full-integer INT8, the NumPy golden model
must be bit-exact against the TFLite reference kernels, and we report the
before/after behaviour on sample2, sample1 and held-out synthetic/external data.

Usage:
    python scripts/finetune_real_healthy.py
    python scripts/finetune_real_healthy.py --image data/raw/sample2-helathy.png \
        --base-model results/soil_landscape_models/small/model_seed42.keras \
        --out results/sample2_finetune/small --epochs 10 --lr 1e-4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

import exw  # noqa: F401 -- configures KERAS_HOME / MPLCONFIGDIR before TF import
from exw.config import add_cli, load_config
from exw.constants import EXW, HEALTHY, N_CLASSES, OTHER
from exw.data.guard import assert_not_real_test_path
from exw.data.tiling import extract_tiles
from exw.infer.predictors import GoldenPredictor, KerasPredictor, TflitePredictor, probs
from exw.pipeline import calibration_tiles, save_json, tile_eval
from exw.quantize import convert_int8, run_int8
from exw.train import class_weights

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ------------------------------------------------------------------ helpers
def resolve_image(path: Path) -> Path:
    if path.exists():
        return path
    candidates = sorted(
        p
        for p in path.parent.glob("sample2*")
        if p.is_file() and p.suffix.lower() in VALID_IMG_EXTS
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No sample2 image found at {path}")


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.uint8)


def image_tiles(img: np.ndarray, size: int, stride: int):
    return extract_tiles(img, size, stride)


def split_healthy_regions(
    img: np.ndarray, size: int, train_frac: float = 0.80, val_frac: float = 0.15
) -> tuple[dict, dict]:
    """Spatial train/val tiles from one wide image, separated by a pixel gap.

    Tiles are non-overlapping (stride == size) so neighbouring crops share no
    pixels; the gap between the regions is at least one full tile.
    """
    tiles, coords, _ = image_tiles(img, size, size)
    w = img.shape[1]
    train_end = int(train_frac * w)
    val_start = int((1.0 - val_frac) * w)

    tr_sel = coords[:, 0] + size <= train_end
    va_sel = coords[:, 0] >= val_start
    assert tr_sel.sum() > 0 and va_sel.sum() > 0, "degenerate region split"
    assert val_start - train_end >= size, "train/val regions must be separated by a gap"

    ids_tr = np.array([f"sample2_tr_{i}" for i in range(int(tr_sel.sum()))])
    ids_va = np.array([f"sample2_va_{i}" for i in range(int(va_sel.sum()))])
    tr = dict(
        X=tiles[tr_sel],
        y=np.full(int(tr_sel.sum()), HEALTHY, np.int64),
        image_id=ids_tr,
    )
    va = dict(
        X=tiles[va_sel],
        y=np.full(int(va_sel.sum()), HEALTHY, np.int64),
        image_id=ids_va,
    )
    return tr, va


def sample_synthetic(
    root: Path, split: str, per_class: dict[int, int], seed: int
) -> dict:
    d = root / "tiles"
    X = np.load(d / f"{split}_X.npy", mmap_mode="r")
    y = np.load(d / f"{split}_y.npy")
    ids = np.load(d / f"{split}_image_id.npy")
    rng = np.random.default_rng(seed)
    chosen = []
    for cls, n in per_class.items():
        if n <= 0:
            continue
        idx = np.where(y == cls)[0]
        if len(idx):
            chosen.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    sel = np.sort(np.concatenate(chosen)) if chosen else np.zeros((0,), np.int64)
    return dict(
        X=np.asarray(X[sel], np.uint8),
        y=y[sel].astype(np.int64),
        image_id=ids[sel],
    )


def sample_external_train(
    ext_dir: Path, tile_size: int, seed: int, n_exw: int, n_healthy: int
) -> dict:
    """Real Enset leaf tiles (train-only source files) used as EXW/healthy anchors."""
    try:
        from scripts.train_hybrid import extract_scale_matched_tiles, split_external_files
    except ImportError:
        from train_hybrid import extract_scale_matched_tiles, split_external_files

    splits = split_external_files(ext_dir, seed=seed)
    ext = extract_scale_matched_tiles(
        splits["train"], tile_size, is_train=True, crops_per_train_img=4, seed=seed
    )
    rng = np.random.default_rng(seed)
    chosen = []
    for cls, n in ((EXW, n_exw), (HEALTHY, n_healthy)):
        idx = np.where(ext["y"] == cls)[0]
        if len(idx) and n > 0:
            chosen.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    sel = np.sort(np.concatenate(chosen)) if chosen else np.zeros((0,), np.int64)
    return dict(
        X=ext["X"][sel],
        y=ext["y"][sel].astype(np.int64),
        image_id=ext["image_id"][sel],
    )


def repeat_dict(d: dict, times: int) -> dict:
    if times <= 1:
        return d
    return dict(
        X=np.concatenate([d["X"]] * times, axis=0),
        y=np.concatenate([d["y"]] * times, axis=0),
        image_id=np.concatenate([d["image_id"]] * times, axis=0),
    )


def merge_dicts(*dicts: dict) -> dict:
    return dict(
        X=np.concatenate([d["X"] for d in dicts], axis=0),
        y=np.concatenate([d["y"] for d in dicts], axis=0),
        image_id=np.concatenate([d["image_id"] for d in dicts], axis=0),
    )


def _augment(x, y, w):
    """Leaves/wide-view augmentation that preserves hue (yellowing is the symptom)."""
    import tensorflow as tf

    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    x = tf.image.rot90(x, k=k)
    x = x + tf.random.normal(tf.shape(x), 0.0, 0.02)
    x = tf.image.random_brightness(x, 0.07)
    x = tf.image.random_contrast(x, 0.88, 1.12)
    return tf.clip_by_value(x, -1.0, 0.9922), y, w


def make_ds(d: dict, weights: dict, batch: int, train: bool, seed: int):
    import tensorflow as tf

    from exw.models import preprocess

    sw = np.array([weights[int(c)] for c in d["y"]], np.float32)
    ds = tf.data.Dataset.from_tensor_slices(
        (preprocess(d["X"]), d["y"].astype(np.int32), sw)
    )
    if train:
        ds = ds.shuffle(len(d["y"]), seed=seed, reshuffle_each_iteration=True).map(
            _augment, num_parallel_calls=tf.data.AUTOTUNE
        )
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def make_heat(coords: np.ndarray, p_exw: np.ndarray, h: int, w: int, size: int) -> np.ndarray:
    heat = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), pv in zip(coords, p_exw):
        heat[y : y + size, x : x + size] += pv
        cnt[y : y + size, x : x + size] += 1
    return np.where(cnt > 0, heat / np.maximum(cnt, 1), 0)


def grid_stats(predictor, tiles: np.ndarray, coords: np.ndarray, grid_shape) -> dict:
    p = probs(predictor, tiles)
    pred = p.argmax(axis=1)
    grid_exw = p[:, EXW].reshape(grid_shape)
    flagged = grid_exw >= 0.5
    _, n_clusters = ndimage.label(flagged)
    return dict(
        n_tiles=int(len(pred)),
        n_exw=int((pred == EXW).sum()),
        n_other=int((pred == OTHER).sum()),
        n_healthy=int((pred == HEALTHY).sum()),
        risk=float(flagged.mean()),
        mean_exw=float(p[:, EXW].mean()),
        max_exw=float(p[:, EXW].max()),
        clusters=int(n_clusters),
        p=p,
        grid_exw=grid_exw,
    )


def stats_json(s: dict) -> dict:
    return {k: v for k, v in s.items() if k not in ("p", "grid_exw")}


# ------------------------------------------------------------------ training
def finetune(args, cfg: dict) -> dict:
    import tensorflow as tf

    image_path = resolve_image(Path(args.image))
    assert_not_real_test_path(image_path, role="fine-tune train/val image")
    tile_size = cfg["tiles"]["size"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    print(f"[1] Loading healthy wide-view image: {image_path}")
    img = load_rgb(image_path)
    real_tr, real_va = split_healthy_regions(
        img, tile_size, train_frac=args.train_frac, val_frac=args.val_frac
    )
    real_tr = repeat_dict(real_tr, args.sample2_repeat)
    print(
        f"    real healthy tiles -> train={len(real_tr['y'])} "
        f"(x{args.sample2_repeat}) val={len(real_va['y'])} | image {img.shape[1]}x{img.shape[0]}"
    )

    print(f"[2] Sampling class-balanced synthetic replay from {args.syn_dir}")
    assert_not_real_test_path(Path(args.syn_dir), role="fine-tune train/val synthetic dir")
    syn_tr = sample_synthetic(
        Path(args.syn_dir),
        "train",
        {EXW: args.syn_exw, OTHER: args.syn_other, HEALTHY: args.syn_healthy},
        seed=args.seed,
    )
    syn_va = sample_synthetic(
        Path(args.syn_dir),
        "val",
        {EXW: args.val_per_class, OTHER: args.val_per_class, HEALTHY: args.val_per_class},
        seed=args.seed + 1,
    )

    replay = [real_tr, syn_tr]
    va_parts = [real_va, syn_va]
    ext_dir = Path(args.ext_dir)
    assert_not_real_test_path(ext_dir, role="fine-tune train/val external dir")
    if not args.skip_external and (ext_dir / "Bacterial-Wilt").is_dir():
        print("[2b] Sampling real external leaf anchors (EXW + healthy)")
        try:
            from scripts.train_hybrid import extract_scale_matched_tiles, split_external_files
        except ImportError:
            from train_hybrid import extract_scale_matched_tiles, split_external_files

        ext_tr = sample_external_train(
            ext_dir, tile_size, args.seed, args.ext_train_exw, args.ext_train_healthy
        )
        ext_va = extract_scale_matched_tiles(
            split_external_files(ext_dir, seed=args.seed)["val"],
            tile_size,
            is_train=False,
            seed=args.seed,
        )
        replay.append(ext_tr)
        va_parts.append(ext_va)

    tr = merge_dicts(*replay)
    va = merge_dicts(*va_parts)
    for name, d in (("train", tr), ("val", va)):
        c = np.bincount(d["y"], minlength=N_CLASSES)
        print(
            f"    {name:5s}: {len(d['y']):5d} tiles "
            f"(EXW={c[EXW]}, OTHER={c[OTHER]}, HEALTHY={c[HEALTHY]})"
        )

    weights = class_weights(tr["y"])
    weights = {k: min(v, 3.5) for k, v in weights.items()}

    print(f"[3] Loading base model: {args.base_model}")
    base_path = Path(args.base_model)
    if not base_path.exists():
        fallback = Path("results/models_comparison/small/model_seed0.keras")
        print(f"    [warn] {base_path} missing, falling back to {fallback}")
        base_path = fallback
    model = tf.keras.models.load_model(base_path)

    if args.freeze_bn:
        frozen = 0
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
                frozen += 1
        print(f"    froze {frozen} BatchNormalization layers (protects base calibration)")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, args.patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(
        f"[4] Fine-tuning {model.name} for {args.epochs} epochs "
        f"(lr={args.lr}, batch={args.batch})"
    )
    t0 = time.time()
    val_weights = class_weights(va["y"]) if args.val_class_balanced else {i: 1.0 for i in range(N_CLASSES)}
    hist = model.fit(
        make_ds(tr, weights, args.batch, True, args.seed),
        validation_data=make_ds(va, val_weights, args.batch, False, args.seed),
        epochs=args.epochs,
        verbose=2,
        callbacks=callbacks,
    )
    train_sec = round(time.time() - t0, 1)
    keras_path = out / f"model_seed{args.seed}.keras"
    model.save(keras_path)
    print(f"    saved {keras_path} ({train_sec}s, {len(hist.history['loss'])} epochs)")

    info = dict(
        epochs_run=len(hist.history["loss"]),
        train_seconds=train_sec,
        class_weights=weights,
        train_loss=[float(v) for v in hist.history["loss"]],
        train_acc=[float(v) for v in hist.history.get("accuracy", [])],
        val_loss=[float(v) for v in hist.history["val_loss"]],
        val_acc=[float(v) for v in hist.history["val_accuracy"]],
    )

    # ---------------------------------------------------------- INT8
    print("[5] INT8 conversion (calibration on fine-tune TRAIN tiles only)")
    tflite_path = out / f"model_seed{args.seed}_int8.tflite"
    blob = convert_int8(model, calibration_tiles(cfg, tr, args.seed), tflite_path, model_name="small")
    int8_ref = TflitePredictor(blob, reference_kernels=True)
    int8_opt = TflitePredictor(blob, reference_kernels=False)
    tflite_kb = round(len(blob) / 1024.0, 1)
    print(f"    {tflite_path} ({tflite_kb} KB)")

    print("[6] Golden NumPy vs TFLite reference bit-exact check")
    sub_golden = np.concatenate([real_va["X"][:16], syn_va["X"][:16]], axis=0)
    gold = GoldenPredictor(blob).g.forward_tiles(sub_golden)
    exact = bool((gold == run_int8(int8_ref.it, sub_golden)).all())
    lsb = int(np.abs(run_int8(int8_opt.it, sub_golden).astype(int) - gold.astype(int)).max())
    assert exact, "Golden model is not bit-exact with the new INT8 model!"
    print(f"    bit-exact={exact} optimized-kernel max diff={lsb} LSB")

    # Latency
    sub_lat = real_va["X"][: min(50, len(real_va["X"]))]
    _ = int8_opt.logits(sub_lat[:4])
    tl0 = time.perf_counter()
    _ = int8_opt.logits(sub_lat)
    latency = round(((time.perf_counter() - tl0) / max(len(sub_lat), 1)) * 1000.0, 3)

    # ---------------------------------------------------------- evaluation
    print("[7] Evaluating before/after on the full deployment grid (stride 48)")
    stride = cfg["tiles"]["stride"]
    tiles_s2, coords_s2, grid_s2 = image_tiles(img, tile_size, stride)

    old_tflite = base_path.parent / base_path.name.replace(".keras", "_int8.tflite")
    before = None
    if old_tflite.exists():
        before = grid_stats(GoldenPredictor(old_tflite.read_bytes()), tiles_s2, coords_s2, grid_s2)
    after_int8 = grid_stats(int8_ref, tiles_s2, coords_s2, grid_s2)
    after_fp32 = grid_stats(KerasPredictor(model), tiles_s2, coords_s2, grid_s2)

    # Fine-tune held-out real region
    val_metrics = {
        "fp32": tile_eval({"fp32": KerasPredictor(model)}, real_va)["fp32"],
        "int8": tile_eval({"int8": int8_ref}, real_va)["int8"],
    }

    # Synthetic held-out test (class-balanced sample)
    print("[8] Evaluating on held-out synthetic test tiles")
    syn_test = sample_synthetic(
        Path(args.syn_dir),
        "test",
        {i: args.test_per_class for i in range(N_CLASSES)},
        seed=args.seed + 2,
    )
    syn_test_metrics = {
        "fp32": tile_eval({"fp32": KerasPredictor(model)}, syn_test)["fp32"],
        "int8": tile_eval({"int8": int8_ref}, syn_test)["int8"],
    }

    # External held-out real leaves (to confirm EXW vs healthy discrimination is kept)
    ext_metrics = None
    ext_dir = Path(args.ext_dir)
    assert_not_real_test_path(ext_dir, role="fine-tune external eval dir")
    if not args.skip_external and (ext_dir / "Bacterial-Wilt").is_dir():
        print("[9] Evaluating on held-out external real leaf test split")
        try:
            from scripts.train_hybrid import extract_scale_matched_tiles, split_external_files
        except ImportError:
            from train_hybrid import extract_scale_matched_tiles, split_external_files

        ext_splits = split_external_files(ext_dir, seed=args.seed)
        ext_test = extract_scale_matched_tiles(
            ext_splits["test"], tile_size, is_train=False, seed=args.seed
        )
        ext_metrics = {
            "fp32": tile_eval({"fp32": KerasPredictor(model)}, ext_test)["fp32"],
            "int8": tile_eval({"int8": int8_ref}, ext_test)["int8"],
        }

    # sample1 regression check (never used for training)
    s1_path = Path(args.sample1)
    assert_not_real_test_path(s1_path, role="fine-tune regression-check image")
    sample1 = None
    if s1_path.exists():
        print(f"[10] Regression check on {s1_path}")
        img1 = load_rgb(s1_path)
        tiles_s1, coords_s1, grid_s1 = image_tiles(img1, tile_size, stride)
        sample1 = {"image": str(s1_path), "n_tiles": int(len(tiles_s1))}
        if old_tflite.exists():
            sample1["before"] = stats_json(
                grid_stats(GoldenPredictor(old_tflite.read_bytes()), tiles_s1, coords_s1, grid_s1)
            )
        sample1["after"] = stats_json(grid_stats(int8_ref, tiles_s1, coords_s1, grid_s1))

    report = dict(
        image=str(image_path),
        base_model=str(base_path),
        out_model=str(keras_path),
        tflite=str(tflite_path),
        seed=args.seed,
        train=info,
        tflite_size_kb=tflite_kb,
        golden_bit_exact=exact,
        optimized_kernel_max_lsb_diff=lsb,
        int8_latency_ms_per_tile=latency,
        sample2_split=dict(
            train_tiles=int(len(real_tr["y"])),
            val_tiles=int(len(real_va["y"])),
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        ),
        sample2_grid=dict(
            n_tiles=int(len(tiles_s2)),
            grid=list(grid_s2),
            before=None if before is None else stats_json(before),
            after_int8=stats_json(after_int8),
            after_fp32=stats_json(after_fp32),
        ),
        sample2_val=val_metrics,
        synthetic_test=syn_test_metrics,
        external_leaf_test=ext_metrics,
        sample1=sample1,
    )
    save_json(report, out / "report.json")

    # ---------------------------------------------------------- figure
    if before is not None:
        fig = plt.figure(figsize=(18, 11), dpi=140)
        gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

        h, w = img.shape[:2]
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(img)
        ax0.set_title(f"Real healthy image (held-out appearance)\n{image_path.name}", fontsize=10.5, fontweight="bold")
        ax0.axis("off")

        for ax, res, tag, cmap_alpha in (
            (fig.add_subplot(gs[0, 1]), before, "BEFORE (base INT8)", 0.55),
            (fig.add_subplot(gs[0, 2]), after_int8, "AFTER (fine-tuned INT8)", 0.55),
        ):
            ax.imshow(img)
            heat = make_heat(coords_s2, res["p"][:, EXW], h, w, tile_size)
            im = ax.imshow(heat, cmap="jet", alpha=cmap_alpha, vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(EXW)")
            ax.set_title(
                f"{tag}\nEXW={res['n_exw']} | Other={res['n_other']} | Healthy={res['n_healthy']} "
                f"(Risk={res['risk']:.1%})",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.axis("off")

        ax3 = fig.add_subplot(gs[1, 0])
        labels = ["Before", "After INT8", "After FP32"]
        exw_c = [before["n_exw"], after_int8["n_exw"], after_fp32["n_exw"]]
        oth_c = [before["n_other"], after_int8["n_other"], after_fp32["n_other"]]
        hl_c = [before["n_healthy"], after_int8["n_healthy"], after_fp32["n_healthy"]]
        x = np.arange(len(labels))
        bw = 0.25
        ax3.bar(x - bw, exw_c, bw, label="EXW Suspect", color="#d62728")
        ax3.bar(x, oth_c, bw, label="Other Condition", color="#ff7f0e")
        ax3.bar(x + bw, hl_c, bw, label="Healthy", color="#2ca02c")
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, fontweight="bold")
        ax3.set_ylabel(f"Tiles (out of {len(tiles_s2)})")
        ax3.set_title("sample2 tile classifications", fontsize=10.5, fontweight="bold")
        ax3.grid(axis="y", linestyle="--", alpha=0.4)
        ax3.legend()

        ax4 = fig.add_subplot(gs[1, 1])
        ep = np.arange(1, len(info["train_acc"]) + 1)
        ax4.plot(ep, np.array(info["train_acc"]) * 100, label="Train Acc", linewidth=2)
        ax4.plot(ep, np.array(info["val_acc"]) * 100, label="Val Acc", linewidth=2)
        ax4.set_xlabel("Epoch")
        ax4.set_ylabel("Accuracy (%)")
        ax4.set_title(f"Fine-tune accuracy ({info['epochs_run']} epochs)", fontsize=10.5, fontweight="bold")
        ax4.grid(True, linestyle="--", alpha=0.4)
        ax4.legend()

        ax5 = fig.add_subplot(gs[1, 2])
        ax5.plot(ep, info["train_loss"], label="Train Loss", linewidth=2)
        ax5.plot(ep, info["val_loss"], label="Val Loss", linewidth=2)
        ax5.set_xlabel("Epoch")
        ax5.set_ylabel("Cross-Entropy Loss")
        ax5.set_title("Fine-tune loss convergence", fontsize=10.5, fontweight="bold")
        ax5.grid(True, linestyle="--", alpha=0.4)
        ax5.legend()

        fig.tight_layout()
        fig_path = out / "sample2_before_after.png"
        plt.savefig(fig_path, bbox_inches="tight")
        plt.close()
        print(f"    figure -> {fig_path}")

    print("\n" + "=" * 78)
    print("RESULT SUMMARY")
    print("=" * 78)
    if before is not None:
        print(
            f" sample2 EXW-flagged tiles: before={before['n_exw']}/{before['n_tiles']} "
            f"({before['risk']:.1%}) -> after={after_int8['n_exw']}/{after_int8['n_tiles']} "
            f"({after_int8['risk']:.1%})"
        )
        print(
            f" sample2 mean P(EXW):       before={before['mean_exw']:.3f} -> after={after_int8['mean_exw']:.3f}"
        )
    print(
        f" sample2 held-out region:   INT8 acc={val_metrics['int8']['accuracy'] * 100:.2f}%"
    )
    print(
        f" synthetic test:            INT8 macro-F1={syn_test_metrics['int8']['macro_f1'] * 100:.2f}% "
        f"EXW-AUC={syn_test_metrics['int8']['exw_auc']:.3f}"
    )
    if ext_metrics is not None:
        print(
            f" external real leaves:      INT8 acc={ext_metrics['int8']['accuracy'] * 100:.2f}% "
            f"EXW-AUC={ext_metrics['int8']['exw_auc']:.3f}"
        )
    if sample1 is not None and "before" in sample1:
        print(
            f" sample1 EXW-flagged tiles: before={sample1['before']['n_exw']} -> after={sample1['after']['n_exw']}"
        )
    print(
        f" INT8 model: {tflite_kb} KB | golden bit-exact={exact} | latency={latency} ms/tile"
    )
    print(f" report -> {out / 'report.json'}")
    return report


def main() -> None:
    ap = add_cli(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--image", default="data/raw/sample2-helathy.png")
    ap.add_argument("--sample1", default="data/raw/sample1.png")
    ap.add_argument(
        "--base-model", default="results/soil_landscape_models/small/model_seed42.keras"
    )
    ap.add_argument("--syn-dir", default="data/data_npy")
    ap.add_argument("--ext-dir", default="data/external")
    ap.add_argument("--out", default="results/sample2_finetune/small")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample2-repeat", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=0.80)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--syn-exw", type=int, default=500)
    ap.add_argument("--syn-other", type=int, default=500)
    ap.add_argument("--syn-healthy", type=int, default=300)
    ap.add_argument("--ext-train-exw", type=int, default=800)
    ap.add_argument("--ext-train-healthy", type=int, default=500)
    ap.add_argument("--val-per-class", type=int, default=200)
    ap.add_argument("--test-per-class", type=int, default=300)
    ap.add_argument("--freeze-bn", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--val-class-balanced", action=argparse.BooleanOptionalAction, default=True
    )
    ap.add_argument("--skip-external", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config, a.overrides)
    finetune(a, cfg)


if __name__ == "__main__":
    main()
