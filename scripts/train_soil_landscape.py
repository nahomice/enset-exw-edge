#!/usr/bin/env python
"""Background-Hardened Stage-1.5 Training: Enset Leaves + Real Soil + Procedural Sky/Hills/Dry-Grass.

Key improvements over scripts/train_hybrid.py:
  1. Adds the 1,378 real agricultural soil images (`data/external/landscapes/Soil types/*`)
     split strictly 70/15/15 by file within each soil category (class=HEALTHY/background).
  2. Generates realistic procedural landscape distractors (sky/clouds, hazy highland hills,
     dry grass over real soil, non-Enset weeds/foliage over real soil) to prevent false EXW
     alarms when cameras capture horizon, sky, or dry farm edges.
  3. Adds Enset-leaf-on-soil compositing in training so the CNN focuses on Enset leaf-blade
     symptoms rather than surrounding earth.
  4. Adds dedicated Distractor Stress Tests (`ext_soil_test`, `landscape_test`) reporting exact
     False Positive Rates alongside Real Leaf Accuracy / AUC and bit-exact GoldenModel parity.
  5. Gen-5 real-backdrop hardening: optional real outdoor horizon/pasture/forest photos
     (`--backdrop-dir`, split 70/15/15 by file -> HEALTHY) plus a fully held-out wide-view
     healthy Enset farm set (`--farm-wide-dir`, eval only, never trained on) to measure the
     far-hillside false-alarm rate that synthetic hills cannot capture.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import exw  # noqa: F401
from exw.config import add_cli, load_config
from exw.constants import EXW, HEALTHY, N_CLASSES, OTHER
from exw.data.guard import assert_not_real_test_path
from exw.models import get_model, list_models, model_summary_dict, preprocess

try:
    from scripts.train_hybrid import (
        _augment_hybrid,
        extract_scale_matched_tiles,
        merge_dicts,
        sample_synthetic_context,
        split_external_files,
    )
except ImportError:
    from train_hybrid import (
        _augment_hybrid,
        extract_scale_matched_tiles,
        merge_dicts,
        sample_synthetic_context,
        split_external_files,
    )

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def empty_tiles(tile_size: int) -> dict:
    return dict(
        X=np.zeros((0, tile_size, tile_size, 3), np.uint8),
        y=np.zeros((0,), np.int64),
        image_id=np.zeros((0,), dtype="<U1"),
    )


def list_image_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in VALID_IMG_EXTS
    )


def split_backdrop_files(
    backdrop_root: Path, seed: int = 42
) -> dict[str, list[tuple[Path, int]]]:
    """Split real landscape/horizon photos 70/15/15 by file, all labelled HEALTHY.

    Images are grouped by their immediate parent folder (Pasture, Hills, Forest, Sky, ...),
    so each category is stratified independently. Missing/empty root -> empty splits.
    """
    rng = np.random.default_rng(seed)
    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    if not backdrop_root.exists():
        return splits

    by_category: dict[Path, list[Path]] = {}
    for f in list_image_files(backdrop_root):
        by_category.setdefault(f.parent, []).append(f)

    for category in sorted(by_category, key=str):
        files = by_category[category]
        idx = np.arange(len(files))
        rng.shuffle(idx)
        n = len(files)
        n_val = max(1, round(n * 0.15))
        n_test = max(1, round(n * 0.15))
        n_train = max(0, n - n_val - n_test)
        for i in idx[:n_train]:
            splits["train"].append((files[i], HEALTHY))
        for i in idx[n_train : n_train + n_val]:
            splits["val"].append((files[i], HEALTHY))
        for i in idx[n_train + n_val :]:
            splits["test"].append((files[i], HEALTHY))

    return splits


def split_soil_files(soil_root: Path, seed: int = 42) -> dict[str, list[tuple[Path, int]]]:
    """Stratified 70/15/15 split by source file across all 8 soil categories."""
    rng = np.random.default_rng(seed)
    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    subdirs = sorted([d for d in soil_root.iterdir() if d.is_dir()])
    assert len(subdirs) > 0, f"No soil directories found in {soil_root}"

    for d in subdirs:
        files = sorted(
            [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in VALID_IMG_EXTS]
        )
        if not files:
            continue
        idx = np.arange(len(files))
        rng.shuffle(idx)
        n = len(files)
        n_val = max(1, round(n * 0.15))
        n_test = max(1, round(n * 0.15))
        n_train = n - n_val - n_test

        for i in idx[:n_train]:
            splits["train"].append((files[i], HEALTHY))
        for i in idx[n_train : n_train + n_val]:
            splits["val"].append((files[i], HEALTHY))
        for i in idx[n_train + n_val :]:
            splits["test"].append((files[i], HEALTHY))

    return splits


def extract_soil_tiles(
    items: list[tuple[Path, int]],
    tile_size: int = 96,
    is_train: bool = True,
    seed: int = 42,
    prefix: str = "soil",
) -> dict:
    """Extract multi-scale surface tiles from soil/backdrop images without stretching edges."""
    if not items:
        return empty_tiles(tile_size)
    rng = np.random.default_rng(seed)
    xs, ys, ids = [], [], []

    for path, label in items:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                # Full resized surface
                full = np.asarray(
                    im.resize((tile_size, tile_size), Image.Resampling.BILINEAR), np.uint8
                )
                xs.append(full)
                ys.append(label)
                ids.append(f"{prefix}_{path.parent.name}_{path.stem}")

                if is_train and min(w, h) >= 120:
                    # Center 65% crop avoids borders/pots often appearing at the outer frame
                    side = int(0.65 * min(w, h))
                    x0 = int(rng.integers(0, max(1, w - side + 1)))
                    y0 = int(rng.integers(0, max(1, h - side + 1)))
                    sub = im.crop((x0, y0, x0 + side, y0 + side)).resize(
                        (tile_size, tile_size), Image.Resampling.BILINEAR
                    )
                    xs.append(np.asarray(sub, np.uint8))
                    ys.append(label)
                    ids.append(f"{prefix}_{path.parent.name}_{path.stem}")
        except Exception:
            continue

    return dict(X=np.stack(xs), y=np.array(ys, np.int64), image_id=np.array(ids))


def make_landscape_distractors(
    soil_tiles: np.ndarray,
    n_sky: int,
    n_hills: int,
    n_dry_grass: int,
    n_green_weeds: int,
    tile_size: int = 96,
    seed: int = 42,
    tag: str = "train",
) -> dict:
    """Synthesize realistic non-Enset background distractors (sky, hazy hills, dry grass, weeds)."""
    rng = np.random.default_rng(seed)
    xs, ids = [], []

    # 1. Sky & Overcast Clouds
    for i in range(n_sky):
        img = np.zeros((tile_size, tile_size, 3), np.float32)
        if rng.random() < 0.55:
            # Blue sky gradient with soft white clouds
            top = np.array([105, 165, 235], np.float32) + rng.normal(0, 15, 3)
            bot = np.array([185, 215, 245], np.float32) + rng.normal(0, 12, 3)
        else:
            # Overcast bright gray-white Ethiopian highland sky
            v = rng.uniform(190, 242)
            top = np.array([v, v + 2, v + 5], np.float32)
            bot = np.array([v - 15, v - 12, v - 8], np.float32)
        t = np.linspace(0, 1, tile_size, dtype=np.float32)[:, None, None]
        img[:] = top * (1 - t) + bot * t
        # Soft low-freq clouds
        cloud = cv2.GaussianBlur(
            rng.normal(0, 22, (tile_size // 4, tile_size // 4)).astype(np.float32), (0, 0), 2.0
        )
        cloud = cv2.resize(cloud, (tile_size, tile_size))[..., None]
        img = np.clip(img + cloud, 0, 255).astype(np.uint8)
        xs.append(img)
        ids.append(f"land_{tag}_sky_{i}")

    # 2. Distant Mountains / Hazy Hills + Sky Horizon
    for i in range(n_hills):
        img = np.zeros((tile_size, tile_size, 3), np.float32)
        sky_v = rng.uniform(175, 235)
        img[:] = np.array([sky_v - 15, sky_v - 5, sky_v + 12], np.float32)
        horizon = int(rng.uniform(0.25, 0.65) * tile_size)
        ridge = horizon + (
            np.sin(np.linspace(0, rng.uniform(2, 6), tile_size)) * rng.uniform(4, 14)
        ).astype(int)
        # Atmospheric misty green-brown ridge color
        hill_col = (
            np.array([95, 118, 92], np.float32)
            if rng.random() < 0.6
            else np.array([125, 112, 90], np.float32)
        )
        hill_col += rng.normal(0, 12, 3)
        for col_x in range(tile_size):
            y_start = max(0, min(tile_size - 1, int(ridge[col_x])))
            img[y_start:, col_x] = hill_col
        # Distant forest speckle + slight atmospheric blur
        img += rng.normal(0, 7, img.shape)
        img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.7)
        xs.append(img)
        ids.append(f"land_{tag}_hills_{i}")

    # 3. Dry Yellow/Tan Grass & Straw over Real Soil (critical for sample1 bottom-right!)
    for i in range(n_dry_grass):
        base = soil_tiles[int(rng.integers(0, len(soil_tiles)))].copy()
        n_blades = int(rng.integers(25, 80))
        for _ in range(n_blades):
            x0, y0 = int(rng.integers(0, tile_size)), int(rng.integers(0, tile_size))
            ang = rng.uniform(-np.pi, np.pi)
            length = rng.uniform(10, 34)
            x1 = int(x0 + np.cos(ang) * length)
            y1 = int(y0 + np.sin(ang) * length)
            # Dry tan / straw / dead grass hue (thin lines, NO broad ribbed Enset leaf texture)
            col = (
                int(rng.uniform(155, 215)),
                int(rng.uniform(135, 190)),
                int(rng.uniform(65, 120)),
            )
            cv2.line(
                base,
                (x0, y0),
                (x1, y1),
                col,
                thickness=int(rng.integers(1, 3)),
                lineType=cv2.LINE_AA,
            )
        xs.append(base)
        ids.append(f"land_{tag}_drygrass_{i}")

    # 4. Wild Green Shrubs / Non-Enset Weeds over Real Soil
    for i in range(n_green_weeds):
        base = soil_tiles[int(rng.integers(0, len(soil_tiles)))].copy()
        n_dots = int(rng.integers(20, 60))
        for _ in range(n_dots):
            cx, cy = int(rng.integers(0, tile_size)), int(rng.integers(0, tile_size))
            r = int(rng.integers(2, 7))
            col = (
                int(rng.uniform(45, 95)),
                int(rng.uniform(95, 155)),
                int(rng.uniform(35, 80)),
            )
            cv2.circle(base, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)
        xs.append(base)
        ids.append(f"land_{tag}_weeds_{i}")

    return dict(
        X=np.stack(xs),
        y=np.full(len(xs), HEALTHY, dtype=np.int64),
        image_id=np.array(ids),
    )


def make_senescence_hard_negatives(
    leaf_data: dict,
    soil_tiles: np.ndarray,
    n_samples: int,
    seed: int = 42,
    tag: str = "tr",
) -> dict:
    """Synthesize HEALTHY Natural Senescence hard negatives per plant-pathology criteria:
    1. Sharp-edged dry papery brown/tan outer margins on healthy Enset leaves (NO diffuse inward yellow halo).
    2. Vertical dark-brown fibrous lower pseudostem sheaths paired with green leaf/soil edges.
    """
    rng = np.random.default_rng(seed)
    hl_idx = np.where(leaf_data["y"] == HEALTHY)[0]
    assert len(hl_idx) > 0, "Need healthy leaf tiles to synthesize senescence"
    tile_size = leaf_data["X"].shape[1]
    xs, ids = [], []

    for i in range(n_samples):
        base_leaf = leaf_data["X"][int(rng.choice(hl_idx))].astype(np.float32)

        if i % 2 == 0:
            # 1. Sharp papery brown outer leaf margin / tip senescence (Criterion 2)
            # Modulate by underlying green leaf luminance so veins/ribs stay textured
            lum = base_leaf.mean(axis=2, keepdims=True) / 145.0
            tan_tint = np.array(
                [rng.uniform(125, 168), rng.uniform(95, 132), rng.uniform(52, 85)], np.float32
            )
            dry_leaf = np.clip(tan_tint * lum, 0, 255)

            # Sharp irregular margin along one side or corner (Gaussian blur sigma=0.7 -> crisp boundary)
            mask = np.zeros((tile_size, tile_size), np.float32)
            side = int(rng.integers(0, 4))
            depth = rng.uniform(0.22, 0.48) * tile_size
            pts = np.linspace(0, tile_size - 1, tile_size)
            jagged = (
                depth + rng.normal(0, 2.5, tile_size) + np.sin(pts * rng.uniform(0.08, 0.2)) * 4.0
            )
            for idx_p in range(tile_size):
                d = int(np.clip(jagged[idx_p], 4, tile_size - 4))
                if side == 0:
                    mask[:d, idx_p] = 1.0
                elif side == 1:
                    mask[-d:, idx_p] = 1.0
                elif side == 2:
                    mask[idx_p, :d] = 1.0
                else:
                    mask[idx_p, -d:] = 1.0
            mask = cv2.GaussianBlur(mask, (3, 3), 0.7)[..., None]
            out = np.clip(dry_leaf * mask + base_leaf * (1.0 - mask), 0, 255).astype(np.uint8)
        else:
            # 2. Dark-brown fibrous lower pseudostem trunk sheaths against soil/green leaves
            soil = soil_tiles[int(rng.integers(0, len(soil_tiles)))].astype(np.float32)
            trunk = np.zeros((tile_size, tile_size, 3), np.float32)
            col_dark = np.array(
                [rng.uniform(58, 92), rng.uniform(42, 72), rng.uniform(28, 52)], np.float32
            )
            trunk[:] = col_dark
            # Vertical fibrous sheath striations
            n_stripes = int(rng.integers(14, 30))
            for _ in range(n_stripes):
                x = int(rng.integers(0, tile_size))
                shade = rng.uniform(-22, 28)
                cv2.line(
                    trunk,
                    (x, 0),
                    (int(np.clip(x + rng.integers(-6, 7), 0, tile_size - 1)), tile_size - 1),
                    tuple(float(c) for c in np.clip(col_dark + shade, 15, 165)),
                    thickness=int(rng.integers(1, 4)),
                )
            trunk = cv2.GaussianBlur(trunk, (3, 3), 0.6)
            # Mix: trunk occupying a vertical slab (~45-70% width) over healthy green leaf or soil
            bg = base_leaf if rng.random() < 0.55 else soil
            x_start = int(rng.uniform(0.05, 0.35) * tile_size)
            x_end = int(
                np.clip(x_start + rng.uniform(0.45, 0.72) * tile_size, x_start + 15, tile_size)
            )
            out_f = bg.copy()
            out_f[:, x_start:x_end] = trunk[:, x_start:x_end]
            out = np.clip(out_f + rng.normal(0, 4, out_f.shape), 0, 255).astype(np.uint8)

        xs.append(out)
        ids.append(f"sen_{tag}_{i}")

    return dict(
        X=np.stack(xs),
        y=np.full(len(xs), HEALTHY, dtype=np.int64),
        image_id=np.array(ids),
    )


def make_leaf_on_soil_composites(
    leaf_data: dict, soil_tiles: np.ndarray, n_composites: int, seed: int = 42
) -> dict:
    """Composite/mask portions of real EXW & Healthy leaves over real soil to force background invariance."""
    rng = np.random.default_rng(seed)
    xs, ys, ids = [], [], []
    n_leaf = len(leaf_data["X"])
    tile_size = leaf_data["X"].shape[1]

    for i in range(n_composites):
        li = int(rng.integers(0, n_leaf))
        leaf = leaf_data["X"][li].copy()
        soil = soil_tiles[int(rng.integers(0, len(soil_tiles)))].copy()
        lab = int(leaf_data["y"][li])

        # Diagonal or edge mask so 45-70% of tile is real Enset leaf and 30-55% is real soil
        mask = np.zeros((tile_size, tile_size), np.float32)
        cx = rng.uniform(0.25, 0.75) * tile_size
        cy = rng.uniform(0.25, 0.75) * tile_size
        r = rng.uniform(0.45, 0.68) * tile_size
        yy, xx = np.ogrid[:tile_size, :tile_size]
        in_leaf = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2
        mask[in_leaf] = 1.0
        mask = cv2.GaussianBlur(mask, (5, 5), 1.2)[..., None]

        comp = np.clip(leaf * mask + soil * (1.0 - mask), 0, 255).astype(np.uint8)
        xs.append(comp)
        ys.append(lab)
        ids.append(f"comp_{i}")

    return dict(X=np.stack(xs), y=np.array(ys, np.int64), image_id=np.array(ids))


def train_model(
    model_name: str,
    cfg: dict,
    data: dict,
    out: Path,
    epochs: int,
    patience: int,
    lr: float,
    seed: int,
) -> dict:
    import tensorflow as tf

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
    assert n_params < cfg["model"]["max_params"]

    tr, va = data["train"], data["val"]
    cw = class_weights(tr["y"])
    # Slightly cap extreme OTHER class weight so it doesn't destabilize EXW vs BG boundary
    cw = {k: min(v, 3.5) for k, v in cw.items()}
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

    print("\n================================================================")
    print(f" SOIL+LANDSCAPE+LEAF TRAINING: {model_name.upper()} ({n_params:,} params, {epochs} ep)")
    print("================================================================")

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

    fp32 = KerasPredictor(model)
    summary = model_summary_dict(model)
    report = dict(model_name=model_name, seed=seed, summary=summary, train=info, tile={})

    eval_splits = [
        "ext_leaf_test",
        "ext_soil_test",
        "landscape_test",
        "senescence_test",
        "syn_test",
        "syn_shift",
    ]
    eval_splits += [
        sp
        for sp in ("real_landscape_test", "real_farm_test")
        if sp in data and len(data[sp]["y"]) > 0
    ]
    for sp in eval_splits:
        report["tile"][sp] = tile_eval({"fp32": fp32}, data[sp])

    tflite_path = out / f"model_seed{seed}_int8.tflite"
    blob = convert_int8(model, calibration_tiles(cfg, tr, seed), tflite_path, model_name=model_name)
    int8_ref = TflitePredictor(blob, True)
    int8_opt = TflitePredictor(blob, False)
    tflite_kb = round(len(blob) / 1024.0, 1)

    sub_golden = np.concatenate(
        [
            data["ext_leaf_test"]["X"][:10],
            data["ext_soil_test"]["X"][:10],
            data["landscape_test"]["X"][:6],
            data["senescence_test"]["X"][:6],
        ],
        axis=0,
    )
    gold = GoldenPredictor(blob).g.forward_tiles(sub_golden)
    exact = bool((gold == run_int8(int8_ref.it, sub_golden)).all())
    lsb = int(np.abs(run_int8(int8_opt.it, sub_golden).astype(int) - gold.astype(int)).max())
    assert exact, f"Golden bit-exact failed on {model_name}!"

    for sp in eval_splits:
        report["tile"][sp].update(tile_eval({"int8": int8_ref}, data[sp]))

    # Compute exact False Positive Rates on pure distractor test sets (predicted as EXW)
    def distractor_fpr(split: str) -> float | None:
        if split not in report["tile"]:
            return None
        cm = np.array(report["tile"][split]["int8"]["confusion"])
        return float(cm[HEALTHY, EXW] / max(cm[HEALTHY].sum(), 1))

    soil_fpr_exw = distractor_fpr("ext_soil_test")
    land_fpr_exw = distractor_fpr("landscape_test")
    sen_fpr_exw = distractor_fpr("senescence_test")
    real_land_fpr_exw = distractor_fpr("real_landscape_test")
    real_farm_fpr_exw = distractor_fpr("real_farm_test")

    # Latency benchmark
    sub_lat = data["ext_leaf_test"]["X"][:50]
    _ = int8_opt.logits(sub_lat[:4])
    tl0 = time.perf_counter()
    _ = int8_opt.logits(sub_lat)
    lat_ms = round(((time.perf_counter() - tl0) / len(sub_lat)) * 1000.0, 3)

    report.update(
        tflite_size_kb=tflite_kb,
        golden_bit_exact=exact,
        optimized_kernel_max_lsb_diff=lsb,
        int8_latency_ms_per_tile=lat_ms,
        soil_exw_false_positive_rate=round(soil_fpr_exw * 100, 2),
        landscape_exw_false_positive_rate=round(land_fpr_exw * 100, 2),
        senescence_exw_false_positive_rate=round(sen_fpr_exw * 100, 2),
        real_landscape_exw_false_positive_rate=(
            None if real_land_fpr_exw is None else round(real_land_fpr_exw * 100, 2)
        ),
        real_farm_exw_false_positive_rate=(
            None if real_farm_fpr_exw is None else round(real_farm_fpr_exw * 100, 2)
        ),
    )
    save_json(report, out / "report.json")

    leaf_acc = report["tile"]["ext_leaf_test"]["int8"]["accuracy"] * 100
    leaf_auc = report["tile"]["ext_leaf_test"]["int8"]["exw_auc"]
    syn_f1 = report["tile"]["syn_test"]["int8"]["macro_f1"] * 100
    real_fp = ""
    if real_land_fpr_exw is not None:
        real_fp += f" | RealLandFP={real_land_fpr_exw * 100:.2f}%"
    if real_farm_fpr_exw is not None:
        real_fp += f" | FarmFP={real_farm_fpr_exw * 100:.2f}%"
    print(
        f"  [{model_name}] {train_sec}s ({info['epochs_run']} ep) | "
        f"LeafAcc={leaf_acc:.2f}% LeafAUC={leaf_auc:.3f} | "
        f"SoilFP={soil_fpr_exw * 100:.2f}% | LandFP={land_fpr_exw * 100:.2f}% | "
        f"SenFP={sen_fpr_exw * 100:.2f}%{real_fp} | SynF1={syn_f1:.2f}% | "
        f"Golden={'PASS' if exact else 'FAIL'}"
    )
    return report


def main() -> None:
    ap = add_cli(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--ext-dir", default="data/external")
    ap.add_argument("--soil-dir", default="data/external/landscapes/Soil types")
    ap.add_argument(
        "--backdrop-dir", default="data/external/landscapes/Real backdrops"
    )
    ap.add_argument(
        "--farm-wide-dir", default="data/external/landscapes/Wide farm test"
    )
    ap.add_argument("--syn-dir", default="data/data_npy")
    ap.add_argument("--out", default="results/soil_landscape_models")
    ap.add_argument("--model", default="k5,small")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = load_config(a.config, a.overrides)
    tile_size = cfg["tiles"]["size"]
    ext_dir, soil_dir, backdrop_dir, farm_wide_dir, syn_dir, base_out = (
        Path(a.ext_dir),
        Path(a.soil_dir),
        Path(a.backdrop_dir),
        Path(a.farm_wide_dir),
        Path(a.syn_dir),
        Path(a.out),
    )
    assert_not_real_test_path(ext_dir, role="soil-landscape training external dir")
    assert_not_real_test_path(soil_dir, role="soil-landscape training soil dir")
    assert_not_real_test_path(backdrop_dir, role="soil-landscape training backdrop dir")
    assert_not_real_test_path(farm_wide_dir, role="soil-landscape eval-only wide-farm dir")
    assert_not_real_test_path(syn_dir, role="soil-landscape training synthetic dir")
    base_out.mkdir(parents=True, exist_ok=True)

    print("[1] Splitting external Enset leaves, soil & real backdrop datasets (zero leakage)...")
    leaf_splits = split_external_files(ext_dir, seed=a.seed)
    soil_splits = split_soil_files(soil_dir, seed=a.seed)
    backdrop_splits = split_backdrop_files(backdrop_dir, seed=a.seed)
    farm_files = [(p, HEALTHY) for p in list_image_files(farm_wide_dir)]

    # Leakage assertions
    for name, splits in (("soil", soil_splits), ("backdrop", backdrop_splits)):
        assert not ({p for p, _ in splits["train"]} & {p for p, _ in splits["test"]}), name
        assert not ({p for p, _ in splits["val"]} & {p for p, _ in splits["test"]}), name

    print(
        f"    Leaves   -> train={len(leaf_splits['train'])}, val={len(leaf_splits['val'])}, test={len(leaf_splits['test'])}"
    )
    print(
        f"    Soil     -> train={len(soil_splits['train'])}, val={len(soil_splits['val'])}, test={len(soil_splits['test'])}"
    )
    print(
        f"    Backdrop -> train={len(backdrop_splits['train'])}, val={len(backdrop_splits['val'])}, test={len(backdrop_splits['test'])}"
    )
    print(f"    FarmWide -> held-out test={len(farm_files)} (never trained on)")
    if not backdrop_splits["train"]:
        print(
            f"    [warn] No real backdrop images under {backdrop_dir}; "
            "Gen-5 will fall back to procedural landscape distractors."
        )

    print("[2] Extracting tiles & synthesizing sky / mountain / dry-grass / composite tiles...")
    leaf_tr = extract_scale_matched_tiles(
        leaf_splits["train"], tile_size, is_train=True, crops_per_train_img=4, seed=a.seed
    )
    leaf_va = extract_scale_matched_tiles(
        leaf_splits["val"], tile_size, is_train=False, seed=a.seed
    )
    leaf_te = extract_scale_matched_tiles(
        leaf_splits["test"], tile_size, is_train=False, seed=a.seed
    )

    soil_tr = extract_soil_tiles(soil_splits["train"], tile_size, is_train=True, seed=a.seed)
    soil_va = extract_soil_tiles(soil_splits["val"], tile_size, is_train=False, seed=a.seed)
    soil_te = extract_soil_tiles(soil_splits["test"], tile_size, is_train=False, seed=a.seed)

    backdrop_tr = extract_soil_tiles(
        backdrop_splits["train"], tile_size, is_train=True, seed=a.seed, prefix="backdrop"
    )
    backdrop_va = extract_soil_tiles(
        backdrop_splits["val"], tile_size, is_train=False, seed=a.seed, prefix="backdrop"
    )
    backdrop_te = extract_soil_tiles(
        backdrop_splits["test"], tile_size, is_train=False, seed=a.seed, prefix="backdrop"
    )
    farm_te = extract_soil_tiles(
        farm_files, tile_size, is_train=False, seed=a.seed, prefix="farmwide"
    )

    # Procedural landscapes seeded deterministically per split (val/test use held-out RNG seeds)
    land_tr = make_landscape_distractors(
        soil_tr["X"], 400, 400, 500, 300, tile_size, a.seed + 1, "tr"
    )
    land_va = make_landscape_distractors(soil_va["X"], 80, 80, 100, 60, tile_size, a.seed + 2, "va")
    land_te = make_landscape_distractors(
        soil_te["X"], 100, 100, 120, 80, tile_size, a.seed + 3, "te"
    )

    # Natural Senescence Hard Negatives (sharp dry margins & dark-brown lower stems -> HEALTHY)
    sen_tr = make_senescence_hard_negatives(leaf_tr, soil_tr["X"], 900, a.seed + 21, "tr")
    sen_va = make_senescence_hard_negatives(leaf_va, soil_va["X"], 160, a.seed + 22, "va")
    sen_te = make_senescence_hard_negatives(leaf_te, soil_te["X"], 200, a.seed + 23, "te")

    # Leaves composited over real soil so EXW triggers on leaf symptoms, NOT dirt borders
    comp_tr = make_leaf_on_soil_composites(
        leaf_tr, soil_tr["X"], n_composites=800, seed=a.seed + 10
    )

    # Synthetic context anchor
    syn_tr = sample_synthetic_context(
        syn_dir, "train", {EXW: 350, OTHER: 800, HEALTHY: 400}, seed=a.seed
    )
    syn_va = sample_synthetic_context(
        syn_dir, "val", {EXW: 150, OTHER: 300, HEALTHY: 150}, seed=a.seed
    )
    syn_te = sample_synthetic_context(
        syn_dir, "test", {EXW: 500, OTHER: 500, HEALTHY: 500}, seed=a.seed
    )
    syn_sh = sample_synthetic_context(
        syn_dir, "test_shift", {EXW: 500, OTHER: 500, HEALTHY: 500}, seed=a.seed
    )

    tr_all = merge_dicts(
        merge_dicts(
            merge_dicts(leaf_tr, soil_tr),
            merge_dicts(land_tr, merge_dicts(sen_tr, comp_tr)),
        ),
        merge_dicts(syn_tr, backdrop_tr),
    )
    va_all = merge_dicts(
        merge_dicts(
            merge_dicts(leaf_va, soil_va),
            merge_dicts(land_va, merge_dicts(sen_va, syn_va)),
        ),
        backdrop_va,
    )

    for name, d in [
        ("train_all", tr_all),
        ("val_all", va_all),
        ("ext_leaf_test", leaf_te),
        ("ext_soil_test", soil_te),
        ("landscape_test", land_te),
        ("senescence_test", sen_te),
        ("real_landscape_test", backdrop_te),
        ("real_farm_test", farm_te),
    ]:
        c = np.bincount(d["y"], minlength=N_CLASSES)
        print(
            f"    {name:15s}: {len(d['y']):5d} tiles (EXW={c[0]}, OTHER={c[1]}, HEALTHY/BG={c[2]})"
        )

    data = {
        "train": tr_all,
        "val": va_all,
        "ext_leaf_test": leaf_te,
        "ext_soil_test": soil_te,
        "landscape_test": land_te,
        "senescence_test": sen_te,
        "real_landscape_test": backdrop_te,
        "real_farm_test": farm_te,
        "syn_test": syn_te,
        "syn_shift": syn_sh,
    }

    models = [m.strip().lower() for m in a.model.split(",") if m.strip()]
    rows = []
    for m in models:
        rep = train_model(m, cfg, data, base_out / m, a.epochs, a.patience, a.lr, a.seed)
        rows.append(
            {
                "model": m,
                "params": rep["summary"]["n_params"],
                "int8_kb": rep["tflite_size_kb"],
                "epochs": rep["train"]["epochs_run"],
                "leaf_acc_int8": round(rep["tile"]["ext_leaf_test"]["int8"]["accuracy"] * 100, 2),
                "leaf_auc": round(rep["tile"]["ext_leaf_test"]["int8"]["exw_auc"], 4),
                "soil_exw_fpr_pct": rep["soil_exw_false_positive_rate"],
                "landscape_exw_fpr_pct": rep["landscape_exw_false_positive_rate"],
                "senescence_exw_fpr_pct": rep["senescence_exw_false_positive_rate"],
                "real_landscape_exw_fpr_pct": rep["real_landscape_exw_false_positive_rate"],
                "real_farm_exw_fpr_pct": rep["real_farm_exw_false_positive_rate"],
                "syn_test_f1": round(rep["tile"]["syn_test"]["int8"]["macro_f1"] * 100, 2),
                "latency_ms": rep["int8_latency_ms_per_tile"],
                "bit_exact": rep["golden_bit_exact"],
            }
        )

    with open(base_out / "summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\nSUMMARY:")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
