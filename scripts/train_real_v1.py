#!/usr/bin/env python
"""Successor to real_v1: train real_v2 only from an audited, independent development cohort."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from exw.config import load_config
from exw.constants import HEALTHY
from exw.data.development import BATCH
from exw.data.fseries import RAW, digest, read_rows, require, safe
from exw.data.guard import assert_not_real_test_path
from exw.data.tiling import extract_tiles
from exw.eval.fseries import evaluate
from exw.infer.predictors import TflitePredictor
from exw.infer.predictors import probs as infer_probs
from exw.pipeline import calibration_tiles
from exw.quantize import convert_int8

if __package__:
    from . import bakeoff as cb
    from . import f_series as fs
    from .prepare_real_batch import audit as audit_batch
else:
    import bakeoff as cb
    import f_series as fs
    from prepare_real_batch import audit as audit_batch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/real_v2"


def _tile_wide_view(path: Path, expected_sha256: str, long_side: int) -> np.ndarray:
    assert_not_real_test_path(path, role="train")
    require(digest(path) == expected_sha256, f"SHA-256 mismatch for {path}")
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        scale = long_side / max(rgb.size)
        size = tuple(round(n * scale) for n in rgb.size)
        require(min(size) >= 96, f"Frame too narrow after resize: {path} -> {size}")
        arr = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR))
    return extract_tiles(arr, 96, 48)[0]


def _load_real_batch(plan: dict) -> tuple[dict, list[dict], dict]:
    rows, audit = audit_batch()
    require(rows == read_rows(BATCH / 'manifest.csv'), 'Stale manifest: rerun prepare_real_batch.py')
    require({'train', 'val'} <= set(audit['split_counts']),
            'No independent confirmed cohort. Review data/real_batch_v2/review.csv before training.')
    train_x, train_ids, train_groups = [], [], []
    val_items = []

    for r in rows:
        if r['split'] == 'quarantine':
            continue
        sha = str(r["sha256"])
        img_path = RAW / r['filename']
        lbl = str(r["farm_label"])
        assert_not_real_test_path(img_path, role=str(r["split"]))

        if r["split"] == "train" and lbl == "healthy":
            tiles = _tile_wide_view(img_path, sha, plan["long_side"])
            train_x.append(tiles)
            train_ids.append(sha)
            train_groups.append(str(r["split_group"]))
        elif r["split"] == "val":
            tiles = _tile_wide_view(img_path, sha, plan["long_side"])
            val_items.append(
                dict(
                    image_id=sha,
                    filename=str(r["filename"]),
                    farm_label=lbl,
                    split_group=str(r["split_group"]),
                    X=tiles,
                    n_tiles=len(tiles),
                )
            )

    require(not set(train_ids).intersection(v['image_id'] for v in val_items), 'Hash overlap')
    require(not set(train_groups).intersection(v['split_group'] for v in val_items), 'Group overlap')

    train_pack = dict(
        X=np.concatenate(train_x) if train_x else np.zeros((0, 96, 96, 3), np.uint8),
        y=np.full(sum(len(x) for x in train_x), HEALTHY, dtype=np.int32),
        origins=np.array(["real_batch_v2"] * sum(len(x) for x in train_x)),
        ids=train_ids,
        groups=train_groups,
    )
    audit.update(
        manifest_sha256=digest(BATCH / 'manifest.csv'),
        added_train_healthy_images=len(train_ids),
        added_train_healthy_tiles=int(len(train_pack["y"])),
        held_out_val_images=len(val_items),
    )
    return train_pack, val_items, audit


def _eval_real_val(blob: bytes, val_items: list[dict], tile_cut: float, farm_cut: float) -> dict:
    pred_fn = TflitePredictor(blob, reference_kernels=True)
    by_label = {'healthy': [], 'other_condition': [], 'exw_suspect': []}
    for item in val_items:
        p_exw = infer_probs(pred_fn, item["X"])[:, 0]  # EXW-suspect probability
        risk = float(np.mean(p_exw.astype(float) >= tile_cut))
        alert = bool(risk > 0.0 if farm_cut == 0.0 else risk >= farm_cut)
        by_label[item["farm_label"]].append(
            dict(image_id=item["image_id"], filename=item["filename"],
                 n_tiles=item["n_tiles"], risk=risk, alert=alert)
        )
    summary = {}
    for lbl, rows in by_label.items():
        alerts = sum(1 for r in rows if r["alert"])
        summary[lbl] = dict(
            n_images=len(rows),
            alerts=alerts,
            alert_rate=alerts / len(rows) if rows else None,
            mean_risk=float(np.mean([r["risk"] for r in rows])) if rows else None,
            max_risk=float(np.max([r["risk"] for r in rows])) if rows else None,
            images=rows,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument('--audit-only', action='store_true')
    args = ap.parse_args()

    plan = load_config(fs.PLAN)
    control = load_config(plan["control"])
    cfg = load_config(control["base"])
    try:
        real_train, real_val, audit = _load_real_batch(plan)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print('DEVELOPMENT AUDIT:', json.dumps(audit, indent=2), flush=True)
    if args.audit_only:
        return
    state, _rows, data = fs.load_frozen()

    safe(OUT_DIR).mkdir(parents=True, exist_ok=False)
    use = fs.TRAIN
    # Discard inherited GroupA AI labels; retain synthetic, leaf, soil and training-parent proxies.
    neg = data['negatives']
    mask = neg['origin'] != 'groupA'
    keep = np.repeat(mask, neg['lengths'])
    data['negatives'] = {k: v[keep if k == 'X' else mask] for k, v in neg.items()}

    runs = []
    for seed in args.seeds:
        t0 = perf_counter()
        out = OUT_DIR / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)

        y_f = np.concatenate([np.repeat(data[k]["y"], data[k]["lengths"]) for k in use])
        o_f = np.concatenate([np.repeat(data[k]["origin"], data[k]["lengths"]) for k in use])
        x_all = np.concatenate([data[k]["X"] for k in use] + [real_train["X"]])
        y_all = np.concatenate([y_f, real_train["y"]])
        o_all = np.concatenate([o_f, real_train["origins"]])

        train = dict(X=x_all, y=y_all)
        model, train_info = cb.fit(dict(train=train, val=data['val']), cfg, control['defaults'], seed, out)
        calib = calibration_tiles(cfg, train, seed)
        blob = convert_int8(model, calib, out / 'model.tflite', model_name='base')

        report: dict = dict(
            id=f"real_v2_s{seed}",
            seed=seed,
            archive=None,
            started=datetime.now(timezone.utc).isoformat(),
            base_revision=state["revision"],
            recipe=control["defaults"],
            audit=audit,
            real_train_images=len(real_train["ids"]),
            real_train_tiles=int(len(real_train["y"])),
            training_tiles=int(len(y_all)),
            train=train_info,
            keras_sha256=digest(out / "model.keras"),
            int8_sha256=digest(out / "model.tflite"),
        )
        evaluate(cb, plan, model, blob, y_all, o_all, data, fs.VALID, report, out)

        cut1 = report["cuts"]["int8"]["1"]
        report["real_batch_v2_val"] = _eval_real_val(blob, real_val, cut1["tile"], cut1["farm"])
        report["seconds"] = perf_counter() - t0
        cb.write_json(out / "report.json", report)

        val_m = report["domains"]["val"]["int8"]["metrics"]
        val_sh = report["domains"]["val_shift"]["int8"]["metrics"]
        ens_m = report["domains"]["enset"]["int8"]["metrics"]
        ban_m = report["domains"]["banana"]["int8"]["metrics"]
        grp_m = report["domains"]["groupA"]["int8"]["metrics"]
        soil_m = report["domains"]["soil"]["int8"]["metrics"]
        rb_h = report["real_batch_v2_val"]["healthy"]
        rb_o = report["real_batch_v2_val"]["other_condition"]
        row = dict(
            seed=seed,
            sha256=report["int8_sha256"],
            val_macro_f1=val_m["macro_f1"]["point"],
            val_auc=val_m["auc"]["point"],
            val_recall1=val_m["recall1"]["point"],
            val_shift_macro_f1=val_sh["macro_f1"]["point"],
            enset_auc=ens_m["auc"]["point"],
            enset_macro_f1=ens_m["macro_f1"]["point"],
            banana_auc=ban_m["auc"]["point"],
            soil_fpr1=soil_m["fpr1"]["point"],
            groupA_alert1=grp_m["alert rate on presumed-healthy images (ai_draft, banana?) 1"]["point"],
            real_val_healthy_alert1=rb_h["alert_rate"],
            real_val_other_alert1=rb_o["alert_rate"],
            parity=report["parity"],
            seconds=round(report["seconds"], 1),
        )
        runs.append(row)
        print("DONE", json.dumps(row), flush=True)
        del model

    (OUT_DIR / "summary.json").write_text(json.dumps(dict(audit=audit, runs=runs), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
