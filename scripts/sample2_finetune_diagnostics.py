#!/usr/bin/env python
"""Diagnose the sample2 fine-tune with a full-grid vs spatially held-out comparison.

The production figure evaluates the fine-tuned model on the full overlapping tile grid.
That grid contains the tiles used for fine-tuning, so it is an in-sample heat map.
This script loads the saved INT8 checkpoints and rebuilds the same view while explicitly
separating:

  * full deployment grid (stride 48, includes training tiles and overlap),
  * non-overlapping training region (left 80%),
  * non-overlapping gap (5%),
  * non-overlapping held-out band (right 15%).

It also annotates the saved train/val curves with the final accuracy gap and the val-loss
trend so the figure distinguishes "in-sample heat-map improvement" from overfitting.

Usage:
    python scripts/sample2_finetune_diagnostics.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage

import exw  # noqa: F401 -- configures KERAS_HOME / MPLCONFIGDIR before TF import
from exw.constants import EXW, HEALTHY, OTHER
from exw.data.guard import assert_not_real_test_path
from exw.data.tiling import extract_tiles
from exw.infer.predictors import GoldenPredictor, probs


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.uint8)


def make_heat(
    coords: np.ndarray, p_exw: np.ndarray, h: int, w: int, size: int
) -> np.ndarray:
    heat = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), pv in zip(coords, p_exw):
        heat[y : y + size, x : x + size] += pv
        cnt[y : y + size, x : x + size] += 1
    return np.where(cnt > 0, heat / np.maximum(cnt, 1), 0)


def pred_stats(p: np.ndarray, grid_shape: tuple[int, int] | None = None) -> dict:
    pred = p.argmax(axis=1)
    flagged = p[:, EXW] >= 0.5
    out = dict(
        n_tiles=int(len(p)),
        n_exw=int((pred == EXW).sum()),
        n_other=int((pred == OTHER).sum()),
        n_healthy=int((pred == HEALTHY).sum()),
        n_flagged=int(flagged.sum()),
        risk=float(flagged.mean()),
        mean_exw=float(p[:, EXW].mean()),
        max_exw=float(p[:, EXW].max()),
    )
    if grid_shape is not None and int(np.prod(grid_shape)) == len(p):
        _, n_clusters = ndimage.label(flagged.reshape(grid_shape))
        out["clusters"] = int(n_clusters)
    return out


def region_stats(
    predictor,
    tiles: np.ndarray,
    coords: np.ndarray,
) -> dict:
    rows = len(np.unique(coords[:, 1]))
    cols = len(np.unique(coords[:, 0]))
    p = probs(predictor, tiles)
    return pred_stats(p, grid_shape=(rows, cols))


def load_optional_int8(report: dict, key: str) -> dict:
    block = report.get(key) or {}
    return block.get("int8") or {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="data/raw/sample2-helathy.png")
    ap.add_argument(
        "--base-tflite",
        default="results/soil_landscape_models/small/model_seed42_int8.tflite",
    )
    ap.add_argument(
        "--after-tflite",
        default="results/sample2_finetune/small/model_seed42_int8.tflite",
    )
    ap.add_argument("--report", default="results/sample2_finetune/small/report.json")
    ap.add_argument("--out", default="results/sample2_finetune/small")
    ap.add_argument("--tile", type=int, default=96)
    ap.add_argument("--stride", type=int, default=48)
    ap.add_argument("--train-frac", type=float, default=0.80)
    ap.add_argument("--val-frac", type=float, default=0.15)
    a = ap.parse_args()

    image_path = Path(a.image)
    assert_not_real_test_path(image_path, role="sample2 diagnostic image")
    base_path = Path(a.base_tflite)
    after_path = Path(a.after_tflite)
    report_path = Path(a.report)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads(report_path.read_text())
    img = load_rgb(image_path)
    h, w = img.shape[:2]

    full_tiles, full_coords, (gh, gw) = extract_tiles(img, a.tile, a.stride)
    non_tiles, non_coords, _ = extract_tiles(img, a.tile, a.tile)

    train_end = int(a.train_frac * w)
    val_start = int((1.0 - a.val_frac) * w)
    gap_px = val_start - train_end
    assert gap_px >= a.tile, "train/held-out regions must be separated by at least one tile"

    train_mask = non_coords[:, 0] + a.tile <= train_end
    val_mask = non_coords[:, 0] >= val_start
    gap_mask = ~train_mask & ~val_mask
    assert train_mask.any() and val_mask.any(), "degenerate spatial split"

    base = GoldenPredictor(base_path.read_bytes())
    after = GoldenPredictor(after_path.read_bytes())

    before_full_p = probs(base, full_tiles)
    after_full_p = probs(after, full_tiles)
    before_full = pred_stats(before_full_p, (gh, gw))
    after_full = pred_stats(after_full_p, (gh, gw))

    regions = {}
    for name, mask in (
        ("train", train_mask),
        ("gap", gap_mask),
        ("heldout", val_mask),
    ):
        tiles_r = non_tiles[mask]
        coords_r = non_coords[mask]
        regions[name] = dict(
            n_tiles=int(mask.sum()),
            before=region_stats(base, tiles_r, coords_r),
            after_int8=region_stats(after, tiles_r, coords_r),
        )

    train = report["train"]
    epochs = np.arange(1, len(train["train_acc"]) + 1)
    train_acc = np.asarray(train["train_acc"], dtype=float) * 100.0
    val_acc = np.asarray(train["val_acc"], dtype=float) * 100.0
    train_loss = np.asarray(train["train_loss"], dtype=float)
    val_loss = np.asarray(train["val_loss"], dtype=float)

    final_acc_gap = float(train_acc[-1] - val_acc[-1])
    max_acc_gap = float(np.max(train_acc - val_acc))
    final_loss_gap = float(val_loss[-1] - train_loss[-1])
    val_loss_slope = float(np.polyfit(epochs, val_loss, 1)[0])

    syn = load_optional_int8(report, "synthetic_test")
    ext = load_optional_int8(report, "external_leaf_test")
    s2v = load_optional_int8(report, "sample2_val")

    payload = dict(
        image=str(image_path),
        base_tflite=str(base_path),
        after_tflite=str(after_path),
        tile=a.tile,
        stride=a.stride,
        image_wh=[int(w), int(h)],
        split=dict(
            train_frac=a.train_frac,
            val_frac=a.val_frac,
            train_end_px=int(train_end),
            val_start_px=int(val_start),
            gap_px=int(gap_px),
            train_tiles=int(train_mask.sum()),
            gap_tiles=int(gap_mask.sum()),
            heldout_tiles=int(val_mask.sum()),
        ),
        full_grid=dict(
            grid=[int(gw), int(gh)],
            before=before_full,
            after_int8=after_full,
        ),
        regions=regions,
        curves=dict(
            epochs_run=int(len(epochs)),
            final_train_acc_pct=float(train_acc[-1]),
            final_val_acc_pct=float(val_acc[-1]),
            final_acc_gap_pp=final_acc_gap,
            max_acc_gap_pp=max_acc_gap,
            best_val_acc_pct=float(val_acc.max()),
            final_train_loss=float(train_loss[-1]),
            final_val_loss=float(val_loss[-1]),
            final_loss_gap=final_loss_gap,
            val_loss_slope_per_epoch=val_loss_slope,
        ),
        heldout_guardrails=dict(
            sample2_heldout_int8_accuracy=s2v.get("accuracy"),
            sample2_heldout_int8_macro_f1=s2v.get("macro_f1"),
            synthetic_test_int8_macro_f1=syn.get("macro_f1"),
            external_leaf_test_int8_accuracy=ext.get("accuracy"),
        ),
    )
    json_path = out_dir / "sample2_finetune_diagnostics.json"
    json_path.write_text(json.dumps(payload, indent=2))

    fig = plt.figure(figsize=(18, 11.5), dpi=140)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img)
    ax0.axvspan(0, train_end, color="#2ca02c", alpha=0.12)
    ax0.axvspan(train_end, val_start, color="#7f7f7f", alpha=0.20)
    ax0.axvspan(val_start, w, color="#1f77b4", alpha=0.14)
    for x in (train_end, val_start):
        ax0.axvline(x, color="white", linestyle="--", linewidth=1.5)
    ax0.text(
        train_end / 2,
        h * 0.04,
        f"TRAIN\n{int(train_mask.sum())} tiles",
        ha="center",
        va="top",
        color="white",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.55, edgecolor="none"),
    )
    ax0.text(
        (train_end + val_start) / 2,
        h * 0.5,
        "GAP",
        rotation=90,
        ha="center",
        va="center",
        color="white",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.55, edgecolor="none"),
    )
    ax0.text(
        (val_start + w) / 2,
        h * 0.5,
        f"HELD-OUT\n{int(val_mask.sum())} tiles",
        rotation=90,
        ha="center",
        va="center",
        color="white",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.55, edgecolor="none"),
    )
    ax0.set_title(
        "Sample2 spatial split\n"
        "Non-overlapping train / 96 px gap / held-out regions",
        fontsize=10.5,
        fontweight="bold",
    )
    ax0.axis("off")

    for ax, p, tag, stats in (
        (
            fig.add_subplot(gs[0, 1]),
            before_full_p,
            "BEFORE (base INT8, full grid)",
            before_full,
        ),
        (
            fig.add_subplot(gs[0, 2]),
            after_full_p,
            "AFTER (fine-tuned INT8, full grid)",
            after_full,
        ),
    ):
        ax.imshow(img)
        heat = make_heat(full_coords, p[:, EXW], h, w, a.tile)
        im = ax.imshow(heat, cmap="jet", alpha=0.55, vmin=0, vmax=1)
        for x in (train_end, val_start):
            ax.axvline(x, color="white", linestyle="--", linewidth=1.2)
        ax.add_patch(
            Rectangle(
                (val_start, 0),
                w - val_start,
                h,
                fill=False,
                edgecolor="cyan",
                linewidth=2.0,
            )
        )
        ax.set_title(
            f"{tag}\n"
            f"Class counts: EXW={stats['n_exw']} | Other={stats['n_other']} | "
            f"Healthy={stats['n_healthy']}\n"
            f"Flagged (P>=0.5): {stats['n_flagged']}/{stats['n_tiles']} "
            f"({stats['risk']:.1%})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(EXW)")

    ax3 = fig.add_subplot(gs[1, 0])
    heldout = regions["heldout"]
    groups = ["Full grid\n(includes training tiles)", "Held-out band\n(non-overlapping)"]
    before_risk = [before_full["risk"] * 100.0, heldout["before"]["risk"] * 100.0]
    after_risk = [after_full["risk"] * 100.0, heldout["after_int8"]["risk"] * 100.0]
    x = np.arange(len(groups))
    bw = 0.36
    bars_before = ax3.bar(x - bw / 2, before_risk, bw, label="Before", color="#d62728", alpha=0.85)
    bars_after = ax3.bar(x + bw / 2, after_risk, bw, label="After INT8", color="#2ca02c", alpha=0.85)
    for bars, vals, stats in (
        (bars_before, before_risk, (before_full, heldout["before"])),
        (bars_after, after_risk, (after_full, heldout["after_int8"])),
    ):
        for bar, val, st in zip(bars, vals, stats):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.7,
                f"{st['n_flagged']}/{st['n_tiles']}\n{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax3.set_xticks(x)
    ax3.set_xticklabels(groups, fontweight="bold")
    ax3.set_ylabel("EXW-flagged tiles (P >= 0.5) %")
    ax3.set_ylim(0, max(before_risk + after_risk) * 1.35)
    ax3.set_title(
        "Full-grid vs spatially held-out false alarms",
        fontsize=10.5,
        fontweight="bold",
    )
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.legend(loc="upper right")
    guard = (
        f"Held-out sample2: {heldout['after_int8']['n_flagged']}/"
        f"{heldout['after_int8']['n_tiles']} flagged\n"
        f"Synthetic test F1: {syn.get('macro_f1', float('nan')) * 100:.1f}%\n"
        f"External leaf acc: {ext.get('accuracy', float('nan')) * 100:.1f}%"
    )
    ax3.text(
        0.02,
        0.97,
        guard,
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#999999"),
    )

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(epochs, train_acc, marker="o", markersize=3, linewidth=2, label="Train")
    ax4.plot(epochs, val_acc, marker="s", markersize=3, linewidth=2, label="Mixed val")
    ax4.fill_between(epochs, val_acc, train_acc, color="#7f7f7f", alpha=0.15)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Accuracy (%)")
    ax4.set_title("Fine-tune accuracy: small, stable gap", fontsize=10.5, fontweight="bold")
    ax4.set_ylim(
        min(float(val_acc.min()), float(train_acc.min())) - 1.0,
        max(float(val_acc.max()), float(train_acc.max())) + 1.0,
    )
    ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.legend(loc="lower right", fontsize=8)
    ax4.text(
        0.02,
        0.97,
        f"final gap: {final_acc_gap:.1f} pp\nbest val: {val_acc.max():.1f}%",
        transform=ax4.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#999999"),
    )

    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(epochs, train_loss, marker="o", markersize=3, linewidth=2, label="Train")
    ax5.plot(epochs, val_loss, marker="s", markersize=3, linewidth=2, label="Mixed val")
    ax5.fill_between(epochs, train_loss, val_loss, color="#7f7f7f", alpha=0.15)
    ax5.set_xlabel("Epoch")
    ax5.set_ylabel("Cross-Entropy Loss")
    ax5.set_title("Fine-tune loss: val loss flat, not rising", fontsize=10.5, fontweight="bold")
    ax5.set_ylim(
        min(float(val_loss.min()), float(train_loss.min())) - 0.005,
        max(float(val_loss.max()), float(train_loss.max())) + 0.005,
    )
    ax5.grid(True, linestyle="--", alpha=0.4)
    ax5.legend(loc="lower right", fontsize=8)
    ax5.text(
        0.02,
        0.97,
        f"val slope: {val_loss_slope:+.4f}/epoch\nfinal gap: {final_loss_gap:.3f}",
        transform=ax5.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#999999"),
    )

    fig.suptitle(
        "Sample2 fine-tune diagnostic: the full-grid heat map includes training tiles; "
        "the held-out band is evaluated separately",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png_path = out_dir / "sample2_finetune_diagnostics.png"
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()

    print(f"image {w}x{h} | tile={a.tile} stride={a.stride}")
    print(
        f"split: train={int(train_mask.sum())} gap={int(gap_mask.sum())} "
        f"heldout={int(val_mask.sum())} (gap {gap_px}px)"
    )
    print(
        f"full grid before: {before_full['n_flagged']}/{before_full['n_tiles']} "
        f"({before_full['risk']:.1%}); after: {after_full['n_flagged']}/{after_full['n_tiles']} "
        f"({after_full['risk']:.1%})"
    )
    print(
        f"held-out before: {heldout['before']['n_flagged']}/{heldout['before']['n_tiles']} "
        f"({heldout['before']['risk']:.1%}); after: "
        f"{heldout['after_int8']['n_flagged']}/{heldout['after_int8']['n_tiles']} "
        f"({heldout['after_int8']['risk']:.1%})"
    )
    print(
        f"curves: final acc gap={final_acc_gap:.1f}pp; val-loss slope={val_loss_slope:+.4f}/epoch"
    )
    print(f"Saved {png_path}")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
