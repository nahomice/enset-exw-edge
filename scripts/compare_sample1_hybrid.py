"""Compare Synthetic-Only vs Hybrid-Trained (External Leaves + Synthetic) INT8 models on sample1.png and plot training/eval diagnostics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

import exw  # noqa: F401
from exw.constants import EXW, HEALTHY, OTHER
from exw.data.tiling import extract_tiles
from exw.infer.predictors import GoldenPredictor, probs


def analyze_sample(
    tflite_path: Path, tiles: np.ndarray, coords: np.ndarray, grid_shape: tuple[int, int]
) -> dict:
    pr = GoldenPredictor(tflite_path.read_bytes())
    p = probs(pr, tiles)
    pred = p.argmax(axis=1)
    grid_exw = p[:, EXW].reshape(grid_shape)
    flagged = grid_exw >= 0.5
    _, n_clusters = ndimage.label(flagged)
    return {
        "p": p,
        "pred": pred,
        "n_exw": int((pred == EXW).sum()),
        "n_other": int((pred == OTHER).sum()),
        "n_healthy": int((pred == HEALTHY).sum()),
        "risk": float(flagged.mean()),
        "mean_exw": float(p[:, EXW].mean()),
        "max_exw": float(p[:, EXW].max()),
        "clusters": int(n_clusters),
        "grid_exw": grid_exw,
        "flagged": flagged,
    }


def make_heat(coords: np.ndarray, p_exw: np.ndarray, h: int, w: int, size: int = 96) -> np.ndarray:
    heat = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), pv in zip(coords, p_exw):
        heat[y : y + size, x : x + size] += pv
        cnt[y : y + size, x : x + size] += 1
    return np.where(cnt > 0, heat / np.maximum(cnt, 1), 0)


def main() -> None:
    img_path = Path("data/raw/sample1.png")
    img_np = np.asarray(Image.open(img_path).convert("RGB"), np.uint8)
    h, w, _ = img_np.shape
    tile_size, stride = 96, 48
    tiles, coords, grid_shape = extract_tiles(img_np, tile_size, stride)
    n_tiles = len(tiles)

    syn_tflite = Path("results/models_comparison/small/model_seed0_int8.tflite")
    hyb_tflite = Path("results/hybrid_models/small/model_seed42_int8.tflite")

    res_syn = analyze_sample(syn_tflite, tiles, coords, grid_shape)
    res_hyb = analyze_sample(hyb_tflite, tiles, coords, grid_shape)

    # Also test k5 and nano hybrid if available
    all_hyb = {}
    for m in ("small", "k5", "nano"):
        p_tfl = Path(f"results/hybrid_models/{m}/model_seed42_int8.tflite")
        if p_tfl.exists():
            all_hyb[m] = analyze_sample(p_tfl, tiles, coords, grid_shape)

    heat_syn = make_heat(coords, res_syn["p"][:, EXW], h, w, tile_size)
    heat_hyb = make_heat(coords, res_hyb["p"][:, EXW], h, w, tile_size)

    # Load hybrid report for training curves & ext_test confusion matrix
    rep_hyb = json.loads(Path("results/hybrid_models/small/report.json").read_text())
    tr_hist = rep_hyb["train"]
    cm = np.array(rep_hyb["tile"]["ext_test"]["int8"]["confusion"])

    fig = plt.figure(figsize=(18, 11), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])

    # 1. Synthetic-only heatmap
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img_np)
    im0 = ax0.imshow(heat_syn, cmap="jet", alpha=0.55, vmin=0, vmax=1)
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="P(EXW)")
    ax0.set_title(
        f"BEFORE: Synthetic-Only INT8 small\n"
        f"EXW={res_syn['n_exw']} | Other={res_syn['n_other']} | Healthy={res_syn['n_healthy']} (Risk={res_syn['risk']:.1%})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax0.axis("off")

    # 2. Hybrid heatmap
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(img_np)
    im1 = ax1.imshow(heat_hyb, cmap="jet", alpha=0.55, vmin=0, vmax=1)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="P(EXW)")
    ax1.set_title(
        f"AFTER: Hybrid (Leaves + Context) INT8 small\n"
        f"EXW={res_hyb['n_exw']} | Other={res_hyb['n_other']} | Healthy={res_hyb['n_healthy']} (Risk={res_hyb['risk']:.1%})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.axis("off")

    # 3. Tile Class Breakdown Comparison across Synthetic vs Hybrid
    ax2 = fig.add_subplot(gs[0, 2])
    labels_bar = ["Syn-small"] + [f"Hyb-{m}" for m in all_hyb]
    exw_c = [res_syn["n_exw"]] + [all_hyb[m]["n_exw"] for m in all_hyb]
    oth_c = [res_syn["n_other"]] + [all_hyb[m]["n_other"] for m in all_hyb]
    hl_c = [res_syn["n_healthy"]] + [all_hyb[m]["n_healthy"] for m in all_hyb]
    x = np.arange(len(labels_bar))
    w_bar = 0.25
    ax2.bar(x - w_bar, exw_c, w_bar, label="EXW Suspect", color="#d62728")
    ax2.bar(x, oth_c, w_bar, label="Other Condition", color="#ff7f0e")
    ax2.bar(x + w_bar, hl_c, w_bar, label="Healthy Foliage", color="#2ca02c")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_bar, fontweight="bold")
    ax2.set_ylabel(f"Tiles (out of {n_tiles})")
    ax2.set_title(
        "sample1.png Tile Classifications:\nSynthetic-Only vs Hybrid Models",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # 4. Hybrid Training Accuracy & Loss Curve
    ax3 = fig.add_subplot(gs[1, 0])
    ep = np.arange(1, len(tr_hist["train_acc"]) + 1)
    ax3.plot(ep, np.array(tr_hist["train_acc"]) * 100, label="Train Acc (%)", linewidth=2)
    ax3.plot(ep, np.array(tr_hist["val_acc"]) * 100, label="Val Acc (%)", linewidth=2)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title(
        f"Hybrid Learning Curve (tilecnn_small, {len(ep)} epochs)", fontsize=10.5, fontweight="bold"
    )
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend()

    # 5. Hybrid Training Loss Curve
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(ep, tr_hist["train_loss"], label="Train Loss", linewidth=2)
    ax4.plot(ep, tr_hist["val_loss"], label="Val Loss", linewidth=2)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Cross-Entropy Loss")
    ax4.set_title("Hybrid Loss Convergence", fontsize=10.5, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.legend()

    # 6. Held-out External Leaf Test Confusion Matrix (INT8)
    ax5 = fig.add_subplot(gs[1, 2])
    # Rows/cols 0=EXW, 1=Other, 2=Healthy; External test only has EXW (0) and Healthy (2)
    im_cm = ax5.imshow(cm, cmap="Blues")
    cls_names = ["EXW", "Other", "Healthy"]
    ax5.set_xticks([0, 1, 2])
    ax5.set_yticks([0, 1, 2])
    ax5.set_xticklabels(cls_names)
    ax5.set_yticklabels(cls_names)
    ax5.set_xlabel("Predicted (INT8)")
    ax5.set_ylabel("True External Leaf Class")
    ext_acc = rep_hyb["tile"]["ext_test"]["int8"]["accuracy"] * 100
    ax5.set_title(
        f"Held-Out External Leaf Test (INT8)\nAcc = {ext_acc:.2f}% (300 images x 2 views)",
        fontsize=10.5,
        fontweight="bold",
    )
    for r_i in range(3):
        for c_i in range(3):
            val = cm[r_i, c_i]
            ax5.text(
                c_i,
                r_i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > cm.max() / 2 else "black",
                fontweight="bold",
            )
    plt.colorbar(im_cm, ax=ax5, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_dir = Path("results/hybrid_models")
    out_img = out_dir / "sample1_before_vs_after_hybrid.png"
    plt.savefig(out_img, bbox_inches="tight")
    plt.close()

    art_dir = Path(
        r"C:\Users\Nahom W\.gemini\antigravity\brain\67912b67-aa72-45b4-8918-b16bc21b04ae"
    )
    if art_dir.exists():
        shutil.copy2(out_img, art_dir / "sample1_before_vs_after_hybrid.png")

    comp = {
        "synthetic_small": {
            k: res_syn[k]
            for k in ("n_exw", "n_other", "n_healthy", "risk", "mean_exw", "max_exw", "clusters")
        },
        "hybrid_models": {
            m: {
                k: all_hyb[m][k]
                for k in (
                    "n_exw",
                    "n_other",
                    "n_healthy",
                    "risk",
                    "mean_exw",
                    "max_exw",
                    "clusters",
                )
            }
            for m in all_hyb
        },
    }
    (out_dir / "sample1_comparison.json").write_text(json.dumps(comp, indent=2))
    print("Saved comparison figure and JSON:", out_img)
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
