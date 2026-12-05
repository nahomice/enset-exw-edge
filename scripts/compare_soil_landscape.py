"""Compare Synthetic-only vs Leaves-Hybrid vs Soil+Landscape+Leaves INT8 models on sample1.png & stress tests."""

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


def score_and_heat(tflite_path: Path, img: np.ndarray, size: int = 96, stride: int = 48) -> dict:
    h, w, _ = img.shape
    tiles, coords, (gh, gw) = extract_tiles(img, size, stride)
    pr = GoldenPredictor(tflite_path.read_bytes())
    p = probs(pr, tiles)
    pred = p.argmax(axis=1)

    grid = p[:, EXW].reshape(gh, gw)
    raw_flag = grid >= 0.5
    lbl, n_raw = ndimage.label(raw_flag)

    # Spatial cluster filter: remove isolated 1-tile noise spikes (size < 2)
    filtered_flag = np.zeros_like(raw_flag)
    n_filt = 0
    for cid in range(1, n_raw + 1):
        comp = lbl == cid
        if int(comp.sum()) >= 2:
            filtered_flag |= comp
            n_filt += 1

    heat = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), pv in zip(coords, p[:, EXW]):
        heat[y : y + size, x : x + size] += pv
        cnt[y : y + size, x : x + size] += 1
    heat = np.where(cnt > 0, heat / np.maximum(cnt, 1), 0)

    # Filtered heat only retains grid cells inside clusters >= 2 tiles
    filt_mask_px = np.zeros((h, w), np.float32)
    for (x, y), is_ok in zip(coords, filtered_flag.ravel()):
        if is_ok:
            filt_mask_px[y : y + size, x : x + size] = 1.0

    return {
        "p": p,
        "heat": heat,
        "heat_filtered": heat * filt_mask_px,
        "coords": coords,
        "raw_flag": raw_flag,
        "filtered_flag": filtered_flag,
        "n_exw": int((pred == EXW).sum()),
        "n_other": int((pred == OTHER).sum()),
        "n_healthy": int((pred == HEALTHY).sum()),
        "risk_raw": float(raw_flag.mean()),
        "risk_filtered": float(filtered_flag.mean()),
        "clusters_raw": int(n_raw),
        "clusters_filtered": int(n_filt),
    }


def main() -> None:
    img = np.asarray(Image.open("data/raw/sample1.png").convert("RGB"), np.uint8)
    models = {
        "Gen1: Syn-only small": Path("results/models_comparison/small/model_seed0_int8.tflite"),
        "Gen2: Leaves+Syn k5": Path("results/hybrid_models/k5/model_seed42_int8.tflite"),
        "Gen3: Soil+Land+Leaves k5": Path(
            "results/soil_landscape_models/k5/model_seed42_int8.tflite"
        ),
        "Gen3: Soil+Land+Leaves small": Path(
            "results/soil_landscape_models/small/model_seed42_int8.tflite"
        ),
    }

    res = {name: score_and_heat(path, img) for name, path in models.items() if path.exists()}
    summary = json.loads(Path("results/soil_landscape_models/summary.json").read_text())
    rep_k5 = json.loads(Path("results/soil_landscape_models/k5/report.json").read_text())

    fig = plt.figure(figsize=(20, 10.5), dpi=140)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])

    # Top row: Heatmaps (Gen1, Gen2, Gen3 k5 raw, Gen3 k5 + Cluster>=2 Filter)
    top_panels = [
        (
            "Gen 1: Synthetic-Only small\n(0 Healthy, misses green canopy)",
            res["Gen1: Syn-only small"],
            False,
        ),
        ("Gen 2: Leaves+Syn k5\n(66 Healthy, flags brown soil)", res["Gen2: Leaves+Syn k5"], False),
        (
            "Gen 3: Soil+Land+Leaves k5\n(Trained on 1,378 real soils)",
            res["Gen3: Soil+Land+Leaves k5"],
            False,
        ),
        (
            "Gen 3 k5 + Cluster>=2 Filter\n(Rejects isolated single-tile noise)",
            res["Gen3: Soil+Land+Leaves k5"],
            True,
        ),
    ]
    for i, (title, d, use_filt) in enumerate(top_panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        hm = d["heat_filtered"] if use_filt else d["heat"]
        im = ax.imshow(hm, cmap="jet", alpha=0.52, vmin=0, vmax=1)
        r_pct = d["risk_filtered"] * 100 if use_filt else d["risk_raw"] * 100
        cl = d["clusters_filtered"] if use_filt else d["clusters_raw"]
        ax.set_title(
            f"{title}\nEXW={d['n_exw']} | Healthy/BG={d['n_healthy']} | Risk={r_pct:.1f}% ({cl} clus)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom-left (cols 0..1): Learning curve of Gen3 k5
    ax_lc = fig.add_subplot(gs[1, 0:2])
    tr = rep_k5["train"]
    ep = np.arange(1, len(tr["train_acc"]) + 1)
    ax_lc.plot(ep, np.array(tr["train_acc"]) * 100, label="Train Accuracy (%)", linewidth=2)
    ax_lc.plot(ep, np.array(tr["val_acc"]) * 100, label="Val Accuracy (%)", linewidth=2)
    ax_lc.set_xlabel("Epoch")
    ax_lc.set_ylabel("Accuracy (%)")
    ax_lc.set_title(
        f"Gen 3 Soil+Landscape+Leaves Learning Curve (tilecnn_k5, {len(ep)} ep)", fontweight="bold"
    )
    ax_lc.grid(True, linestyle="--", alpha=0.4)
    ax_lc.legend()

    # Bottom-right (cols 2..3): Distractor Stress Tests & Leaf Acc
    ax_bar = fig.add_subplot(gs[1, 2:4])
    m_names = [r["model"] for r in summary]
    x = np.arange(len(m_names))
    w_b = 0.22
    leaf_accs = [r["leaf_acc_int8"] for r in summary]
    soil_fprs = [r["soil_exw_fpr_pct"] for r in summary]
    land_fprs = [r["landscape_exw_fpr_pct"] for r in summary]
    syn_f1s = [r["syn_test_f1"] for r in summary]

    b1 = ax_bar.bar(
        x - 1.5 * w_b, leaf_accs, w_b, label="Real Leaf Acc % (Higher better)", color="#2ca02c"
    )
    b2 = ax_bar.bar(
        x - 0.5 * w_b, syn_f1s, w_b, label="Syn Context F1 % (Higher better)", color="#1f77b4"
    )
    b3 = ax_bar.bar(
        x + 0.5 * w_b,
        soil_fprs,
        w_b,
        label="Soil EXW False Positive % (Lower better)",
        color="#d62728",
    )
    b4 = ax_bar.bar(
        x + 1.5 * w_b,
        land_fprs,
        w_b,
        label="Sky/Hills/Grass EXW FP % (Lower better)",
        color="#ff7f0e",
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"tilecnn_{m}" for m in m_names], fontweight="bold")
    ax_bar.set_ylim(0, 112)
    ax_bar.set_ylabel("Percentage (%)")
    ax_bar.set_title(
        "INT8 Held-Out Leaf Accuracy vs Background Distractor False Positive Rates",
        fontweight="bold",
    )
    ax_bar.legend(loc="upper right", fontsize=8.5)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_dir = Path("results/soil_landscape_models")
    out_png = out_dir / "sample1_soil_landscape_comparison.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()

    art_dir = Path(
        r"C:\Users\Nahom W\.gemini\antigravity\brain\67912b67-aa72-45b4-8918-b16bc21b04ae"
    )
    if art_dir.exists():
        shutil.copy2(out_png, art_dir / "sample1_soil_landscape_comparison.png")

    clean_stats = {
        k: {
            key: val
            for key, val in v.items()
            if key
            in (
                "n_exw",
                "n_other",
                "n_healthy",
                "risk_raw",
                "risk_filtered",
                "clusters_raw",
                "clusters_filtered",
            )
        }
        for k, v in res.items()
    }
    (out_dir / "sample1_comparison.json").write_text(json.dumps(clean_stats, indent=2))
    print("Saved comparison:", out_png)
    print(json.dumps(clean_stats, indent=2))


if __name__ == "__main__":
    main()
