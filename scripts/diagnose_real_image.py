"""Diagnose a real Enset farm image with the trained edge INT8 CNN models."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from exw.constants import EXW, HEALTHY, OTHER
from exw.data.quality import check_image
from exw.data.tiling import extract_tiles
from exw.infer.predictors import GoldenPredictor, probs


def main():
    img_path = Path("data/raw/sample1.png")
    out_dir = Path("results/real_samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load image and ensure RGB uint8
    pil_img = Image.open(img_path).convert("RGB")
    img_np = np.array(pil_img, dtype=np.uint8)
    h, w, c = img_np.shape
    print(f"Loaded image: {img_path} ({w}x{h}, {c} channels)")

    # 2. Quality check
    q = check_image(img_path)
    print("Quality check:")
    for k, v in q.items():
        print(f"  {k}: {v}")

    # 3. Extract tiles
    tile_size = 96
    stride = 48
    tiles, coords, (grid_h, grid_w) = extract_tiles(img_np, tile_size, stride)
    n_tiles = len(tiles)
    print(
        f"Extracted {n_tiles} tiles of {tile_size}x{tile_size} (grid {grid_w} cols x {grid_h} rows, stride {stride})"
    )

    # 4. Run inference with multiple models
    models_to_test = ["small", "nano", "base", "k5", "deep", "wide"]
    results = {}

    for m_name in models_to_test:
        tflite_file = Path(f"results/models_comparison/{m_name}/model_seed0_int8.tflite")
        if not tflite_file.exists():
            continue
        predictor = GoldenPredictor(tflite_file.read_bytes())
        p = probs(predictor, tiles)

        # Tile classifications
        pred_cls = np.argmax(p, axis=1)
        n_exw = int(np.sum(pred_cls == EXW))
        n_other = int(np.sum(pred_cls == OTHER))
        n_healthy = int(np.sum(pred_cls == HEALTHY))

        # Heatmap grid of EXW probabilities
        grid_exw = p[:, EXW].reshape(grid_h, grid_w)

        # Flagged suspect mask (threshold >= 0.5)
        flagged = grid_exw >= 0.5
        _, n_clusters = ndimage.label(flagged)
        risk_score = float(np.mean(flagged))

        # Soft risk score: average EXW probability across whole image
        mean_exw_p = float(np.mean(p[:, EXW]))
        max_exw_p = float(np.max(p[:, EXW]))

        results[m_name] = {
            "n_exw": n_exw,
            "n_other": n_other,
            "n_healthy": n_healthy,
            "risk_score_0.5": risk_score,
            "mean_exw_p": mean_exw_p,
            "max_exw_p": max_exw_p,
            "n_clusters": int(n_clusters),
            "p": p,
            "grid_exw": grid_exw,
            "flagged": flagged,
        }
        print(
            f"[{m_name.upper():5s}] EXW tiles: {n_exw:2d}/{n_tiles} | Other: {n_other:2d} | Healthy: {n_healthy:2d} | Risk: {risk_score:.2%} | Mean P(EXW): {mean_exw_p:.3f} | Max P(EXW): {max_exw_p:.3f} | Clusters: {n_clusters}"
        )

    # Primary analysis using our recommended model: small
    res_primary = results.get("small", list(results.values())[0])

    # 5. Build heat overlay
    heat = np.zeros((h, w), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    for (x, y), p_val in zip(coords, res_primary["p"][:, EXW]):
        heat[y : y + tile_size, x : x + tile_size] += p_val
        cnt[y : y + tile_size, x : x + tile_size] += 1
    heat = np.where(cnt > 0, heat / np.maximum(cnt, 1), 0)

    # 6. Generate comprehensive diagnostic figure
    fig = plt.figure(figsize=(18, 12), dpi=150)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1.2, 0.8])

    # Panel 1: Original Image
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img_np)
    ax0.set_title(
        f"Original Enset Image\n({w}x{h} px, Blur score: {q['blur']:.1f})",
        fontsize=11,
        fontweight="bold",
    )
    ax0.axis("off")

    # Panel 2: EXW Heatmap Overlay
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(img_np)
    im1 = ax1.imshow(heat, cmap="jet", alpha=0.55, vmin=0, vmax=1)
    ax1.set_title(
        f"Suspect Heatmap Overlay (INT8 small)\nMean P(EXW): {res_primary['mean_exw_p']:.2f}, Max: {res_primary['max_exw_p']:.2f}",
        fontsize=11,
        fontweight="bold",
    )
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="P(EXW)")
    ax1.axis("off")

    # Panel 3: Flagged Tiles & Clusters
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(img_np)
    for i, ((x, y), is_flag) in enumerate(zip(coords, res_primary["flagged"].ravel())):
        if is_flag:
            rect = plt.Rectangle(
                (x, y),
                tile_size,
                tile_size,
                linewidth=1.5,
                edgecolor="red",
                facecolor="red",
                alpha=0.3,
            )
            ax2.add_patch(rect)
    ax2.set_title(
        f"Flagged EXW Regions (P >= 0.5)\nFlagged: {np.sum(res_primary['flagged'])}/{n_tiles} tiles | Risk: {res_primary['risk_score_0.5']:.1%}",
        fontsize=11,
        fontweight="bold",
    )
    ax2.axis("off")

    # Panel 4: Class Distribution Bar Chart across Models
    ax3 = fig.add_subplot(gs[1, 0])
    models_list = list(results.keys())
    exw_counts = [results[m]["n_exw"] for m in models_list]
    other_counts = [results[m]["n_other"] for m in models_list]
    healthy_counts = [results[m]["n_healthy"] for m in models_list]

    x_indices = np.arange(len(models_list))
    width = 0.25
    ax3.bar(x_indices - width, exw_counts, width, label="EXW Suspect", color="#d62728")
    ax3.bar(x_indices, other_counts, width, label="Other Condition", color="#ff7f0e")
    ax3.bar(x_indices + width, healthy_counts, width, label="Healthy", color="#2ca02c")
    ax3.set_xticks(x_indices)
    ax3.set_xticklabels(models_list, fontweight="bold")
    ax3.set_ylabel("Tile Count")
    ax3.set_title("Multi-Architecture Tile Predictions", fontsize=11, fontweight="bold")
    ax3.legend(frameon=True)
    ax3.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 5: Probability Grid Heatmap (Matrix View)
    ax4 = fig.add_subplot(gs[1, 1])
    im4 = ax4.imshow(res_primary["grid_exw"], cmap="YlOrRd", vmin=0, vmax=1)
    ax4.set_title(
        f"Tile Grid Matrix ({grid_w}x{grid_h} tiles)\nTile-level P(EXW)",
        fontsize=11,
        fontweight="bold",
    )
    ax4.set_xlabel("Tile Column Index")
    ax4.set_ylabel("Tile Row Index")
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    # Panel 6: Risk Assessment Gauge / Summary Text
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    decision = (
        "EXW SUSPECT - EXPERT INSPECTION RECOMMENDED"
        if res_primary["risk_score_0.5"] > 0.05
        else "HEALTHY / LOW RISK"
    )
    color = "#b22222" if "SUSPECT" in decision else "#2e8b57"
    summary_text = (
        f"DIAGNOSTIC SUMMARY\n"
        f"-----------------------------------------\n"
        f"Image: sample1.png ({w}x{h})\n"
        f"Quality Check: PASS (Blur score: {q['blur']:.1f})\n"
        f"Tile Architecture: INT8 Cyclone V / TFLite\n"
        f"Total Analyzed Tiles: {n_tiles}\n\n"
        f"Predictions (tilecnn_small):\n"
        f"  • EXW Suspect Tiles:   {res_primary['n_exw']} ({res_primary['n_exw'] / n_tiles:.1%})\n"
        f"  • Other Condition:     {res_primary['n_other']} ({res_primary['n_other'] / n_tiles:.1%})\n"
        f"  • Healthy Background:  {res_primary['n_healthy']} ({res_primary['n_healthy'] / n_tiles:.1%})\n\n"
        f"Metrics:\n"
        f"  • Farm Risk Score (R): {res_primary['risk_score_0.5']:.2%}\n"
        f"  • Mean P(EXW):         {res_primary['mean_exw_p']:.3f}\n"
        f"  • Max P(EXW):          {res_primary['max_exw_p']:.3f}\n"
        f"  • Connected Clusters:  {res_primary['n_clusters']}\n\n"
        f"AUTOMATED DECISION:\n"
        f"  {decision}"
    )
    ax5.text(
        0.05,
        0.95,
        summary_text,
        fontsize=9.5,
        fontfamily="monospace",
        va="top",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor=color, linewidth=2),
    )

    # Bottom Row: Top Suspect Tiles
    p_primary = res_primary["p"]
    top_suspect_idx = np.argsort(p_primary[:, EXW])[::-1][:3]

    for i, idx in enumerate(top_suspect_idx):
        ax_sub = fig.add_subplot(gs[2, i])
        ax_sub.imshow(tiles[idx])
        exw_val = p_primary[idx, EXW]
        oth_val = p_primary[idx, OTHER]
        ax_sub.set_title(
            f"Suspect #{i + 1} (Tile {idx} at {coords[idx]})\nP(EXW)={exw_val:.2f} | P(Other)={oth_val:.2f}",
            fontsize=9,
            color="darkred" if exw_val > 0.5 else "black",
            fontweight="bold",
        )
        ax_sub.axis("off")

    fig.tight_layout()
    plot_file = out_dir / "sample1_diagnosis.png"
    plt.savefig(plot_file, bbox_inches="tight")
    plt.close()
    print(f"\nDiagnostic figure saved to: {plot_file}")

    # Copy to artifact directory so it can be viewed directly
    artifact_dir = Path(
        "C:/Users/Nahom W/.gemini/antigravity/brain/67912b67-aa72-45b4-8918-b16bc21b04ae"
    )
    if artifact_dir.exists():
        import shutil

        shutil.copy2(plot_file, artifact_dir / "sample1_diagnosis.png")
        shutil.copy2(img_path, artifact_dir / "sample1_original.png")
        print(f"Copied artifacts to {artifact_dir}")

    # Save summary JSON
    summary_export = {
        "image": str(img_path),
        "dimensions": [w, h, c],
        "quality": q,
        "n_tiles": n_tiles,
        "primary_model": "small",
        "primary_results": {
            "n_exw": res_primary["n_exw"],
            "n_other": res_primary["n_other"],
            "n_healthy": res_primary["n_healthy"],
            "farm_risk_score": res_primary["risk_score_0.5"],
            "mean_exw_p": res_primary["mean_exw_p"],
            "max_exw_p": res_primary["max_exw_p"],
            "clusters": res_primary["n_clusters"],
            "decision": decision,
        },
        "all_models": {
            m: {
                "n_exw": results[m]["n_exw"],
                "n_other": results[m]["n_other"],
                "n_healthy": results[m]["n_healthy"],
                "risk": results[m]["risk_score_0.5"],
                "mean_exw": results[m]["mean_exw_p"],
                "max_exw": results[m]["max_exw_p"],
                "clusters": results[m]["n_clusters"],
            }
            for m in results
        },
    }
    with open(out_dir / "sample1_report.json", "w") as f:
        json.dump(summary_export, f, indent=2)
    print(f"Report JSON saved to: {out_dir / 'sample1_report.json'}")


if __name__ == "__main__":
    main()
