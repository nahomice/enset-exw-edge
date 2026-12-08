#!/usr/bin/env python
"""Per-band EXW false-alarm diagnosis for model generations on a wide-view image.

Splits the tile grid into top / upper-mid / lower-mid / bottom bands so the far-hillside
false-alarm bias (Gen-3/Gen-4) is measured explicitly instead of judged by eye. This is the
acceptance metric for Gen-5 real-backdrop hardening: top-band mean P(EXW) and flagged % must
drop without losing foreground EXW tiles.

Example:
    python scripts/sample1_band_diagnostics.py --image data/raw/sample1.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import exw  # noqa: F401 -- configures KERAS_HOME / MPLCONFIGDIR before TF import
from exw.constants import EXW
from exw.data.tiling import extract_tiles
from exw.infer.predictors import GoldenPredictor, probs

BANDS = [
    (0.0, 0.20, "top 0-20%"),
    (0.20, 0.50, "upper 20-50%"),
    (0.50, 0.80, "lower 50-80%"),
    (0.80, 1.00, "bottom 80-100%"),
]

DEFAULT_MODELS = {
    "Gen3 small": "results/soil_landscape_models/small/model_seed42_int8.tflite",
    "Gen3 k5": "results/soil_landscape_models/k5/model_seed42_int8.tflite",
    "Gen4 small": "results/senescence_hardened_models/small/model_seed42_int8.tflite",
    "Gen4 k5": "results/senescence_hardened_models/k5/model_seed42_int8.tflite",
    "Gen5 small": "results/backdrop_hardened_models/small/model_seed42_int8.tflite",
    "Gen5 k5": "results/backdrop_hardened_models/k5/model_seed42_int8.tflite",
}


def score_image_model(tflite_path: Path, img: np.ndarray, size: int, stride: int) -> dict:
    tiles, coords, (gh, gw) = extract_tiles(img, size, stride)
    coords = np.asarray(coords)
    pe = probs(GoldenPredictor(tflite_path.read_bytes()), tiles)[:, EXW]
    h, _w, _ = img.shape
    center_y = coords[:, 1] + size / 2.0

    bands = []
    for lo, hi, label in BANDS:
        m = (center_y >= lo * h) & (center_y < hi * h)
        bands.append(
            dict(
                label=label,
                n=int(m.sum()),
                mean_p=float(pe[m].mean()) if m.any() else None,
                flagged_pct=float((pe[m] >= 0.5).mean() * 100) if m.any() else None,
                max_p=float(pe[m].max()) if m.any() else None,
            )
        )

    order = np.argsort(pe)[::-1][:8]
    return dict(
        n_tiles=int(len(tiles)),
        grid=[int(gw), int(gh)],
        mean_p=float(pe.mean()),
        flagged_pct=float((pe >= 0.5).mean() * 100),
        n_flagged=int((pe >= 0.5).sum()),
        bands=bands,
        hottest=[
            dict(
                x=int(coords[i, 0]),
                y=int(coords[i, 1]),
                y_frac=float((coords[i, 1] + size / 2.0) / h),
                p=float(pe[i]),
            )
            for i in order
        ],
    )


def parse_models(spec: str) -> dict[str, str]:
    out = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        label, _, path = part.partition("=")
        assert path, f"Expected Label=path, got {part!r}"
        out[label.strip()] = path.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="data/raw/sample1.png")
    ap.add_argument("--out", default="results/generation_diagnostics")
    ap.add_argument("--tile", type=int, default=96)
    ap.add_argument("--stride", type=int, default=48)
    ap.add_argument("--models", default="", help="Override list as 'Label=path,Label=path'")
    a = ap.parse_args()

    img = np.asarray(Image.open(a.image).convert("RGB"), np.uint8)
    h, w, _ = img.shape

    spec = parse_models(a.models) if a.models else DEFAULT_MODELS
    models = {label: Path(path) for label, path in spec.items() if Path(path).exists()}
    if not models:
        raise SystemExit("No model files found. Looked for:\n" + "\n".join(spec.values()))

    res = {
        label: score_image_model(path, img, a.tile, a.stride)
        for label, path in models.items()
    }

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    payload = dict(image=str(a.image), width=int(w), height=int(h), models=res)
    json_path = out_dir / f"{stem}_band_diagnostics.json"
    json_path.write_text(json.dumps(payload, indent=2))

    labels = list(res)
    x = np.arange(len(BANDS))
    width = 0.8 / max(len(labels), 1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=140)

    for i, label in enumerate(labels):
        mean_p = [b["mean_p"] or 0.0 for b in res[label]["bands"]]
        flagged = [b["flagged_pct"] or 0.0 for b in res[label]["bands"]]
        offset = (i - (len(labels) - 1) / 2) * width
        axes[0].bar(x + offset, mean_p, width, label=label)
        axes[1].bar(x + offset, flagged, width, label=label)

    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Mean P(EXW)")
    axes[0].set_title(f"{stem}: mean EXW probability by image band", fontweight="bold")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Tiles flagged EXW (P >= 0.5) %")
    axes[1].set_title(f"{stem}: flagged-tile rate by image band", fontweight="bold")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([b[2] for b in BANDS])
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.tight_layout()
    png_path = out_dir / f"{stem}_band_diagnostics.png"
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()

    print(f"image {w}x{h}  tile={a.tile} stride={a.stride}")
    for label, r in res.items():
        print(
            f"\n== {label} ==  flagged {r['n_flagged']}/{r['n_tiles']} "
            f"({r['flagged_pct']:.1f}%)  meanP={r['mean_p']:.3f}"
        )
        for b in r["bands"]:
            mp = "  n/a" if b["mean_p"] is None else f"{b['mean_p']:.3f}"
            fp = "  n/a" if b["flagged_pct"] is None else f"{b['flagged_pct']:.1f}%"
            print(f"   {b['label']:16s} n={b['n']:3d}  meanP={mp}  flagged={fp}")
        top = r["hottest"][0]
        print(f"   hottest tile ({top['x']},{top['y']}) y/h={top['y_frac']:.2f} P={top['p']:.3f}")

    print(f"\nSaved {png_path}\nSaved {json_path}")


if __name__ == "__main__":
    main()
