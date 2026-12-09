#!/usr/bin/env python
"""Build a human review pack for an unlabeled photo inbox.

Scans a folder of raw photos and writes, next to itself (default: data/raw_review/):
  metadata.csv        one row per image, template columns + duplicate_of (farm_label left blank)
  qc_report.csv       blur, exposure, size, EXIF/mtime date per image
  near_duplicates.csv perceptual-hash pairs to review before splitting
  index.csv           contact-sheet number -> filename map
  contact_sheets/     numbered thumbnail grids for fast visual labeling
  summary.txt         one-page overview of the inbox
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from exw.data.quality import check_image, find_near_duplicates

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
META_COLS = [
    "filename",
    "site_id",
    "farm_id",
    "date",
    "farm_label",
    "tier",
    "phone_model",
    "distance_m_estimate",
    "weather",
    "notes",
    "duplicate_of",
]


def exif_date(path: Path) -> tuple[str, str]:
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            for tag in (36867, 306):
                value = ex.get(tag)
                if value:
                    day = value.split()[0].replace(":", "-")
                    return day, "exif"
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d"), "mtime"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf"):
        candidate = Path(r"C:\Windows\Fonts") / name
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def make_contact_sheets(rows: list[dict], out_dir: Path, cols: int, per_sheet: int) -> None:
    thumb_w, thumb_h, cap_h = 320, 240, 52
    pad = 10
    cell_w, cell_h = thumb_w + pad, thumb_h + cap_h + pad
    font = load_font(16)
    small = load_font(13)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sheet_no, start in enumerate(range(0, len(rows), per_sheet), start=1):
        chunk = rows[start : start + per_sheet]
        rows_n = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w + pad, rows_n * cell_h + pad), "white")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(chunk):
            r, c = divmod(k, cols)
            x, y = pad + c * cell_w, pad + r * cell_h
            try:
                with Image.open(row["path"]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
                    ox = x + (thumb_w - im.width) // 2
                    oy = y + (thumb_h - im.height) // 2
                    sheet.paste(im, (ox, oy))
            except Exception:
                draw.rectangle([x, y, x + thumb_w, y + thumb_h], outline="red", width=2)
            label = f"{row['idx']:03d}  {row['filename']}"
            draw.text((x, y + thumb_h + 4), label[:34], fill="black", font=font)
            draw.text(
                (x, y + thumb_h + 26),
                f"{row['date']}  {row['width']}x{row['height']}",
                fill="gray",
                font=small,
            )
        name = out_dir / f"sheet_{sheet_no:02d}.jpg"
        sheet.save(name, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    ap.add_argument("--out", default="data/raw_review")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--per-sheet", type=int, default=20)
    ap.add_argument("--skip-near-dup", action="store_true")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        (p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )
    if not paths:
        raise SystemExit(f"no images found under {src}")

    rows = []
    for p in paths:
        q = check_image(p)
        date, date_src = exif_date(p)
        rows.append(
            dict(
                path=p,
                filename=p.name,
                date=date,
                date_src=date_src,
                width=q["width"],
                height=q["height"],
                blur=round(q["blur"], 2),
                blurred=q["blurred"],
                exposure_ok=q["exposure_ok"],
                bytes=p.stat().st_size,
                sha256=sha256(p),
            )
        )

    by_hash: dict[str, list[str]] = {}
    for row in rows:
        by_hash.setdefault(row["sha256"], []).append(row["filename"])
    duplicate_of = {}
    exact_groups = [v for v in by_hash.values() if len(v) > 1]
    for group in exact_groups:
        keep = sorted(group)[0]
        for name in group:
            if name != keep:
                duplicate_of[name] = keep

    near = []
    if not a.skip_near_dup:
        near = [(Path(x).name, Path(y).name) for x, y in find_near_duplicates([r["path"] for r in rows])]

    ordered = sorted(rows, key=lambda r: (r["date"], r["filename"].lower()))
    for idx, row in enumerate(ordered, start=1):
        row["idx"] = idx

    meta = pd.DataFrame(
        [
            {
                "filename": r["filename"],
                "site_id": "",
                "farm_id": "",
                "date": r["date"],
                "farm_label": "",
                "tier": "",
                "phone_model": "",
                "distance_m_estimate": "",
                "weather": "",
                "notes": "",
                "duplicate_of": duplicate_of.get(r["filename"], ""),
            }
            for r in ordered
        ],
        columns=META_COLS,
    )
    meta.to_csv(out / "metadata.csv", index=False)

    qc = pd.DataFrame(
        [
            {
                "filename": r["filename"],
                "date": r["date"],
                "date_src": r["date_src"],
                "width": r["width"],
                "height": r["height"],
                "bytes": r["bytes"],
                "blur": r["blur"],
                "blurred": r["blurred"],
                "exposure_ok": r["exposure_ok"],
                "duplicate_of": duplicate_of.get(r["filename"], ""),
            }
            for r in ordered
        ]
    )
    qc.to_csv(out / "qc_report.csv", index=False)
    pd.DataFrame(near, columns=["image_a", "image_b"]).to_csv(
        out / "near_duplicates.csv", index=False
    )
    pd.DataFrame(
        [{"number": r["idx"], "filename": r["filename"], "date": r["date"]} for r in ordered]
    ).to_csv(out / "index.csv", index=False)
    make_contact_sheets(ordered, out / "contact_sheets", a.cols, a.per_sheet)

    dates = [r["date"] for r in ordered]
    lines = [
        f"source: {src}",
        f"images: {len(ordered)}   unique by sha256: {len(by_hash)}",
        f"exact duplicate groups: {len(exact_groups)}   redundant files: {len(duplicate_of)}",
        f"near-duplicate pairs (phash<=4): {len(near)}",
        f"blurred: {sum(r['blurred'] for r in rows)}   bad exposure: {sum(not r['exposure_ok'] for r in rows)}",
        f"date range: {min(dates)} .. {max(dates)}   dates from EXIF: {sum(r['date_src'] == 'exif' for r in rows)}",
        f"contact sheets: {(len(ordered) + a.per_sheet - 1) // a.per_sheet}",
        f"next: fill farm_label/site_id/farm_id in {out / 'metadata.csv'}, then ingest with "
        f"scripts/ingest_real.py (expects images/, metadata.csv, boxes.json)",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if near:
        print("\nTop near-duplicate pairs to review:")
        for x, y in near[:10]:
            print(f"  {x}  <->  {y}")


if __name__ == "__main__":
    main()
