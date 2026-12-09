#!/usr/bin/env python
"""Find duplicate photos in an inbox and quarantine the redundant copies.

Two passes:
  1. exact duplicates by SHA256
  2. near-identical images by perceptual hash (pairs auto-flagged up to --max-distance,
     softer pairs listed for manual review up to --review-distance)

The keeper of each group is chosen by: real camera EXIF present, then pixel area, then file
size, then a bonus for non-web filenames (WhatsApp/Snapchat copies lose). Nothing is deleted:
--apply moves losers to --dup-dir and writes moved_undo.csv so the move can be reversed.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

from exw.data.quality import phash

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
WEBISH = ("snapchat", "whatsapp", "telegram", "-wa00")


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def has_camera_exif(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            return bool(ex.get(36867) or ex.get(271) or ex.get(272))
    except Exception:
        return False


def pixel_area(path: Path) -> int:
    try:
        with Image.open(path) as im:
            return im.width * im.height
    except Exception:
        return 0


def keep_key(path: Path) -> tuple:
    web = any(w in path.name.lower() for w in WEBISH)
    return (has_camera_exif(path), pixel_area(path), path.stat().st_size, not web)


def build_plan(paths: list[Path], max_dist: int, review_dist: int) -> tuple[pd.DataFrame, int]:
    hashes = {p: phash(p) for p in paths}
    uf = UnionFind(len(paths))
    auto_edges, review_edges = 0, 0
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            a, b = paths[i], paths[j]
            if a.stat().st_size == b.stat().st_size and sha256(a) == sha256(b):
                uf.union(i, j)
                auto_edges += 1
                continue
            d = hashes[a] - hashes[b]
            if d <= max_dist:
                uf.union(i, j)
                auto_edges += 1
            elif d <= review_dist:
                review_edges += 1
    clusters: dict[int, list[Path]] = {}
    for i, p in enumerate(paths):
        clusters.setdefault(uf.find(i), []).append(p)
    rows = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        keep = max(members, key=keep_key)
        exact = len({sha256(p) for p in members}) == 1
        for p in members:
            if p == keep and len(members) > 1:
                rows.append(
                    dict(
                        action="keep",
                        group_type="exact" if exact else "near",
                        filename=p.name,
                        kept_as="",
                        distance=0,
                        reason="best copy",
                    )
                )
            elif p != keep:
                d = 0 if exact else hashes[p] - hashes[keep]
                rows.append(
                    dict(
                        action="drop",
                        group_type="exact" if exact else "near",
                        filename=p.name,
                        kept_as=keep.name,
                        distance=d,
                        reason="redundant copy",
                    )
                )
    return pd.DataFrame(rows), review_edges


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    ap.add_argument("--out", default="data/raw_review")
    ap.add_argument("--dup-dir", default="data/raw_duplicates")
    ap.add_argument("--max-distance", type=int, default=2)
    ap.add_argument("--review-distance", type=int, default=8)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        (p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )
    if not paths:
        raise SystemExit(f"no images found under {src}")

    plan, review_edges = build_plan(paths, a.max_distance, a.review_distance)
    plan.to_csv(out / "duplicates_plan.csv", index=False)
    drops = plan[plan["action"] == "drop"] if len(plan) else plan
    freed = sum((src / n).stat().st_size for n in drops["filename"]) if len(drops) else 0
    groups = len(plan["kept_as"].dropna().unique()) if len(plan) else 0
    print(f"images scanned: {len(paths)}")
    print(f"duplicate groups: {groups}   files to quarantine: {len(drops)}   freed: {freed/1e6:.1f} MB")
    print(f"softer near-dup pairs for manual review: {review_edges}")
    print(f"plan: {out / 'duplicates_plan.csv'}")

    if a.apply and len(drops):
        dup_dir = Path(a.dup_dir)
        dup_dir.mkdir(parents=True, exist_ok=True)
        moved = []
        for name in drops["filename"]:
            s = src / name
            d = dup_dir / name
            n = 1
            while d.exists():
                d = dup_dir / f"{s.stem}_dup{n}{s.suffix}"
                n += 1
            shutil.move(str(s), str(d))
            moved.append({"original": str(s), "quarantined": str(d)})
        pd.DataFrame(moved).to_csv(dup_dir / "moved_undo.csv", index=False)
        print(f"moved {len(moved)} files to {dup_dir}   undo manifest: {dup_dir / 'moved_undo.csv'}")
    elif len(drops):
        print("dry run only; re-run with --apply to quarantine the drops")


if __name__ == "__main__":
    main()
