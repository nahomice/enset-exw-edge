#!/usr/bin/env python
"""Assign pseudo site_id / farm_id to real photos that have no recorded site or farm.

IDs exist only to keep related photos in the same split; they are capture-session pseudonyms,
not real farm identities. Derived from:
  - EXIF GPS: photos within 500 m of each other are treated as one site (across dates);
  - capture day + 45-minute session gaps for photos without GPS;
  - filename dates for WhatsApp copies (IMG-YYYYMMDD-WAxxxx);
  - one quarantine bucket (SWEB) for photos with no date and no GPS.

Updates metadata.csv (site_id, farm_id, phone_model, content_group) and writes site_farm_map.csv.
Farm labels are never invented; content_group is left blank for your visual triage.
"""

from __future__ import annotations

import argparse
import math
import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from PIL import Image
from PIL.ExifTags import GPSTAGS

SESSION_GAP = timedelta(minutes=45)
GPS_METERS = 500.0
UNDATED_SITE = "SWEB"


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def parse_dt(value) -> datetime | None:
    text = str(value).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            return datetime.strptime(text.split(".")[0], fmt)
        except ValueError:
            pass
    return None


def dms(value) -> float | None:
    try:
        if hasattr(value, "numerator"):
            return float(value)
        if isinstance(value, (tuple, list)):
            return float(value[0]) + float(value[1]) / 60 + float(value[2]) / 3600
        return float(value)
    except (TypeError, ValueError):
        return None


def read_exif(path: Path) -> dict:
    info = dict(dt=None, model="", lat=None, lon=None)
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            raw = ex.get(36867) or ex.get(306)
            if raw:
                info["dt"] = parse_dt(raw)
            info["model"] = str(ex.get(272) or "").strip()
            try:
                gps = ex.get_ifd(34853)
            except Exception:
                gps = {}
            if gps:
                g = {GPSTAGS.get(k, k): v for k, v in gps.items()}
                lat, lon = dms(g.get("GPSLatitude")), dms(g.get("GPSLongitude"))
                if lat is not None:
                    ref = g.get("GPSLatitudeRef")
                    ref = ref.decode() if isinstance(ref, bytes) else str(ref)
                    if ref == "S":
                        lat = -lat
                if lon is not None:
                    ref = g.get("GPSLongitudeRef")
                    ref = ref.decode() if isinstance(ref, bytes) else str(ref)
                    if ref == "W":
                        lon = -lon
                info["lat"], info["lon"] = lat, lon
    except Exception:
        pass
    return info


def meters(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    x = (lon2 - lon1) * math.cos((lat1 + lat2) / 2) * 6371000
    y = (lat2 - lat1) * 6371000
    return math.hypot(x, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    ap.add_argument("--review-dir", default="data/raw_review")
    a = ap.parse_args()

    src = Path(a.src)
    meta_path = Path(a.review_dir) / "metadata.csv"
    df = pd.read_csv(meta_path, dtype=str).fillna("")

    records = []
    for i, row in df.iterrows():
        path = src / row["filename"]
        info = read_exif(path)
        dt, parents = info["dt"], "exif"
        date = row["date"]
        if dt is None:
            m = re.match(r"IMG-(\d{8})-WA", row["filename"], re.IGNORECASE)
            if m:
                dt = datetime.strptime(m.group(1), "%Y%m%d").replace(hour=12)
                date, parents = dt.strftime("%Y-%m-%d"), "filename"
            else:
                parents = "undated"
        else:
            date = dt.strftime("%Y-%m-%d")
        records.append(
            dict(
                idx=i,
                filename=row["filename"],
                dt=dt,
                date=date,
                basis=parents,
                model=info["model"],
                lat=info["lat"],
                lon=info["lon"],
            )
        )

    uf = UnionFind()
    gps_records = [r for r in records if r["lat"] is not None and r["lon"] is not None]
    for i in range(len(gps_records)):
        for j in range(i + 1, len(gps_records)):
            ri, rj = gps_records[i], gps_records[j]
            if meters((ri["lat"], ri["lon"]), (rj["lat"], rj["lon"])) <= GPS_METERS:
                uf.union(("gps", i), ("gps", j))

    by_day: dict[str, list[int]] = {}
    for k, r in enumerate(gps_records):
        by_day.setdefault(r["date"], []).append(k)
    for keys in by_day.values():
        for k in keys[1:]:
            uf.union(("gps", keys[0]), ("gps", k))

    dated = sorted(
        (r for r in records if r["dt"] is not None), key=lambda r: (r["dt"], r["filename"])
    )
    session_of: dict[str, int] = {}
    sessions: list[dict] = []
    prev_dt = None
    for r in dated:
        if prev_dt is None or r["dt"] - prev_dt > SESSION_GAP or r["date"] != prev_dt.strftime("%Y-%m-%d"):
            sessions.append(dict(date=r["date"], start=r["dt"], members=[]))
        sessions[-1]["members"].append(r)
        session_of[r["filename"]] = len(sessions) - 1
        prev_dt = r["dt"]

    gps_index = {r["filename"]: k for k, r in enumerate(gps_records)}
    day_sites: dict[str, object] = {}
    for k, r in enumerate(gps_records):
        root = uf.find(("gps", k))
        day_sites.setdefault(r["date"], root)

    site_key: dict[str, object] = {}
    for s in sessions:
        keys = [day_sites[m["date"]] for m in s["members"] if m["date"] in day_sites]
        if keys:
            key = keys[0]
            for extra in keys[1:]:
                uf.union(key, extra)
            site_key[s["date"] + "#" + str(s["start"])] = key
        else:
            site_key[s["date"] + "#" + str(s["start"])] = ("day", s["date"])
    resolved = {k: uf.find(v) if isinstance(v, tuple) and v and v[0] == "gps" else v for k, v in site_key.items()}

    first_seen: dict[object, str] = {}
    for s in sessions:
        key = resolved[s["date"] + "#" + str(s["start"])]
        first_seen[key] = min(first_seen.get(key, s["date"]), s["date"])
    site_ids = {}
    for n, key in enumerate(sorted(first_seen, key=lambda k: (first_seen[k], str(k))), start=1):
        site_ids[key] = f"S{n:02d}"

    farm_order: dict[str, list] = {}
    for s in sessions:
        site = site_ids[resolved[s["date"] + "#" + str(s["start"])]]
        farm_order.setdefault(site, []).append(s)
    farm_ids: dict[int, str] = {}
    farm_rows = []
    for site, sess in farm_order.items():
        sess.sort(key=lambda s: s["start"])
        for n, s in enumerate(sess, start=1):
            fid = f"{site}F{n:02d}"
            for m in s["members"]:
                farm_ids[m["idx"]] = fid
            farm_rows.append(
                dict(
                    site_id=site,
                    farm_id=fid,
                    n_images=len(s["members"]),
                    first_date=s["date"],
                    last_date=s["date"],
                    phones=";".join(sorted({m["model"] for m in s["members"] if m["model"]})),
                    gps_lat="",
                    gps_lon="",
                    basis="gps+session" if any(m["filename"] in gps_index for m in s["members"]) else "session",
                )
            )

    for r in records:
        if r["idx"] in farm_ids:
            continue
        farm_ids[r["idx"]] = f"{UNDATED_SITE}F01"
        farm_rows.append(
            dict(
                site_id=UNDATED_SITE,
                farm_id=f"{UNDATED_SITE}F01",
                n_images=1,
                first_date=r["date"],
                last_date=r["date"],
                phones=r["model"],
                gps_lat="",
                gps_lon="",
                basis="undated",
            )
        )

    df["site_id"] = [farm_ids[i].split("F")[0] for i in range(len(df))]
    df["farm_id"] = [farm_ids[i] for i in range(len(df))]
    if "content_group" not in df.columns:
        df.insert(len(df.columns) - 1, "content_group", "")
    for i, r in enumerate(records):
        if r["model"] and not df.at[i, "phone_model"]:
            df.at[i, "phone_model"] = r["model"]
        if r["basis"] == "filename":
            df.at[i, "date"] = r["date"]
    df.to_csv(meta_path, index=False)

    fmap = pd.DataFrame(farm_rows)
    fmap = (
        fmap.groupby(["site_id", "farm_id"], as_index=False)
        .agg(
            n_images=("n_images", "sum"),
            first_date=("first_date", "min"),
            last_date=("last_date", "max"),
            phones=("phones", lambda s: ";".join(sorted({p for v in s for p in str(v).split(";") if p}))),
            basis=("basis", lambda s: ";".join(sorted(set(s)))),
        )
        .sort_values(["site_id", "farm_id"])
    )
    fmap.to_csv(Path(a.review_dir) / "site_farm_map.csv", index=False)
    print(f"sites: {fmap['site_id'].nunique()}   farms: {len(fmap)}   images: {len(df)}")
    print(fmap.groupby("site_id").agg(farms=("farm_id", "nunique"), images=("n_images", "sum")).to_string())


if __name__ == "__main__":
    main()
