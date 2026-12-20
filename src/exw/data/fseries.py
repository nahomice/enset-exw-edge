"""F-series inventory and partitioning. The raw tree is never enumerated."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import imagehash
import numpy as np
from PIL import Image, ImageOps

from exw.config import load_config
from exw.constants import CLASSES, HEALTHY
from exw.data.guard import assert_not_real_test_path
from exw.data.tiling import extract_tiles

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / 'configs/experiments/f_series.yaml'
MAN = ROOT / 'data/manifests'
OUT = ROOT / 'results/f_series'
EXTERNAL = ROOT / 'data/external'
RAW = ROOT / 'data/raw'
LABELS = RAW / 'real_farm/labels.csv'
FIELDS = 'image_id source capture_group split sha256 provenance label label_status'.split()
DETAILS = ('image_id origin path scene_id original_group phash reason parent_leaf parent_soil '
           'unit_sha256 n_tiles domain').split()
NOTICE = 'internal ablation, no claim of lifetime independence'
ALERT = 'alert rate on presumed-healthy images (ai_draft, banana?)'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe(path):
    # Restrict paths before opening them. No junction or symlink substitutions.
    require(path.is_absolute() and '..' not in path.parts and path.resolve() == path,
            f'Unexpected path: {path}')
    assert_not_real_test_path(path)
    return path


def digest(path):
    h = hashlib.sha256()
    with safe(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def pixels(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read_rows(path):
    with safe(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields=FIELDS):
    with safe(path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def record(uid, source, origin, label, provenance, group='', reason='', path=None):
    return dict(image_id=uid, source=source, origin=origin, label=label, provenance=provenance,
                original_group=group, capture_group=group, reason=reason, sha256='unknown',
                path=str(path.relative_to(ROOT).as_posix()) if path else '',
                split='quarantine' if reason else '', label_status='suspected' if label else '')


def leaves(plan):
    for folder, cls in plan['leaf_folders'].items():
        for path in sorted(safe(EXTERNAL / folder).iterdir()):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
                continue
            origins = [k for k, pat in plan['leaf_patterns'].items()
                       if re.fullmatch(pat, path.stem) and plan['source_caps'][k][cls]]
            origin = origins[0] if len(origins) == 1 else 'unknown'
            yield record(f'leaf:{folder}:{path.name}', 'public_leaf', origin, CLASSES[cls],
                         'folder_label', reason='ambiguous leaf origin' if origin == 'unknown' else '',
                         path=path)


def inventory(plan):
    rows = list(leaves(plan))
    counts = Counter((r['origin'], r['label']) for r in rows)
    for r in rows:
        key = r['origin'], r['label']
        if key[0] != 'unknown' and counts[key] > plan['source_caps'][key[0]][CLASSES.index(key[1])]:
            r.update(split='quarantine', reason='inferred count exceeds SOURCE.txt')
    for folder in sorted(safe(EXTERNAL / 'landscapes/Soil types').iterdir()):
        if not safe(folder).is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}:
                rows.append(record(f'soil:{folder.name}:{path.name}', 'soil_landscape', 'soil',
                                   CLASSES[HEALTHY], 'folder_label', 'proxy:soil:' + folder.name,
                                   path=path))
    for row in read_rows(LABELS):
        name, site = row['filename'], row['site_id']
        require(Path(name).name == name and Path(name).suffix.lower() in {'.png', '.jpg', '.jpeg'},
                'Raw entries must be direct image basenames')
        demo = (not row['source_group'].startswith('groupA ') or site.upper() == 'SWEB'
                or 'sample' in name.casefold() or row['idx'] in {'103', '104'})
        use = (not demo and re.fullmatch(r'S\d+', site) and row['farm_id'].startswith(site + 'F')
               and not row['duplicate_of'] and row['provenance'] == 'ai_draft'
               and row['species_note'] == 'banana?' and row['farm_label'] == 'healthy'
               and row['usable_wide_view'] == 'yes' and row['scene_type'] in {'wide_field', 'row_view'})
        r = record('raw:' + row['idx'], 'web_demo' if demo else 'real_healthy_groupA',
                   'excluded' if demo else 'groupA', row['farm_label'], row['provenance'],
                   'proxy:site:' + site, '' if use else 'not an eligible groupA ground view', RAW / name)
        if demo:
            r.update(split='excluded', reason='demo, SWEB, sample or non-groupA')
        rows.append(r)
    return rows


def inspect(r):
    path = safe(ROOT / r['path'])
    if not path.is_file():
        r['reason'] = 'file missing from primary source'
        if r['split'] != 'excluded':
            r['split'] = 'quarantine'
        return
    r['sha256'] = digest(path)
    try:
        with Image.open(path) as im:
            if getattr(im, 'is_animated', False) and not r['reason']:
                r.update(split='quarantine', reason='animated image')
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            r['phash'] = str(imagehash.phash(rgb))
    except (ValueError, OSError) as exc:
        r['reason'] = f'cannot decode: {type(exc).__name__}'
        if r['split'] != 'excluded':
            r['split'] = 'quarantine'


def components(rows, distance):
    """Quarantine mixed-origin/label duplicate components before merging capture groups."""
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    seen, hashes = {}, []
    for i, row in enumerate(rows):
        sha = row['sha256']
        if sha != 'unknown':
            union(i, seen.setdefault(sha, i))
        if row.get('phash'):
            h = int(row['phash'], 16)
            for j, other in hashes:
                if (h ^ other).bit_count() <= distance:
                    union(i, j)
            hashes.append((i, h))
    near = defaultdict(list)
    for i, r in enumerate(rows):
        near[find(i)].append(r)
    for block in near.values():
        if len(block) == 1:
            continue
        if len({(r['origin'], r['label']) for r in block}) > 1 or any(r['reason'] for r in block):
            for r in block:
                if not r['reason']:
                    r.update(split='quarantine', reason='duplicate of excluded or conflicting origin/label')
        else:
            unique = set()
            for r in block:
                if r['sha256'] in unique:
                    r.update(split='quarantine', reason='exact duplicate')
                unique.add(r['sha256'])
    anchors = {}
    for i, row in enumerate(rows):
        group = row['original_group']
        if group and not row['reason']:
            union(i, anchors.setdefault(group, i))
    for i, r in enumerate(rows):
        if not r['reason']:
            root = rows[find(i)]
            r['capture_group'] = root['original_group'] or 'proxy:phash:' + root['phash']


def balanced_holdout(ordered, counts, n, fraction, max_share):
    """Minimize image-count error; preserve the seeded order for ties."""
    target = fraction * sum(counts.values())
    best, error = None, float('inf')
    for candidate in combinations(ordered, n):
        sizes = [counts[g] for g in candidate]
        total = sum(sizes)
        if max(sizes) <= max_share * total and abs(total - target) < error:
            best, error = candidate, abs(total - target)
    require(best is not None, 'No feasible whole-group holdout')
    return best


def assign(rows, plan):
    rng = np.random.default_rng(plan['split_seed'])
    components(rows, plan['phash_distance'])
    strata = defaultdict(Counter)
    for r in rows:
        if not r['reason']:
            strata[r['origin'], r['label']][r['capture_group']] += 1
    held = set()
    for (origin, label), groups in sorted(strata.items()):
        require(len(groups) >= 2, f'Cannot separate {origin}/{label} groups')
        fraction = plan['leaf_holdout' if origin in plan['leaf_patterns'] else 'group_holdout']
        ordered = sorted(groups)
        rng.shuffle(ordered)
        n = max(1, round(fraction * len(groups)))
        if origin in ('groupA', 'soil'):
            limit = plan['groupA_max_holdout_share'] if origin == 'groupA' else 1.0
            held.update(balanced_holdout(ordered, groups, n, fraction, limit))
        else:
            held.update(ordered[:n])
    for r in rows:
        if not r['reason']:
            r['split'] = 'val' if r['capture_group'] in held else 'train'
            r['domain'] = r['origin']
    for origin in ('enset', 'banana', 'soil', 'groupA'):
        require({r['split'] for r in rows if r.get('domain') == origin} == {'train', 'val'},
                f'Missing {origin} split')


def real_tiles(row, plan):
    path = safe(ROOT / row['path'])
    require(row['split'] in ('train', 'val') and not row['reason'] and digest(path) == row['sha256'],
            'Attempted use of excluded or changed input')
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        if row['origin'] == 'groupA':
            scale = plan['long_side'] / max(rgb.size)
            size = tuple(round(n * scale) for n in rgb.size)
            require(min(size) >= 96, 'GroupA frame too narrow')
            return extract_tiles(np.asarray(rgb.resize(size, Image.Resampling.BILINEAR)), 96, 48)[0]
        return np.asarray(rgb.resize((96, 96), Image.Resampling.BILINEAR))[None]


def proxies(parents, plan):
    rng = np.random.default_rng(plan['split_seed'])
    soils = [(r, x) for r, x in parents if r['origin'] == 'soil']
    require(all(r['split'] == 'train' and not r['reason'] for r, _ in parents), 'Held-out parent')
    for leaf, tile in parents:
        if leaf['origin'] not in plan['leaf_patterns']:
            continue
        soil, bg = soils[int(rng.integers(len(soils)))]
        x = bg.copy()
        side = plan['patch']
        i, j = rng.integers(0, 97 - side, size=2)
        x[i:i+side, j:j+side] = np.asarray(Image.fromarray(tile).resize((side, side)))
        row = record('mix:' + leaf['image_id'], 'composite', 'leaf_on_soil', leaf['label'],
                     'synthetic_proxy', 'proxy:mix:' + leaf['capture_group'])
        row.update(parent_leaf=leaf['image_id'], parent_soil=soil['image_id'])
        yield row, x
    for soil, tile in soils:
        x = tile.copy()
        phase = rng.uniform(0, 2 * np.pi)
        ridge = (38 + 10 * np.sin(np.arange(96) / 23 + phase)).astype(int)
        sky = rng.integers([120, 155, 180], [190, 215, 256])
        hills = rng.integers([45, 85, 35], [120, 155, 105])
        for j, h in enumerate(ridge):
            x[:h, j] = sky
            x[h:64, j] = hills
        row = record('land:' + soil['image_id'], 'synthetic', 'generated_landscape',
                     CLASSES[HEALTHY], 'synthetic_proxy', 'proxy:land:' + soil['capture_group'])
        row.update(parent_soil=soil['image_id'])
        yield row, x


def profile():
    plan = load_config(PLAN)
    rows = inventory(plan)
    print(NOTICE, Counter((r['origin'], r['label']) for r in rows if not r['reason']))
    print('Ambiguous leaves:', sum(r['origin'] == 'unknown' for r in rows))
    for origin in ('banana', 'enset', 'soil', 'groupA'):
        items = [r for r in rows if r['origin'] == origin and not r['reason']]
        t = perf_counter()
        for r in items[:12]:
            inspect(r)
        print(origin, len(items), 'seconds per hash pair', (perf_counter()-t)/max(1, min(12, len(items))))


if __name__ == '__main__':
    profile()
