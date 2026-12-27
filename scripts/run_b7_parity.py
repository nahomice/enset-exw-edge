"""B7 corrected exploratory replay: six frozen groupA views, twelve F-series slots."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from exw.constants import EXW
from exw.data.fseries import LABELS, MAN, ROOT, digest, pixels, read_rows, require, safe
from exw.data.tiling import extract_tiles
from exw.infer.predictors import softmax

ELIGIBLE = {27, 28, 29, 30, 31, 32}
OTHER = {27, 28, 29}


def operating_point(report):
    try:
        cut = report['cuts']['int8']['1']
        tile, farm = float(cut['tile']), float(cut['farm'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Missing frozen F-series INT8 1% operating point') from exc
    require(0 <= tile <= 1 and 0 <= farm <= 1, 'Invalid probability cutoff')
    return tile, farm


def score_tiles(logits, scale, zero, grid, tile_cut, farm_cut):
    require(logits.dtype == np.int8 and logits.shape == (int(np.prod(grid)), 3) and scale > 0,
            'Expected signed three-class logits for every tile')
    p = softmax((logits.astype(np.float32) - zero) * scale)[:, EXW].astype(float)
    # Preserve nextafter boundaries from exw.eval.fseries.cutoff (float64).
    flagged = p >= tile_cut
    risk = float(flagged.mean())
    return p, dict(n_tiles=len(p), n_flagged=int(flagged.sum()), risk=risk,
                   alert=risk >= farm_cut if farm_cut > 0 else risk > 0,
                   n_clusters=int(ndimage.label(flagged.reshape(grid))[1]))


def load_views(ids, manifest, labels):
    require(ids and set(ids) <= ELIGIBLE, 'IDs 2 and 41 are training views. Use only 27–32.')
    rows = {r['image_id']: r for r in read_rows(manifest)}
    by_id = {int(r['idx']): r for r in read_rows(labels)}
    views = []
    for idx in sorted(ids):
        row = rows[f'raw:{idx}']
        require(row['split'] == 'val' and row['domain'] == 'groupA', 'Not a groupA validation view')
        path = safe(ROOT / row['path'])
        require(path.name == by_id[idx]['filename'] and digest(path) == row['sha256'], 'Image drift')
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            scale = 960 / max(im.size)
            rgb = np.asarray(im.resize(tuple(round(x * scale) for x in im.size), Image.Resampling.BILINEAR))
        tiles, coords, grid = extract_tiles(rgb, 96, 48)
        require(pixels(tiles) == row['unit_sha256'], 'Preprocessing differs from the frozen F input')
        views.append((idx, row, rgb, tiles, coords, grid))
    return views


def heatmap(path, rgb, coords, probability):
    heat = np.zeros(rgb.shape[:2], dtype=np.float32)
    count = np.zeros_like(heat)
    for (x, y), p in zip(coords, probability, strict=True):
        heat[y:y+96, x:x+96] += p
        count[y:y+96, x:x+96] += 1
    alpha = (.45 * heat / np.maximum(count, 1))[..., None]
    overlay = rgb * (1 - alpha) + np.array([255, 0, 0]) * alpha
    Image.fromarray(overlay.astype(np.uint8)).save(path)


def replay(root, slot, views, out, freeze):
    from exw.quantize import make_interpreter, run_int8

    folder = root / 'f_series' / slot
    report = json.loads(safe(folder / 'report.json').read_bytes())
    require(report['id'] == slot and report['freeze'] == freeze, 'Mismatched run ID or freeze')
    model = folder / 'model.tflite'
    if report.get('archive'):
        model = root / 'bakeoff' / report['archive']['slot'] / 'model.tflite'
    require(digest(model) == report['int8_sha256'], f'Wrong model for {slot}')
    require(digest(folder / 'train.csv') == report['train_list'], 'Missing or stale training manifest')
    train = read_rows(folder / 'train.csv')
    for key in ('image_id', 'sha256', 'capture_group'):
        values = {r[key] for r in train}
        require(not any(row[key] in values for _, row, *_ in views), f'{slot}: {key} leakage')
    tile_cut, farm_cut = operating_point(report)
    ref = make_interpreter(model.read_bytes(), True)
    scale, zero = ref.get_output_details()[0]['quantization']
    results = []
    with np.load(safe(folder / 'groupA.npz'), allow_pickle=False) as archive:
        golden = archive['golden']
        require(np.array_equal(golden, archive['int8']), 'Archived golden/reference disagreement')
        keys = np.repeat(archive['ids'], archive['lengths'])
        for idx, row, rgb, tiles, coords, grid in views:
            q = golden[keys == row['image_id']]
            require(np.array_equal(q, run_int8(ref, tiles)), f'{slot}: fresh reference mismatch')
            p, result = score_tiles(q, scale, zero, grid, tile_cut, farm_cut)
            name = f'{slot}_{idx}_heatmap.png'
            heatmap(out / name, rgb, coords, p)
            results.append(dict(image_id=idx, cohort='other_condition' if idx in OTHER else 'presumed_healthy',
                                heatmap=name, **result))
    return dict(slot=slot, arm=report['arm'], seed=report['seed'], model_sha256=report['int8_sha256'],
                tile_cut=tile_cut, farm_cut=farm_cut, results=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, default=ROOT / 'results')
    ap.add_argument('--images', type=Path, default=LABELS)
    ap.add_argument('--ids', default='27,28,29,30,31,32')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/b7_corrected')
    a = ap.parse_args()
    ids = {int(i) for i in a.ids.split(',')}
    root = a.model_dir.absolute()
    if root.name in ('bakeoff', 'f_series'):
        root = root.parent
    freeze = root / 'f_series/freeze.json'
    hashes = json.loads(safe(freeze).read_bytes())['sha256']
    manifest = MAN / 'real_healthy_validation.csv'
    for path in (manifest, a.images.absolute()):
        require(digest(path) == hashes.get(path.relative_to(ROOT).as_posix()), 'Stale labels/manifest')
    views = load_views(ids, manifest, a.images.absolute())
    out = safe(a.out.absolute())
    out.mkdir(parents=True, exist_ok=False)
    runs = [replay(root, f'F{i:02d}', views, out, digest(freeze)) for i in range(1, 13)]
    payload = dict(notice='Single proxy site. Exploratory alerts only; no field accuracy or site CI.',
                   ids=sorted(ids), excluded_training_ids=[2, 41], results=runs)
    (out / 'b7_results.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    for arm in ('A0', 'A1', 'A2', 'A3'):
        for group in ('presumed_healthy', 'other_condition'):
            alerts = [x['alert'] for r in runs if r['arm'] == arm for x in r['results'] if x['cohort'] == group]
            print(arm, group, sum(alerts), '/', len(alerts), 'image-seed alerts')


if __name__ == '__main__':
    main()
