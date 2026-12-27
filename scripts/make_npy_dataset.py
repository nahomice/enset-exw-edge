#!/usr/bin/env python
"""Generate a new grouped synthetic NPY dataset. Reserve both shift styles before tiling."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from exw.config import load_config
from exw.data.dataset import build_split_tiles, load_image
from exw.data.guard import assert_not_real_test_path
from exw.data.manifest import build_synthetic_manifest, load_annotations
from exw.data.splits import verify_npy_splits
from exw.data.synthetic import STYLES


def generate(args, work):
    out = args.out
    assert_not_real_test_path(out, role='synthetic export')
    if not 4 <= args.n_styles <= len(STYLES):
        raise ValueError('Use 4 or 5 distinct styles; the last two are reserved')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose an empty output, already populated: {out}')
    cfg = load_config(args.config)
    cfg['seed'] = args.seed
    cfg['paths']['data_dir'] = str(work)
    cfg['synthetic'].update(n_sites=args.n_sites, n_styles=args.n_styles,
                            holdout_styles=[args.n_styles - 2], validation_styles=[args.n_styles - 1])
    df = build_synthetic_manifest(cfg)
    ann = load_annotations(work)
    rng = np.random.default_rng(args.seed)
    for kind in ('tiles', 'scenes'):
        (out / kind).mkdir(parents=True, exist_ok=True)
    df[['image_id', 'site_id', 'farm_id', 'style', 'split']].to_csv(out / 'groups.csv', index=False)
    classes = {'healthy': 0, 'other_condition': 1, 'exw_suspect': 2}
    counts = {}
    for split in ('train', 'val', 'val_shift', 'test', 'test_shift'):
        d = build_split_tiles(cfg, split, seed=args.seed)
        n = min(args.cap_train if split == 'train' else args.cap_eval, len(d['y']))
        if n < 1:
            raise ValueError(f'Empty {split} split; increase site count')
        selected = np.sort(rng.choice(len(d['y']), size=n, replace=False))
        for key, dtype in [('X', np.uint8), ('y', np.int8), ('xy', np.int32), ('image_id', 'U32')]:
            np.save(out / 'tiles' / f'{split}_{key}.npy', d[key][selected].astype(dtype, copy=False))
        counts[split] = np.bincount(d['y'][selected], minlength=3).tolist()
        del d
        if split == 'train':
            continue
        subset = df[df['split'] == split]
        # Preserve the test protocol's class proportions, filling any shortfall without repeats.
        chosen = []
        for label, frac in [('exw_suspect', .375), ('other_condition', .25), ('healthy', .375)]:
            pool = subset[subset.farm_label == label]
            take = min(len(pool), round(frac * args.scenes_per_split), args.scenes_per_split - len(chosen))
            chosen.extend(pool.sample(take, random_state=args.seed).index)
        rest = subset.drop(chosen)
        chosen.extend(rest.sample(min(len(rest), args.scenes_per_split - len(chosen)), random_state=args.seed).index)
        sel = df.loc[chosen]
        prefix = out / 'scenes'
        np.save(prefix / f'{split}_X.npy', np.stack([load_image(work, p) for p in sel.path]))
        np.save(prefix / f'{split}_y_farm.npy', sel.farm_label.map(classes).to_numpy(np.int8))
        np.save(prefix / f'{split}_farm_id.npy', sel.farm_id.to_numpy(np.int32))
        np.save(prefix / f'{split}_image_id.npy', sel.image_id.to_numpy(dtype='U32'))
        boxes = {i: ann[i]['boxes'] for i in sel.image_id}
        (prefix / f'{split}_boxes.json').write_text(json.dumps(boxes), encoding='utf-8')
    summary = dict(seed=args.seed, synthetic=cfg['synthetic'], tiles=cfg['tiles'],
                   sites=verify_npy_splits(out), tile_class_counts=counts)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--out', type=Path, default=Path('data/data_npy_v3'))
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--n-sites', type=int, default=60)
    ap.add_argument('--n-styles', type=int, default=5)
    ap.add_argument('--cap-train', type=int, default=3000)
    ap.add_argument('--cap-eval', type=int, default=1500)
    ap.add_argument('--scenes-per-split', type=int, default=40)
    args = ap.parse_args()
    with TemporaryDirectory(prefix='exw_npy_') as work:
        generate(args, Path(work))


if __name__ == '__main__':
    main()
