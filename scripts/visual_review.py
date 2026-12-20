"""Fit V01 once or make an offline visual review of one local image from the repo root."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import sklearn
from PIL import Image, ImageOps

from exw.config import load_config
from exw.constants import EXW
from exw.data.cue_scenes import render
from exw.data.fseries import NOTICE, OUT, PLAN, ROOT, digest, pixels, read_rows, require, safe
from exw.data.guard import assert_not_real_test_path
from exw.data.tiling import extract_tiles
from exw.infer import visual
from exw.infer.visual_plate import geometry, render_plate

if __package__:
    from . import bakeoff as cb
else:
    import bakeoff as cb

CONFIG = ROOT / 'configs/experiments/visual_review.yaml'
DEST = ROOT / 'results/visual_review_v1'
MODEL = DEST / 'localizer.joblib'
SPLITS = ('train', 'val', 'holdout')


def backgrounds(n, seed):
    """Allow only hash-verified soil training rows; no access to raw photos or demo labels."""
    freeze = OUT / 'freeze.json'
    cache = OUT / 'negatives.npz'
    train = OUT / 'F07/train.csv'
    source = cb.read_json(OUT / 'F07/report.json')
    require(source['freeze'] == digest(freeze) and source['train_list'] == digest(train),
            'F07 training provenance mismatch')
    require(digest(cache) == cb.read_json(freeze)['sha256']['results/f_series/negatives.npz'],
            'Training cache drift')
    rows = {r['image_id']: r for r in read_rows(train) if r['split'] == 'train'
            and r['origin'] == 'soil' and r['source'] == 'soil_landscape'
            and r['image_id'].startswith('soil:') and r['capture_group'].startswith('proxy:soil:')}
    with np.load(cache, allow_pickle=False) as z:
        choices = np.flatnonzero(z['origin'] == 'soil')
        selected = np.random.default_rng(seed).choice(choices, n, replace=False)
        offsets = np.cumsum(z['lengths']) - z['lengths']
        tiles = z['X'][offsets[selected]]
        parents = [rows[uid] for uid in z['ids'][selected]]
    require(len({r['sha256'] for r in parents}) == n, 'Repeated training background')
    for r, tile in zip(parents, tiles, strict=True):
        require(pixels(tile) == r['unit_sha256'], 'Wrong parent tile')
    return parents, tiles


def scene_plan(config, split, parents=()):
    n = config['scenes'][split]
    require((split == 'train' and len(parents) == n) or (split != 'train' and not parents),
            'Only training scenes can use texture parents')
    specs = []
    for i in range(n):
        seed = np.random.SeedSequence([config['seed'], SPLITS.index(split), i])
        spec = dict(id=f'v01:{split}:{i}', split=split, index=i,
                    seed=int(seed.generate_state(1, dtype=np.uint64)[0]))
        if parents:
            spec['training_parent'] = {k: parents[i][k] for k in
                                       ('image_id', 'sha256', 'unit_sha256', 'capture_group')}
        specs.append(spec)
    return specs


def scenes(specs, config, backgrounds=None):
    for s in specs:
        require((backgrounds is not None) == (s['split'] == 'train'), 'Invalid texture split')
        rgb, mask = render(s['seed'], s['index'], config['width'], config['height'],
                           None if backgrounds is None else backgrounds[s['index']])
        s.update(rgb_sha256=pixels(rgb), mask_sha256=pixels(mask))
        yield rgb, mask


def fit(config):
    require(not DEST.exists(), 'V01 is single-use: results directory already exists')
    require('### V01 ' in cb.LOG.read_text(encoding='utf-8'), 'Missing preregistration')
    parents, tiles = backgrounds(config['scenes']['train'], config['seed'])
    spec = {k: scene_plan(config, k, parents if k == 'train' else ()) for k in SPLITS}
    seeds = [s['seed'] for split in spec.values() for s in split]
    require(len(seeds) == len(set(seeds)), 'Repeated scene seed')
    stage = dict(notice=NOTICE, experiment='V01', config=config, config_sha256=digest(CONFIG),
                 revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                 started=datetime.now(timezone.utc).isoformat(), sklearn=sklearn.__version__,
                 numpy=np.__version__, opencv=cv2.__version__,
                 code={p.relative_to(ROOT).as_posix(): digest(p) for p in [Path(__file__).resolve(),
                       ROOT / 'src/exw/data/cue_scenes.py', ROOT / 'src/exw/infer/visual.py',
                       ROOT / 'src/exw/infer/visual_plate.py']})
    DEST.mkdir(exist_ok=False)
    cb.write_json(DEST / 'started.json', dict(**stage, scenes=spec))
    start = perf_counter()
    model, stage['sampled_pixels'] = visual.fit(scenes(spec['train'], config, tiles), config)
    stage['fit_seconds'] = perf_counter()-start
    joblib.dump(model, MODEL, compress=3)
    stage['model_sha256'] = digest(MODEL)
    stage['cuts'] = visual.calibrate(model, scenes(spec['val'], config))
    cb.write_json(DEST / 'frozen.json', stage)
    print(NOTICE, 'V01 frozen:', stage['model_sha256'], 'cuts', stage['cuts'], flush=True)
    scores = []
    for rgb, truth in scenes(spec['holdout'], config):
        probs = visual.predict(model, rgb)
        mask, marks = visual.localize(probs, stage['cuts'], config['min_area_fraction'])
        scores.append(visual.score_scene(mask, truth, marks))
    hashes = [s['rgb_sha256'] for split in spec.values() for s in split]
    require(len(set(hashes)) == len(hashes), 'Identical rendered scenes')
    cb.write_json(DEST / 'scenes.json', spec)
    summary = visual.summarize(scores, config['bootstrap_draws'], config['seed'])
    elapsed = perf_counter()-start
    cb.write_json(DEST / 'holdout.json', dict(notice=NOTICE, summary=summary, per_scene=scores,
                                              seconds=elapsed, frozen_sha256=digest(DEST/'frozen.json')))
    print(json.dumps(summary, indent=2), 'seconds', elapsed)


def a2(image):
    import tensorflow as tf

    from exw.golden import GoldenModel
    from exw.quantize import make_interpreter

    freeze = cb.read_json(OUT/'freeze.json')
    for path in (PLAN, ROOT/'configs/default.yaml', ROOT/'scripts/bakeoff.py'):
        require(digest(path) == freeze['sha256'][path.relative_to(ROOT).as_posix()], 'F-series drift')
    scale = load_config(PLAN)['long_side'] / max(image.size)
    wh = tuple(round(d*scale) for d in image.size)
    tc = load_config()['tiles']
    if min(wh) < tc['size']:
        raise ValueError('Image too narrow for A2 at its fixed working resolution')
    rgb = np.asarray(image.resize(wh, Image.Resampling.BILINEAR))
    tiles = extract_tiles(rgb, tc['size'], tc['stride'])[0]
    decisions = []
    for seed, name in enumerate(('F07', 'F08', 'F09')):
        folder = OUT / name
        r = cb.read_json(folder / 'report.json')
        require(r['id'] == name and r['arm'] == 'A2' and r['seed'] == seed
                and r['freeze'] == digest(OUT/'freeze.json')
                and digest(folder/'model.keras') == r['keras_sha256']
                and digest(folder/'model.tflite') == r['int8_sha256'], 'Unexpected A2 model')
        model = tf.keras.models.load_model(folder/'model.keras', compile=False)
        blob = (folder/'model.tflite').read_bytes()
        ref = make_interpreter(blob, True)
        cb.check_integer(ref)
        probs, parity, _ = cb.predict(tiles, model, ref, make_interpreter(blob), GoldenModel(blob))
        row = dict(id=name, seed=seed, working_wh=wh, int8_sha256=r['int8_sha256'], parity=parity)
        for backend, p in probs.items():
            cut = r['cuts'][backend]['1']
            flags = p[:, EXW].astype(float) >= cut['tile']
            risk = float(flags.mean())
            row[backend] = dict(cut=cut, n=len(flags), flagged=int(flags.sum()), risk=risk,
                                alert=risk >= cut['farm'] if cut['farm'] > 0 else risk > 0)
        decisions.append(row)
    return decisions


def review(path, config):
    assert_not_real_test_path(path, role='desktop demonstration')
    source = safe(path.absolute())
    require(source.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'), 'Expected a photo')
    stage = cb.read_json(safe(DEST/'frozen.json'))
    require(stage['model_sha256'] == digest(MODEL) and stage['config_sha256'] == digest(CONFIG)
            and stage['sklearn'] == sklearn.__version__, 'Localizer artifact or version mismatch')
    for file, expected in stage['code'].items():
        require(digest(ROOT / file) == expected, 'Localizer code changed since freeze')
    with Image.open(source) as im:
        image = ImageOps.exif_transpose(im).convert('RGB')
    require(min(image.size) >= 96, 'Use a full-size scene, not a tiny crop')
    wh = tuple(round(d * config['width'] / max(image.size)) for d in image.size)
    rgb = np.asarray(image.resize(wh, Image.Resampling.BILINEAR))
    # Only the locally fitted model is accepted; no user-supplied pickle paths.
    forest = joblib.load(MODEL)
    mask, cues = visual.localize(visual.predict(forest, rgb), stage['cuts'], config['min_area_fraction'])
    sha = digest(source)
    report = dict(notice=NOTICE, purpose='visual review only; no diagnosis or supervision',
                  image_sha256=sha, original_wh=image.size, input=source.name, working_wh=wh,
                  coordinates='EXIF-oriented input pixels. Outlines illustrate patches, not plant boxes.',
                  provenance='ai_draft', label_status='suspected', species_note='unknown',
                  source_group='unknown', labeled_by='V01', date=datetime.now(timezone.utc).date().isoformat(),
                  model_sha256=stage['model_sha256'], cuts=stage['cuts'],
                  mask_ids=visual.CUES, marks=[geometry(c, wh, image.size) for c in cues],
                  a2=a2(image))
    folder = safe(DEST / 'reviews' / sha[:16])
    folder.mkdir(parents=True, exist_ok=True)
    render_plate(image, report, safe(folder/'review.png'))
    Image.fromarray(mask).save(safe(folder/'cue_ids.png'))
    safe(folder/'review.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(NOTICE, 'V01', folder)
    print('Marks:', [(m['title'], m['point_px']) for m in report['marks']])
    for row in report['a2']:
        print(row['id'], row['int8'], row['parity'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('fit')
    subs.add_parser('preflight')
    subs.add_parser('review').add_argument('--image', required=True, type=Path)
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, 'Run from repository root')
    safe(DEST)
    config = load_config(CONFIG)
    if args.command == 'fit':
        fit(config)
    elif args.command == 'review':
        review(args.image, config)
    else:
        parents, tiles = backgrounds(config['scenes']['train'], config['seed'])
        start = perf_counter()
        for x, mask in scenes(scene_plan(config, 'train', parents)[:4], config, tiles):
            visual.features(x)
        print('Verified soil parents', len(parents), 'renderer+features seconds per image',
              (perf_counter()-start)/4)


if __name__ == '__main__':
    main()
