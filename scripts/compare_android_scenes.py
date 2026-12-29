"""Select on development farms, then audit the exported Android profile on fresh Tier-0 farms.

Run from the repository root. The optional two example PNGs are development regressions,
never test observations. Each generated observation is a separate synthetic farm.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from exw.data.synthetic import make_farm, render_scene
from exw.data.tiling import extract_tiles
from exw.infer.predictors import softmax
from exw.quantize import make_interpreter

ROOT = Path('results')
CFG = {'width': 960, 'height': 720, 'plant_scale': 1.875}
ASSET = Path('android/app/src/main/assets/model_int8.tflite')
MANIFEST = Path('android/parity/golden/manifest.json')


def candidates():
    for name in ('nano', 'small', 'base', 'wide', 'k5', 'deep'):
        yield name, ROOT / 'models_comparison' / name / 'model_seed0_int8.tflite'
    yield 'v3_strong', ROOT / 'v3_strong/base/model_seed0_int8.tflite'
    for n in range(7, 13):
        yield f'F{n:02}', ROOT / f'f_series/F{n:02}/model.tflite'
    for seed in range(3):
        yield f'real_v1_s{seed}', ROOT / f'real_v1/seed_{seed}/model.tflite'


def farms(test, final=False):
    # Two positive farms, one healthy and one with look-alike conditions per block.
    # Retain the farm's label even if some plants are hidden in this particular view.
    rng = np.random.default_rng(5170429 if final else 817236 if test else 316741)
    for style in range(5):
        for i in range(60 if final else 40 if test else 20):
            kind = ('exw', 'exw', 'healthy', 'other')[i % 4]
            seed, view = rng.integers(2**32, size=2).tolist()
            farm = make_farm(seed, style, kind, seed, CFG)
            rgb, _ = render_scene(farm, 0, CFG, view)
            yield style, farm['label'] == 'exw_suspect', rgb


def stress(rgb):
    # A paired colour shift; do not count this as an additional independent farm.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[:, :, 1] = np.minimum(255, hsv[:, :, 1] * 1.35)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def limit_saturation(rgb, cap, max_gain=1.0):
    """Same quarter-grid sample, integer HSV saturation and Q8 scale as Android."""
    if cap is None:
        return rgb
    sample = rgb[::4, ::4].astype(np.int32)
    high = sample.max(axis=2)
    mean = (255 * (high - sample.min(axis=2)) // np.maximum(high, 1)).mean() / 255
    if mean == 0 or (mean <= cap and max_gain == 1.0):
        return rgb
    scale = round(256 * min(max_gain, cap / mean))
    pixels = rgb.astype(np.int32)
    peak = pixels.max(axis=2, keepdims=True)
    return np.maximum(0, peak - ((peak - pixels) * scale + 128) // 256).astype(np.uint8)


def predict(blob, scenes, cap=None, max_gain=1.0):
    it = make_interpreter(blob)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    if inp['dtype'] != np.int8 or inp['quantization'] != (1 / 128, 0):
        raise ValueError('Model does not match Android input contract')
    scale, zero = out['quantization']
    predictions = []
    for rgb in scenes:
        tiles = extract_tiles(limit_saturation(rgb, cap, max_gain), 96, 48)[0]
        signed = np.bitwise_xor(tiles, 128).view(np.int8)
        logits = np.empty((len(tiles), 3), dtype=np.float32)
        for i in range(len(tiles)):
            it.set_tensor(inp['index'], signed[i:i+1])
            it.invoke()
            logits[i] = it.get_tensor(out['index'])[0]
        predictions.append(softmax((logits - zero) * scale)[:, 0])
    return np.stack(predictions)


def counts(truth, alerts):
    tp = int(np.sum(truth & alerts))
    tn = int(np.sum(~truth & ~alerts))
    fn = int(truth.sum()) - tp
    fp = len(truth) - tp - tn - fn
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, accuracy=(tp + tn) / len(truth),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp))


def compare(example_dir, truth, scenes):
    for name in ('synthetic_healthy.png', 'synthetic_exw_cue.png'):
        with Image.open(example_dir / name) as im:
            if im.size != (960, 720):
                raise ValueError('Expected original 960x720 examples')
            scenes.append(np.asarray(im.convert('RGB')))
    n = len(truth)
    best = []
    # Original screen, then colour-correction follow-up on selected models.
    trials = [(name, path, None) for name, path in candidates()]
    trials += [(name, path, cap) for name, path in candidates()
               if name in ('small', 'v3_strong', 'F11', 'real_v1_s0') for cap in (.46, .50)]
    for name, path, cap in trials:
        blob = path.read_bytes()
        scores = predict(blob, scenes, cap)
        report = json.loads(path.with_name('report.json').read_text(encoding='utf-8'))
        cuts = report.get('cuts', {}).get('int8', {}).get('1', {})
        frozen = (cuts.get('tile', .5), cuts.get('farm', .05))
        options = [(t, f) for t in (.5, .7, .85, .95, .99)
                   for f in (.01, .02, .03, .04, .05, .075, .10)]
        if cap is None:
            options.insert(0, frozen)
        else:
            options = [(t, f) for t in (.5, .6, .7, .75, .8, .85, .9, .95, .99)
                       for f in (.01, .015, .02, .025, .03, .04, .05, .075, .1)]
        rows = []
        for tile, farm in options:
            risk = (scores >= tile).mean(axis=1)
            healthy, cue = risk[-2:]
            metrics = [counts(truth, r > farm) for r in (risk[:n], risk[n:2*n])]
            rates = [m[key] for m in metrics for key in ('sensitivity', 'specificity')]
            # Demand two tiles' clearance either side of the boundary on the known regressions.
            eligible = healthy + 2 / 266 <= farm < cue - 2 / 266
            rank = (eligible, min(rates), sum(rates), (tile, farm) == frozen)
            rows.append((rank, f'{name} cap={cap}', tile, farm, healthy, cue, *rates))
        winner = max(rows, key=lambda row: row[0])
        best.append(winner)
        for label, row in [('archived/default', rows[0]), ('development', winner)]:
            if cap is not None and label == 'archived/default':
                continue
            print(row[1], label, 'eligible' if row[0][0] else 'fails examples',
                  ' '.join(f'{v:.4f}' for v in row[2:]), flush=True)
    print('Selected (rank, model, tile, farm, examples, sensitivity/specificity x2):',
          max(best, key=lambda row: row[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--development', type=Path, metavar='EXAMPLE_DIR')
    group.add_argument('--test-export', action='store_true')
    group.add_argument('--check-muted', action='store_true', help='Development only: compare muted colour correction')
    group.add_argument('--final-audit', action='store_true', help='Independent second-stage audit')
    args = parser.parse_args()
    styles, truth, images = zip(*farms(args.test_export, args.final_audit), strict=True)
    styles, truth = np.asarray(styles), np.asarray(truth)
    if args.development:
        compare(args.development, truth, [*images, *map(stress, images)])
        return
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    blob = ASSET.read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest['model_sha256']:
        raise ValueError('Staged model does not match manifest')
    rule = manifest['decision']
    print(manifest['model_sha256'], rule)
    if args.check_muted:
        for name, scenes in [('native', images), ('saturation x1.35', map(stress, images))]:
            risk = (predict(blob, scenes, .46, 1.35) >= .60).mean(axis=1)
            print('Development: boost up to 1.35', name, counts(truth, risk > .025))
        return
    for name, scenes in [('native', images), ('saturation x1.35', map(stress, images))]:
        scores = predict(blob, scenes, rule['mean_saturation_cap'], rule.get('max_gain', 1.0))
        risk = (scores >= rule['tile_threshold']).mean(axis=1)
        alerts = risk > rule['farm_threshold']
        print(name, counts(truth, alerts))
        for style in np.unique(styles):
            mask = styles == style
            print('style', style, counts(truth[mask], alerts[mask]))


if __name__ == '__main__':
    main()
