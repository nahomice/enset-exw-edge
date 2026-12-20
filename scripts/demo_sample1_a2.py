"""Render sample1 as a demo with all frozen A2 seeds. Never fit or select a model here."""

import json

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from exw.config import load_config
from exw.constants import EXW
from exw.data.fseries import MAN, NOTICE, OUT, PLAN, ROOT, digest, read_rows, require, safe
from exw.data.tiling import extract_tiles
from exw.infer.heatmap import overlay

if __package__:
    from . import bakeoff as cb
else:
    import bakeoff as cb


def decision(scores, cut, shape):
    # Match F-series comparisons, including thresholds just above a tied float32 score.
    mask = scores.astype(np.float64) >= cut['tile']
    risk = float(mask.mean())
    alert = risk >= cut['farm'] if cut['farm'] > 0 else risk > 0
    return dict(cut=cut, flagged=int(mask.sum()), risk=risk, alert=alert,
                clusters=int(ndimage.label(mask.reshape(shape))[1]),
                indices=np.flatnonzero(mask).tolist())


def render(image, coords, report, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12.8, 11.4), facecolor='#f4f7f5')
    fig.text(.027, .955, 'Sample 1   /   A2 inspection flags', fontsize=22, weight='bold',
             color='#132c29')
    fig.text(.027, .925, 'Red tint: overlapping EXW-suspect scores     •     Yellow dots: flagged tile centers'
             '     •     R: fraction of tiles flagged', fontsize=12, color='#334947')
    for i, item in enumerate([None, *report['runs']]):
        ax = fig.add_axes([.027 + .486 * (i % 2), .512 - .435 * (i // 2), .46, .374])
        ax.set_axis_off()
        if item is None:
            ax.imshow(image)
            ax.set_title('Input   /   sample1.png', loc='left', weight='bold', color='#132c29')
            continue
        result = item['int8']
        p = np.asarray(item['int8_probs'])
        ax.imshow(overlay(image, dict(coords=coords, p=p), size=report['size'], alpha=.75))
        centers = coords[result['indices']] + report['size'] / 2
        ax.scatter(*centers.T, s=38, c='#ffed68', edgecolors='#26160d', linewidths=1.1)
        ax.set_title(f"{item['id']}   /   seed {item['seed']}", loc='left', weight='bold',
                     color='#132c29')
        flag = 'Inspect' if result['alert'] else 'No image alert'
        ax.set_title(f"{result['flagged']}/{len(coords)}   ·   R {result['risk']:.1%}   ·   {flag}",
                     loc='right', color='#993d16' if result['alert'] else '#334947', fontsize=11)
    fig.text(.027, .042, 'Visual demo only   /   INT8 reference   /   Frozen synthetic validation cutoffs'
             '   /   Inspection flags are not a diagnosis.', fontsize=11, color='#334947')
    fig.text(.027, .019, NOTICE, fontsize=10, color='#506963')
    fig.savefig(path, dpi=135)


def main():
    import tensorflow as tf

    from exw.golden import GoldenModel
    from exw.quantize import make_interpreter

    source = safe(ROOT / 'data/raw/sample1.png')
    output = safe(ROOT / 'results/real_samples')
    frozen = cb.read_json(OUT / 'freeze.json')
    for path in (PLAN, MAN / 'all_sources.csv', cb.PLAN, ROOT / 'scripts/bakeoff.py',
                 ROOT / 'configs/default.yaml'):
        require(digest(path) == frozen['sha256'][path.relative_to(ROOT).as_posix()], 'Freeze drift')
    row = next(r for r in read_rows(MAN/'all_sources.csv') if r['image_id'] == 'raw:103')
    require(row['source'] == 'web_demo' and row['split'] == 'excluded'
            and row['sha256'] == digest(source), 'Unexpected demo image')
    plan = load_config(PLAN)
    config = load_config(ROOT / 'configs/default.yaml')['tiles']
    size, stride = config['size'], config['stride']
    with Image.open(source) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        scale = plan['long_side'] / max(rgb.size)
        wh = tuple(round(v * scale) for v in rgb.size)
        image = np.asarray(rgb.resize(wh, Image.Resampling.BILINEAR))
    tiles, coords, shape = extract_tiles(image, size, stride)
    report = dict(notice=NOTICE, purpose='web_demo only', image_id=row['image_id'],
                  sha256=row['sha256'], revision=frozen['revision'], input_wh=rgb.size,
                  working_wh=wh, size=size, stride=stride, n=len(tiles), grid=shape,
                  coords=coords.tolist(), runs=[])
    print(NOTICE, 'demo', wh, shape, len(tiles))
    for seed, name in enumerate(('F07', 'F08', 'F09')):
        folder = OUT / name
        run = cb.read_json(folder / 'report.json')
        require(run['arm'] == 'A2' and run['seed'] == seed and run['id'] == name and
                run['freeze'] == digest(OUT/'freeze.json'), 'Unexpected run')
        for file, field in [('model.keras', 'keras_sha256'), ('model.tflite', 'int8_sha256'),
                            ('train.csv', 'train_list'), ('val.csv', 'val_list')]:
            require(digest(folder / file) == run[field], f'Changed {name}/{file}')
        for file in ('train.csv', 'val.csv'):
            require(all(r['image_id'] != row['image_id'] and r['source'] != 'web_demo'
                        for r in read_rows(folder/file)), 'Unexpected demo membership')
        model = tf.keras.models.load_model(folder/'model.keras', compile=False)
        blob = (folder/'model.tflite').read_bytes()
        ref = make_interpreter(blob, True)
        cb.check_integer(ref)
        p, parity, _ = cb.predict(tiles, model, ref, make_interpreter(blob), GoldenModel(blob))
        item = dict(id=name, seed=seed, int8_sha256=run['int8_sha256'], parity=parity)
        for b in ('fp32', 'int8', 'golden'):
            item[b] = decision(p[b][:, EXW], run['cuts'][b]['1'], shape)
        print(name, {b: (item[b]['flagged'], item[b]['clusters'], item[b]['alert'])
                     for b in p}, parity)
        item['int8_probs'] = p['int8'].tolist()
        report['runs'].append(item)
    render(image, coords, report, output/'sample1_a2.png')
    (output/'sample1_a2.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
