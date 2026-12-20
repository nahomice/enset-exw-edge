"""Controlled recipe comparison. Run from the repo root with its venv.

prepare; run 1 1; run 2 11; run 12 20; summary. Every fit needs a matching
advance entry in the experiment log. Output directories are single-use slots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from exw.config import load_config
from exw.constants import EXW, IGNORE
from exw.data.guard import assert_not_real_test_path
from exw.data.labels import tile_labels
from exw.data.synthetic import boxes_from_plants, make_farm, render_scene
from exw.data.tiling import extract_tiles
from exw.eval.bakeoff import (
    DOMAINS,
    METRICS,
    at_threshold,
    compare,
    farm_bootstrap,
    finalists,
    interval,
    operating_point,
    tile_bootstrap,
)
from exw.eval.metrics import choose_threshold, exw_tile_auc, tile_metrics

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'configs/experiments/bakeoff.yaml'
OUT = ROOT / 'results/bakeoff'
LOG = ROOT / 'docs/EXPERIMENT_LOG.md'
SPLIT = ROOT / 'data/data_npy/tiles'
BACKENDS = ('fp32', 'int8', 'golden')


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fingerprint(arrays):
    h = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        h.update(f'{key}:{value.dtype}:{value.shape}'.encode())
        h.update(np.ascontiguousarray(value).view(np.uint8))
    return h.hexdigest()


def load_tiles(split):
    if split not in ('train', 'val'):
        raise ValueError('Only train and val arrays are inputs')
    data = {}
    for name in ('X', 'y', 'image_id'):
        path = SPLIT / f'{split}_{name}.npy'
        assert_not_real_test_path(path)
        data[name] = np.load(path, allow_pickle=False)
    ids = [re.fullmatch(r'syn_s(\d+)_f(\d+)_v\d+', str(i)) for i in data['image_id']]
    if not all(ids):
        raise ValueError('Unrecognized synthetic image ID')
    data['site'] = np.array([int(m[1]) for m in ids])
    data['farm'] = np.array([int(m[2]) for m in ids])
    return data


def new_validation(plan, cfg):
    """Fresh sites assigned to unboxed farm val or boxed val_shift BEFORE tiling."""
    sc, spec = cfg['synthetic'], plan['validation']
    rng = np.random.default_rng(plan['data_seed'])
    n = spec['scenes_per_domain']
    farm_tiles, farm_y, shifted, labels, sites = [], [], [], [], []
    farm_sites = np.arange(10000, 10000 + n)
    for i in range(2 * n):
        site = 10000 + i
        kind = ('exw', 'other', 'exw', 'healthy')[i % 4]
        farm = make_farm(site, i % 3, kind, int(rng.integers(2**31)), sc)
        image, visible = render_scene(farm, 0, sc, int(rng.integers(2**31)))
        if i < n:
            farm_tiles.append(extract_tiles(image, 96, 48)[0])
            farm_y.append(int(farm['label'] == 'exw_suspect'))
            continue
        image = (image / 255.0) ** spec['shift_gamma'] * spec['shift_rgb'] * 255.0
        tiles, xy, _ = extract_tiles(np.clip(np.rint(image), 0, 255).astype(np.uint8), 96, 48)
        y = tile_labels(xy, boxes_from_plants(visible, sc, rng), 96)
        keep = y != IGNORE
        shifted.append(tiles[keep])
        labels.append(y[keep])
        sites.append(np.full(keep.sum(), site))
    y = np.concatenate(labels)
    idx = np.sort(rng.choice(len(y), spec['shift_tile_cap'], replace=False))
    return dict(val_shift=dict(X=np.concatenate(shifted)[idx], y=y[idx],
                               site=np.concatenate(sites)[idx]),
                farm_val=dict(X=np.stack(farm_tiles), y=np.array(farm_y), site=farm_sites))


def validated_data(plan, cfg, prepare=False):
    data = {s: load_tiles(s) for s in ('train', 'val')}
    if prepare:
        data.update(new_validation(plan, cfg))
    else:
        for s in ('val_shift', 'farm_val'):
            path = OUT / f'{s}.npz'
            assert_not_real_test_path(path)
            with np.load(path, allow_pickle=False) as arrays:
                data[s] = dict(arrays)
    used_sites, used_farms, metadata = set(), set(), {}
    for split, d in data.items():
        x, y = d['X'], d['y']
        sites, farms = set(d['site']), set(d.get('farm', d['site']))
        if sites & used_sites or farms & used_farms:
            raise ValueError('Site/farm overlap across splits')
        used_sites.update(sites)
        used_farms.update(farms)
        farm = split == 'farm_val'
        if (x.dtype != np.uint8 or x.shape[-3:] != (96, 96, 3) or len(x) != len(y)
                or x.ndim != (5 if farm else 4) or len(d['site']) != len(y)
                or set(y) != set(range(2 if farm else 3))):
            raise ValueError(f'Invalid {split} arrays, labels, or missing class')
        metadata[split] = dict(shape=list(x.shape), counts=np.bincount(y).tolist(),
                               sites=len(sites), farms=len(farms), sha256=fingerprint(d))
    for path in (PLAN, ROOT / plan['base'], Path(__file__), ROOT / 'src/exw/eval/bakeoff.py'):
        key = 'scripts/bakeoff.py' if path == Path(__file__) else path.name
        metadata[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata['base_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if prepare:
        OUT.mkdir(exist_ok=False)
        for s in ('val_shift', 'farm_val'):
            np.savez(OUT / f'{s}.npz', **data[s])
        write_json(OUT / 'manifest.json', metadata)
        print(json.dumps(metadata, indent=2))
    elif metadata != read_json(OUT / 'manifest.json'):
        raise ValueError('Input, plan, code or revision changed between runs')
    return data


def fit(data, cfg, recipe, seed, out):
    import tensorflow as tf

    from exw.models.tilecnn import preprocess, tilecnn_base
    from exw.train import class_weights

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = tilecnn_base(size=96)
    bn = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
    if model.count_params() != 49827 or not bn or any(layer.momentum != 0.9 for layer in bn):
        raise ValueError('Unexpected model or BatchNorm momentum')
    train, val, tc = data['train'], data['val'], cfg['train']
    y = train['y'].astype(np.int32)
    weights = np.array(list(class_weights(y).values())) ** recipe['weight_power']
    weights /= weights[y].mean()

    def augment(x, label, w):
        # Same random draws for a given seed, even when an amplitude is zero.
        x = tf.image.random_flip_left_right(x)
        x += tf.random.normal(tf.shape(x), stddev=recipe['noise'])
        u = tf.random.uniform([tf.shape(x)[0], 1, 1, 5], -1., 1.)
        x += u[..., :1] * recipe['brightness']
        x += (x - tf.reduce_mean(x, (1, 2), keepdims=True)) * u[..., 1:2] * recipe['contrast']
        x += (x + 1.) * u[..., 2:] * recipe['gain']
        return tf.clip_by_value(x, -1., 127 / 128), label, w

    batch = tc['batch_size']
    ds = tf.data.Dataset.from_tensor_slices((preprocess(train['X']), y, weights[y].astype('f')))
    ds = ds.shuffle(len(y), seed=seed).batch(batch).map(augment).prefetch(1)
    va = tf.data.Dataset.from_tensor_slices((preprocess(val['X']), val['y'].astype(np.int32)))
    model.compile(optimizer=tf.keras.optimizers.Adam(recipe['lr'], weight_decay=recipe['decay']),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=tc['patience'],
                                             restore_best_weights=True)
    hist = model.fit(ds, validation_data=va.batch(batch), epochs=tc['epochs'],
                     verbose=0, callbacks=[early]).history
    model.save(out / 'model.keras')
    write_json(out / 'history.json', hist)
    return model, dict(epochs=len(hist['loss']), best_epoch=int(np.argmin(hist['val_loss'])) + 1,
                       weights=weights.tolist(), params=model.count_params(), momentum=bn[0].momentum)


def check_integer(ref):
    compute = {'CONV_2D', 'DEPTHWISE_CONV_2D', 'AVERAGE_POOL_2D', 'RESHAPE', 'FULLY_CONNECTED'}
    ops = ref._get_ops_details()
    names = {o['op_name'] for o in ops}
    extra = names - compute - {'SHAPE', 'STRIDED_SLICE', 'PACK'}
    if extra:
        raise ValueError(f'STOP: unexpected exported ops: {extra}')
    tensors = {t['index']: t for t in ref.get_tensor_details()}
    inp, out = ref.get_input_details()[0], ref.get_output_details()[0]
    if (inp['quantization'] != (1 / 128, 0) or inp['dtype'] != np.int8 or out['dtype'] != np.int8
            or any(not np.issubdtype(t['dtype'], np.integer) for t in tensors.values())):
        raise ValueError('Invalid INT8 contract')
    for op in ops:
        if op['op_name'] in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED'):
            w = tensors[op['inputs'][1]]
            channels = tensors[op['outputs'][0]]['shape'][-1]
            if w['dtype'] != np.int8 or len(w['quantization_parameters']['scales']) != channels:
                raise ValueError('Expected INT8 per-channel weights')
    return sorted(names)


def predict(x, model, ref, opt, golden):
    from exw.infer.predictors import softmax
    from exw.models.tilecnn import preprocess
    from exw.quantize import dequantize_output, run_int8

    x = x.reshape(-1, 96, 96, 3)
    fp = np.concatenate([model(preprocess(x[i:i + 64]), training=False).numpy()
                         for i in range(0, len(x), 64)])
    q = run_int8(ref, x)
    optimized = run_int8(opt, x)
    gold = golden.forward_tiles(x)
    parity = dict(n=len(x), fp32_int8_disagree=int((fp.argmax(1) != q.argmax(1)).sum()),
                  golden_mismatched_logits=int((q != gold).sum()),
                  golden_max_lsb=int(abs(q.astype(int) - gold).max()),
                  optimized_max_lsb=int(abs(q.astype(int) - optimized).max()),
                  optimized_class_disagree=int((optimized.argmax(1) != q.argmax(1)).sum()))
    p = dict(fp32=softmax(fp), int8=softmax(dequantize_output(ref, q)),
             golden=softmax(dequantize_output(ref, gold)))
    return p, parity, dict(fp32=fp, int8=q, optimized=optimized, golden=gold)


def evaluate(model, blob, data, plan, cfg, out, report):
    from exw.golden import GoldenModel
    from exw.quantize import make_interpreter

    ref = make_interpreter(blob, True)
    report['ops'] = check_integer(ref)
    opt, golden = make_interpreter(blob, False), GoldenModel(blob)
    boot, report['eligible'] = {}, True
    for k, split in enumerate((*DOMAINS, 'farm_val')):
        d = data[split]
        y, sites = d['y'], d['site']
        p, parity, raw = predict(d['X'], model, ref, opt, golden)
        np.savez(out / f'{split}.npz', y=y, site=sites, **raw)
        row = report[split] = dict(parity=parity)
        if parity['golden_mismatched_logits'] or parity['optimized_max_lsb'] > 2:
            report['eligible'] = False
        args = sites, plan['bootstrap_draws'], plan['bootstrap_seed'] + k
        for backend, probs in p.items():
            scores = probs[:, EXW].astype(np.float64)
            key = f'{split}_{backend}'
            exact = backend == 'golden' and parity['golden_mismatched_logits'] == 0
            if split == 'farm_val':
                tile_cut = report['val'][backend]['operating_point']['threshold']
                risk = (scores >= tile_cut).reshape(len(y), -1).mean(1)
                boot[key] = (boot['farm_val_int8'] if exact else farm_bootstrap(y, risk, *args))
                row[backend] = dict(tile_cut=tile_cut, risk=risk.tolist(),
                                    farm_cut=float(choose_threshold(risk, y)),
                                    auc=float(roc_auc_score(y, risk)), **interval(boot[key]))
                continue
            m = row[backend] = tile_metrics(y, probs)
            m['exw_auc'] = exw_tile_auc(y, probs)
            m['operating_point'] = operating_point(y, scores)
            if split == 'val_shift':
                frozen = report['val'][backend]['operating_point']['threshold']
                m['at_val_threshold'] = at_threshold(y, scores, frozen)
            boot[key] = (boot[f'{split}_int8'] if exact else tile_bootstrap(y, probs, *args))
            m['bootstrap'] = {name: interval(boot[key][:, j]) for j, name in enumerate(METRICS)}
        if split in DOMAINS:
            row['drop_pp'] = 100 * (row['fp32']['macro_f1'] - row['int8']['macro_f1'])
            if row['drop_pp'] > cfg['quant']['max_drop_pp']:
                report['eligible'] = False
    np.savez(out / 'bootstrap.npz', **boot)


def slot(i):
    if not 1 <= i <= 20:
        raise ValueError('Outside the 20-run budget')
    return OUT / f'CB{i:02d}'


def preregistered(i, name, seed):
    prefix = f'| CB{i:02d} | {name} | {seed} | '
    rows = [s for s in LOG.read_text(encoding='utf-8').splitlines() if s.startswith(prefix)]
    if len(rows) != 1 or not rows[0][len(prefix):].strip(' |'):
        raise ValueError(f'Missing unique preregistration: {prefix}')
    return rows[0]


def schedule(plan, confirm):
    jobs = [(name, plan['screen_seed']) for name in plan['recipes']]
    if len(jobs) != 11 or plan['confirmation_seeds'] != [0, 1, 2]:
        raise ValueError('Invalid run budget')
    if confirm:
        selected = finalists([read_json(slot(i) / 'report.json') for i in range(1, 12)])
        print('Confirmation:', selected, flush=True)
        jobs.extend((name, seed) for name in selected for seed in plan['confirmation_seeds'])
    return jobs


def run(plan, cfg, start, end):
    import tensorflow as tf

    from exw.pipeline import calibration_tiles
    from exw.quantize import convert_int8

    if not 1 <= start <= end <= 20 or start <= 11 < end:
        raise ValueError('Use screen 1..11 or confirmation 12..20')
    jobs = schedule(plan, start > 11)
    for i in range(1, end + 1):
        if i < start and not (slot(i) / 'report.json').is_file():
            raise ValueError(f'Missing preceding run {i}')
        if i >= start and slot(i).exists():
            raise ValueError(f'Slot {i} already consumed')
        preregistered(i, *jobs[i - 1])
    data = validated_data(plan, cfg)
    for i in range(start, end + 1):
        name, seed = jobs[i - 1]
        out = slot(i)
        recipe = plan['defaults'] | plan['recipes'][name]
        report = dict(id=out.name, recipe=name, seed=seed, overrides=recipe,
                      started=datetime.now(timezone.utc).isoformat(), tensorflow=tf.__version__,
                      numpy=np.__version__, preregistration=preregistered(i, name, seed),
                      manifest=read_json(OUT / 'manifest.json'))
        out.mkdir(exist_ok=False)
        write_json(out / 'started.json', report)
        print(out.name, name, seed, flush=True)
        t0 = perf_counter()
        model, report['train'] = fit(data, cfg, recipe, seed, out)
        report['fit_seconds'] = perf_counter() - t0
        calib = calibration_tiles(cfg, data['train'], seed)
        blob = convert_int8(model, calib, out / 'model.tflite', model_name='base')
        report['calibration_n'] = len(calib)
        report['model_sha256'] = hashlib.sha256(blob).hexdigest()
        evaluate(model, blob, data, plan, cfg, out, report)
        report['seconds'] = perf_counter() - t0
        write_json(out / 'report.json', report)
        print(compact(report), flush=True)
    if end == 11:
        schedule(plan, True)


def compact(r):
    values = [r['id'], r['recipe'], str(r['seed']), str(r['train']['epochs'])]
    for split in DOMAINS:
        d = r[split]
        op = d['int8']['operating_point']
        values += [f"{d[b]['macro_f1']:.5f}" for b in BACKENDS]
        values += [f"{op['tp']}/{op['positives']}", f"{op['fp']}/{op['negatives']}"]
    frozen = r['val_shift']['int8']['at_val_threshold']
    parity = [r[s]['parity'] for s in (*DOMAINS, 'farm_val')]
    values += [f"{frozen['recall']:.5f}", f"{frozen['fpr']:.5f}",
               str(sum(p['fp32_int8_disagree'] for p in parity)),
               str(sum(p['golden_mismatched_logits'] for p in parity)),
               str(max(p['optimized_max_lsb'] for p in parity)), str(r['eligible']),
               f"{r['seconds']:.1f}"]
    return ' | '.join(values)


def summary(plan):
    jobs = schedule(plan, True)
    reports, draws = [], []
    print('ID | recipe | seed | epochs | val: FP/Q/G F1 | TP/P | FP/N | shift: FP/Q/G F1 | '
          'TP/P | FP/N | transferred recall | transferred FPR | FP-Q disagreements | '
          'G-Q logit mismatches | opt max LSB | eligible | seconds')
    for i, job in enumerate(jobs, 1):
        r = read_json(slot(i) / 'report.json')
        if (r['recipe'], r['seed']) != job or r['manifest'] != read_json(OUT / 'manifest.json'):
            raise ValueError('Unpaired experiment')
        print(compact(r))
        if i >= 12:
            reports.append(r)
            with np.load(slot(i) / 'bootstrap.npz', allow_pickle=False) as b:
                draws.append(dict(b))
    results = {}
    for split in (*DOMAINS, 'farm_val'):
        for backend in BACKENDS:
            key = f'{split}_{backend}'
            boot = np.stack([b[key] for b in draws]).reshape(3, 3, plan['bootstrap_draws'], -1)
            rows = [r[split][backend] for r in reports]
            if split == 'farm_val':
                points, fields = [[m['auc']] for m in rows], ('auc',)
            else:
                points = [[m['macro_f1'], m['operating_point']['recall'],
                           m['operating_point']['fpr']] for m in rows]
                fields = METRICS
            for j, field in enumerate(fields):
                values = np.array(points)[:, j].reshape(3, 3)
                stats = compare(values, boot[..., j], plan['bootstrap_seed'] + 10)
                for r, stat in zip(reports[::3], stats, strict=True):
                    results.setdefault(r['recipe'], {})[f'{key}_{field}'] = stat
                    if backend == 'int8' and field != 'achieved_fpr':
                        print(r['recipe'], key, field, json.dumps(stat))
    path = OUT / 'comparison.json'
    if path.exists():
        if read_json(path) != results:
            raise ValueError('Summary differs from previous results')
    else:
        write_json(path, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('prepare')
    batch = sub.add_parser('run')
    batch.add_argument('start', type=int)
    batch.add_argument('end', type=int)
    sub.add_parser('summary')
    args = parser.parse_args()
    assert_not_real_test_path(OUT)
    if Path.cwd().resolve() != ROOT or OUT.resolve() != OUT:
        raise ValueError('Run at the repository root with a local results directory')
    plan = load_config(PLAN)
    cfg = load_config(plan['base'])
    if args.action == 'prepare':
        validated_data(plan, cfg, prepare=True)
    elif args.action == 'run':
        run(plan, cfg, args.start, args.end)
    else:
        summary(plan)


if __name__ == '__main__':
    main()
