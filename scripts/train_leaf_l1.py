#!/usr/bin/env python
"""L1: leaf-only ablation on the frozen grouped F-series partitions (one input per file)."""

import argparse
import json
from pathlib import Path

import numpy as np

from exw.config import load_config
from exw.data.fseries import OUT, ROOT, digest, require, safe
from exw.eval.metrics import exw_tile_auc, tile_metrics
from exw.infer.predictors import KerasPredictor, TflitePredictor, probs
from exw.pipeline import calibration_tiles
from exw.quantize import convert_int8
from exw.train import train_one


def leaf_data():
    freeze = json.loads(safe(OUT / 'freeze.json').read_bytes())
    data = {}
    groups = set()
    for domain in ('leaves', 'enset', 'banana'):
        path = OUT / f'{domain}.npz'
        require(digest(path) == freeze['sha256'][path.relative_to(ROOT).as_posix()], 'Stale leaf cache')
        with np.load(path, allow_pickle=False) as z:
            d = data[domain] = dict(z)
        require(np.all(d['lengths'] == 1) and len(d['X']) == len(d['y']), 'Expected one tile per leaf')
        require(not groups.intersection(d['groups']), 'Cross-domain leaf group')
        groups.update(d['groups'])
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--out', type=Path, default=Path('results/leaf_l1'))
    args = ap.parse_args()
    if args.epochs < 1 or len(set(args.seed)) != len(args.seed):
        ap.error('Use positive epochs and distinct seeds')
    import tensorflow as tf

    cfg = load_config()
    cfg['train']['epochs'] = args.epochs
    data = leaf_data()
    train = data.pop('leaves')
    val = {k: np.concatenate([d[k] for d in data.values()]) for k in ('X', 'y')}
    for seed in args.seed:
        out = safe(args.out.absolute() / f'seed_{seed}')
        out.mkdir(parents=True, exist_ok=False)
        tf.keras.backend.clear_session()
        tf.config.experimental.enable_op_determinism()
        info = train_one(cfg, train, val, seed, out, model_name='base')
        model = tf.keras.models.load_model(out / f'model_seed{seed}.keras', compile=False)
        path = out / 'model.tflite'
        blob = convert_int8(model, calibration_tiles(cfg, train, seed), path, model_name='base')
        predictors = {'fp32': KerasPredictor(model), 'int8': TflitePredictor(blob, True)}
        report = dict(seed=seed, training_images=len(train['y']), epochs=info['epochs_run'],
                      freeze=digest(OUT / 'freeze.json'), int8_sha256=digest(path), domains={})
        for domain, d in data.items():
            results = report['domains'][domain] = {}
            for name, predictor in predictors.items():
                p = probs(predictor, d['X'])
                metrics = tile_metrics(d['y'], p)
                # As in the F-series, average only classes supported in this origin.
                metrics['macro_f1_all_classes'] = metrics.pop('macro_f1')
                scores = list(metrics['per_class'].values())
                metrics['macro_f1'] = float(np.mean([scores[c]['f1'] for c in np.unique(d['y'])]))
                metrics['exw_auc'] = exw_tile_auc(d['y'], p)
                results[name] = metrics
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(seed, {k: v['int8']['exw_auc'] for k, v in report['domains'].items()}, flush=True)


if __name__ == '__main__':
    main()
