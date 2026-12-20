"""Preregistered F-series: prepare once, then run contiguous slots and summarize."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from exw.config import load_config
from exw.constants import CLASSES, HEALTHY
from exw.data.fseries import (
    DETAILS,
    FIELDS,
    LABELS,
    MAN,
    NOTICE,
    OUT,
    PLAN,
    ROOT,
    assign,
    digest,
    inspect,
    inventory,
    pixels,
    proxies,
    read_rows,
    real_tiles,
    record,
    require,
    safe,
    write_rows,
)

if __package__:
    from . import bakeoff as cb
else:
    import bakeoff as cb

TRAIN = ('synthetic', 'leaves', 'negatives', 'proxies')
VALID = ('val', 'val_shift', 'farm_val', 'enset', 'banana', 'groupA', 'soil')
RUN_FIELDS = FIELDS + ['origin', 'scene_id', 'unit_sha256', 'n_tiles', 'domain',
                       'parent_leaf', 'parent_soil']


def archive(seed, manifest):
    folder = cb.slot(12 + seed)
    try:
        report = cb.read_json(folder / 'report.json')
        started = cb.read_json(folder / 'started.json')
        ok = (report['manifest'] == started['manifest'] == manifest
              and report['seed'] == started['seed'] == seed
              and report['recipe'] == started['recipe'] == 'control'
              and report['overrides'] == load_config(cb.PLAN)['defaults']
              and report['train']['params'] == 49827 and report['train']['momentum'] == 0.9
              and report['calibration_n'] == 300
              and digest(folder / 'model.tflite') == report['model_sha256'])
        if ok:
            return dict(slot=folder.name, tflite=report['model_sha256'],
                        keras=digest(folder / 'model.keras'), report=digest(folder / 'report.json'))
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    return None


def add_synthetic(data, rows, units):
    for split, d in data.items():
        domain = 'synthetic' if split == 'train' else split
        for i, (x, y, site) in enumerate(zip(d['X'], d['y'], d['site'], strict=True)):
            farm = split == 'farm_val'
            scene = str(d['image_id'][i]) if 'image_id' in d else f'{split}:site{site}'
            label = ('exw_suspect' if y else 'non_exw') if farm else CLASSES[y]
            r = record(f'syn:{split}:{i}:{scene}', 'synthetic', 'synthetic', label,
                       'synthetic', f'synthetic:{site}')
            r.update(split=split, label_status='generated', scene_id=scene, sha256=pixels(x),
                     domain=domain)
            rows.append(r)
            units[domain].append((r, x if farm else x[None], int(y)))


def verify(rows):
    ids = {r['image_id']: r for r in rows}
    require(len(ids) == len(rows), 'Repeated manifest ID')
    partitions = {}
    for r in rows:
        split = r['split']
        if split in {'excluded', 'quarantine'}:
            continue
        require(split in {'train', 'val', 'val_shift', 'farm_val'}, 'Unexpected split')
        require(r['source'] not in ('locked_test', 'web_demo') and not r.get('reason')
                and 'SWEB' not in r['capture_group'] and 'sample' not in r.get('path', '').lower()
                and len(r['sha256']) == 64 and r['capture_group'], 'Forbidden record')
        for key in ('capture_group', 'sha256', 'unit_sha256'):
            val = r[key]
            require(partitions.setdefault((key, val), split) == split, f'Cross-split {key}')
        if r['provenance'] == 'synthetic_proxy':
            require(split == 'train', 'Generated example outside train')
            for field in (['parent_leaf', 'parent_soil'] if r['source'] == 'composite'
                          else ['parent_soil']):
                parent = ids[r[field]]
                expected = 'leaves' if field == 'parent_leaf' else 'negatives'
                require(parent['split'] == 'train' and parent['domain'] == expected,
                        'Held-out or wrong parent')
                if field == 'parent_soil':
                    require(parent['origin'] == 'soil', 'Non-soil parent')


def prepare(plan, control, cfg):
    require(not OUT.exists() and not (MAN / 'all_sources.csv').exists(), 'Already prepared')
    data = cb.validated_data(control, cfg)
    manifest = cb.read_json(cb.OUT / 'manifest.json')
    # The CB digest covers the ordered tensors, synthetic image IDs, labels, sites and farms.
    require(cb.fingerprint(data['train']) == manifest['train']['sha256'], 'Control data drift')
    reuse = {str(s): archive(s, manifest) for s in plan['seeds']}
    rows, units = inventory(plan), defaultdict(list)
    for r in rows:
        inspect(r)
    assign(rows, plan)
    parents = []
    for r in rows:
        if r['reason']:
            continue
        x = real_tiles(r, plan)
        y = HEALTHY if r['origin'] == 'groupA' else CLASSES.index(r['label'])
        if r['split'] == 'train':
            r['domain'] = 'leaves' if r['source'] == 'public_leaf' else 'negatives'
            if r['origin'] != 'groupA':
                parents.append((r, x[0]))
        units[r['domain']].append((r, x, y))
    for r, x in proxies(parents, plan):
        r.update(split='train', domain='proxies', sha256=pixels(x))
        rows.append(r)
        units['proxies'].append((r, x[None], CLASSES.index(r['label'])))
    add_synthetic(data, rows, units)
    # Folder-level policy only. No filesystem inspection or fabricated membership.
    locked = record('unknown', 'locked_test', 'unknown', '', 'unknown', 'unknown',
                    'folder-level exclusion; no enumeration')
    locked.update(split='excluded')
    rows.append(locked)
    for entries in units.values():
        for r, x, _ in entries:
            r.update(n_tiles=len(x), unit_sha256=pixels(x))
    verify(rows)
    safe(OUT).mkdir(exist_ok=False)
    paths = [PLAN, LABELS, ROOT / 'data/external/SOURCE.txt', ROOT / 'src/exw/data/fseries.py',
             Path(__file__).resolve(), ROOT / 'src/exw/eval/fseries.py', cb.PLAN,
             ROOT / control['base'], ROOT / 'scripts/bakeoff.py', cb.OUT / 'manifest.json']
    for domain in TRAIN + VALID:
        batch = units[domain]
        require(batch, 'Missing domain ' + domain)
        p = OUT / f'{domain}.npz'
        np.savez(p, X=np.concatenate([x for _, x, _ in batch]),
                 y=np.array([y for _, _, y in batch], dtype=np.int32),
                 ids=np.array([r['image_id'] for r, _, _ in batch]),
                 groups=np.array([r['capture_group'] for r, _, _ in batch]),
                 origin=np.array([r['origin'] for r, _, _ in batch]),
                 lengths=np.array([len(x) for _, x, _ in batch]))
        paths.append(p)
    for file, selection, fields in [
        ('all_sources', rows, FIELDS), ('lineage', rows, DETAILS),
        ('quarantine', [r for r in rows if r['reason']], FIELDS + DETAILS[1:]),
        ('real_healthy_validation', [r for r in rows if r.get('domain') == 'groupA'
                                     and r['split'] == 'val'], FIELDS + DETAILS[1:])
    ]:
        p = MAN / f'{file}.csv'
        write_rows(p, selection, fields)
        paths.append(p)
    state = dict(notice=NOTICE, revision=manifest['base_commit'], archives=reuse,
                 historical='groupA exposure unknown; mixed leaves used previously',
                 real_landscape_coverage=False, split_seed=plan['split_seed'],
                 sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in paths})
    cb.write_json(OUT / 'freeze.json', state)
    print(NOTICE, 'A0 reuse:', [v['slot'] if v else 'retrain' for v in reuse.values()])
    for domain in TRAIN + VALID:
        batch = units[domain]
        for origin in sorted({r['origin'] for r, _, _ in batch}):
            subset = [(r, x, y) for r, x, y in batch if r['origin'] == origin]
            print(domain, origin, 'units', len(subset), 'tiles', sum(len(x) for _, x, _ in subset),
                  'groups', len({r['capture_group'] for r, _, _ in subset}),
                  'unit labels', dict(Counter(y for _, _, y in subset)))
    print('groupA held:', [(r['image_id'], r['original_group']) for r, _, _ in units['groupA']])
    print('soil held:', sorted({r['original_group'] for r, _, _ in units['soil']}))
    print('exclusions', dict(Counter((r['split'], r['reason']) for r in rows if r['reason'])))


def load_frozen():
    state = cb.read_json(OUT / 'freeze.json')
    for path, expected in state['sha256'].items():
        require(digest(ROOT / path) == expected, f'Frozen file changed: {path}')
    rows = read_rows(MAN / 'all_sources.csv')
    for r, info in zip(rows, read_rows(MAN / 'lineage.csv'), strict=True):
        require(r['image_id'] == info['image_id'], 'Mismatched lineage')
        r.update(info)
    verify(rows)
    by_id = {r['image_id']: r for r in rows}
    data = {}
    for domain in TRAIN + VALID:
        with np.load(OUT / f'{domain}.npz', allow_pickle=False) as npz:
            d = data[domain] = dict(npz)
        offset = 0
        for uid, n in zip(d['ids'], d['lengths'], strict=True):
            r = by_id[uid]
            require(r['domain'] == domain and r['unit_sha256'] == pixels(d['X'][offset:offset+n]),
                    'Cached input drift')
            offset += n
        require(offset == len(d['X']), 'Incomplete tile coverage')
    return state, by_id, data


def slot(i):
    require(1 <= i <= 12, 'Budget exceeded')
    return OUT / f'F{i:02d}'


def jobs(plan):
    lines = cb.LOG.read_text(encoding='utf-8').splitlines()
    table = []
    for arm in plan['arms']:
        for seed in plan['seeds']:
            prefix = f'| {slot(len(table)+1).name} | {arm} | {seed} | '
            matches = [s for s in lines if s.startswith(prefix)]
            require(len(matches) == 1 and matches[0][len(prefix):].strip(' |'), prefix)
            table.append((int(arm[1]), seed, matches[0]))
    require(len(table) == 12, 'Invalid budget')
    return table


def run(start, end, plan, control, cfg):
    import tensorflow as tf

    from exw.eval.fseries import evaluate
    from exw.pipeline import calibration_tiles
    from exw.quantize import convert_int8

    require(1 <= start <= end <= 12, 'Invalid run range')
    table = jobs(plan)
    state, rows, data = load_frozen()
    for j in range(1, start):
        require((slot(j) / 'report.json').is_file(), 'Preceding run incomplete')
    for i in range(start, end+1):
        t = perf_counter()
        arm, seed, log = table[i-1]
        out = slot(i)
        use = TRAIN[:arm+1]
        archived = state['archives'][str(seed)] if arm == 0 else None
        if archived:
            require(archived == archive(seed, cb.read_json(cb.OUT / 'manifest.json')),
                    'Archive changed after freeze')
        out.mkdir(exist_ok=False)
        for role, keys in [('train', use), ('val', VALID)]:
            write_rows(out / f'{role}.csv', (rows[uid] for k in keys for uid in data[k]['ids']),
                       RUN_FIELDS)
        report = dict(notice=NOTICE, id=out.name, arm=f'A{arm}', seed=seed, preregistration=log,
                      started=datetime.now(timezone.utc).isoformat(), revision=state['revision'],
                      archive=archived, real_landscape_coverage=False, freeze=digest(OUT/'freeze.json'),
                      train_list=digest(out/'train.csv'), val_list=digest(out/'val.csv'),
                      recipe=control['defaults'], tensorflow=tf.__version__, numpy=np.__version__)
        cb.write_json(out / 'started.json', report)
        print(NOTICE, out.name, log, flush=True)
        y = np.concatenate([np.repeat(data[k]['y'], data[k]['lengths']) for k in use])
        origins = np.concatenate([np.repeat(data[k]['origin'], data[k]['lengths']) for k in use])
        if archived:
            tf.keras.backend.clear_session()
            folder = cb.OUT / archived['slot']
            model = tf.keras.models.load_model(folder / 'model.keras', compile=False)
            blob = (folder / 'model.tflite').read_bytes()
            report['train'] = cb.read_json(folder / 'report.json')['train']
        else:
            train = dict(X=np.concatenate([data[k]['X'] for k in use]), y=y)
            model, report['train'] = cb.fit(dict(train=train, val=data['val']), cfg,
                                            control['defaults'], seed, out)
            calib = calibration_tiles(cfg, train, seed)
            require(len(calib) == 300, 'Calibration count')
            blob = convert_int8(model, calib, out / 'model.tflite', model_name='base')
            del train
            folder = out
        report.update(training_tiles=len(y), keras_sha256=digest(folder / 'model.keras'),
                      int8_sha256=digest(folder / 'model.tflite'), fit_seconds=perf_counter()-t)
        evaluate(cb, plan, model, blob, y, origins, data, VALID, report, out)
        report['seconds'] = perf_counter()-t
        cb.write_json(out / 'report.json', report)
        print(out.name, 'seconds', round(report['seconds'], 1), 'parity', report['parity'], flush=True)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for cmd in ('prepare', 'check', 'summary'):
        commands.add_parser(cmd)
    batch = commands.add_parser('run')
    batch.add_argument('first', type=int)
    batch.add_argument('last', type=int)
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, 'Run at repo root')
    safe(MAN)
    safe(OUT)
    plan = load_config(PLAN)
    control = load_config(plan['control'])
    cfg = load_config(control['base'])
    jobs(plan)
    if args.command == 'prepare':
        prepare(plan, control, cfg)
    elif args.command == 'check':
        state, rows, data = load_frozen()
        print(NOTICE, 'inputs verified', len(rows), 'rows;',
              {f'A{i}': sum(len(data[k]['X']) for k in TRAIN[:i+1]) for i in range(4)},
              'scored tiles per run', sum(len(data[k]['X']) for k in VALID),
              'cache MB', sum(d['X'].nbytes for d in data.values()) / 1e6)
    elif args.command == 'run':
        run(args.first, args.last, plan, control, cfg)
    else:
        from exw.eval.fseries import summarize
        summarize(plan, [slot(i) for i in range(1, 13)])


if __name__ == '__main__':
    main()
