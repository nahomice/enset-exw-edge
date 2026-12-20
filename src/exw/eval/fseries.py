"""Frozen operating points, within-source diagnostics and paired cluster intervals."""

from __future__ import annotations

import json

import numpy as np

from exw.constants import EXW
from exw.data.fseries import ALERT, NOTICE, OUT, digest, require
from exw.eval.metrics import choose_threshold


def cutoff(y, score, pct):
    negative = np.asarray(score, float)[y != EXW]
    i = len(negative) - 1 - len(negative) * pct // 100
    return float(np.nextafter(np.partition(negative, i)[i], np.inf))


def source_prior(y, origins, name):
    mask = origins == name
    counts = np.bincount(y[mask] if mask.any() else y, minlength=3)
    return counts / counts.sum()


def cluster_weights(groups, draws, seed):
    """Row 0 is the observed sample. Other rows resample complete groups."""
    keys, idx = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    mult = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=draws)
    return np.vstack((np.ones(len(keys)), mult))[:, idx]


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def auc(positive, scores, weights):
    """Weighted probability of strict concordance plus half credit for ties."""
    order = np.argsort(scores, kind='stable')
    start = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    p = positive[order]
    w = weights[:, order]
    npos = np.add.reduceat(w * p, start, axis=1)
    nneg = np.add.reduceat(w * ~p, start, axis=1)
    wins = (npos * (nneg.cumsum(axis=1) - nneg * .5)).sum(axis=1)
    return ratio(wins, npos.sum(axis=1) * nneg.sum(axis=1))


def macro(y, pred, w):
    scores = []
    for cls in np.unique(y):
        count = w @ (y == cls)
        den = count + w @ (pred == cls)
        tp = w @ ((y == cls) & (pred == cls))
        scores.append(ratio(2 * tp, np.where(count > 0, den, 0)))
    return np.mean(scores, axis=0)


def risks(lengths, scores, cut):
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    return np.add.reduceat((scores >= cut).astype(int), starts) / lengths


def stats(domain, d, p, cuts, w, min_sens):
    y = d['y']
    scores = p[:, EXW].astype(np.float64)
    output, image = {}, {}
    if domain in ('farm_val', 'groupA'):
        for pct, point in cuts.items():
            risk = risks(d['lengths'], scores, point['tile'])
            if domain == 'farm_val':
                point['farm'] = float(choose_threshold(risk, y, min_sens=min_sens))
                output['farm_auc' + pct] = auc(y == 1, risk, w)
            flagged = risk >= point['farm'] if point['farm'] > 0 else risk > 0
            if domain == 'groupA':
                output[ALERT + ' ' + pct] = ratio(w @ flagged, w.sum(1))
            image[pct] = dict(ids=d['ids'].tolist(), risk=risk.tolist(), alerts=flagged.tolist())
        return output, image
    pos = y == EXW
    if pos.any() and (~pos).any():
        output['macro_f1'] = macro(y, p.argmax(1), w)
        output['auc'] = auc(pos, scores, w)
    for pct, point in cuts.items():
        flag = scores >= point['tile']
        if pos.any():
            output['recall' + pct] = ratio(w @ (flag & pos), w @ pos)
        output['fpr' + pct] = ratio(w @ (flag & ~pos), w @ ~pos)
    return output, image


def ci(samples):
    values = samples[np.isfinite(samples)]
    return dict(ci95=np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None,
                draws_used=len(values))


def evaluate(cb, plan, model, blob, y, origins, data, domains, report, out):
    from exw.golden import GoldenModel
    from exw.quantize import make_interpreter

    ref = make_interpreter(blob, True)
    report['ops'] = cb.check_integer(ref)
    opt, golden = make_interpreter(blob), GoldenModel(blob)
    report['domains'], report['cuts'] = {}, {}
    total = CounterTotals()
    bootstrap = {}
    for index, domain in enumerate(domains):
        d = data[domain]
        p, parity, raw = cb.predict(d['X'], model, ref, opt, golden)
        np.savez(out / f'{domain}.npz', **raw, ids=d['ids'], lengths=d['lengths'])
        total.add(parity)
        if report['archive'] and domain in ('val', 'val_shift', 'farm_val'):
            with np.load(cb.OUT / report['archive']['slot'] / f'{domain}.npz') as old:
                require(np.array_equal(raw['int8'], old['int8']) and
                        np.allclose(raw['fp32'], old['fp32'], rtol=1e-5, atol=1e-5),
                        'Control replay mismatch')
        require(len(np.unique(d['origin'])) == 1, 'Do not pool origins')
        prior = source_prior(y, origins, d['origin'][0])
        p['source_only'] = np.broadcast_to(prior, (len(d['X']), 3))
        w = cluster_weights(d['groups'], plan['draws'], plan['bootstrap_seed'] + index)
        entry = report['domains'][domain] = dict(parity=parity, units=len(d['ids']),
                                               groups=len(np.unique(d['groups'])),
                                               source_prior=prior.tolist())
        for name, probs in p.items():
            if domain == 'val':
                report['cuts'][name] = {str(c): dict(tile=cutoff(d['y'], probs[:, EXW], c))
                                        for c in plan['caps_percent']}
            if name == 'golden' and not parity['golden_mismatched_logits']:
                entry[name] = entry['int8']
                report['cuts'][name] = report['cuts']['int8'].copy()
                for key in entry[name]['metrics']:
                    bootstrap[f'{domain}:{name}:{key}'] = bootstrap[f'{domain}:int8:{key}']
                continue
            values, images = stats(domain, d, probs, report['cuts'][name], w,
                                   plan['farm_min_sensitivity'])
            entry[name] = dict(metrics={}, images=images)
            for key, vector in values.items():
                entry[name]['metrics'][key] = dict(point=float(vector[0]), **ci(vector[1:]))
                bootstrap[f'{domain}:{name}:{key}'] = vector
        if 'macro_f1' in entry['fp32']['metrics']:
            f = [entry[b]['metrics']['macro_f1']['point'] for b in ('fp32', 'int8')]
            entry['drop_pp'] = 100 * (f[0] - f[1])
    np.savez(out / 'bootstrap.npz', **bootstrap)
    report['parity'] = total.values
    report['parity']['largest_drop_pp'] = max(d.get('drop_pp', 0) for d in report['domains'].values())


class CounterTotals:
    def __init__(self):
        self.values = {}

    def add(self, stats):
        for key, value in stats.items():
            old = self.values.get(key, 0)
            self.values[key] = max(old, value) if key.endswith('lsb') else old + value


def summarize(plan, folders):
    records, samples = [], []
    for i, folder in enumerate(folders):
        r = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
        require(r['id'] == folder.name and r['seed'] == plan['seeds'][i % 3]
                and r['arm'] == plan['arms'][i // 3] and r['freeze'] == digest(OUT / 'freeze.json')
                and r['train_list'] == digest(folder / 'train.csv')
                and r['val_list'] == digest(folder / 'val.csv'), 'Mismatched run records')
        records.append(r)
        with np.load(folder / 'bootstrap.npz', allow_pickle=False) as b:
            samples.append(dict(b))
    require(len({r['val_list'] for r in records}) == 1, 'Holdouts differ')
    require(all(len({r['train_list'] for r in records[i:i+3]}) == 1 for i in range(0, 12, 3)),
            'Training sets differ between seeds')
    n = plan['draws']
    pick = np.random.default_rng(plan['bootstrap_seed'] + 10).integers(3, size=(3, n))
    result = dict(notice=NOTICE, historical='groupA unknown; mixed leaf pool previously used',
                  real_landscape_coverage=False, samples={}, parity={})
    print(NOTICE)
    for r in records:
        result['parity'][r['id']] = r['parity']
        print(r['id'], r['arm'], r['seed'], r['parity'])
    for key in samples[0]:
        v = np.stack([d[key] for d in samples]).reshape(4, 3, n + 1)
        seeds = v[:, :, 0]
        means, spread = seeds.mean(axis=1), np.ptp(seeds, axis=1)
        draws = v[:, pick, 1 + np.arange(n)].mean(axis=1)
        values = result['samples'][key] = {}
        lower = 'fpr' in key or ALERT in key
        for i, arm in enumerate(plan['arms']):
            row = values[arm] = dict(mean=float(means[i]), seeds=seeds[i].tolist(),
                                     spread=float(spread[i]), **ci(draws[i]))
            for j in sorted({0, i-1}) if i else []:
                delta = float(means[i] - means[j])
                pair = ci(draws[i] - draws[j])
                bounds = pair['ci95']
                clears = bool(bounds and (bounds[1] < 0 if lower else bounds[0] > 0)
                              and abs(delta) >= max(spread[i], spread[j]))
                row['vs_' + plan['arms'][j]] = dict(delta=delta, **pair, clears_gate=clears)
        if ':int8:' in key or (':source_only:' in key and key.endswith(('auc', 'macro_f1'))):
            print(key, ' '.join(f'{v["mean"]:.5f}' for v in values.values()))
    path = OUT / 'summary.json'
    if path.exists():
        require(json.loads(path.read_text(encoding='utf-8')) == result, 'Previous results changed')
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
