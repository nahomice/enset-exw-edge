"""Compare frozen A3 and real_v1 validation operating points; never optimize the threshold here."""

import json

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from exw.data.fseries import ROOT, digest, require, safe

RESULTS = ROOT / 'results'
DOMAINS = ('val', 'val_shift', 'enset', 'soil')
METRICS = {'soil': ('fpr',), 'default': ('recall', 'fpr')}


def paired_draws(a, b):
    """Matched bootstrap columns share groups, seeds and the original resampling plan."""
    diff = np.asarray(b) - np.asarray(a)
    seeds, draws = diff.shape
    rng = np.random.default_rng(227)
    sample = rng.integers(seeds, size=(seeds, draws - 1))
    values = diff[sample, np.arange(1, draws)].mean(axis=0)
    return dict(a3=float(np.mean(a, axis=0)[0]), real_v1=float(np.mean(b, axis=0)[0]),
                delta_pp=float(diff[:, 0].mean() * 100),
                delta_ci95_pp=np.nanpercentile(values * 100, [2.5, 97.5]).tolist(),
                per_seed_delta_pp=(diff[:, 0] * 100).tolist())


def audit():
    folders = [[RESULTS / 'f_series' / f'F{10+i}' for i in range(3)],
               [RESULTS / 'real_v1' / f'seed_{i}' for i in range(3)]]
    curves = {}
    for domain in DOMAINS:
        expected = None
        for arm in folders:
            for seed, run in enumerate(arm):
                report = json.loads(safe(run / 'report.json').read_bytes())
                require(report['seed'] == seed and report['int8_sha256'] == digest(run / 'model.tflite'),
                        'Model or seed mismatch')
                with np.load(safe(run / f'{domain}.npz'), allow_pickle=False) as p:
                    ids = list(zip(p['ids'].tolist(), p['lengths'].tolist(), strict=True))
                    if expected is None:
                        expected = ids
                    require(ids == expected, 'Unpaired inputs')
                with np.load(safe(run / 'bootstrap.npz'), allow_pickle=False) as draws:
                    for metric in METRICS.get(domain, METRICS['default']):
                        for cap in (1, 5):
                            key = f'{domain}:int8:{metric}{cap}'
                            samples = draws[key]
                            point = report['domains'][domain]['int8']['metrics'][f'{metric}{cap}']['point']
                            require(samples.shape == (2001,) and np.isclose(samples[0], point), 'Stale bootstrap')
                            curves.setdefault(key, []).append(samples)
    return {k: paired_draws(v[:3], v[3:]) for k, v in curves.items()}


def main():
    measurements = audit()
    out = safe(RESULTS / 'sensitivity_audit')
    out.mkdir(exist_ok=True)
    data = {'notice': 'Validation only. Paired 95% bootstrap intervals conditional on frozen cuts.',
            'metrics': measurements}
    (out / 'summary.json').write_text(json.dumps(data, allow_nan=False, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for axis, domain, title in zip(axes, ['val_shift', 'enset'], ['Shifted synthetic tiles', 'Enset leaves']):
        for arm, label, color in [('a3', 'A3', '#126782'), ('real_v1', 'real_v1', '#b04a1c')]:
            for marker, cap in [('o', 1), ('^', 5)]:
                recall = measurements[f'{domain}:int8:recall{cap}'][arm] * 100
                fpr = measurements[f'{domain}:int8:fpr{cap}'][arm] * 100
                axis.scatter(fpr, recall, marker=marker, s=70, color=color, label=f'{label}, {cap}% cap')
                print(domain, arm, cap, f'recall={recall:.2f}% achieved FPR={fpr:.2f}%')
        axis.set(xlabel='Observed false-positive rate (%)', ylabel='EXW recall (%)', title=title,
                 ylim=(0, 102), xlim=(0, max(10, axis.get_xlim()[1] * 1.08)))
        axis.grid(alpha=.2)
    axes[0].legend(loc='lower right', fontsize=8)
    fig.suptitle('Three-seed INT8 validation means • caps selected on synthetic validation')
    fig.savefig(out / 'operating_points.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
