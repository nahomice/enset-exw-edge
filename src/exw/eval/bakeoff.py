"""Validation-only operating points and paired site/seed uncertainty for the recipe study."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from exw.constants import EXW, N_CLASSES

METRICS = ('macro_f1', 'recall_at_cap', 'achieved_fpr')
DOMAINS = ('val', 'val_shift')


def operating_point(y, scores):
    """Smallest float64 cutoff satisfying FP <= floor(non-EXW / 100) with >=.

    Exclude the whole boundary tie. No interpolated ROC points or random tie breaking.
    """
    scores = np.asarray(scores, np.float64)
    positive = y == EXW
    neg = scores[~positive]
    if not len(neg) or not positive.any() or not np.isfinite(scores).all():
        raise ValueError('Need finite scores and both EXW and non-EXW tiles')
    i = len(neg) - 1 - len(neg) // 100
    threshold = float(np.nextafter(np.partition(neg, i)[i], np.inf))
    return at_threshold(y, scores, threshold)


def at_threshold(y, scores, threshold):
    flagged = np.asarray(scores, np.float64) >= threshold
    positive = y == EXW
    return dict(threshold=threshold, recall=float(flagged[positive].mean()),
                fpr=float(flagged[~positive].mean()), fp=int(flagged[~positive].sum()),
                negatives=int((~positive).sum()), tp=int(flagged[positive].sum()),
                positives=int(positive.sum()))


def site_draws(groups, draws, seed):
    sites, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(sites))]
    rng = np.random.default_rng(seed)
    for pick in rng.integers(len(sites), size=(draws, len(sites))):
        yield np.concatenate([members[i] for i in pick])


def tile_bootstrap(y, p, groups, draws, seed):
    """Re-estimate the constrained operating point in each site draw, preserving pairing."""
    pair = N_CLASSES * y.astype(int) + p.argmax(1)
    scores = p[:, EXW].astype(np.float64)
    samples = np.full((draws, len(METRICS)), np.nan)
    for b, idx in enumerate(site_draws(groups, draws, seed)):
        cm = np.bincount(pair[idx], minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
        # Intervals conditional on all three classes present, identical mask for every run.
        if (cm.sum(1) == 0).any():
            continue
        f1 = (2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))).mean()
        op = operating_point(y[idx], scores[idx])
        samples[b] = f1, op['recall'], op['fpr']
    return samples


def farm_bootstrap(y, risks, groups, draws, seed):
    samples = np.full(draws, np.nan)
    for b, idx in enumerate(site_draws(groups, draws, seed)):
        pos = y[idx].astype(bool)
        n, m = pos.sum(), (~pos).sum()
        if n and m:
            samples[b] = (rankdata(risks[idx])[pos].sum() - n * (n + 1) / 2) / (n * m)
    return samples


def interval(samples):
    valid = np.isfinite(samples)
    if not valid.any():
        raise ValueError('No usable bootstrap draws')
    return dict(ci95=np.percentile(samples[valid], [2.5, 97.5]).tolist(), valid=int(valid.sum()))


def compare(points, samples, seed):
    """Shape = recipes x seeds [x paired site draws]. Row zero is the control."""
    points, samples = np.asarray(points), np.asarray(samples)
    recipes, seeds, draws = samples.shape
    if points.shape != (recipes, seeds) or seeds != 3:
        raise ValueError('Expected matched three-seed results per recipe')
    pick = np.random.default_rng(seed).integers(seeds, size=(seeds, draws))
    boot = samples[:, pick, np.arange(draws)].mean(axis=1)
    mean, spread = points.mean(axis=1), np.ptp(points, axis=1)
    rows = []
    for i in range(recipes):
        delta = float(mean[i] - mean[0])
        paired = interval(boot[i] - boot[0])
        rows.append(dict(seeds=points[i].tolist(), mean=float(mean[i]),
                         spread=float(spread[i]), **interval(boot[i]), delta=delta,
                         paired_delta=paired, clears_increase_gate=bool(
                             delta >= max(spread[0], spread[i]) and paired['ci95'][0] > 0)))
    return rows


def finalists(reports):
    """Control is mandatory. Rank eligible INT8 challengers without pooling domains."""
    def rank(report):
        metrics = [report[d]['int8'] for d in DOMAINS]
        return (min(m['macro_f1'] for m in metrics),
                min(m['operating_point']['recall'] for m in metrics))

    eligible = [r for r in reports if r['eligible'] and r['recipe'] != 'control']
    if len(eligible) < 2:
        raise ValueError('Fewer than two parity-eligible challengers; do not substitute runs')
    best = sorted(eligible, key=rank, reverse=True)[:2]
    return ['control', *(r['recipe'] for r in best)]
