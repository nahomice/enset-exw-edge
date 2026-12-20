"""V01 desktop appearance localizer. It has no access to the disease classifier's decisions."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from exw.data.cue_scenes import CUES, GREEN, MARGIN


def features(rgb):
    """Location-free descriptors: color, local contrast, texture and edge coherence."""
    x = rgb.astype(np.float32) / 255
    r, g, b = cv2.split(x)
    lum = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    green = (g-r) / (g+r+.01)
    yellow = np.minimum(g, r)-b
    channels = [r, g, b, green, yellow, x.max(2)-x.min(2), cv2.magnitude(dx, dy)]
    for width in (5, 17, 39):
        def mean(a, k=width):
            return cv2.blur(a, (k, k))

        xx, yy, xy = mean(dx*dx), mean(dy*dy), mean(dx*dy)
        channels.extend([xx+yy, np.hypot(xx-yy, 2*xy)/(xx+yy+.001)])
        for a in (lum, green, yellow):
            mu = mean(a)
            channels.extend([mu, a-mu, np.sqrt(np.maximum(0, mean(a*a)-mu*mu))])
    return np.stack(channels, axis=-1)


def fit(scenes, config):
    rng = np.random.default_rng(config['seed'])
    xs, ys = [], []
    for rgb, mask in scenes:
        desc = features(rgb)
        for kind in np.unique(mask):
            indices = np.flatnonzero(mask == kind)
            n = min(len(indices), config['pixels_per_class'] * (3 if kind == 0 else 1))
            chosen = rng.choice(indices, n, replace=False)
            xs.append(desc.reshape(-1, desc.shape[-1])[chosen])
            ys.append(np.full(n, kind, np.uint8))
    labels = np.concatenate(ys)
    if set(labels) != {0, *CUES}:
        raise ValueError('Training masks lack a class')
    forest = ExtraTreesClassifier(n_estimators=config['trees'], max_depth=config['max_depth'],
                                  min_samples_leaf=config['min_samples_leaf'],
                                  random_state=config['seed'], n_jobs=-1)
    return forest.fit(np.concatenate(xs), labels), np.bincount(labels).tolist()


def predict(model, rgb):
    desc = features(rgb)
    return model.predict_proba(desc.reshape(-1, desc.shape[-1])).reshape(*rgb.shape[:2], 4)


def calibrate(model, scenes):
    """Maximize validation pixel F0.5 for each winning class, prefer higher cut on ties."""
    hist = np.zeros((4, 2, 101), np.int64)
    totals = np.zeros(4, np.int64)
    for rgb, truth in scenes:
        probs = predict(model, rgb)
        winner = probs.argmax(2)
        bins = np.floor(probs.max(2)*100).astype(int).clip(0, 100)
        for kind in CUES:
            actual = truth == kind
            totals[kind] += actual.sum()
            for correct in (0, 1):
                keep = (winner == kind) & (actual == correct)
                hist[kind, correct] += np.bincount(bins[keep], minlength=101)
    cuts = {}
    for kind, name in CUES.items():
        fp, tp = hist[kind, :, ::-1].cumsum(axis=1)
        if not tp[-1]:
            raise ValueError(f'No validation hits for {name}')
        score = 1.25 * tp / (.25 * totals[kind] + tp + fp)
        cuts[name] = (100 - int(score.argmax())) / 100
    return cuts


def segment(probs, cuts):
    winner = probs.argmax(2)
    out = np.zeros(winner.shape, np.uint8)
    for k, name in CUES.items():
        out[(winner == k) & (probs[:, :, k] >= cuts[name])] = k
    return out


def localize(probs, cuts, area_fraction):
    """Keep at most one coherent patch per cue. Use no absolute position or image ID."""
    mask = segment(probs, cuts)
    h, w = mask.shape
    min_area = max(12, int(area_fraction * h * w))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_green = cv2.dilate((mask == GREEN).astype('uint8'), kernel, iterations=4)
    marks = []
    for kind, name in CUES.items():
        active = (mask == kind).astype('uint8')
        joined = cv2.morphologyEx(active, cv2.MORPH_CLOSE, kernel)
        count, ids, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        candidates = []
        for i in range(1, count):
            x, y, a, b, area = map(int, stats[i])
            if area < min_area or area > h*w*.18:
                continue
            sl = np.s_[y:y+b, x:x+a]
            support = (ids[sl] == i) & (active[sl] != 0)
            if support.sum() < min_area:
                continue
            yy, xx = np.nonzero(support)
            pts = np.column_stack([xx+x, yy+y]).astype(np.float32)
            center, axes, angle = cv2.minAreaRect(pts)
            long, short = max(axes), min(axes)
            if short < 2 or len(pts)/(long*short) < .16:
                continue
            if kind != GREEN and not near_green[sl][support].any():
                continue
            if kind == GREEN and long/short < 1.6:
                continue
            major_angle = angle if axes[0] >= axes[1] else angle + 90
            vertical = abs((major_angle % 180) - 90) <= 30
            scores = probs[sl][:, :, kind][support]
            # An interior representative pixel rather than a centroid in a gap.
            depth = cv2.distanceTransform(np.pad(support.astype('uint8'), 1), cv2.DIST_L2, 5)
            point = pts[np.argmax(depth[yy+1, xx+1] * scores)]
            strength = float(scores.mean())
            rank = strength * np.sqrt(len(pts)) * (1.5 if vertical and kind == GREEN else 1)
            region = dict(cue=name, point=point.astype(int).tolist(), center=list(center),
                          axes=[float(n+6) for n in axes], angle_deg=float(angle),
                          bbox=[x, y, x+a, y+b], pixels=len(pts), score=strength,
                          vertical=bool(vertical))
            candidates.append((rank, region))
        if candidates:
            marks.append(max(candidates, key=lambda pair: pair[0])[1])
    return mask, marks


def describe(mark):
    """Conservative wording: geometry and appearance, no inference of cause or age."""
    if mark['cue'] == CUES[MARGIN]:
        return 'Patchy edge cue', 'Check the yellow-brown pattern near green tissue.'
    if mark['cue'] == CUES[GREEN]:
        title = 'Upright green feature' if mark['vertical'] else 'Green surface'
        return title, 'Compare with nearby foliage. Color alone cannot establish health.'
    return 'Broad color change', 'Inspect this yellow-brown area. Drying and aging can look similar.'


def score_scene(mask, truth, marks):
    """Sufficient statistics by independent scene for paired region and pixel checks."""
    row = dict(background_only=int(not truth.any()),
               background_with_marks=int(not truth.any() and bool(marks)),
               background_with_color_marks=int(not truth.any() and any(
                   m['cue'] != CUES[GREEN] for m in marks)))
    for kind, name in CUES.items():
        actual, predicted = truth == kind, mask == kind
        points = [m['point'] for m in marks if m['cue'] == name]
        row[name] = dict(intersection=int((actual & predicted).sum()),
                         union=int((actual | predicted).sum()),
                         marked=len(points), present=int(actual.any()),
                         hit=int(any(actual[y, x] for x, y in points)))
    return row


def summarize(rows, draws, seed):
    pick = np.random.default_rng(seed).integers(len(rows), size=(draws, len(rows)))

    def ratio(items, numerator, denominator):
        a = np.array([r[numerator] for r in items])
        b = np.array([r[denominator] for r in items])
        den = b[pick].sum(1)
        valid = den > 0
        vals = a[pick].sum(1)[valid] / den[valid]
        return dict(n=int(a.sum()), total=int(b.sum()),
                    value=float(a.sum()/b.sum()) if b.sum() else None,
                    ci95=np.percentile(vals, [2.5, 97.5]).tolist() if len(vals) else None,
                    draws_used=len(vals))

    report = {field: ratio(rows, field, 'background_only')
              for field in ('background_with_marks', 'background_with_color_marks')}
    for name in CUES.values():
        group = [r[name] for r in rows]
        report[name] = dict(pixel_iou=ratio(group, 'intersection', 'union'),
                            marker_precision=ratio(group, 'hit', 'marked'),
                            scene_recall=ratio(group, 'hit', 'present'))
    return report
