"""Procedural leaf surfaces with exact visible-region masks, for desktop V01 only.

Appearance IDs are local to this task; they do not encode EXW or any pathology.
The last shape painted wins in both RGB and the supervision mask.
"""

from __future__ import annotations

import cv2
import numpy as np

BACKGROUND, MARGIN, BROAD, GREEN = range(4)
CUES = {MARGIN: 'patchy_margin', BROAD: 'broad_discoloration', GREEN: 'green_reference'}


def _background(rng, h, w, soil):
    # Distant texture, sunlit grass, yellow clutter and an irregular horizon.
    green = np.array([59, 115, 45]) + rng.uniform(-22, 25, 3)
    grass = np.array([190, 172, 92]) + rng.uniform(-30, 28, 3)
    blend = cv2.resize(rng.random((6, 9)), (w, h))[..., None]
    im = (1 - blend) * green + blend * grass
    floor = cv2.resize(soil, (w, h)) if soil is not None else np.full_like(im, [145, 105, 64])
    horizon = cv2.resize(rng.uniform(.45, .94, (1, 7)), (w, 1)).ravel() * h
    below = np.arange(h)[:, None] > horizon
    im[below] = floor[below]
    for scale, sigma in [(1, 15), (3, 23), (10, 16)]:
        noise = rng.normal(0, sigma, (h // scale, w // scale))
        im += cv2.resize(noise, (w, h))[..., None]
    for _ in range(240):
        x, y = rng.integers([0, 0], [w, h])
        col = tuple(rng.uniform([45, 60, 15], [232, 222, 100]).tolist())
        cv2.line(im, (x, y), (x + int(rng.integers(-7, 8)), y - int(rng.integers(2, 24))),
                 col, int(rng.integers(1, 4)))
    return np.clip(im, 0, 255).astype(np.uint8)


def _blade(rgb, labels, rng, root, angle, length, appearance):
    # Rasterize in a curved local frame: t runs from base to tip, v across the blade.
    axis = np.array([np.sin(angle), -np.cos(angle)])
    normal = np.array([-axis[1], axis[0]])
    half_width = rng.uniform(.055, .165) * length
    bend = length * rng.uniform(-.115, .115)
    pad = abs(bend) + half_width + 2
    end = root + length * axis
    x0, y0 = np.maximum(0, np.minimum(root, end) - pad).astype(int)
    x1, y1 = np.minimum(rgb.shape[1::-1], np.maximum(root, end) + pad).astype(int)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    xx -= root[0]
    yy -= root[1]
    t = (axis[0] * xx + axis[1] * yy) / length
    dist = normal[0] * xx + normal[1] * yy - bend * np.sin(np.pi * t)
    width = half_width * np.sin(np.pi * t.clip(0, 1)) ** .6
    v = dist / np.maximum(width, 1.)
    phase = t * rng.uniform(10, 30) - .17 * np.abs(v)
    visible = (t > 0) & (t < 1) & (np.abs(v) < 1)
    visible &= ~((np.mod(phase, 1) < rng.uniform(0, .07)) & (np.abs(v) > .45))
    yy, xx = np.nonzero(visible)
    v, t, phase = v[visible], t[visible], phase[visible]
    leaf = rng.uniform([32, 105, 24], [92, 199, 88])
    if rng.random() < .3:
        leaf += [44, 25, -8]
    colour = np.tile(leaf, (len(v), 1))
    target = np.full(len(v), GREEN, np.uint8)
    if appearance != GREEN:
        yellow = rng.uniform([168, 142, 28], [246, 218, 89])
        brown = rng.uniform([108, 60, 18], [175, 118, 53])
        if appearance == MARGIN:
            side = v * rng.choice([-1, 1])
            boundary = .57 + .27 * np.sin(t * rng.uniform(22, 58)) + .1 * np.cos(phase * 5)
            affected = (side > boundary) & (t > .18)
            depth = (side - boundary).clip(0, 1)
        else:
            affected = (t > rng.uniform(.01, .28)) | (np.abs(v) > .66)
            depth = (.28 * t + .35 * np.abs(v) + .22 * np.sin(phase)).clip(0, 1)
        mix = np.clip((depth - rng.uniform(.10, .48)) * 2.1, 0, 1)[:, None]
        colour[affected] = ((1 - mix) * yellow + mix * brown)[affected]
        target[affected] = appearance
    shade = (rng.uniform(.65, 1.12) + .12 * np.sign(v) + .18 * np.sin(t * 5)
             + .055 * np.cos(phase * 2 * np.pi) + .22 * (np.abs(v) < .045))
    rgb[yy+y0, xx+x0] = np.clip(colour * shade[:, None], 0, 255).astype(np.uint8)
    labels[yy+y0, xx+x0] = target


def render(seed, index, width, height, soil=None):
    """Generate one independent scene. No files, output templates or image annotations read."""
    rng = np.random.default_rng(seed)
    rgb = _background(rng, height, width, soil)
    labels = np.zeros((height, width), np.uint8)
    if index % 4:
        for _ in range(int(rng.integers(1, 5))):
            root = rng.uniform([.10, .48], [.90, .90]) * [width, height]
            size = rng.uniform(.33, .73) * height
            angles = np.linspace(-1.55, 1.55, int(rng.integers(5, 10)))
            for angle in rng.permutation(angles):
                kind = GREEN if index % 4 == 1 else rng.choice([GREEN, MARGIN, BROAD], p=[.55, .3, .15])
                angle += rng.uniform(-.27, .27)
                if kind == BROAD and rng.random() < .5:
                    angle = rng.choice([-1, 1]) * rng.uniform(1.6, 2.85)
                _blade(rgb, labels, rng, root, angle, size * rng.uniform(.64, 1.18), kind)
    rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(.35, 1.22))
    rgb = rgb * rng.uniform(.78, 1.22) * rng.uniform(.90, 1.1, 3)
    rgb += rng.normal(0, rng.uniform(1, 6), rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8), labels
