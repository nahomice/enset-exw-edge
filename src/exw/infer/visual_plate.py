"""Offline inspection sheet. All notes and geometry come from the localizer output."""

from __future__ import annotations

import math
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from exw.data.fseries import NOTICE
from exw.infer.visual import describe

INK = '#102f2d'
MUTED = '#345a50'
COLORS = {'patchy_margin': '#ff673c', 'broad_discoloration': '#ffc247', 'green_reference': '#50dcc7'}


def geometry(mark, work_wh, original_wh):
    """Map model coordinates to the EXIF-oriented input; keep original-pixel crop bounds."""
    width, height = original_wh
    scale = np.array(original_wh) / work_wh
    a = math.radians(mark['angle_deg'])
    theta = np.linspace(0, 2*np.pi, 81)
    x, y = np.asarray(mark['axes']) / 2
    outline = np.column_stack([x*np.cos(theta), y*np.sin(theta)])
    outline = outline @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    center = np.array(mark['center'])
    polygon = ((outline + center) * scale).clip([0, 0], [width-1, height-1])
    point = np.minimum((np.array(mark['point']) + .5) * scale, [width-1, height-1])
    x0, y0, x1, y1 = mark['bbox']
    # Include the whole predicted patch plus local context in an unmarked evidence crop.
    side = max((x1-x0)*scale[0], (y1-y0)*scale[1], min(original_wh)*.20) * 1.35
    mid = np.array([(x0+x1)/2, (y0+y1)/2]) * scale
    lo = np.maximum(0, np.minimum(mid-side/2, np.array(original_wh)-side))
    crop = np.r_[lo, np.minimum(original_wh, lo+side)].round().astype(int)
    title, note = describe(mark)
    return dict(cue=mark['cue'], title=title, observation=note, point_px=point.astype(int).tolist(),
                outline_px=polygon.round(2).tolist(), crop_px=crop.tolist(),
                mean_model_score=mark['score'])


def _font(size, bold=False):
    from matplotlib import get_data_path

    face = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(f'{get_data_path()}/fonts/ttf/{face}', size)


def _badge(draw, xy, number, color):
    x, y = xy
    draw.ellipse((x-22, y-22, x+22, y+22), fill=INK, outline=color, width=4)
    draw.text((x, y), str(number), font=_font(24, True), fill='white', anchor='mm')


def render_plate(image, report, path):
    marks = report['marks']
    photo = ImageOps.contain(image, (1302, 1000), Image.Resampling.LANCZOS)
    bottom = 145 + photo.height
    footer = bottom + (422 if marks else 99)
    plate = Image.new('RGB', (1400, footer+215), '#f6f7f1')
    left = (plate.width-photo.width)//2
    plate.paste(photo, (left, 145))
    draw = ImageDraw.Draw(plate)
    draw.text((49, 23), 'V01    /    AUTOMATED VISUAL REVIEW', font=_font(22, True), fill=MUTED)
    draw.text((49, 63), 'Where to look more closely', font=_font(47, True), fill=INK)
    draw.text((1350, 90), 'AI DRAFT', anchor='rm', font=_font(24, True), fill=MUTED)
    pos = np.array([left, 145])
    scale = np.array(photo.size)/image.size
    points = [np.array(m['point_px'])*scale + pos for m in marks]
    occupied = list(points)
    for i, mark in enumerate(marks):
        color = COLORS[mark['cue']]
        line = [tuple(p) for p in (np.array(mark['outline_px'])*scale + pos)]
        for width, fill in [(7, INK), (4, color)]:
            draw.line(line, fill=fill, width=width, joint='curve')
        # Place the number clear of the feature, avoiding other evidence points and badges.
        choices = []
        for p in line[::8]:
            end = np.array(p)
            vec = end - points[i]
            badge = end + 65 * vec / max(1, np.linalg.norm(vec))
            badge = badge.clip([30, 171], [1370, bottom-25])
            free = min(np.linalg.norm(badge - c) for c in occupied)
            choices.append((free - abs(np.linalg.norm(badge-end)-65), p, badge))
        _, start, badge = max(choices, key=lambda item: item[0])
        occupied.append(badge)
        for width, fill in [(6, INK), (3, color)]:
            draw.line([start, tuple(badge)], fill=fill, width=width)
        _badge(draw, badge, i+1, color)
        x = 49 + i*440
        crop = image.crop(mark['crop_px'])
        detail = ImageOps.pad(crop, (422, 233), Image.Resampling.LANCZOS, color='#dfe7df')
        plate.paste(detail, (x, bottom+19))
        _badge(draw, (x+23, bottom+290), i+1, color)
        draw.text((x+55, bottom+289), mark['title'], font=_font(23, True), fill=INK, anchor='lm')
        draw.multiline_text((x, bottom+324), textwrap.fill(mark['observation'], 33),
                            font=_font(21), spacing=5, fill=MUTED)
    if not marks:
        draw.text((49, bottom+30), 'No coherent region passed the visual cue rules. Health is unknown.',
                  font=_font(23), fill=INK)
    draw.line((49, footer, 1351, footer), fill='#b7cbc2', width=2)
    draw.text((49, footer+17), 'Independent A2 tile flags   /   INT8 reference', font=_font(24, True), fill=INK)
    for i, model in enumerate(report['a2']):
        m = model['int8']
        decision = 'Inspect' if m['alert'] else 'No image alert'
        text = f"{model['id']}   {m['flagged']}/{m['n']}   {m['risk']:.1%}   {decision}"
        draw.text((49+i*440, footer+62), text, font=_font(21, True), fill=MUTED)
    draw.text((49, footer+117), 'Marks show possible visual features. They do not explain the tile scores or confirm EXW.',
              font=_font(22), fill=INK)
    draw.text((49, footer+161), NOTICE, font=_font(19), fill=MUTED)
    plate.save(path)
