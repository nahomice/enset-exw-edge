"""Display the exact saved pixel labels, including small regions not marked on the review sheet."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from exw.config import load_config
from exw.data.cue_scenes import CUES
from exw.data.fseries import NOTICE, digest, require, safe
from exw.data.guard import assert_not_real_test_path
from exw.infer.visual_plate import COLORS, INK, MUTED, _font

if __package__:
    from .visual_review import CONFIG, DEST, cb, review
else:
    from visual_review import CONFIG, DEST, cb, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--review', action='store_true', help='Run frozen V01 and A2 first')
    args = parser.parse_args()
    path = args.image
    if args.review:
        review(path, load_config(CONFIG))
    assert_not_real_test_path(path, role='local review rendering')
    source = safe(path.absolute())
    sha = digest(source)
    folder = safe(DEST / 'reviews' / sha[:16])
    report = cb.read_json(safe(folder / 'review.json'))
    require(report['image_sha256'] == sha, 'Source differs from saved review')
    with Image.open(safe(folder / 'cue_ids.png')) as labels:
        ids = np.asarray(labels)
    require(ids.shape == tuple(reversed(report['working_wh'])) and set(np.unique(ids)) <= {0, *CUES},
            'Invalid cue mask')
    with Image.open(source) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
    photo = ImageOps.contain(rgb, (720, 650), Image.Resampling.LANCZOS)
    dim = Image.blend(photo, ImageOps.grayscale(photo).convert('RGB'), .6)
    dim = Image.blend(dim, Image.new('RGB', photo.size, '#081711'), .47)
    sheet = Image.new('RGB', (1510, 2*photo.height+316), '#f6f7f1')
    draw = ImageDraw.Draw(sheet)
    draw.text((25, 20), 'V01   /   Pixel evidence before region selection', font=_font(32, True), fill=INK)
    names = ['Input photo', 'Patchy edge cue', 'Broad color change', 'Green surface']
    print(NOTICE)
    for k, title in enumerate(names):
        x, y = 25 + (k % 2)*742, 87 + (k // 2)*(photo.height+75)
        panel = photo
        if k:
            name = CUES[k]
            mask = Image.fromarray(np.uint8(ids == k)*255).resize(photo.size, Image.Resampling.NEAREST)
            panel = Image.composite(Image.new('RGB', photo.size, COLORS[name]), dim, mask)
            kept = any(m['cue'] == name for m in report['marks'])
            n = int((ids == k).sum())
            print(name, n, 'pixels;', 'marked' if kept else 'no marker')
            draw.text((x+photo.width, y), f'{n:,} pixels  /  ' + ('marked' if kept else 'no marker'),
                      font=_font(19), fill=MUTED, anchor='ra')
        draw.text((x, y), title, font=_font(22, True), fill=INK)
        sheet.paste(panel, (x, y+37))
    draw.text((25, sheet.height-84), 'Color shows pixels passing each frozen cue cutoff. Isolated pixels may not form a marker. No disease diagnosis.',
              font=_font(21), fill=INK)
    draw.text((25, sheet.height-43), NOTICE, font=_font(18), fill=MUTED)
    sheet.save(safe(folder/'evidence.png'))
    large = ImageOps.contain(rgb, (1302, 1000), Image.Resampling.LANCZOS)
    summary = Image.new('RGB', (1400, large.height+302), '#f6f7f1')
    pen = ImageDraw.Draw(summary)
    pen.text((49, 25), 'V01    /    Visible features', font=_font(40, True), fill=INK)
    pen.text((49, 90), 'AI draft   •   Outlines show all classified pixel regions before marker selection.',
             font=_font(22), fill=MUTED)
    for k, name in CUES.items():
        color = COLORS[name]
        mask = Image.fromarray(np.uint8(ids == k)*255).resize(large.size, Image.Resampling.NEAREST)
        edge = mask.filter(ImageFilter.FIND_EDGES)
        large.paste(INK, mask=edge.filter(ImageFilter.MaxFilter(7)))
        large.paste(color, mask=edge.filter(ImageFilter.MaxFilter(3)))
        x, y = 49 + (k-1)*438, 162 + large.height
        pen.ellipse((x, y, x+26, y+26), fill=color, outline=INK, width=2)
        pen.text((x+38, y), names[k], font=_font(24, True), fill=INK)
        kept = any(m['cue'] == name for m in report['marks'])
        label = 'Marker retained' if kept else 'No marker retained'
        pen.text((x+38, y+42), label, font=_font(20), fill=MUTED)
    summary.paste(large, ((1400-large.width)//2, 130))
    pen.text((49, 260+large.height), NOTICE, font=_font(18), fill=MUTED)
    summary.save(safe(folder/'overview.png'))


if __name__ == '__main__':
    main()
