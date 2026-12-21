"""Synthetic coordinate and INT8-input fixtures for SceneRgbTest; no image files needed."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from exw.config import load_config
from exw.data.tiling import extract_tiles

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'android/app/src/test/resources/tiler.txt'


def fixtures():
    long_side = load_config(ROOT / 'configs/experiments/f_series.yaml')['long_side']
    rows = ['# source W H, working W H, row-major x:y:sha256 (- = coordinate only)']
    for w, h in [(960, 720), (960, 96), (960, 101), (171, 123), (402, 801),
                 (480, 360), (965, 707), (1280, 737), (1920, 1080), (2160, 3840)]:
        y, x = np.ogrid[:h, :w]
        rgb = np.stack([(13*x + 3*y) % 256, (5*x + 17*y + 19) % 256,
                        (x ^ y ^ 157) % 256], axis=2).astype(np.uint8)
        scale = long_side / max(w, h)
        wh = (round(w*scale), round(h*scale))
        img = Image.fromarray(rgb).resize(wh, Image.Resampling.BILINEAR)
        tiles, coords, (ny, nx) = extract_tiles(np.asarray(img), 96, 48)
        selected = {0, nx-1, nx*ny//2, nx*(ny-1), nx*ny-1}
        fields = [str(w), str(h), str(wh[0]), str(wh[1])]
        for i, (tile, (tx, ty)) in enumerate(zip(tiles, coords, strict=True)):
            checksum = '-'
            if i in selected:
                q = (tile.astype(np.int16)-128).astype(np.int8)
                checksum = hashlib.sha256(q.tobytes()).hexdigest()
            fields.append(f'{tx}:{ty}:{checksum}')
        rows.append(' '.join(fields))
    return '\n'.join(rows) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    result = fixtures()
    if parser.parse_args().check:
        if DEST.read_text(encoding='ascii') != result:
            raise SystemExit('FAIL: stale tiler reference')
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_bytes(result.encode('ascii'))
    cells = [s for row in result.splitlines()[1:] for s in row.split()[4:]]
    print('scenes', len(result.splitlines())-1, 'coordinates', len(cells),
          'SHA256 checks', sum(not s.endswith('-') for s in cells))
