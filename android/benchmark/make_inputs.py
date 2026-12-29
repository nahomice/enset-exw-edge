"""D5: verify the shared Android benchmark workload on the packaged model fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exw.config import load_config
from exw.data.tiling import extract_tiles, tile_grid

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / 'android/parity/golden'
TILE_COUNT = 64
SCENE_COUNT = 3


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def reconstruct(tiles, height, width, size, stride):
    ys, xs = tile_grid(height, width, size, stride)
    require(tiles.dtype == np.uint8 and tiles.shape == (len(ys)*len(xs), size, size, 3),
            'Wrong scene tile layout')
    rgb = np.zeros((height, width, 3), np.uint8)
    for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
        rgb[y:y+size, x:x+size] = tiles[i]
    require(np.array_equal(extract_tiles(rgb, size, stride)[0], tiles),
            'Overlapping tiles disagree or are out of order')
    return rgb


def generate():
    root = ROOT / 'results/f_series'
    cache = root / 'farm_val.npz'
    frozen = root / 'freeze.json'
    require(all(p.resolve() == p for p in (cache, frozen, GOLDEN)), 'Redirected input/output')
    expected = json.loads(frozen.read_bytes())['sha256']['results/f_series/farm_val.npz']
    require(sha(cache.read_bytes()) == expected, 'Synthetic cache hash mismatch')
    cfg = load_config(ROOT / 'configs/default.yaml')
    h, w = cfg['synthetic']['height'], cfg['synthetic']['width']
    size, stride = cfg['tiles']['size'], cfg['tiles']['stride']
    manifest = json.loads((GOLDEN / 'manifest.json').read_bytes())
    require(manifest['schema'] == 'exw-android-model-v1', 'Unexpected Android manifest')
    index = (GOLDEN / 'vectors.json').read_bytes()
    require(sha(index) == manifest['vectors']['sha256'], 'Stale vector index')
    vectors = json.loads(index)
    packed = (GOLDEN / 'inputs.bin').read_bytes()
    require(vectors['schema'] == 'exw-android-vectors-v1' and
            vectors['model_sha256'] == manifest['model_sha256'] and
            sha(packed) == vectors['packed_sha256']['inputs.bin'] and
            len(packed) == vectors['count'] * size * size * 3 and vectors['count'] >= TILE_COUNT
            and all(row['kind'] == 'synthetic' for row in vectors['tiles'][:TILE_COUNT]),
            'Invalid synthetic benchmark inputs')
    prefix = packed[:TILE_COUNT * size * size * 3]
    scenes, raw = [], bytearray()
    with np.load(cache, allow_pickle=False) as z:
        lengths, ids = z['lengths'], z['ids']
        require(len(ids) >= SCENE_COUNT and np.all(z['origin'] == 'synthetic')
                and all(str(i).startswith('syn:farm_val:') for i in ids), 'Non-synthetic cache')
        tiles = z['X'][:sum(lengths[:SCENE_COUNT])]
        offset = 0
        for i in range(SCENE_COUNT):
            n = int(lengths[i])
            batch = tiles[offset:offset+n]
            rgb = reconstruct(batch, h, w, size, stride)
            raw.extend(rgb.tobytes())
            scenes.append(dict(id=str(ids[i]), count=n, rgb_sha256=sha(rgb.tobytes()),
                               tiles_sha256=sha((batch.astype(np.int16)-128).astype(np.int8).tobytes())))
            offset += n
    spec = dict(schema='exw-phone-v1', model_sha256=manifest['model_sha256'],
                cache_sha256=expected, input_sha256=sha(packed), first_tiles=TILE_COUNT,
                prefix_sha256=sha(prefix), scenes_sha256=sha(raw), width=w, height=h,
                tile_size=size, stride=stride, scenes=scenes)
    require(sha((json.dumps(spec, indent=2) + '\n').encode()) == manifest['benchmark']['sha256'],
            'Stale benchmark index')
    return spec, bytes(raw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    spec, raw = generate()
    for name, content in [('bench_scenes.rgb', raw),
                          ('bench_index.json', (json.dumps(spec, indent=2)+'\n').encode())]:
        dest = GOLDEN / name
        require(dest.resolve() == dest, 'Redirected output')
        if not args.check:
            dest.write_bytes(content)
        require(dest.is_file() and dest.read_bytes() == content, f'Stale benchmark asset {name}')
    print('PASS: first', spec['first_tiles'], 'tiles;', len(spec['scenes']), 'scenes;',
          sum(s['count'] for s in spec['scenes']), 'retiled inputs;', spec['scenes_sha256'])
