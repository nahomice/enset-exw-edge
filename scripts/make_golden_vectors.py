"""Generate deterministic S0 synthetic vectors, checking each layer against BUILTIN_REF."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from exw.golden import requantize
from exw.hw_export import (
    CONTROL,
    ROOT,
    SIM,
    check,
    describe,
    encode_mem,
    json_bytes,
    model_bytes,
    sha,
)


def stratify(labels, n, seed):
    check(n >= 86, 'Need at least 256 class-stratified inputs before corners')
    rng = np.random.default_rng(seed)
    groups = [rng.choice(np.flatnonzero(labels == c), n, replace=False) for c in range(3)]
    return np.stack(groups, axis=1).ravel()


def saturation(first, shape):
    # Align a periodic extreme-valued RGB pattern with one first-layer filter.
    w = first['w']
    high = np.where(w >= 0, 127, -128)
    acc = (w * high).sum(axis=(1, 2, 3)) + first['b']
    raw = requantize(acc, first['mult'], first['shift']) + first['z_out']
    ch = int(raw.argmax())
    pattern = high[ch]
    if raw[ch] <= first['hi']:
        low = np.where(w >= 0, -128, 127)
        acc = (w * low).sum(axis=(1, 2, 3)) + first['b']
        raw = requantize(acc, first['mult'], first['shift']) + first['z_out']
        ch = int(raw.argmin())
        pattern = low[ch]
    clipped = int(np.clip(raw[ch], first['lo'], first['hi']))
    check(clipped != raw[ch], 'No saturating first-layer case for these weights')
    tiled = np.tile(pattern, (math.ceil(shape[0]/pattern.shape[0]), math.ceil(shape[1]/pattern.shape[1]), 1))
    return tiled[:shape[0], :shape[1]].astype(np.int8), dict(channel=ch, before=int(raw[ch]), after=clipped)


def inputs(golden, seed, n):
    source = ROOT / 'results/f_series/synthetic.npz'
    freeze = ROOT / 'results/f_series/freeze.json'
    check(source.resolve() == source and freeze.resolve() == freeze, 'Redirected synthetic cache')
    expected = json.loads(freeze.read_text(encoding='utf-8'))['sha256']['results/f_series/synthetic.npz']
    check(sha(source.read_bytes()) == expected, 'Synthetic cache hash mismatch')
    with np.load(source, allow_pickle=False) as cache:
        x, y, ids = cache['X'], cache['y'], cache['ids']
        check(x.dtype == np.uint8 and x.shape == (len(y), 96, 96, 3)
              and len(ids) == len(y) and np.all(cache['origin'] == 'synthetic')
              and all(str(i).startswith('syn:train:') for i in ids), 'Expected synthetic RGB train tiles')
    items = [((x[i].astype(np.int16)-128).astype(np.int8),
              dict(kind='synthetic', index=int(i), label=int(y[i]), image_id=str(ids[i])))
             for i in stratify(y, n, seed)]
    shape = x.shape[1:]
    checker = np.indices(shape[:2]).sum(0) % 2
    for name, tile in [('all_zero', np.zeros(shape, np.uint8)),
                       ('all_255', np.full(shape, 255, np.uint8)),
                       ('noise', np.random.default_rng(seed).integers(0, 256, shape, np.uint8)),
                       ('checkerboard', np.repeat((checker*255)[..., None], 3, axis=2))]:
        items.append(((tile.astype(np.int16)-128).astype(np.int8), dict(kind=name)))
    tile, witness = saturation(golden.layers[0], shape)
    items.append((tile, dict(kind='saturation', first_pixel=witness)))
    return items, expected


def compare_layer(tile, layer, expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(f'STOP {tile}/{layer}: golden {expected.shape} {expected.dtype} '
                         f'vs reference {actual.shape} {actual.dtype}')
    if not np.array_equal(expected, actual):
        at = tuple(map(int, np.argwhere(expected != actual)[0]))
        raise ValueError(f'STOP {tile}/{layer} at {at}: golden={expected[at]}, reference={actual[at]}')


def generate(blob, golden, ref, layers, seed, n, sink):
    items, dataset = inputs(golden, seed, n)
    base = SIM / 'out/golden'
    records, all_inputs, all_logits = [], bytearray(), bytearray()
    checks = 0
    for i, (tile, item) in enumerate(items):
        tag = f'tile_{i:03d}'
        logits, activations = golden.forward_int8(tile, return_all=True)
        ref.set_tensor(ref.get_input_details()[0]['index'], tile[None])
        ref.invoke()
        for layer, actual in zip(layers, activations, strict=True):
            compare_layer(tag, layer['id'], actual, ref.get_tensor(layer['tensor'])[0])
            checks += 1
        compare_layer(tag, 'logits', logits, ref.get_tensor(ref.get_output_details()[0]['index'])[0])
        if item['kind'] == 'saturation':
            witness = item['first_pixel']
            check(activations[0][0, 0, witness['channel']] == witness['after'], 'No observed saturation')
        arrays = {'input': tile, **{s['id']: a for s, a in zip(layers, activations, strict=True)},
                  'logits': logits}
        hashes = {}
        for key, array in arrays.items():
            filename = f'{tag}_{key}.mem'
            encoded = encode_mem(array, 8)
            sink(base / filename, encoded)
            hashes[filename] = sha(encoded)
        all_inputs.extend(tile.tobytes())
        all_logits.extend(logits.tobytes())
        records.append(dict(id=tag, **item, logits=logits.tolist(), argmax=int(logits.argmax()), sha256=hashes))
    packed = {'inputs.bin': bytes(all_inputs), 'logits.bin': bytes(all_logits)}
    for name, data in packed.items():
        sink(base / name, data)
    report = dict(model_sha256=sha(blob), source='results/f_series/synthetic.npz', source_sha256=dataset,
                  seed=seed, per_class=n, count=len(items), layer_checks=checks,
                  interpreter='BUILTIN_REF', mismatches=0, layer_order=[s['id'] for s in layers],
                  packed_sha256={k: sha(v) for k, v in packed.items()}, tiles=records)
    content = json_bytes(report)
    sink(base / 'vectors.json', content)
    print(f'BUILTIN_REF PASS: {len(items)} inputs, {checks} layer comparisons, '
          f'{len(items)} logit vectors, 0 mismatches; saturation={witness}')
    return dict(index='../out/golden/vectors.json', sha256=sha(content), count=len(items), seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=CONTROL)
    args = parser.parse_args()
    blob = model_bytes(args.model)
    golden, ref, layers, _ = describe(blob)
    (SIM / 'out/golden').mkdir(parents=True, exist_ok=True)
    print(generate(blob, golden, ref, layers, 0, 86, lambda path, data: path.write_bytes(data)))


if __name__ == '__main__':
    main()
