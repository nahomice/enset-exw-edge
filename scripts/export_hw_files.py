"""S0 one-command export: python scripts/export_hw_files.py --all [--model results/.../model.tflite]."""

import argparse
import json

from exw.hw_export import (
    ASSET,
    CONTROL,
    SIM,
    TABLE,
    check,
    describe,
    encode_mem,
    json_bytes,
    manifest,
    model_bytes,
    sha,
    table,
)

if __package__:
    from .make_golden_vectors import generate
else:
    from make_golden_vectors import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=CONTROL)
    parser.add_argument('--all', action='store_true', help='also generate test vectors and stage Android asset')
    parser.add_argument('--check', action='store_true', help='compare against disk, writing nothing')
    args = parser.parse_args()
    blob = model_bytes(args.model)
    golden, ref, layers, memories = describe(blob)
    spec = manifest(blob, layers, memories)
    vectors = SIM / 'vectors'
    target = vectors / 'manifest.json'

    def sink(path, data):
        check(path.resolve() == path, f'Redirected output: {path}')
        if not args.check:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        check(path.read_bytes() == data, f'Missing, corrupt or stale: {path}')

    if args.all:
        if ASSET.exists() and not args.check and ASSET.read_bytes() != blob:
            old = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {}
            check(old.get('model_sha256') == sha(ASSET.read_bytes()), 'Refusing to replace unrelated app model')
        spec['vectors'] = generate(blob, golden, ref, layers, 0, 86, sink)
        sink(ASSET, blob)
    elif args.check:
        index = SIM / 'out/golden/vectors.json'
        report = json.loads(index.read_text(encoding='utf-8'))
        check(report['model_sha256'] == spec['model_sha256'] and report['seed'] == 0
              and report['count'] == len(report['tiles']) and report['mismatches'] == 0,
              'Missing, corrupt or stale golden vectors')
        spec['vectors'] = dict(index='../out/golden/vectors.json', sha256=sha(index.read_bytes()),
                               count=report['count'], seed=report['seed'])
        sink(ASSET, blob)
    for filename, (array, bits) in memories.items():
        sink(vectors / filename, encode_mem(array, bits))
    sink(TABLE, table(spec))
    sink(target, json_bytes(spec))
    print('CHECK' if args.check else 'EXPORT', 'PASS:', spec['model_sha256'],
          len(layers), 'layers,', len(memories), 'memory files;', spec['totals'],
          'peak bytes', spec['peak_output_bytes'])


if __name__ == '__main__':
    main()
