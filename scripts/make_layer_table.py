"""Generate only the S0 layer table. For a coherent release use export_hw_files.py --all."""

import argparse

from exw.hw_export import CONTROL, TABLE, describe, manifest, model_bytes, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=CONTROL)
    args = parser.parse_args()
    blob = model_bytes(args.model)
    _, _, layers, memories = describe(blob)
    spec = manifest(blob, layers, memories)
    TABLE.write_bytes(table(spec))
    print(TABLE, spec['model_sha256'], spec['totals'])


if __name__ == '__main__':
    main()
