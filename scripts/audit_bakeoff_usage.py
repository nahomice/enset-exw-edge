"""Inventory evidence of historical image use. Never open photographs or infer non-use."""

import csv
import json
import re
from pathlib import Path

from exw.data.guard import assert_not_real_test_path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = {
    'models_comparison': ('nano', 'small', 'base', 'wide', 'k5', 'deep'),
    'hybrid_models': ('small', 'k5', 'nano'),
    'soil_landscape_models': ('k5', 'small'),
    'senescence_hardened_models': ('k5', 'small'),
    'hybrid_models_v2': ('nano', 'small', 'k5'),
}


def candidates(rows):
    return [r for r in rows if (
        r['source_group'].split(' ')[0] == 'groupA'
        and re.fullmatch(r'S\d+', r['site_id']) and r['farm_id'].startswith(r['site_id'] + 'F')
        and r['usable_wide_view'] == 'yes' and r['scene_type'] in ('row_view', 'wide_field')
        and r['farm_label'] == 'healthy' and r['provenance'] == 'ai_draft'
        and r['species_note'] == 'banana?' and not r['duplicate_of']
        and re.fullmatch(r'[\w-]+\.jpe?g', r['filename'], re.I)
        and 'sample' not in r['filename'].lower()
    )]


def evidence_keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if re.search('manifest|sha256|filename|image_id|source_file|selection|fine.?tun', key, re.I):
                yield key
            yield from evidence_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from evidence_keys(value)


def main():
    path = ROOT / 'data/raw/real_farm/labels.csv'
    assert_not_real_test_path(path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = candidates(csv.DictReader(f))
    names = {r['filename'].casefold() for r in rows}
    print(f'groupA candidates: {len(names)} unique files, {len(rows)} rows, '
          f'{len({r["site_id"] for r in rows})} recorded site IDs')
    number = 0
    for family, models in HISTORY.items():
        for model in models:
            number += 1
            report = ROOT / 'results' / family / model / 'report.json'
            assert_not_real_test_path(report)
            print(f'E{number:03d} {family}/{model}:', end=' ')
            if not report.is_file():
                print('missing report')
                continue
            raw = report.read_text(encoding='utf-8')
            matches = sum(name in raw.casefold() for name in names)
            print('evidence keys', sorted(set(evidence_keys(json.loads(raw)))),
                  'candidate filename mentions', matches)
    print('Mentions need review. Non-use requires complete historical membership and selection records.')


if __name__ == '__main__':
    main()
