"""Prepare the private V2 manifest. Historical V1 results are archival only."""

import json

from exw.data.development import BATCH, FIELDS, build
from exw.data.fseries import require, safe, write_rows

if __package__:
    from .verify_test_set import CHECKSUMS, load_checksums
else:
    from verify_test_set import CHECKSUMS, load_checksums


def audit():
    locked, errors = load_checksums(CHECKSUMS)
    require(not errors, 'Invalid holdout checksum list')
    return build(locked)


if __name__ == '__main__':
    rows, summary = audit()
    safe(BATCH).mkdir(exist_ok=True)
    for name, payload in (('manifest.csv', rows), ('review.csv', [r for r in rows if r['reason']])):
        path = safe(BATCH / name)
        tmp = safe(path.with_suffix('.tmp'))
        write_rows(tmp, payload, fields=FIELDS)
        tmp.replace(path)
    report = json.dumps(summary, indent=2)
    safe(BATCH / 'summary.json').write_text(report + '\n', encoding='utf-8')
    print(report)
