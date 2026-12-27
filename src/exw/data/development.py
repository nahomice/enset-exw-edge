"""Build a new, auditable development cohort without copying photos or altering frozen studies."""

from collections import Counter, defaultdict
from datetime import date

import imagehash
from PIL import Image, ImageOps

from exw.data.fseries import LABELS, MAN, RAW, ROOT, digest, read_rows, require, safe
from exw.data.quality import check_image

BATCH = ROOT / 'data/real_batch_v2'
FIELDS = ['filename', 'sha256', 'farm_label', 'split_group', 'split', 'reason']


def known(value):
    return value not in {'', 'na', 'n/a', 'none', 'nan', 'sweb', '0', '-'} and 'unknown' not in value


def partition(rows):
    """Join transitive capture and duplicate links, including historical and rejected rows."""
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    anchors, hashes = {}, []
    for i, row in enumerate(rows):
        for field in ('sha256', 'site_id', 'farm_id', 'date', 'capture_group', 'original_group'):
            value = row.get(field, '').strip().casefold()
            if known(value):
                # The original and component capture IDs use the same namespace.
                key = ('capture' if field.endswith('_group') else field, value)
                join(i, anchors.setdefault(key, i))
        if row.get('phash'):
            h = int(row['phash'], 16)
            for j, other in hashes:
                if (h ^ other).bit_count() <= 4:
                    join(i, j)
            hashes.append((i, h))

    history = {find(i) for i, row in enumerate(rows) if row.get('historical')}
    conflicts = {find(i) for i, row in enumerate(rows) if 'conflict' in row.get('reason', '')}
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get('historical'):
            continue
        group = find(i)
        row['split_group'] = f'group_{group:04d}'
        row['split'] = 'quarantine'
        if not row['reason']:
            if group in history:
                row['reason'] = 'linked_to_historical_group'
            elif group in conflicts:
                row['reason'] = 'linked_to_conflict'
            else:
                groups[group].append(row)

    # Reserve whole groups, retaining at least one healthy training group. A
    # single group is insufficient: do not silently fall back to a tile split.
    ordered = sorted(groups, key=lambda g: (len(groups[g]), g))
    healthy = [g for g in ordered if any(r['farm_label'] == 'healthy' for r in groups[g])]
    validation = {g for g in ordered if g not in healthy}
    if len(healthy) >= 2:
        validation.update(healthy[:max(1, round(len(healthy) * .3))])
    for g in ordered:
        for row in groups[g]:
            if len(healthy) < 2:
                row['reason'] = 'insufficient_independent_healthy_groups'
            elif g in validation:
                row['split'] = 'val'
            elif row['farm_label'] == 'healthy':
                row['split'] = 'train'
            else:
                row['reason'] = 'no_box_for_supervised_tile_training'


def reconcile(records, locked_names):
    """Never settle contradictory labels by CSV order."""
    by_file = defaultdict(list)
    for rec in records:
        name = rec['filename'].strip().casefold()
        require(name and '/' not in name and '\\' not in name and ':' not in name
                and name.endswith(('.jpg', '.jpeg', '.png')), 'Expected a raw image basename')
        if name not in locked_names:
            by_file[name].append({k: v.strip().casefold() for k, v in rec.items() if v})
    for name, items in sorted(by_file.items()):
        keys = ('farm_label', 'site_id', 'farm_id', 'date', 'label_status', 'usable_wide_view')
        row = {key: items[0].get(key, '') for key in keys}
        row.update(filename=name, reason='', sha256='')
        for key in keys:
            if len({r.get(key, '') for r in items}) > 1:
                row['reason'] = f'conflict_{key}'
                row['farm_label'] = ''
                break
        yield row


def build(locked):
    """Use only the checksum list for name/content exclusion; never open final images."""
    require(len(locked) == 22 and len(set(locked.values())) == 22, 'Invalid holdout inventory')
    locked_names = {n.casefold() for n in locked}
    locked_hashes = set(locked.values())
    records = [r for path in sorted(safe(RAW / 'labels_batch').glob('*.csv')) for r in read_rows(path)]
    require(records, 'No metadata rows')
    source = read_rows(MAN / 'all_sources.csv')
    lineage = read_rows(MAN / 'lineage.csv')
    capture = {'raw:' + r['idx']: r for r in read_rows(LABELS)}
    old, raw_by_sha = [], defaultdict(list)
    for r, detail in zip(source, lineage, strict=True):
        require(r['image_id'] == detail['image_id'], 'Mismatched lineage')
        if r['split'] in ('train', 'val'):
            require(r['sha256'] not in locked_hashes, 'Historical train/val overlaps locked hashes')
        if r['image_id'].startswith('raw:'):
            info = capture[r['image_id']]
            old.append(dict(r, phash=detail['phash'], original_group=detail['original_group'],
                            site_id=info['site_id'], farm_id=info['farm_id'], date=info['date'],
                            historical=True))
            raw_by_sha[r['sha256']].append(r)
    rows = list(reconcile(records, locked_names))
    files = {f.name.casefold(): f for f in RAW.iterdir() if f.is_file()}
    seen = {}
    for row in rows:
        path = files.get(row['filename'])
        if path is None:
            row['reason'] = row['reason'] or 'missing_file'
            continue
        sha = digest(path)
        if sha in locked_hashes:
            row['reason'] = 'locked_content'
            continue
        row.update(filename=path.name, sha256=sha)
        previous = seen.setdefault(sha, row)
        if previous is not row:
            if previous['farm_label'] != row['farm_label']:
                previous['reason'] = row['reason'] = 'conflict_same_content'
            else:
                row['reason'] = row['reason'] or 'duplicate_bytes'
        history = raw_by_sha.get(sha, [])
        if history:
            row['reason'] = row['reason'] or 'historical_' + history[0]['split']
            continue
        with Image.open(path) as im:
            row['phash'] = str(imagehash.phash(ImageOps.exif_transpose(im).convert('RGB')))
        if row['reason']:
            continue
        try:
            date.fromisoformat(row['date'])
        except ValueError:
            row['reason'] = 'missing_capture_date'
            continue
        if not all(known(row[k]) for k in ('site_id', 'farm_id')):
            row['reason'] = 'unverified_group'
        elif (row['label_status'] != 'confirmed' or row['usable_wide_view'] != 'yes'
              or row['farm_label'] not in {'healthy', 'other_condition', 'exw_suspect'}):
            row['reason'] = 'needs_label_or_view_review'
        else:
            qc = check_image(path)
            if qc['blurred'] or not qc['exposure_ok']:
                row['reason'] = 'needs_quality_review'
    partition(old + rows)
    summary = dict(input_rows=len(records), locked_rows=sum(
        r['filename'].strip().casefold() in locked_names for r in records),
        unique_nonlocked_names=len(rows), split_counts=dict(Counter(r['split'] for r in rows)),
        reasons=dict(Counter(r['reason'] for r in rows if r['reason'])),
        stale_training_labels=sum(r['farm_label'] == 'other_condition' and any(
            p['split'] == 'train' and p['label'] == 'healthy' for p in raw_by_sha.get(r['sha256'], [])
        ) for r in rows))
    return [{key: row[key] for key in FIELDS} for row in rows], summary
