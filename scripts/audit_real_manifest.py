"""R0/S4: private photo inventory and an archive-only B7 capture-overlap audit."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from exw.data.fseries import LABELS, MAN, RAW, ROOT, digest, read_rows, safe
from exw.data.guard import REAL_TEST_DIR

RESULT = ROOT / 'results/next_phase'
OUTPUT = ROOT / 'data/real_manifest.csv'
SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff'}
CLASSES = {'exw_suspect', 'other_condition', 'healthy'}


class Components:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = sorted((self.root(i), self.root(j)))
        self.parent[b] = a


def locked_fingerprints():
    """Only exclusion fingerprints escape this function. Never emit an image or locked path."""
    with (REAL_TEST_DIR / 'checksums.sha256').open(encoding='utf-8-sig') as stream:
        entries = [line.strip().split(maxsplit=1) for line in stream if line.strip()]
    hashes, perceptual = set(), []
    names = {name for _, name in entries}
    if (len(entries) != 22 or len(names) != 22 or
            names != {p.name for p in (REAL_TEST_DIR / 'originals').iterdir()}):
        raise ValueError('Locked inventory changed')
    for expected, name in entries:
        path = REAL_TEST_DIR / 'originals' / name
        if Path(name).name != name or path.is_symlink() or path.resolve() != path:
            raise ValueError('Invalid locked original path')
        with path.open('rb') as image:
            if hashlib.file_digest(image, 'sha256').hexdigest() != expected.lower():
                raise ValueError('Locked checksum mismatch')
        hashes.add(expected.lower())
        perceptual.append(fingerprint(path)[0])
    return hashes, set(perceptual)


def fingerprint(path):
    with Image.open(path) as im:
        norm = ImageOps.exif_transpose(im)
        return int(str(imagehash.phash(norm.convert('RGB'))), 16), norm.size


def paths():
    keep = list(RAW.iterdir())  # do not descend into the locked root
    for sub in ('raw_duplicates', 'real_batch_v1/images', 'interim', 'external'):
        anchor = ROOT / 'data' / sub
        keep.extend(p for p in anchor.rglob('*') if 'ethio_nsis' not in p.parts)
    return sorted({safe(p) for p in keep if p.suffix.lower() in SUFFIXES and p.is_file()})


def archive():
    source = {r['image_id']: r for r in read_rows(MAN / 'all_sources.csv')}
    details = {r['image_id']: r for r in read_rows(MAN / 'lineage.csv')}
    by_path = {r['path'].casefold(): source[uid] | r for uid, r in details.items() if r['path']}
    slots = {f'F{i:02}': read_rows(ROOT / f'results/f_series/F{i:02}/train.csv') for i in range(1, 13)}
    used = defaultdict(set)
    for slot, rows in slots.items():
        for r in rows:
            for id_ in (r['image_id'], r['parent_leaf'], r['parent_soil']):
                if id_ and id_ in source and source[id_]['sha256'] != 'unknown':
                    used[source[id_]['sha256']].add(slot)
    batch = read_rows(ROOT / 'data/real_batch_v1/manifest.csv')
    r1 = json.loads((ROOT / 'results/real_v1/seed_0/report.json').read_text(encoding='utf-8'))
    skipped = set(r1['audit']['skipped_train_overlap_with_f_series'])
    added = [r for r in batch if r['split'] == 'train' and r['farm_label'] == 'healthy'
             and r['filename'] not in skipped]
    if len(added) != r1['real_train_images']:
        raise ValueError('Cannot reconstruct historical real_v1 healthy membership')
    for r in added:
        used[r['sha256']].add('real_v1_added_healthy')
    return by_path, source, details, slots, used, batch


def metadata(path, weak, archived, batch, labels_v2):
    rel = path.relative_to(ROOT).as_posix()
    r = weak.get(path.name.casefold(), {})
    a = archived.get(rel.casefold(), {})
    b = batch.get(path.name.casefold(), {})
    candidates = {x for x in labels_v2.get(path.name.casefold(), ()) if x in CLASSES}
    draft = r.get('farm_label', '')
    label = draft or b.get('farm_label', '') or a.get('label', '')
    if not label and len(candidates) == 1:
        label = next(iter(candidates))
    conflict = len(candidates | ({label} if label in CLASSES else set())) > 1
    provenance = 'ai_draft' if r or b or (label and not a) else a.get('provenance', '')
    host_keys = {'banana', 'enset'}
    raw_host = r.get('species_note', '').rstrip('?').strip().lower()
    host = next((x for x in (a.get('origin'), raw_host) if x in host_keys), 'unknown')
    site = r.get('site_id', '')
    group = f'proxy:site:{site}' if site.startswith('S') and site[1:].isdigit() else ''
    land = '/landscapes/' in rel
    close = a.get('source') == 'public_leaf' or 'closeup' in r.get('scene_type', '')
    wide = r.get('usable_wide_view') == 'yes' or '/Wide farm test/' in rel
    if '/Wide farm test/' in rel and not label:
        label, provenance = 'healthy', 'folder_label'
    src = 'wide' if wide else 'close' if close else 'background' if land else 'other_or_unknown'
    if not group and not r and a.get('capture_group') and src != 'wide':
        group = a['capture_group']
    if not group and src != 'wide' and b.get('capture_group'):
        group = 'batch:' + b['capture_group']
    return dict(path=rel, source=src, host=host, host_inferred='yes' if host != 'unknown' else '',
                label='healthy' if label=='healthy_background' else label or 'unknown',
                provenance=provenance or 'unlabeled', usable_wide_view='yes' if wide else 'no',
                capture_group=group, site_id=site, farm_id=r.get('farm_id',''),
                raw_index=r.get('idx',''), box_key=path.name, metadata_conflict='yes' if conflict else 'no')


def write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if OUTPUT.exists() or (RESULT / 'r0_summary.json').exists():
        raise FileExistsError('R0 is frozen; archive existing outputs before rerunning')
    locked_sha, locked_phash = locked_fingerprints()
    archived, source, details, slots, used, batch = archive()
    weak = {}
    for r in read_rows(LABELS):
        weak.setdefault(r['filename'].casefold(), r)
    labels_v2 = defaultdict(set)
    for r in read_rows(ROOT / 'data/real_batch_v2/manifest.csv'):
        labels_v2[r['filename'].casefold()].add(r['farm_label'])
    batch = {r['filename'].casefold():r for r in batch}
    rows, exclude, bad = [], [], []
    for path in paths():
        sha = digest(path)
        try:
            p, (w, h) = fingerprint(path)
        except (OSError, ValueError):
            bad.append(path.relative_to(ROOT).as_posix())
            continue
        row = metadata(path, weak, archived, batch, labels_v2)
        row.update(sha256=sha, phash=f'{p:016x}', width=w, height=h,
                   past_training=('documented' if used[sha] else 'not_documented'),
                   past_training_runs=';'.join(sorted(used[sha])))
        rows.append(row)
        exclude.append(sha in locked_sha or any((p ^ q).bit_count() <= 4 for q in locked_phash))
    dup, capture = Components(len(rows)), Components(len(rows))
    anchors = {}
    fingerprints = [int(r['phash'],16) for r in rows]
    for i, row in enumerate(rows):
        for j in range(i):
            if (fingerprints[i] ^ fingerprints[j]).bit_count() <= 4 or row['sha256']==rows[j]['sha256']:
                dup.join(i,j)
                capture.join(i,j)
        if row['capture_group']:
            capture.join(i, anchors.setdefault(row['capture_group'], i))
    excluded = {dup.root(i) for i, mark in enumerate(exclude) if mark}
    captures = {capture.root(i) for i,r in enumerate(rows) if r['capture_group'] and dup.root(i) not in excluded}
    used_groups = {dup.root(i) for i, r in enumerate(rows) if r['past_training']=='documented'}
    kept = []
    for i, r in enumerate(rows):
        if dup.root(i) in excluded:
            continue
        group = capture.root(i)
        r.update(phash_group=f'p{dup.root(i):05}', capture_component=f'c{group:05}' if group in captures else '',
                 related_past_training='yes' if dup.root(i) in used_groups else 'no')
        kept.append(r)
    unique = list({r['sha256']:r for r in reversed(kept)}.values())
    wide = [r for r in unique if r['usable_wide_view']=='yes']
    unresolved = [r for r in wide if not r['capture_component'] or r['metadata_conflict']=='yes']
    groups = Counter(r['capture_component'] for r in wide if r['capture_component'])
    counts = Counter('/'.join((r['source'],r['host'],r['label'])) for r in unique)
    s4 = []
    b7_ids = {f'raw:{i}' for i in range(27,33)}
    b7_shas = {source[i]['sha256'] for i in b7_ids}
    b7_groups = {details[i]['original_group'] for i in b7_ids}
    b7_sites = {r['site_id'] for r in weak.values() if 'raw:'+r['idx'] in b7_ids}
    b7_phash = {int(details[i]['phash'],16) for i in b7_ids if details[i]['phash']}
    raw_id = {'raw:'+r['idx']:r for r in weak.values()}
    for name, train in slots.items():
        if int(name[1:]) < 7:
            continue
        raw = [r for r in train if r['image_id'] in raw_id]
        same_sha = [r for r in raw if r['sha256'] in b7_shas]
        same_site = [r for r in raw if raw_id[r['image_id']]['site_id'] in b7_sites]
        same_source = [r for r in raw if details[r['image_id']]['original_group'] in b7_groups]
        same_phash = [r for r in raw if details[r['image_id']]['phash'] and any(
            (int(details[r['image_id']]['phash'],16)^q).bit_count()<=4 for q in b7_phash)]
        s4.append(dict(slot=name, exact_files=len(same_sha), near_files=len(same_phash),
                       same_raw_site=len(same_site), same_capture_proxy=len(same_source)))
    summary = dict(paths_checked=len(rows)+len(bad), inventory_paths=len(kept), exact_unique=len(unique),
                   phash_groups=len({r['phash_group'] for r in kept}), undecodable=len(bad),
                   excluded_by_locked=len(rows)-len(kept), directly_matching_locked=sum(exclude),
                   documented_used_unique=sum(r['past_training']=='documented' for r in unique),
                   by_source_host_class=dict(sorted(counts.items())), wide_unique=len(wide),
                   wide_labels=dict(Counter(r['label'] for r in wide)), wide_group_sizes=sorted(groups.values(), reverse=True),
                   wide_unresolved=len(unresolved), wide_unresolved_captures=sum(not r['capture_component'] for r in wide),
                   wide_conflicting_labels=sum(r['metadata_conflict']=='yes' for r in wide),
                   five_fold_gate=len(groups)>=5 and not unresolved, b7_capture_audit=s4)
    RESULT.mkdir(exist_ok=True)
    if bad:
        (RESULT/'r0_decode_errors.json').write_text(json.dumps(bad,indent=2)+'\n', encoding='utf-8')
    write(OUTPUT, kept)
    (RESULT/'r0_summary.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
