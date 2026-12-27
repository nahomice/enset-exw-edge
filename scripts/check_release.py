"""Fail if private data occurs in the index or any outgoing commit (even if later deleted)."""

import argparse
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = {
    'data/readme.md', 'data/raw/.gitkeep', 'data/interim/.gitkeep',
    'data/external/.gitkeep', 'data/external/readme.md', 'data/manifests/.gitignore',
    'data/schema/boxes_example.json', 'data/schema/manifest_columns.md',
    'data/schema/metadata_template.csv', 'data/schema/capture_log_template.csv',
    'data/schema/permission_template.md', 'results/.gitkeep', 'results/readme.md',
}


def restricted(path):
    name = path.lower()
    if name.startswith(('data/', 'results/')):
        return name not in PUBLIC
    return PurePosixPath(name).suffix in {'.keras', '.tflite', '.npy', '.npz', '.sof', '.rbf'}


def check(base, root=ROOT):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root)

    paths = git('ls-files', '-z').split(b'\0')
    for commit in git('rev-list', f'{base}..HEAD').splitlines():
        paths.extend(git('diff-tree', '--root', '-m', '-r', '--no-commit-id', '--no-renames',
                         '--diff-filter=AMT', '--name-only', '-z', commit.decode()).split(b'\0'))
    return {p for p in paths if p and restricted(p.decode('utf-8', 'surrogateescape'))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='origin/main')
    blocked = check(parser.parse_args().base)
    if blocked:
        raise SystemExit(f'BLOCK: {len(blocked)} private/generated paths in index or outgoing history')
    print('PASS: no restricted paths in index or outgoing history')
