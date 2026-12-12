#!/usr/bin/env python
"""Verify the final real Enset test set is unchanged.

Fails if any file in ``data/raw/real_enset_test/originals`` was added, removed, or
modified relative to ``data/raw/real_enset_test/checksums.sha256``.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = REPO_ROOT / "data" / "raw" / "real_enset_test"
ORIGINALS = TEST_DIR / "originals"
CHECKSUMS = TEST_DIR / "checksums.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(path: Path) -> tuple[dict[str, str], list[str]]:
    expected: dict[str, str] = {}
    errors: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            errors.append(f"{path.name}:{line_number}: expected '<hash>  <filename>'")
            continue
        digest, name = parts[0].lower(), parts[1].strip()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            errors.append(f"{path.name}:{line_number}: invalid SHA-256 digest")
            continue
        if not name:
            errors.append(f"{path.name}:{line_number}: empty filename")
            continue
        if name in expected:
            errors.append(f"{path.name}:{line_number}: duplicate entry for {name}")
            continue
        expected[name] = digest
    return expected, errors


def main() -> int:
    if not TEST_DIR.is_dir():
        print(f"FAIL: test folder not found: {TEST_DIR}")
        return 1
    if not CHECKSUMS.is_file():
        print(f"FAIL: checksums file not found: {CHECKSUMS}")
        return 1
    if not ORIGINALS.is_dir():
        print(f"FAIL: originals folder not found: {ORIGINALS}")
        return 1

    expected, errors = load_checksums(CHECKSUMS)
    if not expected:
        errors.append(f"{CHECKSUMS.name}: no checksums found")

    entries = list(ORIGINALS.iterdir())
    subdirectories = [p for p in entries if p.is_dir()]
    actual = {p.name: p for p in entries if p.is_file()}
    if subdirectories:
        errors.append(
            "unexpected subdirectory/directories in originals/: "
            + ", ".join(sorted(p.name for p in subdirectories))
        )

    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if missing:
        errors.append("missing file(s): " + ", ".join(missing))
    if unexpected:
        errors.append("unexpected added file(s): " + ", ".join(unexpected))

    changed = []
    for name in sorted(set(expected) & set(actual)):
        actual_digest = sha256(actual[name])
        if actual_digest != expected[name]:
            changed.append((name, expected[name], actual_digest))
    for name, want, got in changed:
        errors.append(f"changed file: {name} (expected {want}, got {got})")

    if errors:
        print("FAIL: real Enset test set verification failed")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(
        f"OK: {len(expected)} file(s) verified in {ORIGINALS}; "
        "no files added, removed, or changed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
