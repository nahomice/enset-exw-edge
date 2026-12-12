"""Hard guard against accidental use of the final real test set for training/validation.

The final real test set lives at ``data/raw/real_enset_test``. It is evaluated once at
the end of the work. No training, validation, threshold selection, scale selection,
augmentation choice, or early stopping may read from it.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_TEST_DIR = REPO_ROOT / "data" / "raw" / "real_enset_test"


class RealTestSetUsageError(ValueError):
    """Raised when a train/val path points inside the final real test set."""


def _resolved(path: str | Path) -> Path:
    p = Path(path).expanduser()
    try:
        return p.resolve()
    except OSError:
        return p.absolute()


def assert_not_real_test_path(
    path: str | Path,
    role: str = "train/val",
    forbidden_root: str | Path | None = None,
) -> None:
    """Raise if ``path`` is inside the final real test set.

    ``path`` may be a directory or a file. Relative paths are resolved against the
    current working directory. Symlinks are followed, so a link pointing into the test
    folder is rejected too.
    """
    p = _resolved(path)
    root = _resolved(REAL_TEST_DIR if forbidden_root is None else forbidden_root)
    if p == root or root in p.parents:
        raise RealTestSetUsageError(
            f"Refusing {role} path inside the final real test set: {p}\n"
            f"Test-only folder: {root}\n"
            "This set must never be used for training, validation, threshold/scale/"
            "augmentation selection, or early stopping."
        )
