from pathlib import Path

import pytest

from exw.data.dataset import build_split_tiles
from exw.data.guard import (
    REAL_TEST_DIR,
    REPO_ROOT,
    RealTestSetUsageError,
    assert_not_real_test_path,
)


def test_guard_rejects_train_path_inside_real_test_set():
    with pytest.raises(RealTestSetUsageError):
        assert_not_real_test_path(REAL_TEST_DIR / "originals" / "example.jpg", role="train")


def test_guard_rejects_val_path_inside_real_test_set():
    with pytest.raises(RealTestSetUsageError):
        assert_not_real_test_path(REAL_TEST_DIR / "splits" / "val", role="val")


def test_guard_rejects_the_real_test_directory_itself():
    with pytest.raises(RealTestSetUsageError):
        assert_not_real_test_path(REAL_TEST_DIR, role="train")


def test_guard_rejects_relative_path_inside_real_test_set(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    with pytest.raises(RealTestSetUsageError):
        assert_not_real_test_path(
            Path("data/raw/real_enset_test/originals/example.jpg"), role="train"
        )


def test_guard_allows_paths_outside_real_test_set(tmp_path):
    assert_not_real_test_path(tmp_path / "images" / "example.jpg", role="train")
    assert_not_real_test_path(REPO_ROOT / "data" / "synthetic" / "scene.jpg", role="val")
    assert_not_real_test_path(
        REPO_ROOT / "data" / "raw" / "real_enset_test_backup" / "example.jpg", role="train"
    )


def test_split_loader_rejects_real_test_dir_for_train_and_val():
    cfg = {"paths": {"data_dir": str(REAL_TEST_DIR)}}
    for split in ("train", "val"):
        with pytest.raises(RealTestSetUsageError):
            build_split_tiles(cfg, split)
