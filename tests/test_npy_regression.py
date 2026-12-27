import numpy as np
import pytest

from exw.data.splits import verify_npy_splits


def test_shifted_scene_cannot_share_a_training_site(tmp_path):
    for folder in ['tiles', 'scenes']:
        (tmp_path / folder).mkdir()
    np.save(tmp_path / 'tiles/train_image_id.npy', ['syn_s04_f012_v0'])
    np.save(tmp_path / 'scenes/val_shift_image_id.npy', ['syn_s04_f015_v3'])
    with pytest.raises(ValueError, match='Cross-split'):
        verify_npy_splits(tmp_path)


@pytest.mark.tf
def test_strong_augmentation_keeps_batch_and_pixel_dimensions():
    pytest.importorskip('tensorflow')
    from exw.train import make_ds

    x = np.zeros((3, 96, 96, 3), np.uint8)
    dataset = make_ds(x, np.array([0, 0, 0]), {0: 1.0}, 2, True, 0, aug='strong')
    assert [tuple(batch.shape) for batch, _, _ in dataset] == [(2, 96, 96, 3), (1, 96, 96, 3)]
