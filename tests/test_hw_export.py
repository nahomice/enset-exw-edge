import numpy as np
import pytest

from exw.hw_export import describe, encode_mem, manifest
from scripts.make_golden_vectors import compare_layer, saturation, stratify


def test_signed_readmemh_encoding():
    assert encode_mem(np.array([[-128, -1], [0, 127]]), 8) == b'80\nff\n00\n7f\n'
    assert encode_mem(np.array([-2**31, -7, 2**31-1]), 32) == b'80000000\nfffffff9\n7fffffff\n'
    with pytest.raises(ValueError, match='overflow'):
        encode_mem(np.array([128]), 8)


def test_reproducible_without_replacement_and_missing_class_fails():
    y = np.repeat([0, 1, 2], [110, 120, 140])
    idx = stratify(y, 86, 0)
    assert np.array_equal(idx, stratify(y, 86, 0))
    assert len(set(idx)) == 258 and np.bincount(y[idx]).tolist() == [86]*3
    with pytest.raises(ValueError):
        stratify(y[:250], 86, 0)


def test_mismatch_is_fatal_with_first_bad_coordinate():
    x = np.zeros((2, 3, 4), np.int8)
    bad = x.copy()
    bad[1, 0, 2] = -1
    with pytest.raises(ValueError, match=r'STOP tile_000/L08 at \(1, 0, 2\)'):
        compare_layer('tile_000', 'L08', x, bad)


@pytest.mark.tf
def test_untrained_model_export_roundtrip(tmp_path):
    import tensorflow as tf

    from exw.models.tilecnn import build_tilecnn
    from exw.quantize import convert_int8

    tf.keras.utils.set_random_seed(17)
    tiles = np.random.default_rng(17).integers(0, 256, (16, 96, 96, 3), dtype=np.uint8)
    blob = convert_int8(build_tilecnn(), tiles, tmp_path/'unit.tflite')
    g, ref, layers, memories = describe(blob)
    assert [s['id'] for s in layers if s['pad_tblr'] == [0, 1, 0, 1]] == ['L00', 'L03', 'L05', 'L07']
    assert layers[-1]['rounding'] == 'single'
    assert all(s['rounding'] == 'double' for s in layers[:9])
    spec = manifest(blob, layers, memories)
    assert spec['totals'] == dict(macs=6336768, weight_bytes=46880, bias_bytes=2956)
    for array, bits in memories.values():
        words = encode_mem(array, bits).splitlines()
        decoded = np.array([int(w, 16) for w in words], dtype=f'uint{bits}').view(f'int{bits}')
        np.testing.assert_array_equal(decoded, array.ravel())
    tile, witness = saturation(g.layers[0], (96, 96, 3))
    assert witness['before'] != witness['after']
    _, acts = g.forward_int8(tile, return_all=True)
    ref.set_tensor(ref.get_input_details()[0]['index'], tile[None])
    ref.invoke()
    for layer, a in zip(layers, acts, strict=True):
        compare_layer('corner', layer['id'], a, ref.get_tensor(layer['tensor'])[0])
