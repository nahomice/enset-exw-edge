import numpy as np
import pytest

from exw.eval.bakeoff import compare, finalists, operating_point, site_draws, tile_bootstrap
from scripts import bakeoff


def test_boundary_ties_are_excluded_even_at_float32_precision():
    y = np.r_[0, 0, np.ones(50), np.full(50, 2)]
    scores = np.array([0.95, 0.8, 0.8, 0.8] + [0.] * 98, np.float32)
    point = operating_point(y, scores)
    assert (point['negatives'], point['fp'], point['recall']) == (100, 0, 0.5)
    scores[2] = 0.9
    assert operating_point(y, scores)['fp'] == 1
    assert operating_point(y[:-1], scores[:-1])['fp'] == 0


def test_clusters_remain_intact_and_missing_class_draws_are_counted():
    groups = np.array([1, 1, 2, 2, 2])
    y = np.array([0, 1, 2, 2, 2])
    for idx in site_draws(groups, 100, 0):
        a, b, c, d, e = np.bincount(idx, minlength=5)
        assert a == b and c == d == e
    samples = tile_bootstrap(y, np.eye(3)[y], groups, 100, 0)
    assert 0 < np.isnan(samples[:, 0]).sum() < 100
    assert np.nanmin(samples[:, 0]) == 1


def test_paired_positive_delta_smaller_than_seed_spread_is_insufficient():
    scores = np.array([[0.7, 0.8, 0.9], [0.71, 0.81, 0.91]])
    samples = scores[..., None] + np.linspace(-0.05, 0.05, 100)
    _, challenger = compare(scores, samples, 3)
    assert challenger['paired_delta']['ci95'] == pytest.approx([0.01, 0.01])
    assert not challenger['clears_increase_gate']


def test_selection_uses_weaker_domain_and_eligibility():
    def row(name, clean, shifted, eligible=True):
        def domain(f1):
            return dict(int8=dict(macro_f1=f1, operating_point=dict(recall=0.8)))

        return dict(recipe=name, eligible=eligible, val=domain(clean), val_shift=domain(shifted))

    rows = [row('control', .6, .5), row('invalid', 1., 1., False), row('a', .99, .55),
            row('b', .7, .7), row('c', .85, .65)]
    assert finalists(rows) == ['control', 'b', 'c']


def test_unregistered_runs_budget_and_split_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(bakeoff, 'LOG', tmp_path / 'log.md')
    bakeoff.LOG.write_text('| CB01 | control | 42 | baseline |\n', encoding='utf-8')
    with pytest.raises(ValueError, match='preregistration'):
        bakeoff.preregistered(1, 'control', 1)
    with pytest.raises(ValueError, match='budget'):
        bakeoff.slot(21)
    for split in ['test', 'test_shift', '../other']:
        with pytest.raises(ValueError, match='Only train and val'):
            bakeoff.load_tiles(split)


@pytest.mark.tf
def test_untrained_integer_contract_and_batch_parity(tmp_path):
    from exw.golden import GoldenModel
    from exw.models.tilecnn import tilecnn_base
    from exw.quantize import convert_int8, make_interpreter

    tiles = np.random.default_rng(22).integers(0, 256, (32, 96, 96, 3), dtype=np.uint8)
    model = tilecnn_base()
    assert model.count_params() == 49827
    blob = convert_int8(model, tiles, tmp_path / 'unit.tflite')
    ref = make_interpreter(blob, True)
    bakeoff.check_integer(ref)
    _, parity, raw = bakeoff.predict(tiles, model, ref, make_interpreter(blob), GoldenModel(blob))
    assert not parity['golden_mismatched_logits']
    assert raw['int8'].shape == (32, 3)
