import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from exw.data.fseries import balanced_holdout, components, proxies, record
from exw.eval.fseries import auc, cluster_weights, cutoff, risks, source_prior
from scripts.f_series import slot


def test_whole_groups_balance_by_file_count_with_a_concentration_limit():
    # 6+4+1 exceeds the cap. 6+3+3 is the closest feasible split, exactly at 50%.
    sizes = dict(enumerate([14, 6, 4, 3, 3, 1, 1, 1, 1]))
    assert set(balanced_holdout(list(sizes), sizes, 3, 1/3, .5)) == {1, 3, 4}
    soil = dict(enumerate([553, 184, 30, 30, 28]))
    assert balanced_holdout([0, 1, 3, 2, 4], soil, 2, 1/3, 1) == (1, 3)
    with pytest.raises(ValueError, match='No feasible'):
        balanced_holdout(list(soil), soil, 1, 1/3, .5)


def test_transitive_near_duplicates_merge_distinct_soil_groups():
    rows = []
    for i, (phash, group) in enumerate([('00', 'a'), ('01', 'b'), ('03', 'c'), ('ff', 'c')]):
        r = record(str(i), 'soil_landscape', 'soil', 'healthy', 'folder_label', 'proxy:' + group)
        r.update(phash=phash, sha256=str(i))
        rows.append(r)
    components(rows, 1)
    assert len({r['capture_group'] for r in rows}) == 1


def test_ambiguous_duplicate_cannot_enter_fit():
    a = record('a', 'public_leaf', 'banana', 'healthy', 'folder_label')
    b = record('b', 'web_demo', 'excluded', 'healthy', 'ai_draft', reason='demo')
    for r in (a, b):
        r.update(sha256='same')
    components([a, b], 4)
    assert a['split'] == 'quarantine'


def test_held_out_parent_and_excess_run_rejected():
    for name in ['soil', 'banana']:
        with pytest.raises(ValueError, match='Held-out'):
            list(proxies([({'origin': name, 'split': 'val'}, None)], {'split_seed': 42}))
    with pytest.raises(ValueError, match='Budget'):
        slot(13)


def test_frozen_cutoff_handles_ties_and_image_sizes():
    y = np.r_[0, np.ones(100)]
    p = np.r_[.8, .7, .7, .6, np.zeros(97)]
    assert np.sum(p[1:] >= cutoff(y, p, 1)) == 0
    assert np.sum(p[1:] >= cutoff(y, p, 5)) == 3
    np.testing.assert_allclose(risks(np.array([2, 3]), p[:5], .7), [1, 1 / 3])


def test_weighted_auc_matches_tied_group_resamples():
    w = cluster_weights(np.array([0, 0, 1, 2, 3]), 10, 9)
    positive = np.array([True, False, False, True, False])
    score = np.array([.7, .2, .2, .2, .8])
    for weights, result in zip(w, auc(positive, score, w), strict=True):
        assert weights[0] == weights[1]
        if weights[positive].sum() and weights[~positive].sum():
            assert result == pytest.approx(roc_auc_score(positive, score, sample_weight=weights))
        else:
            assert np.isnan(result)
    prior = source_prior(np.array([0, 2]), np.array(['a', 'b']), 'unseen')
    np.testing.assert_allclose(prior, [.5, 0, .5])
