import numpy as np
import pytest

from scripts.run_b7_parity import load_views, operating_point, score_tiles


def test_competing_class_can_suppress_positive_raw_logit():
    logits = np.array([[10, 70, 0], [10, 0, 0], [10, 0, 0], [10, 70, 0]], np.int8)
    p, result = score_tiles(logits, .25, 0, (2, 2), .5, .5)
    assert p[0] < .001 and p[1] > .8
    assert result['risk'] == .5 and result['alert'] and result['n_clusters'] == 2
    _, tied = score_tiles(logits, .25, 0, (2, 2), np.nextafter(p[1], np.inf), 0)
    assert not tied['alert'] and tied['n_flagged'] == 0


def test_b7_rejects_leaked_ids_before_loading_and_never_guesses_cutoffs():
    with pytest.raises(ValueError, match='training views'):
        load_views({27, 41}, None, None)
    with pytest.raises(ValueError, match='Missing frozen'):
        operating_point({})
