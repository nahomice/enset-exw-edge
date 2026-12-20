import numpy as np
import pytest
from PIL import Image

from exw.data.cue_scenes import CUES, GREEN, MARGIN, render
from exw.infer import visual
from exw.infer.visual_plate import geometry, render_plate
from scripts import visual_review as cli


def test_splits_have_independent_seeds_and_no_validation_parents():
    config = {'seed': 42, 'scenes': dict.fromkeys(cli.SPLITS, 4)}
    parents = [dict.fromkeys(('image_id', 'sha256', 'unit_sha256', 'capture_group'), str(i))
               for i in range(4)]
    specs = [cli.scene_plan(config, s, parents if s == 'train' else ()) for s in cli.SPLITS]
    assert len({item['seed'] for split in specs for item in split}) == 12
    with pytest.raises(ValueError, match='training scenes'):
        cli.scene_plan(config, 'holdout', parents)
    for split in specs:
        _, mask = render(split[0]['seed'], 0, 256, 200)
        assert not mask.any()
        _, mask = render(split[1]['seed'], 1, 256, 200)
        assert set(np.unique(mask)) == {0, GREEN}


def test_location_follows_evidence_and_rejects_isolated_color():
    cuts = dict.fromkeys(CUES.values(), .6)
    for off in (0, 55):
        labels = np.zeros((100, 180), np.uint8)
        labels[10:30, 145:160] = MARGIN  # no nearby foliage
        labels[10:80, off+30:off+47] = GREEN
        labels[20:39, off+23:off+30] = MARGIN
        _, marks = visual.localize(np.eye(4)[labels], cuts, .0004)
        assert {m['cue'] for m in marks} == {CUES[MARGIN], CUES[GREEN]}
        for m in marks:
            x, y = m['point']
            assert x < off+48 and CUES[labels[y, x]] == m['cue']
            result = geometry(m, (180, 100), (900, 500))
            assert result['point_px'] == [5*x+2, 5*y+2]
            x0, y0, x1, y1 = result['crop_px']
            assert 0 <= x0 <= 5*x < x1 <= 900 and 0 <= y0 <= 5*y < y1 <= 500


def test_scene_score_counts_misses_and_wrong_locations():
    actual = np.zeros((8, 8), np.uint8)
    actual[1:3, 1:3] = MARGIN
    wrong = [{'cue': CUES[MARGIN], 'point': [6, 6]}]
    blank = actual * 0
    rows = [visual.score_scene(actual, actual, wrong), visual.score_scene(blank, actual, []),
            visual.score_scene(blank, blank, wrong)]
    report = visual.summarize(rows, 100, 42)
    assert report[CUES[MARGIN]]['marker_precision']['value'] == 0
    assert report[CUES[MARGIN]]['scene_recall']['total'] == 2
    assert report[CUES[GREEN]]['pixel_iou']['value'] is None
    assert report['background_with_color_marks']['value'] == 1


def test_visual_abstention_and_report(tmp_path):
    no_cues = np.zeros((100, 150, 4))
    no_cues[:, :, 0] = 1
    _, marks = visual.localize(no_cues, dict.fromkeys(CUES.values(), .5), .0004)
    assert marks == []
    mock = {'id': 'unit', 'int8': {'alert': False, 'flagged': 0, 'n': 1, 'risk': 0.}}
    for items in ([], [geometry(dict(cue=CUES[MARGIN], center=[70, 50], point=[70, 50],
                                     axes=[15, 29], angle_deg=45, bbox=[60, 40, 80, 65], score=.8),
                                (150, 100), (150, 100))]):
        path = tmp_path / 'unit.png'
        render_plate(Image.new('RGB', (150, 100)), dict(marks=items, a2=[mock]), path)
        with Image.open(path) as im:
            im.verify()
