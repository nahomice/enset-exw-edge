"""D5 host checks. Arithmetic inputs are test sequences, never device results."""

import csv
import json
from datetime import datetime, timezone

import pytest

from android.benchmark import run_phone as phone


def test_nearest_rank_and_throughput_use_all_samples():
    # Split a descending integer sequence into two rounds with different medians.
    rows = [list(range(20, 10, -1)), list(range(10, 0, -1))]
    stats = phone.summarize_ns(rows, 2, 10)
    assert stats['median_ms'] * 1e6 == pytest.approx(10.5)
    assert stats['p95_ms'] * 1e6 == pytest.approx(19)
    assert stats['per_second'] == pytest.approx(20 * 1e9 / 210)


@pytest.fixture
def fixture():
    # No ADB, model, private input or real measurement log is required.
    state = dict(utc=datetime.now(timezone.utc).isoformat(), charging=False,
                 screen_interactive=True, plugged=0, battery_pct=None, charge_uah=None,
                 thermal_status=None, battery_temp_c=None, airplane_mode=1, brightness_setting=-1)
    spec = dict(model_sha256='unit-only', scenes=[dict(count=266) for _ in range(3)])
    report = dict(input=spec.copy(), model_sha256=spec['model_sha256'], run_id='fixture',
                  device='unit-only', android='unit-only', sdk=1, abi='unit-only',
                  delegate='unit-only', threads=2, scope='prepacked TileClassifier.logits',
                  warmup=5, repeats=30, start=state, end=state.copy(),
                  tile_ns=[list(range(1, 65)) for _ in range(30)],
                  scene_ns=[list(range(1, 4)) for _ in range(30)])
    return report, spec


@pytest.mark.parametrize(('field', 'value'), [
    ('run_id', 'stale'), ('threads', 4), ('input', {}), ('model_sha256', 'different'),
    ('warmup', 4), ('repeats', 29), ('tile_ns', [[1] * 63] * 30),
    ('scene_ns', [[1, 0, 2]] * 30), ('scene_ns', [[1, True, 2]] * 30),
])
def test_rejects_unusable_measurement(fixture, field, value):
    report, spec = fixture
    report[field] = value
    with pytest.raises(ValueError):
        phone.summarize(report, spec, 'fixture', 2, False)


def test_requires_device_conditions_and_requested_charge_trials(fixture):
    report, spec = fixture
    with pytest.raises(ValueError, match='charge trials'):
        phone.summarize(report, spec, 'fixture', 2, True)
    report['end']['screen_interactive'] = None
    with pytest.raises(ValueError, match='screen state'):
        phone.summarize(report, spec, 'fixture', 2, False)


def test_preserves_prior_rows_and_links_both_logs_to_raw_record(tmp_path, monkeypatch, fixture):
    paths = ('android/benchmark/benchmark_log.csv', 'fpga/docs/benchmark_log.csv')
    for name in paths:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (phone.ROOT / name).open(encoding='utf-8') as source:
            dest.write_text(source.readline().rstrip() + '\nprior\n', encoding='utf-8')
    monkeypatch.setattr(phone, 'ROOT', tmp_path)
    report, spec = fixture
    stats = phone.summarize(report, spec, 'fixture', 2, False)
    assert stats['tile']['samples'] == 30 * 64
    assert stats['scene']['samples'] == 30 * 3
    meta = dict(commit='unit-only', room_temp_c='unknown', temperature_note='unknown, unit-only')
    phone.record(report, stats, meta, tmp_path / 'fixture')
    for name in paths:
        with (tmp_path / name).open(encoding='utf-8', newline='') as f:
            previous, current = list(csv.DictReader(f))
        assert previous['date'] == 'prior'
        notes = json.loads(current['notes'])
        assert notes['raw'] == notes['run_id'] == 'fixture'
        assert notes['scene_p95_ms'] == stats['scene']['p95_ms']
        assert notes['temperature_note'] == meta['temperature_note']
        assert current.get('mah_per_image', current.get('joules_per_tile')) == 'unknown'
