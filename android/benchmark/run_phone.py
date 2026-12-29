"""D5: verify fixtures, or collect one explicitly requested physical-phone run.

Run as `python -m android.benchmark.run_phone` from the repository root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from android.benchmark.make_inputs import SCENE_COUNT, TILE_COUNT, generate
from android.parity.run_parity import APK, APP, GOLDEN, ROOT, RUNNER, call, require, target

APP_APK = APK / 'debug/app-debug.apk'
TEST_APK = APK / 'androidTest/debug/app-debug-androidTest.apk'
RUNS = ROOT / 'fpga/sim/out/phone'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_apks():
    spec, scenes = generate()
    with ZipFile(APP_APK) as app, ZipFile(TEST_APK) as tests:
        model = app.getinfo('assets/model_int8.tflite')
        require(model.compress_type == ZIP_STORED and sha(app.read(model)) == spec['model_sha256'],
                'App model missing, compressed or stale')
        require(json.loads(tests.read('assets/bench_index.json')) == spec, 'Wrong benchmark index')
        require(tests.read('assets/bench_scenes.rgb') == scenes, 'Wrong benchmark scenes')
        require(sha(tests.read('assets/inputs.bin')) == spec['input_sha256'], 'Wrong benchmark input batch')
        require(tests.read('assets/manifest.json') == (GOLDEN / 'manifest.json').read_bytes(),
                'Wrong Android model manifest')
    print(f'PASS APK assets: {TILE_COUNT} tiles, {len(spec["scenes"])} scenes, '
          f'{sum(s["count"] for s in spec["scenes"])} scene tiles; model={spec["model_sha256"]}')
    return spec


def summarize_ns(rows, repeats, width):
    require(len(rows) == repeats and all(len(row) == width for row in rows), 'Missing samples')
    samples = sorted(n for row in rows for n in row)
    require(all(type(n) is int and n > 0 for n in samples), 'Invalid elapsed time')
    return dict(samples=len(samples), median_ms=statistics.median(samples)/1e6,
                p95_ms=samples[math.ceil(.95*len(samples))-1]/1e6,
                min_ms=samples[0]/1e6, max_ms=samples[-1]/1e6,
                per_second=len(samples)*1e9/sum(samples))


def summarize(report, spec, run_id, threads, counter):
    require(report['run_id'] == run_id and report['threads'] == threads, 'Stale run')
    require(report['input'] == spec and report['model_sha256'] == spec['model_sha256'],
            'Model or input mismatch')
    require(report['scope'] == 'prepacked TileClassifier.logits' and report['warmup'] >= 5,
            'Wrong measurement scope or warm-up')
    repeats = report['repeats']
    require(type(repeats) is int and repeats >= 30, 'Not enough timed rounds')
    require(all(report[k] for k in ('device', 'android', 'abi', 'sdk', 'delegate')), 'Missing device info')
    for state in (report['start'], report['end']):
        require(type(state['charging']) is bool and type(state['screen_interactive']) is bool,
                'Missing charging or screen state')
        require({'utc', 'battery_pct', 'plugged', 'charge_uah', 'thermal_status', 'battery_temp_c',
                 'airplane_mode', 'brightness_setting'} <= state.keys(), 'Incomplete device conditions')
        datetime.fromisoformat(state['utc'].replace('Z', '+00:00'))
    require(len(report.get('charge_trials', [])) == (3 if counter else 0), 'Missing charge trials')
    for trial in report.get('charge_trials', []):
        require(trial['images'] == 300 and all('charge_uah' in trial[k] for k in ('start', 'end')),
                'Incomplete charge trial')
    return dict(tile=summarize_ns(report['tile_ns'], repeats, TILE_COUNT),
                scene=summarize_ns(report['scene_ns'], repeats, SCENE_COUNT))


def append_row(path, values):
    with path.open(encoding='utf-8', newline='') as f:
        header = next(csv.reader(f))
    require(set(header) == set(values), f'Unexpected log schema: {path}')
    with path.open('a', encoding='utf-8', newline='') as f:
        csv.DictWriter(f, fieldnames=header).writerow(values)


def record(report, stats, meta, directory):
    tile, scene = stats['tile'], stats['scene']
    start = report['start']
    date = start['utc'][:10]
    notes = dict(run_id=report['run_id'], raw=directory.relative_to(ROOT).as_posix(),
                 scope=report['scope'], tile_p95_ms=tile['p95_ms'], scene_p95_ms=scene['p95_ms'],
                 tiles_per_second=tile['per_second'], scenes_per_second=scene['per_second'],
                 temperature_note=meta['temperature_note'], charging=start['charging'],
                 screen_interactive=start['screen_interactive'], commit=meta['commit'],
                 threads=report['threads'], model_sha256=report['model_sha256'])
    common = dict(date=date, device=report['device'], ms_per_tile_median=tile['median_ms'],
                  ms_per_tile_min=tile['min_ms'], ms_per_tile_max=tile['max_ms'],
                  notes=json.dumps(notes, separators=(',', ':')))
    append_row(ROOT / 'android/benchmark/benchmark_log.csv', dict(
        **common, commit=meta['commit'], model_sha256=report['model_sha256'],
        android=report['android'], threads=report['threads'], delegate=report['delegate'],
        room_temp_c=meta['room_temp_c'], battery_start_pct=start['battery_pct'],
        images=SCENE_COUNT, tiles_per_image=report['input']['scenes'][0]['count'],
        ms_per_image_median=scene['median_ms'], mah_per_image='unknown'))
    append_row(ROOT / 'fpga/docs/benchmark_log.csv', dict(
        **common, backend='Android TFLite INT8', model_file='model_int8.tflite', n_tiles=TILE_COUNT,
        warmup=report['warmup'], repeats=report['repeats'], power_idle_w='unknown',
        power_load_w='unknown', joules_per_tile='unknown'))


def run(args, spec):
    with target(args) as device:
        if args.serial:
            require(not args.serial.startswith('emulator-') and all(
                call([*device, 'shell', 'getprop', key]) != '1'
                for key in ('ro.kernel.qemu', 'ro.boot.qemu')), 'Physical phone required')
        for apk in (APP_APK, TEST_APK):
            result = call([*device, 'install', '-r', '-t', apk])
            require('Success' in result, result)
        cmd = [*device, 'shell', 'am', 'instrument', '-w', '-r', '-e', 'class']
        text = call([*cmd, APP + '.BenchmarkInputsTest', RUNNER], timeout=300)
        print(text)
        require('reconstructsSignedPythonInputs' in text and 'OK (1 test)' in text,
                'Device workload verification failed')
        if not args.serial:
            return
        run_id = uuid.uuid4().hex
        directory = RUNS / run_id
        directory.mkdir(parents=True, exist_ok=False)
        meta = dict(commit=call(['git', 'rev-parse', 'HEAD']), run_id=run_id,
                    app_sha256=sha(APP_APK.read_bytes()), test_sha256=sha(TEST_APK.read_bytes()),
                    temperature_note=args.temperature_note, room_temp_c=args.room_temp_c,
                    threads=args.threads, charge_counter=args.charge_counter)
        print('Measurement record:', directory, flush=True)
        (directory / 'request.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        text = call([*cmd, APP + '.PhoneBenchmarkTest', '-e', 'exwBenchmark', 'physical',
                     '-e', 'runId', run_id, '-e', 'threads', str(args.threads), '-e', 'chargeCounter',
                     'yes' if args.charge_counter else 'no', RUNNER], timeout=3600)
        (directory / 'instrumentation.txt').write_text(text, encoding='utf-8')
        require(re.search(r'OK \(1 test\)', text) and 'physicalPhoneOnly' in text, text)
        raw = call([*device, 'exec-out', 'run-as', APP, 'cat', f'files/bench_{run_id}.json'])
        (directory / 'raw.json').write_text(raw, encoding='utf-8')
    report = json.loads(raw)
    stats = summarize(report, spec, run_id, args.threads, args.charge_counter)
    (directory / 'summary.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    record(report, stats, meta, directory)
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Verify the packaged fixtures only')
    mode.add_argument('--avd', help='Run only the fixture test on a temporary emulator')
    mode.add_argument('--serial', help='Install and measure on this physical phone')
    parser.add_argument('--port', type=int, default=5580)
    parser.add_argument('--sdk', type=Path, default=os.environ.get('ANDROID_HOME') or
                        Path.home() / 'AppData/Local/Android/Sdk')
    parser.add_argument('--threads', type=int, choices=(1, 2, 4))
    parser.add_argument('--temperature-note')
    parser.add_argument('--room-temp-c', type=float)
    parser.add_argument('--charge-counter', action='store_true')
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, 'Run from the repository root')
    if args.serial:
        require(args.threads and (args.temperature_note or '').strip(),
                'Provide --threads and --temperature-note for a measurement')
        if args.room_temp_c is None:
            args.room_temp_c = 'unknown'
        else:
            require(math.isfinite(args.room_temp_c), 'Invalid temperature')
    elif args.charge_counter or args.threads:
        parser.error('Timing options require --serial')
    spec = check_apks()
    if not args.check:
        run(args, spec)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f'FAIL: exit={exc.returncode} {exc.stdout}') from exc
