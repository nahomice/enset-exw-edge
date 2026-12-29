"""D4: run the packaged Android classifier on its fixtures and independently check the raw result."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
APK = ROOT / 'android/app/build/outputs/apk'
GOLDEN = ROOT / 'android/parity/golden'
OUT = ROOT / 'android/parity/out'
APP = 'et.edu.aau.exw'
RUNNER = f'{APP}.test/androidx.test.runner.AndroidJUnitRunner'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_report(report):
    manifest = json.loads((GOLDEN / 'manifest.json').read_bytes())
    require(manifest.get('schema') == 'exw-android-model-v1', 'Unexpected Android manifest schema')
    index_raw = (GOLDEN / 'vectors.json').read_bytes()
    require(hashlib.sha256(index_raw).hexdigest() == manifest['vectors']['sha256'], 'Stale index')
    data = json.loads(index_raw)
    require(data['schema'] == 'exw-android-vectors-v1', 'Unexpected vector index schema')
    require(report['model_sha256'] == data['model_sha256'] == manifest['model_sha256'], 'Wrong model')
    require(data['interpreter'] == 'BUILTIN_REF' and data['mismatches'] == 0, 'Missing model parity')
    for name in ('inputs.bin', 'logits.bin'):
        raw = (GOLDEN / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == data['packed_sha256'][name], f'Corrupt {name}')
    require(report['input_sha256'] == data['packed_sha256']['inputs.bin'], 'Wrong inputs')
    logits_raw = (GOLDEN / 'logits.bin').read_bytes()
    expected = np.frombuffer(logits_raw, dtype=np.int8).reshape(-1, 3)
    n = len(expected)
    require(n == data['count'] == report['tiles'] == manifest['vectors']['count'] and n >= 256,
            'Unexpected vector count')
    require(np.array_equal(expected, [r['logits'] for r in data['tiles']]), 'Vector logits/index mismatch')
    actual = np.asarray(report['actual_logits'])
    require(actual.shape == expected.shape and actual.dtype.kind in 'iu'
            and actual.min() >= -128 and actual.max() <= 127, 'Invalid signed logits')
    diffs = np.abs(actual.astype(np.int16) - expected).max(axis=1)
    outside = np.flatnonzero(diffs > 2).tolist()
    classes = np.flatnonzero(actual.argmax(1) != expected.argmax(1)).tolist()
    require(report['tolerance_lsb'] == 2 and report['max_lsb'] == diffs.max()
            and report['outside_2_lsb'] == outside and report['class_disagreements'] == classes,
            'Host and device disagree on parity statistics')
    print(f"{report['device']} SDK={report['sdk']} ABI={report['abi']} {report['delegate']} "
          f"threads={report['threads']} model={report['model_sha256']}")
    print(f'Host: n={n} max_lsb={diffs.max()} outside_2_lsb={len(outside)} '
          f'class_disagreements={len(classes)}')
    for i in sorted(set(classes + outside)):
        print(data['tiles'][i]['id'], 'expected', expected[i].tolist(), 'actual', actual[i].tolist())
    return not (outside or classes)


def call(cmd, *, timeout=120):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                          check=True, text=True, encoding='utf-8', errors='replace').stdout.strip()


@contextmanager
def target(args):
    suffix = '.exe' if os.name == 'nt' else ''
    adb = args.sdk / 'platform-tools' / ('adb' + suffix)
    if args.serial:
        yield [adb, '-s', args.serial]
        return
    serial = f'emulator-{args.port}'
    require(serial not in call([adb, 'devices']), f'{serial} is already in use')
    device = [adb, '-s', serial]
    cmd = [args.sdk / 'emulator' / ('emulator' + suffix), '-avd', args.avd, '-port', str(args.port),
           '-read-only', '-no-snapshot', '-no-window', '-no-boot-anim', '-no-audio']
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'emulator.log').open('wb') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                require(process.poll() is None, 'Emulator exited; see android/parity/out/emulator.log')
                status = subprocess.run([*device, 'shell', 'getprop', 'sys.boot_completed'],
                                        capture_output=True, timeout=20)
                if status.returncode == 0 and status.stdout.strip() == b'1':
                    break
                time.sleep(3)
            else:
                raise TimeoutError('Emulator did not boot; see android/parity/out/emulator.log')
            yield device
        finally:
            if process.poll() is None:
                subprocess.run([*device, 'emu', 'kill'], capture_output=True, timeout=15)
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    process.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, default=os.environ.get('ANDROID_HOME') or
                        Path.home() / 'AppData/Local/Android/Sdk')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--avd', help='Launch a temporary read-only emulator')
    selection.add_argument('--serial', help='Install on this connected device only')
    selection.add_argument('--recheck', action='store_true', help='Check saved raw output only')
    parser.add_argument('--port', type=int, default=5580)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / 'android_parity.json'
    if args.recheck:
        passed = check_report(json.loads(output.read_bytes()))
        print('PASS' if passed else 'FAIL', 'saved device logits')
        return int(not passed)
    with target(args) as device:
        for name in ('debug/app-debug.apk', 'androidTest/debug/app-debug-androidTest.apk'):
            result = call([*device, 'install', '-r', '-t', APK / name])
            require('Success' in result, result)
        text = call([*device, 'shell', 'am', 'instrument', '-w', '-r', '-e', 'class',
                     APP + '.GoldenParityTest', RUNNER], timeout=420)
        (OUT / 'android_instrumentation.txt').write_text(text, encoding='utf-8')
        print(text)
        require('INSTRUMENTATION_STATUS: exw=' in text, 'Missing fresh device parity result')
        report = json.loads(call([*device, 'exec-out', 'run-as', APP, 'cat', 'files/golden_parity.json']))
        require(report['status'] in text, 'Stale result on device')
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    passed = check_report(report) and bool(re.search(r'OK \(2 tests\)', text))
    print('PASS' if passed else 'FAIL', 'GoldenParityTest:', report['tiles'], 'tiles, EXIF corner test')
    return int(not passed)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as e:
        sys.exit(f'FAIL: adb exit={e.returncode} {e.stdout}')
