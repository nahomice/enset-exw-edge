"""Fast sign-off of the same self-checking SV benches. Run with Ubuntu Python in WSL."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

FPGA = Path(__file__).resolve().parents[1] / 'fpga'
SIM = FPGA / 'sim'
RTL = ['mac_unit.sv', 'requantize.sv', 'conv_engine.sv', 'avgpool_fc.sv', 'tilecnn_top.sv']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_output(cmd, folder, log, timeout):
    with log.open('w') as output:
        subprocess.run(cmd, cwd=folder, stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)
    return log.read_text(errors='replace')


def run(args, work):
    out = SIM / 'out' / args.run
    out.mkdir(exist_ok=False)
    version = subprocess.check_output(['verilator', '--version'], text=True).strip()
    fixture_root = args.fixtures.resolve() if args.fixtures else SIM
    supported = [(FPGA.parent/'results/next_phase'/n).resolve() for n in ('r4','s1_small')]
    if args.fixtures and fixture_root not in supported:
        raise ValueError('Only isolated R4 or S1 fixture directories are supported')
    small = fixture_root==supported[1]
    spec = json.loads(((fixture_root if small else SIM) / 'vectors/manifest.json').read_bytes())
    rom = fixture_root / 'out/roms_p8'
    packed = json.loads((rom / 'rom_manifest.json').read_bytes())
    if packed['model_sha256'] != spec['model_sha256'] or packed['p_lanes'] != 8:
        raise ValueError('Wrong ROMs')
    for file, entry in packed['files'].items():
        if sha(rom / file) != entry['sha256']:
            raise ValueError(f'Bad ROM {file}')
    index = fixture_root / 'out/golden/vectors.json'
    vectors = json.loads(index.read_bytes())
    summary=json.loads((fixture_root/'summary.json').read_bytes()) if args.fixtures else {}
    expected = summary.get('fixture_index_sha256',spec['vectors']['sha256'])
    layer_bytes=summary.get('rtl_layer_bytes',244483)
    if (sha(index) != expected or vectors['model_sha256'] != spec['model_sha256']
            or vectors['mismatches'] or vectors['count'] != len(vectors['tiles'])):
        raise ValueError('Stale golden vectors')
    n = vectors['count']
    if not 256 <= n <= 1000:
        raise ValueError('Expected 256–1000 tiles')
    print(version, n, 'tiles', flush=True)
    sources = [FPGA / 'rtl' / f for f in RTL]
    benches = ['tb_tilecnn_mm'] if args.bridge_only else ['tb_layers', 'tb_tilecnn_top']
    if args.bridge_only:
        sources.append(FPGA / 'rtl/tilecnn_mm.sv')
    sources += [FPGA / 'tb' / f'{bench}.sv' for bench in benches]
    if small:
        sources=[fixture_root/p.name if p.name in summary['sources'] else p for p in sources]
        if any(sha(fixture_root/n)!=h for n,h in summary['sources'].items()):
            raise ValueError('Generated S1 trial sources changed')
    for path in sources:
        shutil.copyfile(path, work / path.name)
    report = dict(simulator=version, model_sha256=spec['model_sha256'],
                  vectors_sha256=sha(index), sources={p.name: sha(p) for p in sources},
                  passed=False, count=n, completed=[])
    path = out / 'report.json'
    path.write_text(json.dumps(report, indent=2))
    for bench in benches:
        cmd = ['verilator', '--binary', '--timing', '--top-module', bench, '--Mdir', bench,
               '-j', str(args.jobs), '-Wno-fatal', *RTL]
        if args.bridge_only:
            cmd.append('tilecnn_mm.sv')
        cmd.append(f'{bench}.sv')
        checked_output(cmd, work, out / f'{bench}_build.log', 600)

    if args.bridge_only:
        for row in vectors['tiles'][:2]:
            for name, h in row['sha256'].items():
                if sha(index.parent / name) != h:
                    raise ValueError(f'Corrupt vector {name}')
        body = checked_output([work / 'tb_tilecnn_mm/Vtb_tilecnn_mm'], SIM, out / 'bridge.log', 120)
        result = re.search(r'tb_tilecnn_mm: PASS \(2 tiles, (\d+) stalls, (\d+) simulation cycles, 0 mismatches\)', body)
        if not result or int(result[1]) == 0:
            raise ValueError('Bridge check failed')
        report.update(passed=True, count=2, completed=[0, 1], stalls=int(result[1]), cycles=int(result[2]))
        path.write_text(json.dumps(report, indent=2))
        print(result[0])
        return

    def simulate(tile):
        tag = f'{tile:03d}'
        inputs = vectors['tiles'][tile]
        expected = {f'tile_{tag}_{layer}.mem' for layer in ['input', *vectors['layer_order'], 'logits']}
        if set(inputs['sha256']) != expected or any(
                sha(index.parent / name) != inputs['sha256'][name] for name in expected):
            raise ValueError(f'Stale input or golden layer: {tag}')
        for bench in benches:
            options = [f'+TILE={tag}', '+STALL=1'] if bench == 'tb_layers' else [f'+TILES={tile}']
            log = checked_output([work / bench / f'V{bench}', *options], fixture_root,
                                 out / f'{bench}_{tag}.log', 120)
            if 'FAIL' in log or 'MISMATCH' in log or '%Error' in log:
                raise ValueError(f'{bench} failed on {tag}')
            if bench == 'tb_layers':
                if f'PASS (tile_{tag}: 11 layers, {layer_bytes} output bytes, 0 mismatches)' not in log:
                    raise ValueError(f'Incomplete layer check: {tag}')
            else:
                match = re.search(r'PASS \(1 tiles, 0 mismatches, 0 class disagreements; '
                                  r'RTL simulation cycles min=(\d+) max=\1 avg=\1\)', log)
                if not match or f'tile_{tag}: rtl=' not in log:
                    raise ValueError(f'Incomplete top check: {tag}')
        return dict(tile=tile, cycles=int(match[1]))

    # Stop early on a compile/runtime incompatibility before launching the remaining cases.
    report['completed'].append(simulate(0))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(simulate, range(1, n)):
            report['completed'].append(row)
            if row['tile'] % 10 == 0:
                path.write_text(json.dumps(report, indent=2))
    cycles = [row['cycles'] for row in report['completed']]
    report.update(passed=True, layer_bytes=layer_bytes * n, layer_checks=11 * n,
                  rtl_min_cycles=min(cycles), rtl_max_cycles=max(cycles))
    path.write_text(json.dumps(report, indent=2))
    print(f'PASS: {n} tiles, {11*n} layers, {layer_bytes*n} bytes, cycles {min(cycles)}..{max(cycles)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--bridge-only', action='store_true')
    parser.add_argument('--run', default='verilator_full')
    parser.add_argument('--fixtures', type=Path, help='Use the isolated R4-01 fixture root')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.run) or args.jobs < 1:
        parser.error('Use a unique run name and positive jobs')
    if args.fixtures and args.bridge_only:
        parser.error('R4 uses the layer and full-network benches')
    with TemporaryDirectory(prefix='exw_verilator_') as temp:
        run(args, Path(temp))
