"""Compile the virtual-pin 50 MHz project in an isolated directory; fail on negative slack."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'fpga/quartus'


def check_slack(summary):
    values = [float(v) for v in re.findall(r'^Slack\s*:\s*([+-]?[\d.]+)', summary, re.M)]
    if not values or min(values) < 0:
        raise ValueError(f'Missing timing results or negative slack: {values}')
    return min(values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quartus', default='quartus_sh')
    a = parser.parse_args()
    out = Path(tempfile.mkdtemp(dir=PROJECT, suffix='_trial'))
    print(out, flush=True)
    # Keep the existing fitted project and its measurements intact.
    qsf = (PROJECT / 'enset_exw.qsf').read_text().replace('../', '../../')
    qsf = qsf.replace('SDC_FILE constraints/', 'SDC_FILE ../constraints/')
    (out / 'enset_exw.qsf').write_text(qsf)
    (out / 'enset_exw.qpf').write_bytes((PROJECT / 'enset_exw.qpf').read_bytes())
    with (out / 'build.log').open('w') as log:
        subprocess.run([a.quartus, '--flow', 'compile', 'enset_exw'], cwd=out,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = (out / 'output_files/enset_exw.sta.summary').read_text()
    print(f'PASS: worst reported slack {check_slack(summary):.3f} ns')
