"""Execute the preregistered R2-01 and S1-01 fits serially on the local CPU."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track', choices=['r2','s1','all'])
    args = parser.parse_args()
    if args.track in ('r2','all'):
        subprocess.run([sys.executable, 'scripts/real_leaf_transfer.py'], cwd=ROOT, check=True)
    if args.track in ('s1','all'):
        for seed in range(3):
            root=ROOT/f'results/next_phase/s1/seed_{seed}'
            missing=[arch for arch in ('nano','small','base','k5') if not (root/arch/'report.json').is_file()]
            if not missing:
                print(f'Seed {seed} already complete',flush=True)
                continue
            for arch in missing:
                partial=root/arch
                if partial.is_dir() and any(partial.iterdir()):
                    suffix=1
                    while (root/f'{arch}_interrupted_{suffix}').exists():
                        suffix+=1
                    partial.rename(root/f'{arch}_interrupted_{suffix}')
            cmd = [sys.executable, 'scripts/train_npy.py', '--data-dir', 'data/data_npy_v3',
                   '--model',','.join(missing),'--train.aug','strong','--seed',str(seed),
                   '--out',f'results/next_phase/s1/seed_{seed}']
            print(subprocess.list2cmdline(cmd),flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
