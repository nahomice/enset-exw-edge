"""S1 fixtures: one signed, fixed-width hex transaction per line after the count header."""

import hashlib
import json
from pathlib import Path

import numpy as np

from exw.golden import requantize

MIN, MAX, HALF = -(1 << 31), (1 << 31) - 1, 1 << 30
FULL = (-128, 127)
SIM_OUT = Path(__file__).resolve().parents[2] / 'fpga/sim/out'

# (acc, Q31 multiplier, shift, output zp, low, high). First case is test_golden.py's
# FC regression. Negative multipliers stress signed arithmetic beyond the model's scales.
DIRECTED = [
    (45918, 2047290786, -9, 0, *FULL), (-45918, 2047290786, -9, 0, *FULL),
    (1, HALF, 0, 0, *FULL), (-1, HALF, 0, 0, *FULL),
    (2, HALF, -1, 0, *FULL), (-2, HALF, -1, 0, *FULL),
    (3, HALF, 0, 0, *FULL), (-3, HALF, 0, 0, *FULL),
    (MIN, MIN, -31, 0, *FULL), (MAX, MIN, -31, 0, *FULL),
    (MIN, MAX, -31, 0, *FULL), (MAX, MAX, -31, 0, *FULL),
    (MIN, MAX, 31, -128, *FULL), (MAX, MAX, 31, 127, *FULL),
    (MIN, 1, 1, 0, *FULL), (MAX, 1, 1, 0, *FULL),
    (-1, MIN, 0, 0, *FULL), (MAX, 0, 30, -128, *FULL),
    (-500, HALF, 0, -25, -25, 71), (500, HALF, 0, -25, -25, 71),
    (-255, MAX, 0, -128, *FULL), (255, MAX, 0, 127, *FULL),
    (0, HALF, -31, 127, *FULL), (1, -1, 30, 1, -1, 2),
]

# (load, bias, activation, weight, input zp). Load beats deliberately carry nonzero products.
MAC_CORNERS = [
    (1, MIN, 127, 127, -128), (0, 0, -128, -128, 127),
    (0, 0, 127, -128, -128), (0, 0, 0, 127, 0),
    (1, MAX, -128, -128, 127), (0, 0, 127, -128, -128),
    (0, 0, -128, -128, 127), (0, 0, -128, 0, 127),
    (1, 0, -128, 127, 127), (0, 0, -128, 127, 127),
    (0, 0, 127, 127, -128), (0, 0, -1, -1, 0),
    (1, -1, 1, 1, 0), (1, 1, 1, 1, 0),
    (0, 0, 127, -128, 127), (0, 0, -128, 127, -128),
]
DOT = 250


def requant_rows(rng, n):
    # Exercise full-range shifts and products, but also values close to rounding
    # boundaries that remain visible after the final INT8 clamp.
    acc = rng.integers(MIN, MAX + 1, n, dtype=np.int64)
    mult = rng.integers(MIN, MAX + 1, n, dtype=np.int64)
    shift = rng.integers(-31, 32, n, dtype=np.int64)
    subset = np.arange(n) % 2 == 0
    k = int(subset.sum())
    shift[subset] = -rng.integers(0, 24, k)
    mult[subset] = rng.integers(HALF, MAX + 1, k)
    acc[subset] = rng.integers(-160, 161, k) * (1 << -shift[subset]) + rng.integers(-2, 3, k)
    zp = rng.integers(-128, 128, n)
    lo = np.where(rng.integers(2, size=n), zp, -128)
    hi = np.minimum(127, lo + rng.integers(1, 256, n))
    hi[lo == -128] = 127
    random = np.column_stack((acc, mult, shift, zp, lo, hi))
    acc, mult, shift, zp, lo, hi = np.vstack((DIRECTED, random)).T
    outputs = [np.clip(requantize(acc, mult, shift, single=mode) + zp, lo, hi)
               for mode in (False, True)]
    for i in range(len(acc)):
        for mode, values in enumerate(outputs):
            yield (2 * int(i >= len(DIRECTED)) + mode, acc[i], mult[i], shift[i],
                   zp[i], lo[i], hi[i], values[i])


def mac_rows(rng, n):
    def operations():
        yield from MAC_CORNERS
        for _ in range(n // DOT):
            yield 3, int(rng.integers(-(1 << 26), 1 << 26)), 0, 0, 0
            for a, w, zp in rng.integers(-128, 128, (DOT, 3)).tolist():
                yield 2, 0, a, w, zp

    acc = 0
    for tag, bias, a, w, zp in operations():
        acc = bias if tag & 1 else acc + (a - zp) * w
        if not MIN <= acc <= MAX:
            raise ValueError('MAC fixture exceeds the golden int32 accumulator contract')
        yield tag, bias, a, w, zp, acc


def pack(row, widths):
    return ''.join(f'{int(v) & ((1 << bits) - 1):0{bits//4}x}'
                   for v, bits in zip(row, widths, strict=True))


def generate(out, n, seed):
    out = out.absolute()
    if not out.is_relative_to(SIM_OUT) or '..' in out.parts or out.resolve() != out:
        raise ValueError('Use a local destination under fpga/sim/out')
    if n < 100_000 or n % DOT or n > 10_000_000:
        raise ValueError('Use 100000..10000000 random inputs in multiples of 250')
    if out.name.lower() in ('mac.mem', 's1.json'):
        raise ValueError('Conflicting output name')
    out.parent.mkdir(exist_ok=True, parents=True)
    rq, mac = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    meta = dict(seed=seed, random_per_mode=n, directed_per_mode=len(DIRECTED),
                mac_directed=len(MAC_CORNERS), mac_random_loads=n//DOT, files={})
    for path, rows, widths in [
        (out, requant_rows(rq, n), (8, 32, 32, 32, 8, 8, 8, 8)),
        (out.with_name('mac.mem'), mac_rows(mac, n), (8, 32, 8, 8, 8, 32)),
    ]:
        count = 0
        with path.open('w', encoding='ascii', newline='\n') as f:
            f.write(f'{n:08x}\n')
            for count, row in enumerate(rows, 1):
                f.write(pack(row, widths) + '\n')
        meta['files'][path.name] = dict(rows=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    text = json.dumps(meta, indent=2) + '\n'
    out.with_name('s1.json').write_text(text, encoding='ascii')
    print(text)
