#!/usr/bin/env python
"""Generate S1 requantization and stateful MAC vectors from the repo root."""

import argparse
from pathlib import Path

from exw.s1_vectors import generate

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100_000, help="random cases per mode and MAC products")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, default=Path("fpga/sim/out/s1/requant.mem"))
ap.add_argument("--config", default=None, help="accepted for Makefile compatibility; unused")
a = ap.parse_args()

generate(a.out, a.n, a.seed)
