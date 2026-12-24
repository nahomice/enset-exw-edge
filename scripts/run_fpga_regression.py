#!/usr/bin/env python
"""Batch FPGA RTL regression runner (ModelSim / Questa).

Compiles RTL and testbenches with vlog -sv, runs selected benches with vsim -c,
enforces strict PASS / '# Errors: 0' / no '** Fatal:' checks, records simulator
version, counts, and RTL simulation cycles in fpga/sim/out/report.json, and
returns a non-zero exit status on any failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = ROOT / "fpga/sim"
OUT_DIR = SIM_DIR / "out"
RTL_FILES = [
    "../rtl/requantize.sv",
    "../rtl/mac_unit.sv",
    "../rtl/conv_engine.sv",
    "../rtl/avgpool_fc.sv",
    "../rtl/tilecnn_top.sv",
]
TB_FILES = [
    "../tb/tb_requantize.sv",
    "../tb/tb_mac_unit.sv",
    "../tb/tb_layers.sv",
    "../tb/tb_tilecnn_top.sv",
]


def _run(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout


def _vsim_version() -> str:
    rc, out = _run(["vsim", "-version"], SIM_DIR, 30)
    return out.strip().splitlines()[0] if rc == 0 and out.strip() else "unknown"


def _run_tb(name: str, plusargs: list[str], timeout: int) -> dict:
    log_path = OUT_DIR / f"reg_{name}.log"
    if log_path.exists():
        log_path.unlink()
    cmd = [
        "vsim",
        "-c",
        f"work.{name}",
        *plusargs,
        "-onfinish",
        "stop",
        "-do",
        "run -all; quit -f",
        "-l",
        str(log_path.relative_to(SIM_DIR)).replace("\\", "/"),
    ]
    rc, out = _run(cmd, SIM_DIR, timeout)
    body = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else out
    pass_lines = re.findall(rf"^# {re.escape(name)}: PASS .*", body, flags=re.M)
    err_ok = bool(re.search(r"^# Errors: 0,", body, flags=re.M))
    has_fatal = bool(re.search(r"^# \*\* Fatal:", body, flags=re.M))
    ok = (rc == 0) and bool(pass_lines) and err_ok and not has_fatal
    rec: dict = dict(
        name=name,
        plusargs=plusargs,
        ok=ok,
        returncode=rc,
        summary=pass_lines[-1].lstrip("# ").strip() if pass_lines else "FAIL",
        log=str(log_path.relative_to(ROOT)).replace("\\", "/"),
    )
    if name == "tb_tilecnn_top":
        m = re.search(r"min=(\d+)\s+max=(\d+)\s+avg=(\d+)", rec["summary"])
        if m:
            rec["rtl_sim_cycles"] = dict(
                min=int(m.group(1)), max=int(m.group(2)), avg=int(m.group(3))
            )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        choices=("all", "s1", "layers", "top"),
        default="all",
        help="which regression subset to run",
    )
    ap.add_argument("--tile", default="000", help="tile ID for tb_layers")
    ap.add_argument("--stall", type=int, default=1, help="out_ready stall flag for tb_layers")
    ap.add_argument("--tiles", default="0,258,259,260,261,262", help="comma-separated tile IDs for tb_tilecnn_top")
    ap.add_argument("--timeout", type=int, default=900, help="per-bench timeout in seconds")
    ap.add_argument("--report", type=Path, default=OUT_DIR / "report.json")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    version = _vsim_version()

    work_dir = SIM_DIR / "work"
    if work_dir.exists():
        _run(["vdel", "-lib", "work", "-all"], SIM_DIR, 30)
    rc, out = _run(["vlib", "work"], SIM_DIR, 30)
    if rc != 0:
        print(out, file=sys.stderr)
        return 1

    rc, vlog_out = _run(["vlog", "-sv", *RTL_FILES, *TB_FILES], SIM_DIR, 120)
    print(vlog_out)
    if rc != 0 or not re.search(r"Errors: 0,", vlog_out):
        return 1

    plan: list[tuple[str, list[str]]] = []
    if args.suite in ("all", "s1"):
        plan.append(("tb_requantize", ["+VEC=out/s1/requant.mem"]))
        plan.append(("tb_mac_unit", ["+VEC=out/s1/mac.mem"]))
    if args.suite in ("all", "layers"):
        plan.append(("tb_layers", [f"+TILE={args.tile}", f"+STALL={args.stall}"]))
    if args.suite in ("all", "top"):
        plan.append(("tb_tilecnn_top", [f"+TILES={args.tiles}"]))

    results = []
    for name, plusargs in plan:
        print(f"=== Running {name} {' '.join(plusargs)} ===")
        rec = _run_tb(name, plusargs, args.timeout)
        print(rec["summary"])
        results.append(rec)

    all_ok = all(r["ok"] for r in results)
    report = dict(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        simulator=version,
        suite=args.suite,
        passed=all_ok,
        results=results,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.report} (passed={all_ok})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
