#!/usr/bin/env python
"""Pack S0 exported .mem files into P-lane banked ROM images under fpga/sim/out/roms_p<P>/.

Leaves fpga/sim/vectors/ untouched so S0 checksums remain valid. Re-run whenever weights change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VEC_DIR = ROOT / "fpga/sim/vectors"
DEFAULT_OUT = ROOT / "fpga/sim/out/roms_p8"


def _read_signed(path: Path, bits: int) -> list[int]:
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    out = []
    for line in path.read_text(encoding="ascii").splitlines():
        v = int(line, 16) & mask
        out.append(v - (1 << bits) if v >= sign else v)
    return out


def _hex(vals: list[int], bits: int) -> bytes:
    mask = (1 << bits) - 1
    w = bits // 4
    return ("\n".join(f"{v & mask:0{w}x}" for v in vals) + "\n").encode("ascii")


def pack(vec_dir: Path, out_dir: Path, p_lanes: int) -> dict:
    manifest = json.loads((vec_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    w_lanes: list[list[int]] = [[] for _ in range(p_lanes)]
    b_lanes: list[list[int]] = [[] for _ in range(p_lanes)]
    mults: list[int] = []
    shifts: list[int] = []
    layer_meta: list[dict] = []

    for L in manifest["layers"]:
        op = L["op"]
        if op not in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            layer_meta.append(
                dict(
                    id=L["id"],
                    op=op,
                    mode=None,
                    w_base=0,
                    g_base=0,
                    ch_base=0,
                    groups=0,
                    dot=0,
                )
            )
            continue

        co = int(L["out_channels"])
        ci = int(L["in_channels"])
        groups = math.ceil(co / p_lanes)
        w_base = len(w_lanes[0])
        g_base = len(b_lanes[0])
        ch_base = len(mults)

        w_raw = _read_signed(vec_dir / L["files"]["weights"], 8)
        b_raw = _read_signed(vec_dir / L["files"]["bias"], 32)
        m_raw = _read_signed(vec_dir / L["files"]["mult"], 32)
        s_raw = _read_signed(vec_dir / L["files"]["shift"], 32)

        for sv in s_raw:
            if not (-128 <= sv <= 127):
                raise ValueError(f"{L['id']}: shift {sv} overflows compact int8 ROM")

        if op == "DEPTHWISE_CONV_2D":
            kh, kw = L["kernel"]
            dot = kh * kw
            mode = 2
            # S0 depthwise layout: 1HWO (last index O fastest)
            for g in range(groups):
                for t in range(dot):
                    for lane in range(p_lanes):
                        oc = g * p_lanes + lane
                        w_lanes[lane].append(w_raw[t * co + oc] if oc < co else 0)
        elif op == "CONV_2D":
            kh, kw = L["kernel"]
            dot = kh * kw * ci
            mode = 0 if (kh == 3 and kw == 3) else 1
            # S0 conv layout: OHWI (last index I fastest)
            for g in range(groups):
                for t in range(dot):
                    for lane in range(p_lanes):
                        oc = g * p_lanes + lane
                        w_lanes[lane].append(w_raw[oc * dot + t] if oc < co else 0)
        else:  # FULLY_CONNECTED
            dot = ci
            mode = 3
            # S0 FC layout: OI (last index I fastest)
            for g in range(groups):
                for t in range(dot):
                    for lane in range(p_lanes):
                        oc = g * p_lanes + lane
                        w_lanes[lane].append(w_raw[oc * dot + t] if oc < co else 0)

        for g in range(groups):
            for lane in range(p_lanes):
                oc = g * p_lanes + lane
                b_lanes[lane].append(b_raw[oc] if oc < co else 0)
                mults.append(m_raw[oc] if oc < co else 0)
                shifts.append(s_raw[oc] if oc < co else 0)

        layer_meta.append(
            dict(
                id=L["id"],
                op=op,
                mode=mode,
                input_shape=L["input_shape"][1:],
                output_shape=L["output_shape"][1:],
                stride=L["stride"][0] if L["stride"] else 1,
                pad_top=L["pad_tblr"][0],
                pad_left=L["pad_tblr"][2],
                zp_in=L["input_zp"],
                zp_out=L["output_zp"],
                clamp_lo=L["clamp"][0],
                clamp_hi=L["clamp"][1],
                w_base=w_base,
                g_base=g_base,
                ch_base=ch_base,
                groups=groups,
                dot=dot,
            )
        )

    files: dict[str, dict] = {}

    def emit(name: str, data: bytes) -> None:
        (out_dir / name).write_bytes(data)
        files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    for lane in range(p_lanes):
        emit(f"w_lane{lane}.mem", _hex(w_lanes[lane], 8))
        emit(f"b_lane{lane}.mem", _hex(b_lanes[lane], 32))
    emit("mult.mem", _hex(mults, 32))
    emit("shift_i8.mem", _hex(shifts, 8))

    # Packed per-layer activation quantization words: {zp_in[7:0], zp_out[7:0], clamp_lo[7:0], clamp_hi[7:0]}
    cfg_words = []
    for L in manifest["layers"]:
        word = (
            ((int(L["input_zp"]) & 0xFF) << 24)
            | ((int(L["output_zp"]) & 0xFF) << 16)
            | ((int(L["clamp"][0]) & 0xFF) << 8)
            | (int(L["clamp"][1]) & 0xFF)
        )
        cfg_words.append(word)
    # The hardware uses a four-bit layer selector. Explicitly initialize all
    # addresses so Quartus and the simulators use the same memory depth.
    if len(cfg_words) != 12:
        raise ValueError('Expected the 12-layer S0 model')
    cfg_words.extend([0] * 4)
    emit("layer_cfg.mem", _hex(cfg_words, 32))

    meta = dict(
        model_sha256=manifest["model_sha256"],
        p_lanes=p_lanes,
        weight_words_per_lane=len(w_lanes[0]),
        bias_words_per_lane=len(b_lanes[0]),
        padded_channels=len(mults),
        shift_range=[min(shifts), max(shifts)],
        layers=layer_meta,
        files=files,
    )
    (out_dir / "rom_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, default=VEC_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--lanes", type=int, default=8)
    args = ap.parse_args()
    meta = pack(args.vectors, args.out, args.lanes)
    print(
        f"packed P={meta['p_lanes']}: {meta['weight_words_per_lane']} w/lane, "
        f"{meta['bias_words_per_lane']} b/lane, {meta['padded_channels']} ch, "
        f"shift_range={meta['shift_range']} -> {args.out}"
    )


if __name__ == "__main__":
    main()
