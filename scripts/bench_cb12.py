"""H1/H2: same-model CPU benchmark and clearly labelled FPGA scaling estimates."""

import hashlib
import json
import math
import platform
import re
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import tensorflow as tf

ROOT=Path(__file__).resolve().parents[1]


def timing(blob, x, mode):
    args={} if mode=='optimized_cpu' else {'experimental_op_resolver_type':tf.lite.experimental.OpResolverType.BUILTIN_REF}
    it=tf.lite.Interpreter(model_content=blob,num_threads=1,**args)
    it.allocate_tensors()
    idx=it.get_input_details()[0]['index']
    passes=[]
    for r in range(14):
        ticks=[]
        for tile in x:
            it.set_tensor(idx,tile[None])
            start=perf_counter_ns()
            it.invoke()
            ticks.append((perf_counter_ns()-start)/1e6)
        if r>=2:
            passes.append(ticks)
    arr=np.asarray(passes)
    med=float(np.median(arr))
    boot=np.random.default_rng(42).integers(0,len(arr),(2000,len(arr)))
    return dict(tiles_per_pass=len(x),passes=len(arr),median_ms=med,p95_ms=float(np.percentile(arr,95)),
                mad_ms=float(np.median(abs(arr-med))),median_ci95_ms=np.percentile(np.median(arr[boot],axis=(1,2)),[2.5,97.5]).tolist(),
                pass_medians_ms=np.median(arr,axis=1).tolist())


def scaling():
    text=(ROOT/'fpga/docs/layer_table.md').read_text(encoding='utf-8')
    layers=[]
    for line in text.splitlines():
        parts=[p.strip() for p in line.strip('| ').split('|')]
        if len(parts)!=12 or not re.fullmatch(r'L\d\d',parts[0]) or parts[8]=='0':
            continue
        dims=list(map(int,parts[3].split('x')))
        pixels, cout=math.prod(dims[1:-1]),dims[-1]
        dot=int(parts[8].replace(',',''))//(pixels*cout)
        layers.append((pixels,cout,dot))
    schedule=lambda p: sum(n*math.ceil(c/p)*max(d,min(p,c)) for n,c,d in layers)  # noqa: E731
    p8=873829
    result=[]
    for p in (8,16,24):
        # Model banks at P-byte width and M10K 40-bit x 256 depth; assume other blocks stay near P=8 remainder.
        bank = lambda w,capacity: math.ceil(w*8/40)*math.ceil(math.ceil(capacity/w)/256)  # noqa: E731
        fixed=213-bank(8,36864)-bank(8,73728)
        result.append(dict(lanes=p, estimated_cycles=schedule(p)+p8-schedule(8),
                           estimated_dsps=24+math.ceil((p-8)/2),
                           estimated_m10k=fixed+bank(p,36864)+bank(p,73728)))
    return result


def main():
    rtl=ROOT/'fpga/sim/out/golden'
    idx=json.loads((rtl/'vectors.json').read_bytes())
    blob=(ROOT/'results/bakeoff/CB12/model.tflite').read_bytes()
    x=(rtl/'inputs.bin').read_bytes()
    assert hashlib.sha256(blob).hexdigest()==idx['model_sha256']
    assert hashlib.sha256(x).hexdigest()==idx['packed_sha256']['inputs.bin']
    arr=np.frombuffer(x,dtype=np.int8).reshape(263,96,96,3)
    h=dict(platform=platform.platform(),tensorflow=tf.__version__,model_sha256=idx['model_sha256'],
           timing={mode:timing(blob,arr,mode) for mode in ('optimized_cpu','BUILTIN_REF')},
           assumed_fpga_50mhz_ms=873829/50000,scaling=scaling())
    out=ROOT/'results/next_phase/hardware.json'
    with out.open('x', encoding='utf-8') as f:
        json.dump(h,f,indent=2)
    print(json.dumps(h,indent=2))


if __name__=='__main__':
    main()
