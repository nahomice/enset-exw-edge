"""R4-01: build isolated non-locked parity fixtures for the frozen CB12 model."""

import json
import shutil
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

from exw.data.fseries import ROOT, digest, read_rows, safe
from exw.data.tiling import tile_grid
from exw.hw_export import describe, encode_mem
from exw.quantize import make_interpreter

if __package__:
    from .make_golden_vectors import compare_layer
else:
    from make_golden_vectors import compare_layer

BASE = ROOT / 'results/next_phase/r4'
MODEL = ROOT / 'results/bakeoff/CB12/model.tflite'
MODEL_SHA = '00301c55fe280b3bff1d312dce54bc6dc30e356f0f159e4e4aa65b163638f3e6'


def sample():
    rng = np.random.default_rng(42)
    seen = set()
    buckets = defaultdict(list)
    for row in read_rows(ROOT / 'data/real_manifest.csv'):
        h = row['phash_group']
        if row['source'] not in ('close','wide') or row['host'] not in ('enset','banana') or h in seen:
            continue
        seen.add(h)
        buckets[row['source'],row['host']].append(row)
    for rows in buckets.values():
        rng.shuffle(rows)
    out = []
    tile_hashes = set()
    for key, quota in [(('wide','enset'),32),(('wide','banana'),160),
                       (('close','enset'),160),(('close','banana'),160)]:
        bucket = buckets[key]
        per_file = max(1,int(np.ceil(quota/len(bucket))))
        n = 0
        for r in bucket:
            path = safe(ROOT/r['path'])
            if digest(path) != r['sha256']:
                raise ValueError('R0 input changed')
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                if key[0]=='close':
                    rgb = rgb.resize((96,96),Image.Resampling.BILINEAR)
                    coords = [(0,0)]
                else:
                    scale=960/max(rgb.size)
                    rgb=rgb.resize(tuple(round(d*scale) for d in rgb.size),Image.Resampling.BILINEAR)
                    if min(rgb.size)<96:
                        continue
                    ys,xs=tile_grid(rgb.height,rgb.width,96,48)
                    coords = [(x,y) for y in ys for x in xs]
            rng.shuffle(coords)
            for x,y in coords[:min(per_file,quota-n)]:
                tile=np.bitwise_xor(np.asarray(rgb)[y:y+96,x:x+96],128).view(np.int8).copy()
                signature=tile.tobytes()
                if signature in tile_hashes:
                    continue
                tile_hashes.add(signature)
                out.append((tile,dict(source=r['source'],host=r['host'],source_sha256=r['sha256'],
                                      phash_group=r['phash_group'],x=x,y=y)))
                n+=1
            if n==quota:
                break
        if n != quota:
            raise ValueError(f'Stratum is short: {key} {n}/{quota}')
    return out


def main():
    from hashlib import sha256

    items=sample()
    assert len(items)==512
    gh = BASE/'out/golden'
    if BASE.exists():
        raise FileExistsError(BASE)
    gh.mkdir(parents=True)
    shutil.copytree(ROOT/'fpga/sim/out/roms_p8',BASE/'out/roms_p8')
    if digest(MODEL)!=MODEL_SHA:
        raise ValueError('Wrong CB12 model')
    blob=MODEL.read_bytes()
    (BASE/'cb12.tflite').write_bytes(blob)
    golden,ref,layers,_=describe(blob)
    opt=make_interpreter(blob)
    inputs, logits, hist, disagreements = bytearray(), bytearray(), Counter(), []
    records=[]
    for i,(tile,meta) in enumerate(items):
        tag=f'tile_{i:03d}'
        out, activations=golden.forward_int8(tile,return_all=True)
        ref.set_tensor(ref.get_input_details()[0]['index'],tile[None]); ref.invoke()
        for layer,arr in zip(layers,activations,strict=True):
            compare_layer(tag,layer['id'],arr,ref.get_tensor(layer['tensor'])[0])
        compare_layer(tag,'logits',out,ref.get_tensor(ref.get_output_details()[0]['index'])[0])
        opt.set_tensor(opt.get_input_details()[0]['index'],tile[None]); opt.invoke()
        other=opt.get_tensor(opt.get_output_details()[0]['index'])[0]
        hist[int(np.max(abs(out.astype(int)-other)))]+=1
        if out.argmax()!=other.argmax(): disagreements.append(i)
        checks={}
        for id_,arr in [('input',tile),*((l['id'],v) for l,v in zip(layers,activations,strict=True)),('logits',out)]:
            name=f'{tag}_{id_}.mem'
            data=encode_mem(arr,8)
            (gh/name).write_bytes(data)
            checks[name]=sha256(data).hexdigest()
        inputs.extend(tile.tobytes()); logits.extend(out.tobytes())
        records.append(dict(id=tag,**meta,sha256=checks,logits=out.tolist()))
    packed={}
    for file,data in [('inputs.bin',inputs),('logits.bin',logits)]:
        (gh/file).write_bytes(data); packed[file]=sha256(data).hexdigest()
    index=dict(model_sha256=MODEL_SHA,count=len(items),layer_order=[r['id'] for r in layers],
               mismatches=0,tiles=records,packed_sha256=packed)
    ix=gh/'vectors.json'; ix.write_text(json.dumps(index,indent=2),encoding='utf-8')
    summary=dict(model_sha256=MODEL_SHA,fixture_index_sha256=digest(ix),n=len(items),
                 checks_per_tile=len(layers),zero_reference_mismatches=True, optimized_max_per_tile_hist=dict(hist),
                 optimized_class_disagreements=disagreements,packed_sha256=packed,
                 stratum_counts=dict(Counter(f'{r["source"]}/{r["host"]}' for r in records)))
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
