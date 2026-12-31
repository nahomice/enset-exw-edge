"""R3-01: fixed A1 inference on paired, weakly labelled real-texture composites."""

import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageOps

from exw.data.fseries import MAN, ROOT, digest, read_rows, safe
from exw.infer.heatmap import score_image
from exw.infer.predictors import TflitePredictor

BASE=ROOT/'results/next_phase/r3'
LABELS=('exw_suspect','other_condition','healthy')


def rgb(row):
    path=safe(ROOT/row['path'])
    if digest(path)!=row['sha256']:
        raise ValueError('R0 source changed')
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def choose():
    raw=read_rows(ROOT/'data/real_manifest.csv')
    frozen_val={r['sha256'] for r in read_rows(MAN/'all_sources.csv')
                if r['source']=='public_leaf' and r['split']=='val'}
    training={r['phash_group'] for r in raw if set(r['past_training_runs'].split(';')) & {'F04','F05','F06'}}
    backgrounds, leaves=defaultdict(list),defaultdict(list)
    seen=set()
    for r in raw:
        if r['phash_group'] in seen or r['phash_group'] in training:
            continue
        if (r['source']=='wide' and r['capture_component'] and r['label']=='healthy'
                and r['metadata_conflict']=='no'):
            backgrounds[r['capture_component']].append(r)
        elif (r['source']=='close' and r['provenance']=='folder_label'
              and r['sha256'] in frozen_val and r['label'] in LABELS):
            leaves[r['label']].append(r)
        else:
            continue
        seen.add(r['phash_group'])
    return backgrounds, leaves


def bootstrap(rows):
    rng=np.random.default_rng(42)
    _, g=np.unique([r['background_group'] for r in rows],return_inverse=True)
    _, h=np.unique([r['leaf_group'] for r in rows],return_inverse=True)
    p=np.array([r['label']=='exw_suspect' for r in rows]); a=np.array([r['flagged'] for r in rows])
    draws=[]
    for _ in range(2000):
        w=np.bincount(rng.integers(g.max()+1,size=g.max()+1),minlength=g.max()+1)[g]
        w=w*np.bincount(rng.integers(h.max()+1,size=h.max()+1),minlength=h.max()+1)[h]
        if w[p].sum() and w[~p].sum():
            draws.append([np.average(a[p],weights=w[p]),np.average(~a[~p],weights=w[~p])])
    return dict(sensitivity=float(a[p].mean()),specificity=float((~a[~p]).mean()),
                positive_pairs=int(p.sum()),negative_pairs=int((~p).sum()),
                ci95=np.percentile(draws,[2.5,97.5],axis=0).T.tolist(),draws_used=len(draws))


def main():
    if (BASE/'summary.json').exists():
        raise FileExistsError('R3 already finalized')
    BASE.mkdir(exist_ok=True)
    bg,lf=choose()
    summary=dict(id='R3-01', background_groups=len(bg), eligible_backgrounds=sum(map(len,bg.values())),
                 leaf_groups={k:len(lf[k]) for k in LABELS})
    if len(bg)<5 or sum(map(len,bg.values()))<12 or any(len(lf[k])<8 for k in LABELS):
        summary.update(status='insufficient_disjoint_cohort')
    else:
        rng=np.random.default_rng(42)
        selected=[group[i] for i in range(max(map(len,bg.values()))) for group in bg.values() if i<len(group)][:24]
        for k in LABELS: rng.shuffle(lf[k])
        predictors=[]
        cuts=[]
        for slot in range(4,7):
            root=ROOT/f'results/f_series/F{slot:02}'
            predictors.append(TflitePredictor((root/'model.tflite').read_bytes(),reference_kernels=True))
            cuts.append(json.loads((root/'report.json').read_text(encoding='utf-8'))['cuts']['int8']['1'])
        rows=[]
        for i,photo in enumerate(selected):
            im=ImageOps.fit(rgb(photo),(960,720),Image.Resampling.BILINEAR)
            x,y=int(rng.integers(120,625)),int(rng.integers(160,440))
            xx,yy=np.meshgrid(np.linspace(-1,1,192),np.linspace(-1,1,192))
            mask=Image.fromarray(np.uint8(255*np.clip((1-np.sqrt(xx**2+yy**2))*7,0,1)))
            chosen={label:lf[label][i%len(lf[label])] for label in LABELS}
            checkpoint=BASE/f'background_{i:02}.json'
            if checkpoint.is_file():
                saved=json.loads(checkpoint.read_bytes())
                assert len(saved)==9 and all(r['background_sha256']==photo['sha256'] and
                    r['leaf_sha256']==chosen[r['label']]['sha256'] for r in saved)
                rows.extend(saved)
                continue
            batch=[]
            for label in LABELS:
                leaf=chosen[label]; scene=im.copy()
                scene.paste(ImageOps.fit(rgb(leaf),(192,192),Image.Resampling.BILINEAR),(x,y),mask)
                for seed,(p,c) in enumerate(zip(predictors,cuts,strict=True)):
                    scores=score_image(p,np.asarray(scene),tile_thr=c['tile'])
                    risk=scores['risk']
                    batch.append(dict(seed=seed,label=label,risk=risk,flagged=(risk>=c['farm'] if c['farm'] else risk>0),
                                     background_group=photo['capture_component'],leaf_group=leaf['phash_group'],
                                     background_sha256=photo['sha256'],leaf_sha256=leaf['sha256']))
            tmp=checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(batch,indent=2),encoding='utf-8')
            tmp.replace(checkpoint)
            rows.extend(batch)
            print(f'R3 background {i+1}/{len(selected)}',flush=True)
        summary.update(status='completed', backgrounds=len(selected), cuts=cuts, pooled=bootstrap(rows),
                       per_seed=[bootstrap([r for r in rows if r['seed']==j]) for j in range(3)])
        (BASE/'per_scene.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
