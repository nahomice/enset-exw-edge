"""R1-DESC-01: synthetic-only frozen controls replayed on all non-locked R0 wide views."""

import json

import numpy as np
from PIL import Image, ImageOps

from exw.data.fseries import ROOT, digest, read_rows, safe
from exw.infer.heatmap import score_image
from exw.infer.predictors import TflitePredictor


def cohort_results(rows):
    keys=sorted({r['cohort'] for r in rows})
    summary={}
    for k in keys:
        rr=[r for r in rows if r['cohort']==k]
        summary[k]=dict(images=len(rr)//3, flagged_pairs=sum(r['alert'] for r in rr),pairs=len(rr))
    grouped=[r for r in rows if r['cohort']=='presumed_healthy' and r['component']]
    _, indices=np.unique([r['component'] for r in grouped],return_inverse=True)
    groups=len(set(indices))
    rng=np.random.default_rng(42)
    w=rng.multinomial(groups,np.ones(groups)/groups,size=2000)[:,indices]
    alerts=np.array([r['alert'] for r in grouped])
    summary['known_group_presumed_healthy']=dict(groups=groups,images=len(grouped)//3,
        flagged_pairs=int(alerts.sum()),pairs=len(grouped),ci95=np.percentile((w@alerts)/w.sum(1),[2.5,97.5]).tolist())
    return summary


def main():
    out=ROOT/'results/next_phase/r1_descriptive'
    if (out/'summary.json').exists():
        raise FileExistsError('Replay already finalized')
    out.mkdir(exist_ok=True)
    manifest=read_rows(ROOT/'data/real_manifest.csv')
    chosen={}
    for r in manifest:
        if r['usable_wide_view']=='yes': chosen.setdefault(r['sha256'],r)
    assert len(chosen)==59
    models=[]
    for s in range(1,4):
        root=ROOT/f'results/f_series/F{s:02}'
        if any(r['source']!='synthetic' for r in read_rows(root/'train.csv')):
            raise ValueError('Control is not synthetic-only')
        rep=json.loads((root/'report.json').read_bytes())
        model=root/'model.tflite'
        if not model.is_file():
            model=ROOT/f'results/bakeoff/CB{11+s}/model.tflite'
        assert digest(model)==rep['int8_sha256']
        models.append((TflitePredictor(model.read_bytes(),reference_kernels=True),rep['cuts']['int8']['1']))
    all_rows=[]
    for i,r in enumerate(chosen.values()):
        checkpoint=out/f'image_{i:02}.json'
        if checkpoint.exists():
            cached=json.loads(checkpoint.read_bytes())
            assert len(cached)==3 and all(s['sha256']==r['sha256'] for s in cached)
            all_rows.extend(cached)
            continue
        path=safe(ROOT/r['path'])
        assert digest(path)==r['sha256']
        with Image.open(path) as img:
            rgb=ImageOps.exif_transpose(img).convert('RGB')
            ratio=960/max(rgb.size)
            rgb=np.asarray(rgb.resize(tuple(round(v*ratio) for v in rgb.size),Image.Resampling.BILINEAR))
        cohort=('draft_suspect' if r['label']=='exw_suspect' else 'conflicting_presumed_healthy'
                if r['metadata_conflict']=='yes' else 'presumed_healthy')
        for seed,(p,c) in enumerate(models):
            scored=score_image(p,rgb,tile_thr=c['tile'])
            risk=scored['risk']
            all_rows.append(dict(sha256=r['sha256'],path=r['path'],seed=seed,component=r['capture_component'],cohort=cohort,
                risk=risk,marked=int(scored['flagged'].sum()),tiles=int(scored['flagged'].size),clusters=scored['n_clusters'],
                alert=bool(risk>=c['farm'] if c['farm'] else risk>0)))
        temp=checkpoint.with_suffix('.tmp')
        temp.write_text(json.dumps(all_rows[-3:],indent=2),encoding='utf-8')
        temp.replace(checkpoint)
    summary=cohort_results(all_rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
