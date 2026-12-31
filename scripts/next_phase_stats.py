"""S1-01/S3-01: paired architecture summaries and archived-scene statistics."""

import json

import numpy as np
import tensorflow as tf

from exw.data.fseries import ROOT, digest, read_rows
from exw.eval.fseries import cluster_weights, macro
from exw.infer.heatmap import score_image
from exw.infer.predictors import KerasPredictor, TflitePredictor

if __package__:
    from .audit_sensitivity import paired_draws
else:
    from audit_sensitivity import paired_draws

DATA=ROOT/'data/data_npy_v3'
PHASE=ROOT/'results/next_phase'
ARCH=('nano','small','base','k5')
SPLITS=('val','val_shift','test','test_shift')


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def tiles(split):
    return [np.load(DATA/'tiles'/f'{split}_{key}.npy',allow_pickle=False,mmap_mode='r')
            for key in ('X','y','image_id')]


def tags(ids, sites):
    return np.array([sites[str(i)] for i in ids])


def s1(sites, selected=None):
    directory=PHASE/'s1'
    results={}; metric={}; shift=[]
    for split in ('test_shift','test','val_shift','val'):
        if selected and split!=selected:
            continue
        checkpoint=directory/f'paired_{split}.json'
        if checkpoint.exists():
            metric[split]=read(checkpoint)
            continue
        X,y,ids=tiles(split)
        w=cluster_weights(tags(ids,sites),2000,42)
        selections=np.random.default_rng(43).integers(3,size=(3,2000))
        macro_draws={}; metric[split]={}
        for arch in ARCH:
            scores=[]; disagreements=[]
            for seed in range(3):
                run=directory/f'seed_{seed}'/arch
                rep=read(run/'report.json')
                blob=(run/f'model_seed{seed}_int8.tflite').read_bytes()
                integer=TflitePredictor(blob,True).logits(X).argmax(1)
                float_=KerasPredictor(tf.keras.models.load_model(run/f'model_seed{seed}.keras')).logits(X).argmax(1)
                curve=macro(y,integer,w)
                assert np.isclose(curve[0],rep['tile'][split]['int8']['macro_f1'])
                scores.append(curve)
                disagreements.append(int(np.sum(float_!=integer)))
                tf.keras.backend.clear_session()
            scores=np.stack(scores)
            macro_draws[arch]=scores[selections,np.arange(1,w.shape[0])].mean(0)
            metric[split][arch]=dict(f1_seeds=scores[:,0].tolist(),mean=float(scores[:,0].mean()),
                sample_sd=float(scores[:,0].std(ddof=1)),disagreements=disagreements,n_per_seed=len(y),
                ci95=np.nanpercentile(macro_draws[arch],[2.5,97.5]).tolist())
        for arch in ARCH:
            d=metric[split][arch]
            d['paired_delta_vs_base']=d['mean']-metric[split]['base']['mean']
            d['paired_delta_ci95']=np.nanpercentile(macro_draws[arch]-macro_draws['base'],[2.5,97.5]).tolist()
        save(checkpoint,metric[split])
        print(split,metric[split],flush=True)
    if selected:
        return metric
    shift=metric['test_shift']['small']
    results.update(id='S1-01',metrics=metric,
        small_competitive=shift['paired_delta_vs_base']>=-.02 and shift['paired_delta_ci95'][0]>-.05)
    save(directory/'paired_summary.json',results)
    return results


def wilson(k,n):
    z=1.959963984540054
    p=k/n
    m=(p+z*z/(2*n))/(1+z*z/n)
    h=(z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
    return [float(max(0,m-h)),float(min(1,m+h))]


def s3(sites):
    folder=ROOT/'results/v3_strong/base'
    report=read(folder/'report.json')
    integer=TflitePredictor((folder/'model_seed0_int8.tflite').read_bytes(),True)
    float_=KerasPredictor(tf.keras.models.load_model(folder/'model_seed0.keras'))
    d=dict(tile={},scene={},auc={},distractors={})
    for split in SPLITS:
        X,_,_=tiles(split)
        d['tile'][split]=dict(n=len(X),disagree=int(np.sum(float_.logits(X).argmax(1)!=integer.logits(X).argmax(1))))
        if split=='val':
            continue
        pre=DATA/'scenes'
        labels=np.load(pre/f'{split}_y_farm.npy',allow_pickle=False)==2
        ids=np.load(pre/f'{split}_image_id.npy',allow_pickle=False)
        g=tags(ids,sites)
        archived=report['farm_int8'][split]
        risk=np.zeros(len(labels))
        scenes=np.load(pre/f'{split}_X.npy',allow_pickle=False,mmap_mode='r')
        assert scenes.shape[1:]==(720,960,3)
        for mask,key in ((labels,'risk_exw'),(~labels,'risk_other')):
            rounded=np.asarray(archived[key]); integer_counts=np.rint(266*rounded)
            assert np.array_equal(np.round(integer_counts/266,3),rounded)
            risk[mask]=integer_counts/266
        for i in (0,len(risk)-1):
            assert score_image(integer,scenes[i])['risk']==risk[i]
        threshold=report['farm_int8']['threshold']
        alert=risk>=threshold
        w=cluster_weights(g,2000,42)[1:]
        expr={}
        for k,t,hit in [('sensitivity',labels,alert),('specificity',~labels,~alert)]:
            tot, good=int(t.sum()),int((t&hit).sum())
            assert good==report['farm_int8'][split]['tp' if k=='sensitivity' else 'tn']
            den=w@t; num=w@(t&hit)
            expr[k]=dict(n=tot,k=good,site_ci95=np.percentile(num[den>0]/den[den>0],[2.5,97.5]).tolist(),
                         wilson95=wilson(good,tot),draws_used=int(np.sum(den>0)))
        cuts=np.linspace(0,.20,201)
        flagged=risk[:,None]>=cuts
        d['scene'][split]=dict(sites=len(set(g)),metrics=expr,threshold=threshold,
            sweep=dict(cut=cuts.tolist(),sensitivity=flagged[labels].mean(0).tolist(),
                       specificity=(~flagged[~labels]).mean(0).tolist()))
        print(split,expr,flush=True)
    for domain in ('val','val_shift','enset','banana'):
        a,b=[],[]
        for seed in range(3):
            dirs=(ROOT/f'results/f_series/F{10+seed}',ROOT/f'results/real_v1/seed_{seed}')
            for where, dest in zip(dirs, (a,b), strict=True):
                rep=read(where/'report.json')
                assert rep['int8_sha256']==digest(where/'model.tflite') and rep['seed']==seed
                with np.load(where/'bootstrap.npz',allow_pickle=False) as z:
                    sample=z[f'{domain}:int8:auc']
                    assert np.isclose(sample[0],rep['domains'][domain]['int8']['metrics']['auc']['point'])
                    dest.append(sample)
            with np.load(dirs[0]/f'{domain}.npz') as left, np.load(dirs[1]/f'{domain}.npz') as right:
                assert np.array_equal(left['ids'],right['ids']) and np.array_equal(left['lengths'],right['lengths'])
        d['auc'][domain]=paired_draws(a,b)
    for folder in ('soil_landscape_models','senescence_hardened_models'):
        for arch in ('small','k5'):
            ds=read(ROOT/f'results/{folder}/{arch}/report.json')['tile']
            d['distractors'][f'{folder}/{arch}']={k:[cm[0],sum(cm)] for k in
                ('ext_soil_test','landscape_test','senescence_test') if k in ds
                for cm in [ds[k]['int8']['confusion'][2]]}
    save(PHASE/'s3_summary.json',d)
    return d


def main():
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track',choices=['s1','s3'])
    parser.add_argument('--split',choices=SPLITS,help='Checkpoint just one S1 split')
    args=parser.parse_args()
    sites={r['image_id']:r['site_id'] for r in read_rows(DATA/'groups.csv')}
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if args.track=='s1':
        s1(sites,args.split)
    else:
        s3(sites)


if __name__=='__main__':
    main()
