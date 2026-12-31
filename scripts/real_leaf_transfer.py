"""R2-01: grouped, folder-labelled leaf development evaluation."""

import json
from collections import defaultdict

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from exw.config import load_config
from exw.data.fseries import ROOT, digest, read_rows, safe
from exw.infer.predictors import KerasPredictor, probs
from exw.train import train_one

OUT = ROOT / 'results/next_phase/r2'
HOSTS = ('banana', 'enset')
LABEL = {'exw_suspect': 0, 'other_condition': 1, 'healthy': 2}
SEEDS = (0, 1, 2)


def load():
    groups = defaultdict(dict)
    for r in read_rows(ROOT / 'data/real_manifest.csv'):
        if r['source']=='close' and r['provenance']=='folder_label' and r['host'] in HOSTS:
            groups[r['phash_group']][r['sha256']] = r
    dataset = {}
    excluded = sum(len(g) for g in groups.values()
                   if len({(r['host'],r['label']) for r in g.values()})!=1)
    for host in HOSTS:
        rows = [r for g in groups.values() if len({(r['host'],r['label']) for r in g.values()})==1
                for r in g.values() if r['host']==host and r['label'] in LABEL]
        y = np.array([LABEL[r['label']] for r in rows])
        groups_ = np.array([r['phash_group'] for r in rows])
        fold = np.full(len(rows), -1)
        for i, (_, test) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                                      .split(np.zeros(len(y)), y, groups_)):
            fold[test] = i
        if (fold<0).any() or any(len(set(fold[groups_==g]))!=1 for g in set(groups_)):
            raise ValueError('Bad grouped split')
        for k in (fold==0, fold==1, fold>=2):
            if np.unique(y[k]==0).size!=2:
                raise ValueError(f'{host} split has one binary class')
        whole=[]
        tiles=[]
        for r, f in zip(rows, fold, strict=True):
            path=safe(ROOT / r['path'])
            if digest(path)!=r['sha256']:
                raise ValueError('R0 photo changed')
            with Image.open(path) as im:
                rgb=ImageOps.exif_transpose(im).convert('RGB')
                whole.append(np.asarray(rgb.resize((96,96),Image.Resampling.BILINEAR)))
                if f==0:
                    x=np.asarray(rgb.resize((144,144),Image.Resampling.BILINEAR))
                    tiles.append(np.stack([x[i:i+96,j:j+96] for i,j in ((0,0),(0,48),(24,24),(48,0),(48,48))]))
        dataset[host]=(rows, y, groups_, fold, np.stack(whole), np.stack(tiles))
    return dataset, excluded


def metrics(y, all_p, groups):
    _, inv=np.unique(groups, return_inverse=True)
    draws=np.random.default_rng(42).multinomial(len(np.unique(inv)), np.ones(len(np.unique(inv)))/len(np.unique(inv)), size=2000)
    output={}
    for domain, z, labels, index in [('tile',all_p.reshape(3,-1),np.repeat(y==0,5),np.repeat(inv,5)),
                                     ('image',all_p.mean(axis=2),y==0,inv)]:
        auc=[roc_auc_score(labels,p) for p in z]
        order=np.unique(index)
        assert len(order)==draws.shape[1]
        boot=[]
        for draw in draws:
            weight=draw[index]
            if not (weight[labels].sum() and weight[~labels].sum()):
                continue
            boot.append(np.mean([roc_auc_score(labels,p,sample_weight=weight) for p in z]))
        confusion=[dict(tp=int(sum((p>=.5)&labels)),fp=int(sum((p>=.5)&~labels)),
                        tn=int(sum((p<.5)&~labels)),fn=int(sum((p<.5)&labels))) for p in z]
        output[domain]=dict(n=len(labels),positive=int(sum(labels)), auc_by_seed=auc,
                            auc_mean=float(np.mean(auc)), auc_ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                            draws_used=len(boot),confusion=confusion,
                            accuracy=[(r['tp']+r['tn'])/len(labels) for r in confusion])
    return output


def main():
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    OUT.mkdir(exist_ok=False)
    d, excluded=load()
    cfg=load_config(ROOT/'configs/default.yaml')
    cfg['train'].update(epochs=8,patience=9)
    results=dict(id='R2-01',excluded_cross_host_or_discordant=excluded,directions={}, split={})
    for host,(rows,y,groups,fold,_,_) in d.items():
        results['split'][host]={str(f):np.bincount(y[fold==f],minlength=3).tolist() for f in range(5)}
        np.savez_compressed(OUT/f'{host}_split.npz',sha=[r['sha256'] for r in rows],y=y,group=groups,fold=fold)
    for src in HOSTS:
        _, y, _, fold, X, _=d[src]
        tr,va=({'X':X[b],'y':y[b]} for b in (fold>=2,fold==1))
        boxes={target:[] for target in HOSTS}
        for seed in SEEDS:
            out=OUT/f'{src}_{seed}'
            # One source-host fit supplies both fixed evaluation directions; no target information enters fit.
            train_one(cfg,tr,va,seed,out,model_name='nano')
            model=tf.keras.models.load_model(out/f'model_seed{seed}.keras')
            for target in HOSTS:
                x=d[target][-1]
                scores=probs(KerasPredictor(model),x.reshape(-1,96,96,3))[:,0].reshape(len(x),5)
                boxes[target].append(scores)
                np.save(out/f'{target}_test_scores.npy',scores)
            print(f'completed {src} seed {seed}',flush=True)
            tf.keras.backend.clear_session()
        for target, ps in boxes.items():
            _, y, group, fold, _, _=d[target]
            results['directions'][f'{src}_to_{target}']=metrics(y[fold==0],np.stack(ps),group[fold==0])
        (OUT/'summary.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    main()
