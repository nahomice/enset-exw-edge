"""Plot saved mid-year defense evidence. No training or private photo inputs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figures/midyear'
BLUE, TEAL, GOLD, RED, INK, MUTED = '#23668e', '#13786b', '#a45a12', '#ae444b', '#162938', '#516479'
COLORS = (BLUE, TEAL, GOLD, RED)
SPLITS = ['val', 'val_shift', 'test', 'test_shift']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': '#b8c4ce',
    'axes.axisbelow': True, 'grid.color': '#dce5ec', 'grid.linewidth': .65,
    'legend.frameon': False, 'savefig.dpi': 175,
})


def read(rel):
    return (ROOT / rel).read_text(encoding='utf-8')


def js(rel):
    return json.loads(read(rel))


def canvas(nrows=1, ncols=1, height=3.1, **kwargs):
    return plt.subplots(nrows, ncols, figsize=(9.1, height), layout='constrained', **kwargs)


def save(fig, name, title, note):
    fig.suptitle(title, color=INK, fontweight='bold', fontsize=16)
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', pad_inches=.20, metadata={'Description': note})
    plt.close(fig)


def pct(ax, label='', upper=100, lower=0):
    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel(label)
    ax.grid(axis='y')


def grouped(ax, labels, series, *, digits=None):
    x = np.arange(len(labels))
    width = .79 / len(series)
    for i, (name, y) in enumerate(series.items()):
        b = ax.bar(x + (i - (len(series)-1)/2)*width, y, width, label=name, color=COLORS[i])
        if digits is not None:
            ax.bar_label(b, fmt=f'%.{digits}f', size=8, padding=2)
    ax.set_xticks(x, labels)
    if len(series) > 1:
        ax.legend(loc='best', fontsize=8.5)
    ax.grid(axis='y')


def curves(ax, h, title, kind='loss', best=None):
    for name, color in [('train', BLUE), ('val', GOLD)]:
        k = f'{name}_{kind}'
        if name == 'train' and kind == 'loss' and k not in h:
            k = 'loss'
        y = np.asarray(h[k]) * (100 if kind == 'acc' else 1)
        ax.plot(np.arange(1, len(y)+1), y, label='Train' if name == 'train' else 'Validation', color=color, lw=1.8)
    if best is not None:
        ax.axvline(best, color=MUTED, linestyle=':', label=f'Selected epoch {best}')
    ax.set(title=title, xlabel='Epoch', ylabel='Accuracy (%)' if kind == 'acc' else 'Loss')
    ax.grid(axis='y')
    ax.legend(fontsize=7.5)


def interval(ax, labels, entries, field='mean', ci='ci95', mult=100):
    for i, entry in enumerate(entries):
        point = entry[field]*mult
        lo, hi = np.asarray(entry[ci])*mult
        ax.hlines(i, lo, hi, color=COLORS[i % len(COLORS)], lw=2)
        ax.scatter(point, i, color=COLORS[i % len(COLORS)], s=29, zorder=3)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.grid(axis='x')


def data_and_training(v3):
    d = js('data/data_npy_v3/summary.json')
    names = list(d['sites'])
    fig, (a,b) = canvas(1, 2, 3.3)
    grouped(a, names, {'Sites': list(d['sites'].values())}, digits=0)
    a.set(ylim=(0, 27), ylabel='Distinct sites')
    x = np.arange(len(names))
    counts = np.array([d['tile_class_counts'][s] for s in names])
    bottom = np.zeros(len(names))
    for k, (label, c) in enumerate(zip(['EXW-suspect', 'Other', 'Healthy / background'], [RED, GOLD, TEAL], strict=True)):
        b.bar(x, counts[:, k], bottom=bottom, label=label, color=c)
        bottom += counts[:, k]
    b.set(xticks=x, xticklabels=names, ylabel='Retained tiles')
    b.legend(fontsize=8)
    for ax in (a,b): ax.tick_params(axis='x', rotation=20)
    save(fig, '01-data', 'V3 synthetic dataset: grouped sites and tile imbalance', 'data/data_npy_v3/summary.json')

    fig, axes = canvas(2, 3, 5.7, sharey=True)
    for ax, name in zip(axes.flat, ['nano','small','base','wide','k5','deep'], strict=True):
        h = js(f'results/models_comparison/{name}/history_seed0.json')
        curves(ax, h, f'{name} · {len(h["val_loss"])} epochs')
    save(fig, '02-family-loss', 'Architecture sweep: six recorded training histories', 'models_comparison/*/history_seed0.json')

    learning_panel('03-training-details','Matched V3 training: validation metrics and checkpoint',
                   [(a, f'results/next_phase/s1/seed_0/{a}/history_seed0.json')
                    for a in ('nano','small','base','k5')])

    fig, axes = canvas(2, 2, 5.3, sharey=True)
    for ax, run in zip(axes.flat, ['bakeoff/CB12','bakeoff/CB15','f_series/F10','real_v1/seed_0'], strict=True):
        h = js(f'results/{run}/history.json')
        r = js(f'results/{run}/report.json')
        curves(ax, h, run.replace('/',' · '), best=r['train'].get('best_epoch'))
    save(fig, '04-ablation-loss', 'Recipe and transfer-training loss traces', 'CB12, CB15, F10 and real_v1 seed 0 histories')


def model_comparisons():
    data = js('results/models_comparison/comparison_summary.json')
    names = [r['model'] for r in data]
    fig, (a,b) = canvas(1, 2, 3.5)
    grouped(a,names,{'FP32 test':[r['test_fp32_f1'] for r in data], 'INT8 test':[r['test_int8_f1'] for r in data],
                     'INT8 shifted test':[r['shift_int8_f1'] for r in data]})
    pct(a,'Tile macro-F1',104,65)
    grouped(b,names,{'Test':[100*r['farm_auc'] for r in data], 'Shifted test':[100*r['farm_shift_auc'] for r in data]})
    pct(b,'Farm ROC-AUC × 100',105,70)
    save(fig, '05-family-quality', 'Original synthetic sweep: tile quality and farm ranking', 'models_comparison/comparison_summary.json; both y-axes truncated')

    fig, (a,b) = canvas(1, 2, 3.4)
    grouped(a,names,{'KB':[r['int8_kb'] for r in data]},digits=1)
    a.set(ylabel='Reported INT8 file size (KB)',ylim=(0,157))
    grouped(b,names,{'ms':[r['latency_ms'] for r in data]},digits=3)
    b.set(ylabel='Recorded CPU INT8 latency (ms/tile)',ylim=(0,.33))
    save(fig,'06-family-cost','Original sweep: model footprint and lab CPU timing', 'models_comparison/comparison_summary.json; no board timings')

    fig, (a,b) = canvas(1, 2, 3.5)
    labels, acc, syn = [], [], []
    for s, prefix in [('hybrid_models','H1'),('hybrid_models_v2','H2')]:
        for r in js(f'results/{s}/hybrid_summary.json'):
            labels.append(f'{prefix}\n{r["model"]}')
            acc.append(r['ext_test_int8_acc'])
            syn.append(r['syn_shift_int8_f1'])
    grouped(a,labels,{'External leaf accuracy':acc,'Synthetic shifted macro-F1':syn})
    pct(a,'Reported score',105)
    labels, soil, sen = [], [], []
    for s, prefix in [('soil_landscape_models','G3'),('senescence_hardened_models','G4')]:
        for r in js(f'results/{s}/summary.json'):
            labels.append(f'{prefix}\n{r["model"]}')
            soil.append(r['soil_exw_fpr_pct'])
            sen.append(r.get('senescence_exw_fpr_pct',np.nan))
    grouped(b,labels,{'Soil FPR':soil,'Senescence FPR':sen},digits=2)
    pct(b,'False-positive rate',10.5)
    b.set_title('Blank senescence bars = not evaluated')
    save(fig,'07-early-transfer','Early transfer runs and hard-negative checks', 'Archived hybrid and hard-negative summaries; protocols differ')

    screen = [js(f'results/bakeoff/CB{i:02}/report.json') for i in range(1,12)]
    comp = js('results/bakeoff/comparison.json')
    fig, (a,b) = canvas(1, 2, 3.5, gridspec_kw={'width_ratios':[1.18,1]})
    grouped(a,[r['id'][-2:] for r in screen],{'Weaker F1':[100*min(r[s]['int8']['macro_f1'] for s in ('val','val_shift')) for r in screen]})
    a.set_xlabel('Single-seed screen slot (CBxx)')
    pct(a,'Weaker validation macro-F1',100,65)
    interval(b,list(comp),[v['val_shift_int8_macro_f1'] for v in comp.values()])
    b.set(xlim=(60,102),xlabel='Shifted validation macro-F1 (%)',title='Three-seed confirmation · 95% intervals')
    save(fig,'08-bakeoff','Controlled recipe comparison: screen versus confirmation', 'CB01–11 reports and bakeoff/comparison.json; intervals are grouped bootstrap')


def v3_quality(v3):
    fig, (a,b) = canvas(1,2,3.55)
    m = v3['tile']
    grouped(a,SPLITS,{'FP32 F1':[100*m[s]['fp32']['macro_f1'] for s in SPLITS],
                      'INT8 F1':[100*m[s]['int8']['macro_f1'] for s in SPLITS],
                      'INT8 EXW recall':[100*m[s]['int8']['per_class']['exw_suspect']['recall'] for s in SPLITS]})
    pct(a,'Tile metric',104)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=8)
    a.tick_params(axis='x',rotation=17)
    cm = np.asarray(m['test_shift']['int8']['confusion'])
    b.imshow(cm / cm.sum(axis=1,keepdims=True), cmap='Blues',vmin=0,vmax=1)
    for (row,col), value in np.ndenumerate(cm):
        b.text(col,row,f'{value:,}',ha='center',va='center',color='white' if value/cm[row].sum()>.55 else INK)
    cls = ['EXW','Other','Healthy/BG']
    b.set(xticks=range(3),yticks=range(3),xticklabels=cls,yticklabels=cls,
          xlabel='Predicted tile class',ylabel='Reference tile class',title='Shifted test · counts, row shading')
    save(fig,'09-v3-tiles','V3 tile evaluation: score gaps and error counts', 'v3_strong/base/report.json; three-way tile argmax')

    splits=['val_shift','test','test_shift']
    f = v3['farm_int8']
    fig,(a,b)=canvas(1,2,3.45)
    grouped(a,splits,{'Sensitivity':[f[s]['sensitivity']*100 for s in splits],
                      'Specificity':[f[s]['specificity']*100 for s in splits]},digits=1)
    pct(a,'Scene metric',113)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=8)
    rng=np.random.default_rng(17)
    for i,s in enumerate(splits):
        for k, (name,c) in enumerate([('risk_other',BLUE),('risk_exw',RED)]):
            y=100*np.asarray(f[s][name]); x=i+(k-.5)*.34+rng.uniform(-.10,.10,len(y))
            b.scatter(x,y,color=c,s=17,alpha=.7,label=('Negative','Positive')[k] if i==0 else None)
    b.axhline(100*f['threshold'],color=MUTED,ls='--',label='Frozen cutoff')
    b.set(xticks=range(3),xticklabels=splits,ylabel='Flagged tile share (%)',title='Each dot is one synthetic scene')
    b.grid(axis='y'); b.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=8)
    save(fig,'10-v3-scenes','V3 scene-level decisions at one frozen cutoff', 'v3 report farm_int8; plotted risk rounded as stored, counts from original unrounded scores')


def examples(v3):
    from exw.infer.heatmap import overlay, score_image
    from exw.infer.predictors import TflitePredictor

    fig, axes = canvas(2, 3, 4.65)
    pred = TflitePredictor((ROOT/'results/v3_strong/base/model_seed0_int8.tflite').read_bytes(), reference_kernels=True)
    scenes = ROOT/'data/data_npy_v3/scenes'
    for i,(split, cls, idx, title) in enumerate([
        ('test_shift',2,0,'Flagged positive'),('val_shift',2,2,'Missed positive'),('test_shift',0,8,'False alarm'),
    ]):
        X=np.load(scenes/f'{split}_X.npy',mmap_mode='r')
        y=np.load(scenes/f'{split}_y_farm.npy')
        labels=np.load(scenes/f'{split}_image_id.npy')
        pool=np.flatnonzero(y==2 if cls==2 else y!=2)
        pos=int(pool[idx]); im=X[pos]
        out=score_image(pred,im)
        expected=v3['farm_int8'][split]['risk_exw' if cls==2 else 'risk_other'][idx]
        assert abs(out['risk']-expected)<.00051
        axes[0,i].imshow(im)
        axes[0,i].set_title(f'{title} · {split}\n{labels[pos]}',fontsize=10)
        axes[1,i].imshow(overlay(im,out))
        axes[1,i].set_title(f'{out["flagged"].sum()}/{out["flagged"].size} tiles marked · R = {out["risk"]:.2%}',fontsize=10)
        for ax in axes[:,i]: ax.axis('off')
    save(fig,'11-synthetic-heatmaps','V3 synthetic localization examples: original and heat overlay', 'Reference TFLite model; three purposefully selected outcome examples, not an accuracy sample')


def transfer():
    f=js('results/f_series/summary.json')['samples']
    arms=['A0','A1','A2','A3']
    fig,axes=canvas(1,3,3.0)
    for ax,k,t in zip(axes,['val_shift:int8:recall1','enset:int8:auc','banana:int8:auc'],
                      ['Shift EXW recall','Enset leaf ROC-AUC × 100','Banana leaf ROC-AUC × 100'],strict=True):
        interval(ax,arms,[f[k][a] for a in arms]); ax.set(xlim=(25,102),xlabel='Score (%)',title=t)
    save(fig,'12-f-series','F-series: leaf discrimination and shifted recall', 'F-series three-seed means and grouped 95% bootstrap intervals; synthetic-val 1% tile cutoff for recall')

    fig,(a,b)=canvas(1,2,3.35)
    leaf=[js(f'results/leaf_l1/seed_{i}/report.json')['domains'] for i in range(3)]
    grouped(a,['Seed 0','Seed 1','Seed 2'],{d.title():[100*x[d]['int8']['exw_auc'] for x in leaf] for d in ('enset','banana')})
    pct(a,'Leaf ROC-AUC × 100',105,60)
    b7=js('results/b7_v2/b7_results.json')['results']
    rates={}
    for key,name in [('other_condition','Other-condition draft'),('presumed_healthy','Presumed healthy')]:
        points=[[item for r in b7 if r['arm']==arm for item in r['results'] if item['cohort']==key] for arm in arms]
        assert [len(items) for items in points]==[9]*4
        rates[name]=[sum(item['alert'] for item in items) for items in points]
    grouped(b,arms,rates,digits=0); b.set(ylim=(0,10.4),ylabel='Alerted model–image pairs (out of 9)')
    save(fig,'13-l1-b7','Leaf-only control and exploratory false-alert replay', 'L1 validation reports; B7 corrected replay of six views at one proxy site')

    sens=js('results/sensitivity_audit/summary.json')['metrics']
    keys=['val:int8:recall1','val_shift:int8:recall1','enset:int8:recall1','enset:int8:fpr1','soil:int8:fpr1',
          'val_shift:int8:recall5','enset:int8:recall5','enset:int8:fpr5','soil:int8:fpr5']
    fig,ax=canvas(height=4)
    interval(ax,['Synthetic val recall · 1%','Synthetic shift recall · 1%','Enset leaf recall · 1%',
                 'Enset leaf FPR · 1%','Soil FPR · 1%','Synthetic shift recall · 5%','Enset leaf recall · 5%',
                 'Enset leaf FPR · 5%','Soil FPR · 5%'],[sens[k] for k in keys], 'delta_pp','delta_ci95_pp',1)
    ax.axvline(0,color=MUTED,ls='--'); ax.set_xlabel('real_v1 − A3 (percentage points) · paired 95% intervals')
    save(fig,'14-sensitivity','Adding real healthy negatives changes the operating trade-off', 'sensitivity_audit/summary.json; conditional on archived synthetic cuts')

    v=js('results/visual_review_v1/holdout.json')['summary']
    keys=['patchy_margin','broad_discoloration','green_reference']
    fig,(a,b)=canvas(1,2,3.2)
    grouped(a,['Patchy\nmargin','Broad\ndiscoloration','Green\nreference'],{name:[100*v[k][field]['value'] for k in keys]
            for name,field in [('Pixel IoU','pixel_iou'),('Marker precision','marker_precision'),('Scene recall','scene_recall')]})
    pct(a,'Procedural cue score',105)
    grouped(b,['Any marker','Discoloration\nmarker'],{'Scenes':[v[k]['n'] for k in ('background_with_marks','background_with_color_marks')]},digits=0)
    b.set(ylim=(0,12.4),ylabel='Background-only scenes with marks (out of 12)')
    save(fig,'15-visual','V01 desktop localization on generated appearance masks', 'visual_review_v1/holdout.json; no disease labels')


def flow(name,title,labels,note):
    fig,ax=canvas(height=1.65)
    ax.set(xlim=(0,len(labels)),ylim=(0,1)); ax.axis('off')
    for i,label in enumerate(labels):
        ax.text(i+.5,.49,label,ha='center',va='center',fontsize=9.2,linespacing=1.3,color=INK,
                bbox={'boxstyle':'round,pad=0.55','fc':'#eaf3f8','ec':BLUE,'lw':1.3})
        if i:
            ax.annotate('',xy=(i+.07,.49),xytext=(i-.12,.49),arrowprops={'arrowstyle':'->','color':TEAL,'lw':1.8})
    save(fig,name,title,note)


def hardware():
    flow('16-hw-flow','P = 8 shared, layer-serial accelerator',
         ['INT8 tile\n27,648 bytes','Ping-pong\nSRAM banks','Window /\nROM reads','Eight MAC lanes\nINT32 sums','Requantize /\npool path','Three INT8\nlogits'], 'S2 proposal and S3–S5 report; simplified logical dataflow')

    layers=[]
    for line in read('fpga/docs/layer_table.md').splitlines():
        cells=[t.strip() for t in line.strip('| ').split('|')]
        if len(cells)==12 and re.fullmatch(r'L\d\d',cells[0]) and cells[8].replace(',','').isdigit():
            layers.append((cells[0],*(int(cells[i].replace(',','')) for i in (8,11))))
    assert len(layers)==12 and sum(r[1] for r in layers)==6336768
    ids, mac, act=zip(*layers, strict=True)
    fig,(a,b)=canvas(1,2,3.25)
    grouped(a,ids,{'MAC':[v/1e6 for v in mac]}); a.set_ylabel('Million MACs per tile')
    grouped(b,ids,{'Output':[v/1024 for v in act]}); b.set_ylabel('Output activation (KiB)')
    for ax in (a,b): ax.tick_params(axis='x',rotation=42)
    save(fig,'17-layer-cost','CB12 layer workload and activation peak', 'fpga/docs/layer_table.md; MAC count excludes pooling additions; reshape is a view')

    rtl=js('fpga/sim/out/full_p8/report.json'); bridge=js('fpga/sim/out/bridge_p8_mm/report.json')
    assert rtl['passed'] and bridge['passed'] and rtl['count']==263
    s1=read('fpga/docs/s1_report.md')
    bench=[int(re.search(p,s1).group(1)) for p in (r'tb_requantize`:\s*`PASS \((\d+)',r'tb_mac_unit`:\s*`PASS \((\d+)')]
    fig,(a,b)=canvas(1,2,3.45)
    labels=['Requantize vectors','MAC vectors','RTL layer checks','RTL end-to-end tiles','Bridge tiles']
    values=[*bench,rtl['layer_checks'],rtl['count'],bridge['count']]
    a.barh(labels,values,color=[BLUE,BLUE,TEAL,TEAL,GOLD]); a.set_xscale('log'); a.set_xlim(1,8e5); a.invert_yaxis()
    for y,v in enumerate(values): a.text(v*1.12,y,f'{v:,}',va='center',fontsize=8)
    a.set_xlabel('Checks passed (log scale; different units)')
    m=read('fpga/docs/microarchitecture.md')
    planned=[int(re.search(p,m).group(1).replace(',','')) for p in (r'`([\d,]+)`\*\* \(double-buffered',r'`([\d,]+)` conservative')]
    grouped(b,['Analytic\nnominal','RTL\nobserved','Analytic\nconservative'],{'kcycles':[planned[0]/1e3,rtl['rtl_min_cycles']/1e3,planned[1]/1e3]},digits=1)
    b.set(ylabel='Thousand cycles per tile',ylim=(0,1030))
    save(fig,'18-verification','FPGA verification coverage and cycle-model check', 'S1 ModelSim and latest Verilator reports; analytic bounds not measured hardware')

    budget=read('fpga/docs/resource_budget.md')
    rows=[line for line in budget.splitlines() if line.startswith('| 2026-')]
    timing, utilization=[],[]
    for line in rows:
        cells=[t.strip() for t in line.strip('| ').split('|')]
        timing.append([float(s) for s in re.findall(r'[\d.]+(?= \(Slow)',cells[3])])
        usage=[re.search(r'([\d,]+) / ([\d,]+)',cell).groups() for cell in cells[4:7]]
        utilization.append([100*int(a.replace(',',''))/int(b.replace(',','')) for a,b in usage])
    fig,(a,b)=canvas(1,2,3.5)
    grouped(a,['Dec 24\npre-pipeline','Dec 27\npipelined'],{'Slow 85 °C':[r[0] for r in timing],'Slow 0 °C':[r[1] for r in timing]},digits=2)
    a.axhline(50,color=RED,ls='--',label='50 MHz target'); a.set(ylabel='Quartus slow-corner Fmax (MHz)',ylim=(0,66)); a.legend(fontsize=8)
    grouped(b,['ALMs','DSPs','M10K blocks'],{'Dec 24':utilization[0],'Dec 27':utilization[1]},digits=1)
    pct(b,'Device resource used',72)
    save(fig,'19-quartus','Quartus timing closure and resource trade-off', 'resource_budget.md; 50 MHz constraint with virtual pins, no board benchmark')


def early_histories():
    fig, axes = canvas(2, 2, 5.3, sharey=True)
    for ax, run, title in zip(axes.flat,
        ['hybrid_models/small','hybrid_models_v2/k5','soil_landscape_models/small','senescence_hardened_models/k5'],
        ['H1 small · leaf/context','H2 k5 · expanded leaf set','G3 small · background negatives','G4 k5 · senescence negatives'], strict=True):
        h=js(f'results/{run}/report.json')['train']
        curves(ax,h,f'{title} · {h["epochs_run"]} epochs')
    save(fig,'20-early-loss','Early transfer experiments: recorded training and validation loss',
         'Selected hybrid, soil/landscape and senescence report.train logs; protocols differ')


def learning_panel(name,title,items):
    fig,axes=canvas(2,2,5.4,sharey=True)
    for ax,(caption,path) in zip(axes.flat,items,strict=True):
        h=js(path)
        epochs=np.arange(1,h['epochs_run']+1)
        for key,label,c in [('val_macro_f1','Macro-F1',BLUE),('val_exw_recall','EXW recall',TEAL),('val_acc','Accuracy',GOLD)]:
            ax.plot(epochs,np.array(h[key])*100,label=label,color=c)
        ax.axhline(h['val_majority_baseline']*100,ls='--',lw=1,color=MUTED,label='Majority accuracy')
        ax.axvline(h['selected_epoch'],ls=':',lw=1,color=RED,label='Selected epoch')
        ax.set(title=caption,xlabel='Epoch',ylabel='Validation score (%)',ylim=(0,104)); ax.grid(axis='y')
    axes[0,0].legend(loc='lower right',fontsize=7.2,ncol=2)
    save(fig,name,title,'Saved epoch predictions from the new fits; all score axes share the same limits')


def next_phase():
    folder='results/next_phase'
    s=js(f'{folder}/s3_summary.json')
    r=js(f'{folder}/r2/summary.json')['directions']
    fig,ax=canvas(height=3.35)
    labels=['Banana → banana','Banana → enset','Enset → banana','Enset → enset']
    entries=[dict(mean=d['image']['auc_mean'],ci95=d['image']['auc_ci95']) for d in r.values()]
    interval(ax,labels,entries)
    ax.axvline(50,ls='--',color=MUTED); ax.set(xlim=(35,100),xlabel='Image ROC-AUC × 100 (95% group intervals)')
    save(fig,'21-real-leaf','Real leaf images: within-host evaluation and cross-host transfer','R2-01, exploratory folder labels, three seeds')

    fig,axes=canvas(1,3,3.05,sharey=True)
    for ax,(name,info) in zip(axes,s['scene'].items(),strict=True):
        c=info['sweep']
        for k,p in [('sensitivity',TEAL),('specificity',BLUE)]:
            ax.step(np.asarray(c['cut'])*100,np.asarray(c[k])*100,where='post',color=p,label=k.title())
        ax.axvline(info['threshold']*100,color=RED,ls='--',label='Frozen cutoff')
        ax.set(title=name,xlabel='Scene cutoff (%)',ylim=(0,105)); ax.grid(axis='y')
    axes[0].set_ylabel('Rate (%)'); axes[-1].legend(loc='lower right',fontsize=7)
    save(fig,'22-scene-cutoffs','Synthetic scene rates across descriptive cutoff sweeps','S3-01; the deployed research cutoff was not refit')

    w=js(f'{folder}/r1_descriptive/summary.json')
    d=js(f'{folder}/r3/summary.json')['pooled']
    fig,(a,b)=canvas(1,2,3.25)
    keys=('presumed_healthy','conflicting_presumed_healthy','draft_suspect')
    bar=a.bar(['Presumed\nhealthy','Label\nconflict','One draft\nsuspect'],[100*w[k]['flagged_pairs']/w[k]['pairs'] for k in keys],color=BLUE)
    a.bar_label(bar,labels=[f'{w[k]["flagged_pairs"]}/{w[k]["pairs"]}' for k in keys],padding=3)
    pct(a,'Pairs flagged',115); a.set_title('Real wide views · frozen CB controls')
    bar=b.bar(['Target crop','Other or\nhealthy crop'],[100*d['sensitivity'],100*(1-d['specificity'])],color=GOLD)
    b.bar_label(bar,labels=['54/54','108/108'],padding=3)
    pct(b,'Pairs flagged',115); b.set_title('Real-texture composites · frozen A1')
    save(fig,'23-real-wide','Real wide-view replay and composite operating-point stress','Exploratory weak labels; no field-accuracy claim')

    learning_panel('24-real-training','Leaf-only fits: source-host validation and selected epoch',[
        (f'{host} · seed {seed}',f'{folder}/r2/{host}_{seed}/history_seed{seed}.json')
        for host in ('banana','enset') for seed in (0,1)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v3=js('results/v3_strong/base/report.json')
    flow('00-system','From wide-view photo to an inspection signal',
         ['Wide-view\nRGB scene','96 × 96 tiles\n48 px stride','TileCNN\nthree logits','EXW score grid\n+ heat overlay','Flagged share R\n+ inspection rule'], 'Conceptual research pipeline; see configs/default.yaml')
    data_and_training(v3)
    model_comparisons()
    v3_quality(v3)
    examples(v3)
    transfer()
    hardware()
    early_histories()
    next_phase()
    print(f'Wrote 25 defense figures under {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
