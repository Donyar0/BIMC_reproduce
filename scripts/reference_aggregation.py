"""Final-session diagnostics. Run python scripts/reference_aggregation.py.
Full train data is a diagnostic reference, never an FSCIL benchmark.
The full set contains the sampled subset. Hold rivals fixed in the own-only
counterfactual (per true class, not a single deployable classifier).
"""
from probe_aggregation import encode, unit
import argparse
import csv
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np


def write(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(out, reps, pools, b, names, text, q, y, beta, lam, tau, seed):
    shots = [1, 3, 5, 10]
    c = len(names)
    assert len(pools) == c and min(map(len, pools[b:])) > max(shots)
    assert np.array_equal(np.unique(y), np.arange(c))
    assert all(np.isfinite(x).all() for x in [q,text,*pools])
    base = unit(np.stack([x.mean(0) for x in pools[:b]]))
    full = unit(np.stack([x.mean(0) for x in pools[b:]]))
    n = np.bincount(y)
    rows, totals = [], []
    idx = np.arange(len(y))
    def counts(h):
        return np.bincount(y[h], minlength=c)
    def calibrate(v):
        a = tau * (v @ base.T)
        a = np.exp(a - a.max(1, keepdims=True))
        return np.vstack([base,unit((1-lam)*v + lam*unit(a @ base))])
    def fuse(v):
        return unit((1-beta)*v + beta*text)
    def distance(u,v):
        return np.clip(1-(u*v).sum(1),0,2) * np.any(u!=v,axis=1)
    ref = calibrate(full)
    ref_scores = q @ fuse(ref).T
    ref_hit = ref_scores.argmax(1) == y
    t = (q @ unit(text).T).argmax(1) == y
    def evaluate(raw, k, rep):
        v = calibrate(raw)
        visual = (q @ v.T).argmax(1) == y
        scores = q @ fuse(v).T
        hit = scores.argmax(1) == y
        scores[idx,y] = ref_scores[idx,y]
        own = scores.argmax(1) == y
        err = np.r_[np.zeros(b),distance(raw,full)]
        post = distance(v,ref)
        metrics = dict(visual=counts(visual), text=counts(t), fused=counts(hit),
                       own_replaced=counts(own), all_replaced=counts(ref_hit),
                       lost_vs_visual=counts(visual & ~hit), rescued_vs_visual=counts(hit & ~visual),
                       lost_vs_text=counts(t & ~hit), rescued_vs_text=counts(hit & ~t))
        for i in range(c):
            rows.append(dict(shots=k,repeat=rep,class_id=i,name=names[i],
                             group='base' if i<b else 'novel',train_n=len(pools[i]),test_n=n[i],
                             raw_error=err[i],input_error=post[i],**{m:a[i] for m,a in metrics.items()}))
        for group,sl in [('novel',slice(b,None)),('base',slice(b)),('all',slice(None))]:
            den=n[sl].sum()
            totals.append(dict(shots=k,repeat=rep,group=group,raw_error=err[sl].mean(),
                               input_error=post[sl].mean(),**{m:100*a[sl].sum()/den for m,a in metrics.items()},
                               classes_below_visual=int((metrics['fused'][sl]<metrics['visual'][sl]).sum()),
                               classes_below_text=int((metrics['fused'][sl]<metrics['text'][sl]).sum())))
    evaluate(full,'full',-1)
    for r in range(reps):
        rng = np.random.default_rng(seed+r)
        draws = [x[rng.choice(len(x),max(shots),replace=False)] for x in pools[b:]]
        for k in shots:
            evaluate(unit(np.stack([x[:k].mean(0) for x in draws])),k,r)
    write(out/'classes.csv',rows)
    write(out/'trials.csv',totals)
    summary,relations=[],[]
    for k in shots+['full']:
        for group in ['novel','base','all']:
            subset=[x for x in totals if x['group']==group and x['shots']==k]
            avg={m:float(np.mean([x[m] for x in subset])) for m in list(subset[0])[3:]}
            summary.append(dict(shots=k,group=group,**avg))
            if group=='novel':
                print(k, 'novel:', {m:round(avg[m],4) for m in
                      ('input_error','visual','text','fused','own_replaced','all_replaced',
                       'classes_below_visual','classes_below_text')},flush=True)
        if k=='full':
            continue
        subset=[x for x in rows if x['group']=='novel' and x['shots']==k]
        def centered(key):
            a=np.asarray([float(x[key]) for x in subset]).reshape(reps,c-b)
            return a-a.mean(axis=0)
        def corr(a,b):
            den=np.linalg.norm(a)*np.linalg.norm(b)
            return float((a*b).sum()/den) if den>1e-10 else None
        den=n[b:][None,:]
        # Same class, same shot, different supports. Text accuracy is constant.
        for m in ['raw_error','input_error']:
            e=centered(m)
            gain=(centered('fused')-centered('text'))/den
            fix=(centered('own_replaced')-centered('fused'))/den
            relations.append(dict(shots=k,metric=m,within_class_r_gain=corr(e,gain),
                                  within_class_r_own_recovery=corr(e,fix)))
    write(out/'summary.csv',summary)
    write(out/'relations.csv',relations)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ds=['cub200','cifar100','miniimagenet']
    ap.add_argument('--dataset',choices=ds+['all'],default='all')
    ap.add_argument('--reps',type=int,default=10)
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    args=ap.parse_args()
    if args.reps<2:
        ap.error('need at least two draws')
    root=Path('output')/datetime.now().strftime('reference_%Y%m%d_%H%M%S_%f')
    for dataset in ds if args.dataset=='all' else [args.dataset]:
        out=root/dataset
        out.mkdir(parents=True)
        analyze(out,args.reps,*encode(dataset,args,out))
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in root.glob('*/*'):
            z.write(p,p.relative_to(root))
        for script in [Path(__file__),Path(__file__).with_name('probe_aggregation.py')]:
            z.write(script,script.name)
    print('Results:',str(root)+'.zip')
