"""Diagnostic only, all train images available for all classes.
python scripts/test_class_weights.py --dataset all
Choose weights on out-of-fold train predictions only, then refit references.
All scores within a method compete jointly, no query-label routing.
"""
from probe_aggregation import unit, encode
from reference_aggregation import write
import numpy as np
import argparse
import zipfile
from datetime import datetime
from pathlib import Path


def prototypes(pools, b, lam, tau):
    v = unit(np.stack([x.mean(0) for x in pools]))
    a = tau * (v[b:] @ v[:b].T)
    a = np.exp(a - a.max(1, keepdims=True))
    v[b:] = unit((1-lam)*v[b:] + lam*unit(a @ v[:b]))
    return v


def tune(scores, y, grid, default, seed):
    # scores[weight, sample, class]. Keep all competing columns when
    # evaluating a change. Break ties by class index, then prefer no change.
    c = scores.shape[2]
    correct = (scores.argmax(2)==y).sum(1)
    g = min(range(len(grid)), key=lambda i:(-correct[i], abs(grid[i]-default)))
    global_ids = np.full(c,g)
    ids = global_ids.copy()
    current = scores[g].copy()
    rng = np.random.default_rng(seed)
    for _ in range(2):
        for j in rng.permutation(c):
            current[:,j] = -np.inf
            rivals = current.argmax(1)
            best = current[np.arange(len(y)),rivals]
            z = scores[:,:,j]
            wins = (z>best) | ((z==best)&(j<rivals))
            hits = np.where(wins, y==j, rivals==y).sum(1)
            if hits.max()>hits[ids[j]]:
                ids[j] = min(np.flatnonzero(hits==hits.max()),key=lambda i:abs(grid[i]-grid[g]))
            current[:,j] = scores[ids[j],:,j]
    assert (current.argmax(1)==y).sum()>=correct[g]
    return global_ids, ids, correct


def fit(pools,b,text,beta,lam,tau,seed):
    rng = np.random.default_rng(seed)
    grid = np.array(sorted(set([beta]+[j/10 for j in range(11)])))
    folds = [np.array_split(rng.permutation(len(x)),5) for x in pools]
    c = len(pools)
    n = sum(map(len,pools))
    scores = np.empty((len(grid),n,c),np.float32)
    labels = np.empty(n,int)
    offset = 0
    for k in range(5):
        train = [np.delete(x,f[k],axis=0) for x,f in zip(pools,folds)]
        val = np.concatenate([x[f[k]] for x,f in zip(pools,folds)])
        ix = slice(offset,offset+len(val))
        labels[ix] = np.repeat(np.arange(c),[len(f[k]) for f in folds])
        v = prototypes(train,b,lam,tau)
        for i,t in enumerate(grid):
            scores[i,ix] = val @ unit((1-t)*v+t*text).T
        offset += len(val)
    assert offset==n and np.isfinite(scores).all()
    g,chosen,hits = tune(scores,labels,grid,beta,seed)
    return grid[g],grid[chosen],[dict(beta=t,train_oof_pct=100*h/n) for t,h in zip(grid,hits)]


def run(out,pools,b,names,text,q,y,beta,lam,tau,seed):
    assert min(map(len,pools))>=5 and np.array_equal(np.unique(y),np.arange(len(names)))
    global_w,local,curve = fit(pools,b,text,beta,lam,tau,seed)
    write(out/'train_grid.csv',curve)
    c = len(names)
    v = prototypes(pools,b,lam,tau)
    def predict(weights):
        w = np.asarray(weights,dtype=np.float32).reshape(-1,1)
        return (q @ unit((1-w)*v+w*text).T).argmax(1)
    methods = dict(visual=np.zeros(c),text=np.ones(c),original=np.full(c,beta),
                   uniform=global_w,per_class=local)
    pred = {k:predict(w) for k,w in methods.items()}
    n = np.bincount(y,minlength=c)
    def count(mask):
        return np.bincount(y[mask],minlength=c)
    hits = {k:count(p==y) for k,p in pred.items()}
    strong = np.maximum(hits['visual'],hits['text'])
    write(out/'classes.csv',[dict(id=j,name=names[j],group='base' if j<b else 'novel',
          n=n[j],uniform_beta=global_w[j],class_beta=local[j],
          **{k:a[j] for k,a in hits.items()}) for j in range(c)])
    write(out/'predictions.csv',[dict(idx=i,label=t,**{k:p[i] for k,p in pred.items()})
                                 for i,t in enumerate(y)])
    groups = dict(all=slice(None),base=slice(b),novel=slice(b,None))
    def metrics(a,s):
        return dict(acc=100*a[s].sum()/n[s].sum(),below_stronger=int((a[s]<strong[s]).sum()),
                    below_both=int((a[s]<np.minimum(hits['visual'],hits['text'])[s]).sum()),
                    shortfall_n=int(np.maximum(strong[s]-a[s],0).sum()))
    summary = []
    for k,a in hits.items():
        for group,s in groups.items():
            row = dict(method=k,group=group,**metrics(a,s))
            for ref in ['original','uniform']:
                row[ref+'_improved_classes']=int((a[s]>hits[ref][s]).sum())
                row[ref+'_hurt_classes']=int((a[s]<hits[ref][s]).sum())
                row[ref+'_fixed']=count((pred[k]==y)&(pred[ref]!=y))[s].sum()
                row[ref+'_lost']=count((pred[k]!=y)&(pred[ref]==y))[s].sum()
            summary.append(row)
    rng = np.random.default_rng(seed+991)
    shuffled = []
    for r in range(100):
        w = np.r_[rng.permutation(local[:b]),rng.permutation(local[b:])]
        a = count(predict(w)==y)
        for group,s in groups.items():
            shuffled.append(dict(repeat=r,group=group,**metrics(a,s)))
    for row in summary:
        null = [u['acc'] for u in shuffled if u['group']==row['group']]
        row['shuffled_mean'] = np.mean(null)
        row['shuffled_p95'] = np.percentile(null,95)
        if row['method'] in ('original','uniform','per_class'):
            print(row['group'],row['method'],round(row['acc'],3),
                  'below stronger',row['below_stronger'],'shuffle p95',round(row['shuffled_p95'],3),flush=True)
    write(out/'shuffled.csv',shuffled)
    write(out/'summary.csv',summary)


if __name__=='__main__':
    datasets=['cub200','cifar100','miniimagenet']
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=datasets+['all'],default='all')
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    args=ap.parse_args()
    root=Path('output')/datetime.now().strftime('class_weights_%Y%m%d_%H%M%S_%f')
    for ds in datasets if args.dataset=='all' else [args.dataset]:
        out=root/ds
        out.mkdir(parents=True)
        run(out,*encode(ds,args,out))
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in root.glob('*/*'):
            z.write(p,p.relative_to(root))
        for name in [Path(__file__).name,'probe_aggregation.py','reference_aggregation.py']:
            z.write(Path(__file__).with_name(name),name)
    print('Results:',str(root)+'.zip')
