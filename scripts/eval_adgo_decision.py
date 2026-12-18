"""Base-only pseudo-incremental validation. Freeze choices before session 1."""
import shutil
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_adgo_m1 import (DATASETS, class_orders, csv_save, load_real,
                          synthetic, unit, validate_cache)
from eval_adgo_pair import diagnose





from eval_adgo_directional import fit,centers
METHODS=('fixed','directional','group_only','estimate','joint','split','protect')
GRID=(0.,.25,.5,.75,1.)

def combine(ref,alt,b,g,r):
    if ref.shape[1]==b or (g==0 and r==0): return ref
    if g==1 and r==1: return alt
    x,y=ref[:,b:],alt[:,b:]
    top=(1-g)*x.max(1,keepdims=True)+g*y.max(1,keepdims=True)
    rank=(1-r)*x+r*y
    return np.concatenate([ref[:,:b],(rank-rank.max(1,keepdims=True))+top],1)

def choose(samples,text,seed,ds):
    n=len(samples)
    b=max(2,round(.6*n))
    q=min(16,min(map(len,samples))-5)
    if q<1 or b>=n: raise ValueError('Need >=3 base classes and >=6 training examples each')
    rng=np.random.default_rng([seed,640])
    pairs=[(g,r) for g in GRID for r in GRID]
    records=[]
    for rep in range(6):
        ids=rng.permutation(n)
        xs=[samples[i][rng.permutation(len(samples[i]))] for i in ids]
        z=np.vstack([x[:q] for x in xs])
        labels=np.repeat(np.arange(n),q)
        train=[x[q:] if i<b else x[q:q+5] for i,x in enumerate(xs)]
        model=fit(train[:b],seed)
        v=unit(np.stack([x.mean(0) for x in train]))
        a=v.copy()
        a[b:]=np.stack([centers(x,model)['directional'] for x in train[b:]])
        st=z@text[ids].T
        ref=.5*(z@v.T+st)
        alt=.5*(z@a.T+st)
        target=unit(np.stack([x[:q].mean(0) for x in xs[b:]]))
        errors={r:np.mean(np.sum(((1-r)*v[b:]+r*a[b:]-target)**2,axis=1)) for r in GRID}
        trial=[]
        for g,r in pairs:
            hit=combine(ref,alt,b,g,r).argmax(1)==labels
            trial.append([hit.mean(),hit[:b*q].mean(),hit[b*q:].mean(),errors[r]])
        records.append(trial)
    stats=dict(zip(pairs,np.mean(records,axis=0)))
    diag=[p for p in pairs if p[0]==p[1]]
    best=lambda pool:max(pool,key=lambda p:(stats[p][0],stats[p][1],-sum(p)))
    chosen=dict(fixed=(0,0),directional=(1,1),group_only=(1,0),
                estimate=min(diag,key=lambda p:stats[p][3]),joint=best(diag),
                split=best(pairs),protect=best([p for p in pairs if stats[p][1]>=stats[0,0][1]]))
    audit=[dict(dataset=ds,seed=seed,group=g,rank=r,val_acc=t[0],val_base=t[1],
                val_novel=t[2],mean_error=t[3],selected=','.join(k for k,v in chosen.items() if v==(g,r)))
           for (g,r),t in stats.items()]
    return chosen,audit

def run(cache, ends, bs, seed, ds):
    tr, ty, te, y, text = validate_cache(cache, ends)
    order = class_orders(ty, ends[-1], seed)
    base = ends[0]

    bank={key:[] for key in METHODS[:2]}
    rows,detail=[],[]
    samples=[]
    old=0
    for s,count in enumerate(ends):
        for c in range(old,count):
            n=5 if s else bs
            ix=order[c] if n==-1 else order[c][:n]
            if not len(ix) or (n!=-1 and len(ix)!=n):
                raise ValueError('insufficient supports')
            x=tr[ix].astype(float)

            if not s:
                samples.append(x)
            else:
                res=centers(x,model)
            for key in bank:
                bank[key].append(res[key] if s else unit(x.mean(0)))
        if not s:
            chosen,detail=choose(samples,text[:base],seed,ds)
            model=fit(samples,seed)
            samples.clear()
        mask=y<count
        z,labels=te[mask],y[mask]
        st=z@text[:count].T
        ref,alt=[.5*(z@np.stack(bank[k]).T+st) for k in METHODS[:2]]
        for key,(g,r) in chosen.items():
            scores=combine(ref,alt,base,g,r)
            pred = scores.argmax(1)
            hit = pred == labels
            b = labels < base
            row = dict(dataset=ds, seed=seed, session=s, method=key,group=g,rank=r,
                       acc=100*hit.mean(), base=100*hit[b].mean(),
                       novel=None, novel_only=None, base_to_novel=None,
                       novel_to_base=None, group_delta=None, rank_delta=None)
            if s:
                d = diagnose([ref, scores], labels, base)
                row.update(novel=d['novel_E4'], novel_only=d['novel_only_E4'],
                           group_delta=d['group_component'], rank_delta=d['rank_component'],
                           base_to_novel=100*(pred[b] >= base).mean(),
                           novel_to_base=100*(pred[~b] < base).mean())
            rows.append(row)
        old = count
    return rows, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=(*DATASETS,'all'), default='all')
    p.add_argument('--seeds', type=int, nargs='+', default=[1,2,3])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--data-root')
    p.add_argument('--cache-dir', default='output/clip_failure_cache')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--self-test', action='store_true')
    p.set_defaults(shots=[5], backbone='ViT-B/16', rebuild_cache=False)
    args = p.parse_args()
    args.seed = args.seeds[0]
    if len(set(args.seeds)) != len(args.seeds):
        p.error('duplicate seed')
    out = Path('output/adgo_decision') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out, flush=True)
    (out/'config.json').write_text(json.dumps(vars(args), indent=2))
    datasets = DATASETS if args.dataset == 'all' else [args.dataset]
    rows, detail, summary, paired = [], [], [], []
    for ds in (['synthetic'] if args.self_test else datasets):
        data = synthetic(args) if args.self_test else load_real(ds,args)
        for seed in args.seeds:
            rr, dd = run(*data, seed, ds)
            rows.extend(rr)
            detail.extend(dd)
            by_method = {}

            for key in METHODS:
                seq = [r for r in rr if r['method']==key]
                last = seq[-1]
                metrics = dict(final=last['acc'], avg=np.mean([r['acc'] for r in seq]),
                               **{k:last[k] for k in ('base','novel','novel_only')})
                summary.append(dict(dataset=ds,seed=seed,method=key,**metrics))
                by_method[key] = metrics

            for key in METHODS[1:]:
                delta={k:v-by_method['fixed'][k] for k,v in by_method[key].items()}
                paired.append(dict(dataset=ds,seed=seed,method=key,**delta))
        for key in METHODS[1:]:
            sub=[r for r in paired if r['dataset']==ds and r['method']==key]
            print(ds,key,'minus fixed',{k:round(float(np.mean([r[k] for r in sub])),4) for k in delta},flush=True)
        for name, table in [('sessions',rows),('validation',detail),('summary',summary),('paired',paired)]:
            csv_save(out/(name+'.csv'),table)


    print(shutil.make_archive(str(out.resolve()),'zip',out))


if __name__ == '__main__':
    main()

