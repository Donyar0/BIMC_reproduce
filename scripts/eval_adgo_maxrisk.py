"""Simulated base-score maxima, no query calibration. Proxy budget only."""
import shutil
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_adgo_m1 import (DATASETS, class_orders, csv_save, load_real,
                          synthetic, unit, validate_cache)
from eval_adgo_pair import diagnose





from eval_adgo_directional import fit, centers

METHODS=('fixed','directional','group_only','half_group','first_cut','dynamic_cut')

def stats(samples,U):
    # Retain means and shared within-class spectrum, no base images.
    means=np.stack([x.mean(0) for x in samples])
    W=np.zeros((U.shape[0],U.shape[0]))
    for x,p in zip(samples,means):
        W+=(x-p).T@(x-p)/((len(x)-1)*len(samples))
    return means,np.sqrt(np.maximum((U*(W@U)).sum(0),0))

def simulate(means,std,U):
    rng=np.random.default_rng(492)
    y=np.repeat(np.arange(len(means)),128)
    return unit(means[y]+(rng.normal(size=(len(y),len(std)))*std)@U.T),y

def calibrate(z,y,V,A,T,b):
    base=z@(.5*(V[:b]+T[:b])).T
    old=base.max(1)
    raw=(z@(.5*(V[b:]+T[b:])).T).max(1)
    new=(z@(.5*(A[b:]+T[b:])).T).max(1)
    # Only count correct baseline predictions that would be lost.
    mask=(base.argmax(1)==y)&(raw<=old)&(new>old)
    diff=new[mask]-old[mask]
    # At most floor(n/2) strict exceedances remain in the simulation.
    k=len(diff)//2
    return (float(np.sort(diff)[::-1][k]) if len(diff) else 0.),len(diff)

def variants(ref,alt,b,first,cut):
    yield 'fixed',ref
    yield 'directional',alt
    if b==ref.shape[1]:
        for k in METHODS[2:]:
            yield k,ref
        return
    r,a=ref[:,b:],alt[:,b:]
    mr,ma=r.max(1,keepdims=True),a.max(1,keepdims=True)
    mb=ref[:,:b].max(1,keepdims=True)
    def guard(t):
        return np.where((mr<=mb)&(ma>mb)&(ma-mb<=t),mr,ma)
    for k,top in [('group_only',ma),('half_group',(ma+mr)/2),
                  ('first_cut',guard(first)),('dynamic_cut',guard(cut))]:
        yield k,np.concatenate((ref[:,:b],(r-mr)+top),axis=1)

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
                detail.append(dict(dataset=ds,seed=seed,session=s,label=c,
                    indices=json.dumps(np.asarray(ix).tolist()),scalar=model[-1],
                    mean_gain=model[2].mean(),std_gain=model[2].std(),
                    cosine=float(res['fixed']@res['directional'])))
            for key in bank:
                bank[key].append(res[key] if s else unit(x.mean(0)))
        if not s:
            model=fit(samples,seed)
            means,std=stats(samples,model[1])
            samples.clear()
            first=cut=0.
            nproxy=0
        mask=y<count
        z,labels=te[mask],y[mask]
        st=z@text[:count].T

        V,A=(np.stack(bank[k]) for k in ('fixed','directional'))
        ref=.5*(z@V.T+st)
        alt=.5*(z@A.T+st)
        if s:
            sim,sy=simulate(means,std,model[1])
            cut,nproxy=calibrate(sim,sy,V,A,text[:count],base)
            del sim,sy
            if s==1:
                first=cut
        for key,scores in variants(ref,alt,base,first,cut):
            pred = scores.argmax(1)
            hit = pred == labels
            b = labels < base
            row = dict(dataset=ds, seed=seed, session=s, method=key,first_threshold=first,threshold=cut,proxy_losses=nproxy,
                       lost=int(((ref.argmax(1)==labels)&b&~hit).sum()),
                       rescued=int(((ref.argmax(1)!=labels)&(~b)&hit).sum()),
                       acc=100*hit.mean(), base=100*hit[b].mean(),
                       novel=None, novel_only=None, base_to_novel=None,
                       novel_to_base=None, group_delta=None, rank_delta=None)
            if s:
                d = diagnose([ref, scores], labels, base)
                row.update(novel=d['novel_E4'], novel_only=d['novel_only_E4'],
                           group_delta=d['group_component'], rank_delta=d['rank_component'],
                           base_to_novel=100*(pred[b] >= base).mean(),
                           novel_to_base=100*(pred[~b] < base).mean())
            row['switches']=int(((ref.argmax(1)<base)&(pred>=base)).sum())
            row['vs_random_pp']=None
            if key=='group_only':
                candidates=row['switches']
                lost=row['lost']
                rescued=row['rescued']
            if key.endswith('_cut'):
                row['vs_random_pp']=100*((row['rescued']-row['lost'])-
                    (rescued-lost)*row['switches']/max(1,candidates))/len(labels)
                assert row['lost']<=lost and row['rescued']<=rescued
                if s==1 and key=='first_cut':
                    early=pred
                if s==1 and key=='dynamic_cut':
                    np.testing.assert_array_equal(early,pred)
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
    out = Path('output/adgo_maxrisk') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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
        for name, table in [('sessions',rows),('weights',detail),('summary',summary),('paired',paired)]:
            csv_save(out/(name+'.csv'),table)


    print(shutil.make_archive(str(out.resolve()),'zip',out))


if __name__ == '__main__':
    main()

