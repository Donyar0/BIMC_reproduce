"""Regularized discriminant re-ranking under a frozen base/incremental decision."""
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

METHODS=('fixed','directional','group_only','base_lda','online_lda','shuffle','online_shrunk','fixed_gate_lda')

def metric(W,seed=None):
    # Fixed 50% isotropic regularization. Normalize precision to mean eigenvalue 1.
    eig,U=np.linalg.eigh(W)
    eig=eig.clip(min=0)
    if eig.mean()<1e-14:
        return np.eye(len(eig))
    p=1/(eig+eig.mean())
    if seed is not None:
        p=np.random.default_rng([seed,1287]).permutation(p)
    return (U*(p/p.mean()))@U.T

def lda(z,v,t,P):
    w=v@P
    return .5*(z@w.T-.5*(w*v).sum(1)+t)

def variants(ref,alt,b,z,V,A,st,P0,W,seed):
    yield 'fixed',ref
    yield 'directional',alt
    if b==ref.shape[1]:
        for k in METHODS[2:]:
            yield k,ref
        return
    top=alt[:,b:].max(1,keepdims=True)
    def rerank(r):
        return np.concatenate((ref[:,:b],(r-r.max(1,keepdims=True))+top),axis=1)
    yield 'group_only',rerank(ref[:,b:])
    P=metric(W)
    for k,v,p in [('base_lda',V,P0),('online_lda',V,P),
                  ('shuffle',V,metric(W,seed)),('online_shrunk',A,P)]:
        yield k,rerank(lda(z,v[b:],st[:,b:],p))

    top=ref[:,b:].max(1,keepdims=True)
    yield 'fixed_gate_lda',rerank(lda(z,V[b:],st[:,b:],P))

def run(cache, ends, bs, seed, ds):
    tr, ty, te, y, text = validate_cache(cache, ends)
    order = class_orders(ty, ends[-1], seed)
    base = ends[0]

    bank={key:[] for key in METHODS[:2]}
    rows,detail=[],[]
    samples=[]
    W=np.zeros((tr.shape[1],tr.shape[1]))
    old=0
    for s,count in enumerate(ends):
        for c in range(old,count):
            n=5 if s else bs
            ix=order[c] if n==-1 else order[c][:n]
            if not len(ix) or (n!=-1 and len(ix)!=n):
                raise ValueError('insufficient supports')
            x=tr[ix].astype(float)
            if len(x)<2: raise ValueError('need at least two samples')
            residual=x-x.mean(0)
            W+=residual.T@residual/(len(x)-1)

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
            P0=metric(W/base)
            model=fit(samples,seed)
            samples.clear()
        mask=y<count
        z,labels=te[mask],y[mask]
        st=z@text[:count].T

        V,A=(np.stack(bank[k]) for k in ('fixed','directional'))
        ref=.5*(z@V.T+st)
        alt=.5*(z@A.T+st)
        for key,scores in variants(ref,alt,base,z,V,A,st,P0,W/count,seed):
            if s and key!='fixed':
                gate=ref if key=="fixed_gate_lda" else alt
                np.testing.assert_array_equal(scores.argmax(1)>=base,gate.argmax(1)>=base)
                np.testing.assert_array_equal(scores[:,:base],ref[:,:base])
            pred = scores.argmax(1)
            hit = pred == labels
            b = labels < base
            row = dict(dataset=ds, seed=seed, session=s, method=key,
                       acc=100*hit.mean(), base=100*hit[b].mean(),
                       novel=None, novel_only=None, base_to_novel=None,
                       novel_to_base=None, group_delta=None, rank_delta=None)
            if s:
                d = diagnose([ref, scores], labels, base)
                row.update(novel=d['novel_E4'], novel_only=d['novel_only_E4'],
                           group_delta=d['group_component'], rank_delta=d['rank_component'],
                           base_to_novel=100*(pred[b] >= base).mean(),
                           novel_to_base=100*(pred[~b] < base).mean())
            if key=='group_only':
                baseline=hit.copy()
            row['repaired_vs_group']=None
            row['broken_vs_group']=None
            if key in METHODS[2:-1]:
                row['repaired_vs_group']=int((hit & ~baseline).sum())
                row['broken_vs_group']=int((~hit & baseline).sum())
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
    out = Path('output/adgo_lda') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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

