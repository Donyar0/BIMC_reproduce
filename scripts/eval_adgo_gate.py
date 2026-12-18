"""Separate base-vs-incremental decisions and within-incremental ranking. No test fitting."""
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
METHODS=('fixed','directional','constant','group_only','rank_only','half')

def variants(ref,alt,b,bias):
    yield 'fixed',ref
    yield 'directional',alt
    if b==ref.shape[1]:
        for k in METHODS[2:]:
            yield k,ref
        return
    r,a=ref[:,b:],alt[:,b:]
    mr,ma=r.max(1,keepdims=True),a.max(1,keepdims=True)
    for k,new in [('constant',r+bias),('group_only',(r-mr)+ma),
                  ('rank_only',(a-ma)+mr),('half',(a-ma)+(mr+ma)/2)]:
        yield k,np.concatenate((ref[:,:b],new),axis=1)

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
            samples.clear()
        mask=y<count
        z,labels=te[mask],y[mask]
        st=z@text[:count].T

        V,A=(np.stack(bank[k]) for k in ('fixed','directional'))
        ref=.5*(z@V.T+st)
        alt=.5*(z@A.T+st)
        # Expected average shift for a query at the base training centroid.
        bias=float(.5*(A[base:]-V[base:]).mean(0)@model[0]) if s else 0.
        for key,scores in variants(ref,alt,base,bias):
            if s and key in ('rank_only','group_only'):
                gate=ref if key=='rank_only' else alt
                rank=alt if key=='rank_only' else ref
                np.testing.assert_array_equal(scores.argmax(1)>=base,gate.argmax(1)>=base)
                np.testing.assert_array_equal(scores[:,base:].argmax(1),rank[:,base:].argmax(1))
            pred = scores.argmax(1)
            hit = pred == labels
            b = labels < base
            row = dict(dataset=ds, seed=seed, session=s, method=key,constant_bias=bias,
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
    out = Path('output/adgo_gate') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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

