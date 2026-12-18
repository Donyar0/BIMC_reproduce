"""Guard E3 base-to-incremental switches by deleting one support at a time. Fixed five-shot filter. No test-set threshold fitting."""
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

METHODS=('fixed','directional','group_only','half_group','stable4','stable5')

def variants(ref,alt,b,z,text,folds):
    yield 'fixed',ref
    yield 'directional',alt
    if b==ref.shape[1]:
        for k in METHODS[2:]:
            yield k,ref
        return
    r,a=ref[:,b:],alt[:,b:]
    mr,ma=r.max(1,keepdims=True),a.max(1,keepdims=True)
    mb=ref[:,:b].max(1,keepdims=True)
    def group(top):
        return np.concatenate((ref[:,:b],(r-mr)+top),axis=1)
    yield 'group_only',group(ma)
    yield 'half_group',group((mr+ma)/2)
    # Only guard a switch from a base prediction to an incremental prediction.
    # Require the full directional winner to beat the best base score after deletions.
    change=((mr<=mb)&(ma>mb)).ravel()
    idx=np.flatnonzero(change)
    winners=a[idx].argmax(1)
    votes=np.zeros(len(idx),int)
    for j in range(5):
        visual=np.stack(folds)[:,j,:][winners]
        score=.5*np.einsum('ij,ij->i',z[idx],visual+text[b+winners])
        votes+=score>mb[idx,0]
    for n in (4,5):
        top=ma.copy()
        reject=idx[votes<n]
        top[reject]=mr[reject]
        yield 'stable'+str(n),group(top)

def run(cache, ends, bs, seed, ds):
    tr, ty, te, y, text = validate_cache(cache, ends)
    order = class_orders(ty, ends[-1], seed)
    base = ends[0]

    bank={key:[] for key in METHODS[:2]}
    rows,detail=[],[]
    samples=[]
    folds=[]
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
                mu,U,gain=model[:3]
                loo=(x.sum(0)-x)/4
                folds.append(unit(mu+(((loo-mu)@U)*gain)@U.T))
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
        for key,scores in variants(ref,alt,base,z,text,folds):
            pred = scores.argmax(1)
            orig=ref.argmax(1)
            switch=(orig<base)&(pred>=base)
            hit = pred == labels
            if s and key.startswith('stable'):
                assert np.all(~switch | (alt.argmax(1)>=base))
                assert np.all(pred[switch]==base+ref[switch,base:].argmax(1))
                assert np.all((pred[labels<base]==labels[labels<base]) >=
                              (alt[labels<base].argmax(1)==labels[labels<base]))

            b = labels < base
            row = dict(dataset=ds, seed=seed, session=s, method=key,switches=int(switch.sum()),
                       fixed_errors=int((switch & hit).sum()),
                       lost_correct=int((switch & (orig==labels)).sum()),
                       acc=100*hit.mean(), base=100*hit[b].mean(),
                       novel=None, novel_only=None, base_to_novel=None,
                       novel_to_base=None, group_delta=None, rank_delta=None)
            if s:
                d = diagnose([ref, scores], labels, base)
                row.update(novel=d['novel_E4'], novel_only=d['novel_only_E4'],
                           group_delta=d['group_component'], rank_delta=d['rank_component'],
                           base_to_novel=100*(pred[b] >= base).mean(),
                           novel_to_base=100*(pred[~b] < base).mean())
            # Offline diagnostic only. Randomly accept the same NUMBER of
            # E3 forward switches, keeping every reverse switch unchanged.
            if key=='group_only':
                group_row=row
            row.update(random_expected_acc=None,selection_gain_pp=None)
            if key.startswith('stable'):
                frac=row['switches']/max(1,group_row['switches'])
                net=group_row['fixed_errors']-group_row['lost_correct']
                expected=group_row['acc']-100*(1-frac)*net/len(labels)
                row.update(random_expected_acc=expected,selection_gain_pp=row['acc']-expected)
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
    out = Path('output/adgo_stability') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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

