"""Paired session replay. Old scores always use original BiMC.
Only current classes change. Previous increments revert to original BiMC
before the next comparison. Matched recall is a diagnostic ROC slice
using test labels, never a deployable threshold or benchmark accuracy.
"""
from test_class_weights import prototypes, encode, unit, write
import argparse
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np


def replay(v, text, q, y, beta, b, step, shot, rep):
    rows = []
    weights = dict(visual=0., text=1., fused=beta, less_text=beta-.05, more_text=beta+.05)
    scores = {m:q @ unit((1-t)*v+t*text).T for m,t in weights.items()}
    for session,lo in enumerate(range(b,len(v),step),1):
        hi = min(lo+step,len(v))
        old = scores['fused'][:,:lo]
        eligible = (y<lo)&(old.argmax(1)==y)
        current = (y>=lo)&(y<hi)
        assert eligible.any() and current.any()
        old_max = old.max(1)
        loss, hit, bounds, gaps = {}, {}, {}, {}
        for m,s in scores.items():
            new = s[:,lo:hi]
            right = current & (lo+new.argmax(1)==y)
            # Strict comparison: lower (old) class id wins ties.
            gap = new.max(1).astype(float)-old_max
            gaps[m] = gap
            loss[m] = eligible & (gap>0)
            hit[m] = right & (gap>0)
            bounds[m] = np.sort(gap[right])[::-1]
            if not np.array_equal(loss[m],eligible & (np.column_stack((old,new)).argmax(1)!=y)):
                raise ValueError('Slice mismatch')
        for m in ('visual','text','less_text','more_text'):
            f = 'fused'
            # Highest common target no higher than baseline fused new hits.
            k = min(int(hit[f].sum()),len(bounds[m]))
            def match(a):
                if not k:
                    return None,None
                cutoff = bounds[a][k-1]
                return int((bounds[a]>=cutoff).sum()),int((eligible & (gaps[a]>=cutoff)).sum())
            fh,fl = match(f)
            mh,ml = match(m)
            rows.append(dict(shot=shot,repeat=rep,session=session,control=m,
                old_n=int((y<lo).sum()),eligible=int(eligible.sum()),new_n=int(current.sum()),
                fused_new=int(hit[f].sum()),control_new=int(hit[m].sum()),
                fused_lost=int(loss[f].sum()),control_lost=int(loss[m].sum()),
                extra=int((loss[f]&~loss[m]).sum()),prevented=int((loss[m]&~loss[f]).sum()),
                matched_fused_hits=fh,matched_control_hits=mh,
                matched_fused_lost=fl,matched_control_lost=ml,
                exact_match=int(k>0 and fh==mh)))
    return rows


def run(out, step, reps, pools,b,names,text,q,y,beta,lam,tau,seed):
    rows=[]
    for r in range(-1,reps):
        rng=np.random.default_rng(seed+r+1)
        data=pools if r<0 else pools[:b]+[x[rng.choice(len(x),5,replace=False)] for x in pools[b:]]
        v=prototypes(data,b,lam,tau)
        rows.extend(replay(v,text,q,y,beta,b,step,'full' if r<0 else '5',r))
    write(out/'sessions.csv',rows)
    summary=[]
    for shot in ('full','5'):
        for m in ('visual','text','less_text','more_text'):
            a=[x for x in rows if x['shot']==shot and x['control']==m]
            matched=[x for x in a if x['exact_match']]
            def diff(key,other,den,rs):
                if not rs:
                    return None
                return 100*sum(x[key]-x[other] for x in rs)/sum(x[den] for x in rs)
            summary.append(dict(shot=shot,control=m,session_draws=len(a),
                new_gain_pp=diff('fused_new','control_new','new_n',a),
                extra_old_loss_pp=diff('extra','prevented','eligible',a),
                both_gain_and_harm=sum(x['fused_new']>x['control_new'] and
                                       x['extra']>x['prevented'] for x in a),
                exact_matches=len(matched),
                matched_extra_loss_pp=diff('matched_fused_lost','matched_control_lost','eligible',matched)))
            print(summary[-1],flush=True)
    write(out/'summary.csv',summary)


if __name__=='__main__':
    from main import setup_cfg
    datasets=['cub200','cifar100','miniimagenet']
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=datasets+['all'],default='all')
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    ap.add_argument('--reps',type=int,default=10)
    args=ap.parse_args()
    if args.reps<1:
        ap.error('positive reps required')
    root=Path('output')/datetime.now().strftime('old_new_%Y%m%d_%H%M%S_%f')
    for ds in datasets if args.dataset=='all' else [args.dataset]:
        out=root/ds
        out.mkdir(parents=True)
        cfg=setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg)
        run(out,cfg.DATASET.NUM_INC_CLS,args.reps,*encode(ds,args,out))
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in root.glob('*/*'):
            z.write(p,p.relative_to(root))
        for name in [Path(__file__).name,'probe_aggregation.py','reference_aggregation.py','test_class_weights.py']:
            z.write(Path(__file__).with_name(name),name)
    print('Results:',str(root)+'.zip')
