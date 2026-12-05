"""T1: decision probe, fixed attributes, static vs incremental readout adaptation.
Reuse C2 (100-shot base, 5-shot novel), train-only validation, no new solving.
Adaptation uses only current support and stored old banks, not query labels.
Oracle is offline diagnostic only; not a method or a bound beyond the grid.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from eval_splice_stage2_s1b import read_cache
from eval_splice_stage2_s1a import unit, make_mean, attr_bank, stats, write_csv

GRIDS={'raw':np.array([0,.25,.5,.75,1,1.25,1.5,1.75,2],np.float32),
       'normalized':np.array([0,.25,.5,.75,1],np.float32)}
METHODS=('A','B','C','D1','D2','Oracle_session','Oracle_static')


def stack_scores(M,F,b,grid,mode):
    # M = direct dot; F = full reconstructed cosine.
    # b uses reconstruction norm, so ||b D||=1.
    # Query normalization cancels in per-query ranking for PSD interpolation.
    scores=M[None]+grid[:,None,None]*(F-M)[None]
    if mode=='normalized':
        norm2=(b*b).sum(1)
        den=np.sqrt((1-grid[:,None])*norm2[None]+grid[:,None])
        scores=scores/np.maximum(den[:,None,:],1e-12)
    return scores


def choose(acc,grid,anchor,eligible=None):
    if eligible is None:eligible=np.ones(len(grid),bool)
    ids=np.flatnonzero(eligible)
    if not len(ids):raise ValueError('No eligible weight (static anchor should always be eligible)')
    best=acc[ids].max()
    ids=ids[np.isclose(acc[ids],best,atol=1e-10,rtol=0)]
    # Prefer frozen base weight on ties, then smaller lambda.
    return int(min(ids,key=lambda j:(abs(float(grid[j])-anchor),float(grid[j]))))


def self_test():
    D=np.array([[1.,0.],[.6,.8]],np.float32)
    a=np.array([[1.,2.],[2.,1.]],np.float32)
    b=np.array([[.2,1.],[1.,.2]],np.float32)
    a=a/np.linalg.norm(a@D,axis=1,keepdims=True)
    b=b/np.linalg.norm(b@D,axis=1,keepdims=True)
    M=a@b.T;F=(a@D)@(b@D).T
    for mode,grid in GRIDS.items():
        s=stack_scores(M,F,b,grid,mode)
        np.testing.assert_allclose(s[np.flatnonzero(grid==1)[0]],F,atol=1e-6)
        if mode=='normalized':
            np.testing.assert_allclose(s[0]/np.linalg.norm(a,axis=1,keepdims=True),unit(a)@unit(b).T,atol=1e-6)
        else:np.testing.assert_allclose(s[0],M,atol=1e-6)
        acc=np.ones(len(grid))
        assert grid[choose(acc,grid,1.)]==1
        mask=np.zeros(len(grid),bool);mask[0]=True
        assert choose(acc,grid,1.,mask)==0
    print('Score endpoints, PSD normalization, selection tie/guard: PASS')


def aggregate(rows,keys):
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    out=[]
    for key,rr in groups.items():
        a=dict(zip(keys,key));a['n_repeats']=len(rr)
        for k in rr[0]:
            if k in keys or k=='repeat':continue
            v=[z[k] for z in rr if z[k] is not None]
            if not v: a[k]=None;continue
            a[k]=stats(v)
            if len(v)>1 and k in ('accuracy','final','avg','delta_C','final_delta_C','avg_delta_C','old_loss_pp','old_rescue_pp'):
                a[k+'_std']=float(np.std(v,ddof=1))
        out.append(a)
    return out


def run(args):
    from eval_clip_failure import config,fingerprint
    from datasets.data_manager import DatasetManager
    from eval_attribute_foundation import normalize_coeff
    start=time.monotonic();csrc=Path(args.source_dir)
    cmeta=json.loads((csrc/'metadata.json').read_text())
    if not cmeta.get('complete') or not cmeta.get('reproduced_A_B'):raise ValueError('S2/S3 incomplete')
    bsrc=Path(cmeta['source_B'])
    bmeta=json.loads((bsrc/'metadata.json').read_text())
    if not bmeta.get('complete') or not bmeta.get('reproduced_A'):
        raise ValueError('S1-B is incomplete or unverified')
    src=Path(bmeta['source_dir'])
    meta=json.loads((src/'metadata.json').read_text())
    if not meta.get('complete'):raise ValueError('S1-A incomplete')
    opt=SimpleNamespace(**meta['args']);opt.device=args.device
    cfg=config('cifar100',opt);dm=DatasetManager(cfg);fp=fingerprint(dm,cfg)
    yall=np.asarray(dm.train_targets,dtype=np.int64);C=len(dm.class_names)
    if C!=100 or list(dm.class_names)!=meta['class_names'] or len(yall)!=50000:
        raise ValueError('Dataset/class order differs from S1-A')
    base_ids=np.asarray(dm.class_index_in_task[0],dtype=int)
    novel_ids=np.concatenate(dm.class_index_in_task[1:]).astype(int)
    if len(base_ids)!=60 or len(novel_ids)!=40 or not np.array_equal(np.sort(np.r_[base_ids,novel_ids]),np.arange(C)):
        raise ValueError('Unexpected FSCIL class groups')
    base=np.isin(np.arange(C),base_ids)
    with np.load(src/'split_indices.npz',allow_pickle=False) as z:
        refs,vals,pools,orders,shots,y=[z[k] for k in ('reference','validation','support_pool','support_orders','shots','val_y')]
    val=vals.ravel();n=len(y);R=len(orders)
    if not np.array_equal(yall[val],y) or R!=opt.repeats or not {5,100}.issubset(set(shots.tolist())):
        raise ValueError('Prior labels/shots/repeats mismatch')
    flat=np.r_[refs.ravel(),vals.ravel(),pools.ravel()]
    if not np.array_equal(np.sort(flat),np.arange(len(yall))):raise ValueError('Prior partition invalid')
    for c in range(C):
        if not all(np.all(yall[x[c]]==c) for x in [refs,vals,pools]):raise ValueError('Class split mismatch')
        if not np.all(np.sort(orders[:,c,:],axis=1)==np.sort(pools[c])[None,:]):
            raise ValueError('Prior support orders mismatch')
    with np.load(meta['feature_cache'],allow_pickle=False) as z:
        if not np.array_equal(z['train_y'],yall):raise ValueError('Feature labels mismatch')
        raw=unit(z['train'].astype(np.float32))
    root=Path(opt.attribute_cache)
    words=[s.strip() for s in (root/'vocab/laion.txt').read_text(encoding='utf-8').splitlines() if s.strip()][-opt.vocab_size:]
    key=hashlib.sha256(('ViT-B/16-fp32-v1\n'+'\n'.join(words)).encode()).hexdigest()[:16]
    with np.load(root/f'dictionary_{key}.npz',allow_pickle=False) as z:D,mt=z['D'],z['mu_t']
    mi=torch.load(root/'means/clip_ViT-B-16_image.pt',map_location='cpu',weights_only=True).float().reshape(-1).numpy()
    centered=unit(raw-mi)
    key=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+centered.tobytes()+
         json.dumps([fp,opt.penalty,opt.max_iter,opt.tol,opt.decomp_batch,'s1-full-v1']).encode()).hexdigest()[:24]
    if Path(meta['attribute_cache']).name!=key or Path(meta['feature_cache']).stem!=fp:
        raise ValueError('S1-A cache identity mismatch')
    print('Reading S1-A sparse cache without solving:',meta['attribute_cache'],flush=True)
    W=read_cache(Path(meta['attribute_cache']),len(yall),len(D),opt.decomp_batch,opt.tol)
    A,recon=normalize_coeff(W,D);del W

    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    if [len(t) for t in tasks]!=[60]+[5]*8 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected class order')
    ends=np.cumsum([len(t) for t in tasks]);ns=len(ends)
    task_of=np.repeat(np.arange(ns),[len(t) for t in tasks]);birth=task_of[y]
    with np.load(csrc/'paired_queries.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['val_index'],val)
        np.testing.assert_array_equal(z['conditions'],['C0','C1','C2','C3'])
        np.testing.assert_array_equal(z['methods'],['E0','E1','E2','E3'])
        prior=z['pred'][2].copy()
    if prior.shape!=(4,R,ns,n):raise ValueError('Prior prediction shape')
    if not np.array_equal(np.sort(np.concatenate([refs.ravel(),vals.ravel(),pools.ravel()])),np.arange(len(yall))):
        raise ValueError('Invalid partition')
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    # No score computation against future banks during adaptation.
    # Read-only feature store is offline infrastructure; each call receives visible ids only.
    def banks(ids):
        q=make_mean(A,ids);return attr_bank(q,D)
    def query_components(ids,b,p):
        # GPU dense multiply for large held-out folds; sparse CPU is fine for small support sets.
        M=(A[ids]@b.T).astype(np.float32)
        F=(recon[ids]@p.T).astype(np.float32)
        return M,F
    def grid_predictions(M,F,b,mode):
        return stack_scores(M,F,b,GRIDS[mode],mode).argmax(2)
    def support_cv(ids,old_b,old_p,fold_count,offset):
        # Each fold excludes one disjoint block per CURRENT class.
        # For novel 5-shot, one image per class held out, other four in bank.
        # For base100, five folds of 20 each; full bank rebuilt after selection.
        K=ids.shape[1]
        if K%fold_count:raise ValueError('Unequal fold size')
        results={m:np.zeros(len(g),np.int64) for m,g in GRIDS.items()}
        for test_cols in np.array_split(np.arange(K),fold_count):
            train_cols=np.setdiff1d(np.arange(K),test_cols)
            qids=ids[:,test_cols].ravel()
            yq=np.repeat(np.arange(offset,offset+len(ids)),len(test_cols))
            np.testing.assert_array_equal(yall[qids],yq)
            b,p=banks(ids[:,train_cols])
            if offset:b,p=np.concatenate([old_b,b]),np.concatenate([old_p,p])
            M,F=query_components(qids,b,p)
            for mode in GRIDS:results[mode]+=(grid_predictions(M,F,b,mode)==yq[None]).sum(1)
        return {m:v/ids.size for m,v in results.items()}
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    info=dict(source_C=str(csrc),source_A=str(src),complete=False,repeats=R,grids={k:v.tolist() for k,v in GRIDS.items()},
              base_shot=100,novel_shot=5,task_classes=[t.tolist() for t in tasks],
              note='Train-only C2 diagnostic, not official FSCIL. C base 5-fold CV; D1 current leave-one-per-class CV; D2 additionally forbids loss of any old prototype correctly classified by C under current candidate set. Old prototypes are optimistic proxies, not old-query validation. Raw grid above 1 is score extrapolation, not necessarily a metric. Normalized grid is PSD convex interpolation; query norm cancels in ranking. Oracle uses held-out validation labels offline only.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];cohorts=[];selections=[];trials=[];gridrows=[]
    allpred=np.full((len(GRIDS),len(METHODS),R,ns,n),-1,np.int16)
    for r in range(R):
        base_support=orders[r,:60,:100]
        cv0=support_cv(base_support,None,None,5,0)
        static={m:choose(cv0[m],g,1.) for m,g in GRIDS.items()}
        b,p=banks(base_support);raw_bank=unit(make_mean(raw,base_support))
        # Save grid validation predictions only for retrospective oracle, never for adaptation.
        val_grid={m:[] for m in GRIDS}
        for t,end in enumerate(ends):
            off=0 if t==0 else ends[t-1]
            if t:
                cur=orders[r,off:end,:5]
                cv=support_cv(cur,b,p,5,off)
                nb,np_=banks(cur)
                b,p=np.concatenate([b,nb]),np.concatenate([p,np_])
                raw_bank=np.concatenate([raw_bank,unit(make_mean(raw,cur))])
            else:cv=cv0
            choice={}
            # Weight selection before any validation scoring in this session.
            for mode,grid in GRIDS.items():
                c=static[mode];anchor=float(grid[c])
                d1=choose(cv[mode],grid,anchor)
                if t:
                    proxy=grid_predictions(b[:off]@b.T,p[:off]@p.T,b,mode)
                    old_ok=proxy==np.arange(off)[None]
                    eligible=np.all(~old_ok[c][None]|old_ok,axis=1)
                    d2=choose(cv[mode],grid,anchor,eligible)
                    proxy_acc=old_ok.mean(1)
                else:
                    d1=d2=c;eligible=np.ones(len(grid),bool);proxy_acc=np.full(len(grid),np.nan)
                choice[mode]=(c,d1,d2)
                for j,v in enumerate(grid):
                    selections.append(dict(mode=mode,repeat=r,session=t,weight=float(v),
                        support_cv_accuracy=100*float(cv[mode][j]),
                        old_proxy_accuracy=100*float(proxy_acc[j]) if t else None,
                        guard_eligible=int(eligible[j]),chosen_C=int(j==c),chosen_D1=int(j==d1),chosen_D2=int(j==d2)))
            idx=np.flatnonzero(birth<=t);yy=y[idx];qids=val[idx]
            # Actual validation starts here, cannot influence current/future choice.
            M,F=query_components(qids,b,p)
            e0=(raw[qids]@raw_bank.T).argmax(1)
            # Check previous C2 endpoints. Sparse-vs-dense fp32 may introduce tiny
            # near-tie differences: verify mismatches by score gap, report them.
            for mi,score,pred in [(0,raw[qids]@raw_bank.T,e0),(2,F,F.argmax(1)),(3,M,M.argmax(1))]:
                old=prior[mi,r,t,idx];bad=pred!=old
                if bad.any():
                    gap=score[np.arange(len(idx)),pred]-score[np.arange(len(idx)),old]
                    if (gap[bad]>2e-6).any():raise ValueError('Prior C2 prediction mismatch beyond fp32 near tie')
                    info['near_tie_differences']=info.get('near_tie_differences',0)+int(bad.sum())
            for k,(mode,grid) in enumerate(GRIDS.items()):
                c,d1,d2=choice[mode]
                ps=grid_predictions(M,F,b,mode);val_grid[mode].append((idx,ps))
                acc=(ps==yy[None]).mean(1)
                o=choose(acc,grid,float(grid[c]));one=int(np.flatnonzero(grid==1)[0])
                for j,v in enumerate(grid):
                    gridrows.append(dict(mode=mode,repeat=r,session=t,weight=float(v),accuracy=100*float(acc[j])))
                for mi,pr in enumerate([e0,ps[one],ps[c],ps[d1],ps[d2],ps[o]]):allpred[k,mi,r,t,idx]=pr
        # Hindsight single static lambda chosen on avg validation across sessions.
        # This is a separate offline control, never a deployable model.
        for k,(mode,grid) in enumerate(GRIDS.items()):
            acc=np.stack([(ps==y[idx][None]).mean(1) for idx,ps in val_grid[mode]])
            j=choose(acc.mean(0),grid,float(grid[static[mode]]))
            for t,(idx,ps) in enumerate(val_grid[mode]):allpred[k,6,r,t,idx]=ps[j]
            for mi,m in enumerate(METHODS):
                overall=[]
                for t,end in enumerate(ends):
                    idx=np.flatnonzero(birth<=t);yy=y[idx];pr=allpred[k,mi,r,t,idx];ok=pr==yy
                    c_ok=allpred[k,2,r,t,idx]==yy
                    masks={'all':np.ones(len(idx),bool),'base':birth[idx]==0,'novel':birth[idx]>0,
                           'current':birth[idx]==t,'previous':birth[idx]<t}
                    overall.append(100*stats(ok))
                    for group,mask in masks.items():
                        if not mask.any():continue
                        old_loss=old_rescue=None
                        if group=='previous' and t:
                            prev=allpred[k,mi,r,t-1,idx[mask]]==yy[mask]
                            old_loss=100*stats(prev&~ok[mask]);old_rescue=100*stats(~prev&ok[mask])
                        rows.append(dict(mode=mode,method=m,repeat=r,session=t,group=group,n=int(mask.sum()),
                            accuracy=100*stats(ok[mask]),delta_C=100*stats((ok.astype(float)-c_ok)[mask]),
                            old_loss_pp=old_loss,old_rescue_pp=old_rescue,
                            novel_to_base_pct=100*stats((~ok&(pr<60))[mask]) if group=='novel' else None,
                            base_to_novel_pct=100*stats((~ok&(pr>=60))[mask]) if group=='base' else None))
                    for cohort in range(t+1):
                        mask=birth[idx]==cohort
                        cohorts.append(dict(mode=mode,method=m,repeat=r,session=t,cohort=cohort,accuracy=100*stats(ok[mask])))
                trials.append(dict(mode=mode,method=m,repeat=r,final=overall[-1],avg=stats(overall),
                    oracle_static_weight=float(grid[j]) if m=='Oracle_static' else None))
            # Paired improvements by repetition (not independent validation data).
            rr=trials[-len(METHODS):];control=rr[2]
            for row in rr:
                row.update(final_delta_C=row['final']-control['final'],avg_delta_C=row['avg']-control['avg'])
        print(f'Repeat {r+1}/{R}: CV-only selection, validation scored, C2 endpoints checked',flush=True)
    for name,data,keys in [('session',rows,['mode','method','session','group']),
        ('taskwise',cohorts,['mode','method','session','cohort']),
        ('selection',selections,['mode','session','weight']),
        ('grid_validation',gridrows,['mode','session','weight']),
        ('final_avg',trials,['mode','method'])]:
        write_csv(out/f'{name}_trials.csv',data);write_csv(out/f'{name}_summary.csv',aggregate(data,keys))
    np.savez_compressed(out/'paired_predictions.npz',modes=list(GRIDS),methods=METHODS,y=y,val_index=val,
                        task_of=task_of,pred=allpred)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='output/splice_stage3_t1/cifar100')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif not a.source_dir:p.error('--source-dir must be completed S2/S3 output')
    else:run(a)
