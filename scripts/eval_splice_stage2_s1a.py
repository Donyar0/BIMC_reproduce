"""Stage 2 S1-A: balanced K-shot attribute estimation and margin diagnostics.
CIFAR100 train-only, fixed 100-way candidates, frozen CLIP. No fusion,
incremental imbalance, model fitting, or official test scoring.
One decomposition per training image; same nested supports across E0--E3.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import scipy.sparse as sp
import torch


def split_plan(y, C, seed, repeats, shots, nr, nv):
    refs, vals, pools = [], [], []
    for c in range(C):
        ids = np.flatnonzero(y == c)
        if len(ids) < nr + nv + max(shots):
            raise ValueError(f'Insufficient class {c} data')
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2101, c]))
        ids = rng.permutation(ids)
        refs.append(ids[:nr]); vals.append(ids[nr:nr+nv]); pools.append(ids[nr+nv:])
    if len(set(map(len,pools)))!=1:
        raise ValueError('Expected balanced CIFAR100 pool')
    refs, vals, pools = map(np.stack,(refs,vals,pools))
    orders = np.stack([np.stack([
        np.random.default_rng(np.random.SeedSequence([seed,2102,r,c])).permutation(pools[c])
        for c in range(C)]) for r in range(repeats)])
    flat=np.concatenate([refs.ravel(),vals.ravel(),pools.ravel()])
    if len(flat)!=len(y) or len(np.unique(flat))!=len(y):
        raise AssertionError('Split not disjoint and exhaustive')
    return refs,vals,pools,orders


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(n).all() or (n<=1e-12).any():
        raise ValueError('Zero or nonfinite vector')
    return x/n


def make_mean(x,ids):
    C,K=ids.shape
    if sp.issparse(x):
        rows=np.repeat(np.arange(C),K)
        w=sp.csr_matrix((np.full(C*K,1./K,np.float32),(rows,ids.ravel())),
                        shape=(C,x.shape[0]),dtype=np.float32)
        return (w@x).toarray().astype(np.float32,copy=False)
    return x[ids].mean(axis=1,dtype=np.float32)


def attr_bank(q,D):
    r=q@D
    n=np.linalg.norm(r,axis=1,keepdims=True)
    if not np.isfinite(n).all() or (n<=1e-12).any():
        raise ValueError('Invalid category attribute prototype')
    return q/n,r/n


def classify(s,y):
    i=np.arange(len(y))
    pred=s.argmax(1)
    wrong=s.copy();wrong[i,y]=-np.inf
    rival=wrong.argmax(1)
    m=s[i,y]-s[i,rival]
    ties=(s==s.max(1,keepdims=True)).sum(1)>1
    return pred,rival,m,ties


def pair_margin(s,y,r):
    i=np.arange(len(y))
    return s[i,y]-s[i,r]


def stats(a):
    return float(np.mean(a))


def run(args):
    from eval_clip_failure import config,fingerprint,PROMPT
    from datasets.data_manager import DatasetManager
    from eval_attribute_foundation import dictionary,decompose,normalize_coeff
    start=time.monotonic()
    cfg=config('cifar100',args);dm=DatasetManager(cfg);fp=fingerprint(dm,cfg)
    labels=np.asarray(dm.train_targets,dtype=np.int64);C=len(dm.class_names)
    if C!=100 or len(labels)!=50000 or not np.array_equal(np.bincount(labels),np.full(100,500)):
        raise ValueError('Expected standard full CIFAR100 train labels')
    path=Path(args.cache_dir)/'cifar100'/(fp+'.npz')
    if not path.exists():
        raise FileNotFoundError(f'Existing CLIP feature cache required: {path}')
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z['train_y'],labels):
            raise ValueError('CLIP feature cache labels mismatch')
        raw=unit(z['train'].astype(np.float32))
    root=Path(args.attribute_cache)
    for rel in ['vocab/laion.txt','means/clip_ViT-B-16_image.pt']:
        if not (root/rel).exists():
            raise FileNotFoundError(f'Missing previous resource: {root/rel}')
    D,mi,mt,words=dictionary(cfg,args,root)
    if D.shape!=(args.vocab_size,raw.shape[1]):
        raise ValueError('Dictionary dimensions mismatch')
    np.testing.assert_allclose(np.linalg.norm(D,axis=1),1,atol=2e-5)
    centered=unit(raw-mi)
    refs,vals,pools,orders=split_plan(labels,C,args.seed,args.repeats,args.shots,args.reference_per_class,args.val_per_class)
    val_idx=vals.ravel();y=labels[val_idx];nv=len(y)
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    np.savez_compressed(out/'split_indices.npz',reference=refs,validation=vals,support_pool=pools,
                        support_orders=orders,shots=args.shots,val_y=y)
    cache_key=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+centered.tobytes()+
                json.dumps([fp,args.penalty,args.max_iter,args.tol,args.decomp_batch,'s1-full-v1']).encode()).hexdigest()[:24]
    folder=Path(args.stage2_cache)/cache_key
    meta=dict(args=vars(args),feature_cache=str(path),attribute_cache=str(folder),
              class_names=list(dm.class_names),prompt=PROMPT,complete=False,
              note='All classes balanced K-shot; reference, support pool, validation disjoint. Reference is finite, offline only. No official test features scored or read. Stage-one data were used to select lambda; this is exploratory, not independent confirmation. E2/E3 share reconstruction-norm normalized coefficients.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('S1-A:',out,'feature cache:',path,flush=True)
    print('Reference/validation/pool per class:',refs.shape[1],vals.shape[1],pools.shape[1],flush=True)
    print('Full training attribute decomposition (one time; resumable):',folder,flush=True)
    W,g,it=decompose(centered,D,args,folder,'train')
    W.eliminate_zeros()
    zero=np.flatnonzero(np.diff(W.indptr)==0)
    decomp_info=dict(n=len(g),n_zero=int(len(zero)),zero_indices=zero.tolist(),
                      gap_max=float(g.max()),gap_p95=float(np.quantile(g,.95)),
                      fraction_above_tol=float((g>args.tol).mean()),max_iter_used=int(max(it)))
    (out/'decomposition.json').write_text(json.dumps(decomp_info,indent=2))
    print(decomp_info,flush=True)
    if not np.isfinite(g).all() or (g>args.tol).any() or len(zero):
        raise ValueError('Decomposition did not meet S1 quality gate; preserve caches and inspect decomposition.json before continuing')
    A,R=normalize_coeff(W,D)
    del W
    print('Preparing shared validation matrices',flush=True)
    dev=torch.device(args.device)
    # Explicit FP32, no TF32 approximation for tiny margin differences.
    if dev.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    T0=torch.as_tensor(raw[val_idx],device=dev)
    T1=torch.as_tensor(centered[val_idx],device=dev)
    T2=torch.as_tensor(R[val_idx],device=dev)
    TA=torch.as_tensor(A[val_idx].toarray(),device=dev)
    def dot(x,p):
        with torch.inference_mode():
            return (x@torch.as_tensor(p,dtype=torch.float32,device=dev).T).cpu().numpy()
    def scores(p0,p1,b,p2):
        return {'E0':dot(T0,p0),'E1':dot(T1,p1),'E2':dot(T2,p2),'E3':dot(TA,b)}
    qref=make_mean(A,refs);bref,p2ref=attr_bank(qref,D)
    p0ref=unit(make_mean(raw,refs));p1ref=unit(make_mean(centered,refs))
    qpool=make_mean(A,pools)
    # Conditional finite-population variance of unnormalized sample means.
    pool_var=np.empty_like(qpool)
    for c in range(C):
        x=A[pools[c]]
        pool_var[c]=np.maximum(np.asarray(x.power(2).mean(axis=0)).ravel()-qpool[c]**2,0)*len(pools[c])/(len(pools[c])-1)
    ref_scores=scores(p0ref,p1ref,bref,p2ref)
    ref_data={m:classify(s,y) for m,s in ref_scores.items()}
    ref_rival=ref_data['E2'][1]
    ref_full=pair_margin(ref_scores['E2'],y,ref_rival)
    ref_match=pair_margin(ref_scores['E3'],y,ref_rival)
    ref_inter=ref_full-ref_match
    ref_ok=ref_data['E2'][0]==y
    # Independent score identity on a small block; never form 10000x10000 G.
    av=A[val_idx[:32]].toarray()
    h=(av@D)@D.T-av
    np.testing.assert_allclose(h@bref.T,ref_scores['E2'][:32]-ref_scores['E3'][:32],atol=3e-5,rtol=2e-4)
    np.savez_compressed(out/'reference.npz',y=y,val_index=val_idx,
        q_ref=qref,b_ref=bref,q_pool=qpool,pool_variance=pool_var,
        **{f'{m}_scores':s for m,s in ref_scores.items()},
        **{f'{m}_pred':v[0] for m,v in ref_data.items()},
        **{f'{m}_rival':v[1] for m,v in ref_data.items()})
    ref_rows=[]
    for m,(pred,riv,mar,ties) in ref_data.items():
        ref_rows.append(dict(method=m,accuracy=100*stats(pred==y),mean_margin=stats(mar),tie_pct=100*stats(ties)))
    write_csv(out/'reference_summary.csv',ref_rows)
    rows=[];per=[];classrows=[];covrows=[];attrrows=[]
    ns=len(args.shots);nr=args.repeats
    # Save paired per-query data across trials, not all 100-way score matrices.
    preds={m:np.empty((ns,nr,nv),dtype=np.int16) for m in ref_data}
    dyn={m:np.empty((ns,nr,nv),dtype=np.float32) for m in ref_data}
    dmarg=np.empty((ns,nr,nv),dtype=np.float32);diarg=np.empty_like(dmarg)
    fixed=np.empty_like(dmarg);rivals=np.empty((ns,nr,nv),dtype=np.int16)
    for kidx,K in enumerate(args.shots):
        sq=np.zeros_like(qref,dtype=np.float64);sq2=np.zeros_like(sq)
        active=np.zeros_like(qref,dtype=np.int32)
        err2=np.zeros_like(sq)
        for rep in range(nr):
            ids=orders[rep,:,:K]
            q=make_mean(A,ids);b,p2=attr_bank(q,D)
            p0=unit(make_mean(raw,ids));p1=unit(make_mean(centered,ids))
            sq+=q;sq2+=q.astype(np.float64)**2;active+=q>0
            err2+=(q.astype(np.float64)-qref)**2
            S=scores(p0,p1,b,p2)
            for m,s in S.items():
                pred,rv,mar,ties=classify(s,y);pr0,rv0,ma0,_=ref_data[m];ok=pred==y;okref=pr0==y
                preds[m][kidx,rep]=pred;dyn[m][kidx,rep]=mar
                row=dict(shot=K,repeat=rep,method=m,accuracy=100*stats(ok),reference_accuracy=100*stats(okref),
                         delta_vs_reference_pp=100*(stats(ok)-stats(okref)),mean_dynamic_margin=stats(mar),
                         mean_dynamic_margin_change=stats(mar-ma0),dynamic_margin_rmse=float(np.sqrt(stats((mar-ma0)**2))),
                         prediction_disagreement_pct=100*stats(pred!=pr0),harmed=int((okref&~ok).sum()),
                         rescued=int((~okref&ok).sum()),tie_pct=100*stats(ties))
                rows.append(row)
                for c in range(C):
                    mask=y==c
                    per.append(dict(shot=K,repeat=rep,method=m,class_id=c,accuracy=100*stats(ok[mask]),
                                    reference_accuracy=100*stats(okref[mask]),mean_dynamic_margin=stats(mar[mask])))
            now_full=pair_margin(S['E2'],y,ref_rival);now_match=pair_margin(S['E3'],y,ref_rival)
            dM=now_match-ref_match;dI=(now_full-now_match)-ref_inter
            np.testing.assert_allclose(dM+dI,now_full-ref_full,atol=2e-6,rtol=2e-4)
            dmarg[kidx,rep]=dM;diarg[kidx,rep]=dI;fixed[kidx,rep]=now_full
            rivals[kidx,rep]=classify(S['E2'],y)[1]
            # Reference-active support coverage is not semantic ground truth.
            qa=q>0;ra=qref>0
            union=(qa|ra).sum(1);jacc=(qa&ra).sum(1)/np.maximum(union,1)
            qerr=np.sum((q-qref)**2,axis=1);berr=np.sum((b-bref)**2,axis=1)
            for c in range(C):
                classrows.append(dict(shot=K,repeat=rep,class_id=c,
                    q_l2_sq=float(qerr[c]),b_l2_sq=float(berr[c]),activation_jaccard=float(jacc[c]),
                    active_attributes=int(qa[c].sum()),reference_active_attributes=int(ra[c].sum()),
                    raw_direction_error=float(1-np.dot(p0[c],p0ref[c])),
                    centered_direction_error=float(1-np.dot(p1[c],p1ref[c])),
                    attribute_direction_error=float(1-np.dot(p2[c],p2ref[c]))))
            print(f'K={K} repeat={rep+1}/{nr}: '+', '.join(f'{m}={100*stats(preds[m][kidx,rep]==y):.2f}' for m in ref_data),flush=True)
        # Across-repeat variance at each fixed query, not pooled across samples.
        x=dmarg[kidx].astype(np.float64);v=diarg[kidx].astype(np.float64)
        vm=x.var(axis=0,ddof=1);vi=v.var(axis=0,ddof=1)
        cov=((x-x.mean(0))*(v-v.mean(0))).sum(0)/(nr-1)
        vt=(x+v).var(axis=0,ddof=1)
        np.testing.assert_allclose(vt,vm+vi+2*cov,atol=1e-10,rtol=1e-8)
        ok=preds['E2'][kidx]==y[None,:];harmed=ref_ok[None,:]&~ok
        flipped=ref_ok[None,:]&(fixed[kidx]<0)
        if np.any(flipped&ok):raise AssertionError('Negative fixed margin but correct prediction')
        for group,mask in [('all',np.ones(nv,bool)),('reference_correct',ref_ok),('reference_wrong',~ref_ok)]:
            if not mask.any():continue
            xx=x[:,mask];vv=v[:,mask];hh=harmed[:,mask]
            covrows.append(dict(shot=K,group=group,n_queries=int(mask.sum()),var_match=stats(vm[mask]),
                var_interaction=stats(vi[mask]),cov_match_interaction=stats(cov[mask]),var_total=stats(vt[mask]),
                fraction_queries_positive_cov=stats(cov[mask]>0),
                mean_match_change=stats(xx),mean_interaction_change=stats(vv),
                both_negative_pct=100*stats((xx<0)&(vv<0)),opposite_sign_pct=100*stats(xx*vv<0),
                harmed_count=int(hh.sum()),fixed_flip_count=int((flipped[:,mask]&hh).sum()),
                harmed_both_negative_pct=100*stats(((xx<0)&(vv<0))[hh]) if hh.any() else None,
                rival_changed_pct=100*stats(rivals[kidx][:,mask]!=ref_rival[None,mask])))
        # Finite population variance benchmark: S^2 * (1-K/N)/K for sampling without replacement.
        var=np.maximum((sq2-sq**2/nr)/(nr-1),0)
        expected=pool_var*(1-K/pools.shape[1])/K
        mse=err2/nr
        np.savez_compressed(out/f'attribute_stats_K{K}.npz',mean_q=(sq/nr).astype(np.float32),
            variance_q=var.astype(np.float32),mse_to_reference=mse.astype(np.float32),
            activation_frequency=(active/nr).astype(np.float32),expected_pool_variance=expected)
        for c in range(C):
            attrrows.append(dict(shot=K,class_id=c,mean_attribute_variance=float(var[c].mean()),
                mean_expected_pool_variance=float(expected[c].mean()),mean_mse_to_reference=float(mse[c].mean())))
        write_csv(out/'trials.csv',rows);write_csv(out/'per_class_trials.csv',per)
        write_csv(out/'prototype_errors.csv',classrows);write_csv(out/'margin_covariance.csv',covrows)
        write_csv(out/'attribute_variance.csv',attrrows)
    summaries=[]
    for K in args.shots:
        for m in ref_data:
            subset=[r for r in rows if r['shot']==K and r['method']==m]
            acc=np.asarray([r['accuracy'] for r in subset])
            summaries.append(dict(shot=K,method=m,mean_acc=float(acc.mean()),std_acc=float(acc.std(ddof=1)),
                reference_acc=subset[0]['reference_accuracy'],mean_delta_vs_reference_pp=stats([r['delta_vs_reference_pp'] for r in subset]),
                mean_prediction_disagreement_pct=stats([r['prediction_disagreement_pct'] for r in subset]),
                mean_dynamic_margin=stats([r['mean_dynamic_margin'] for r in subset]),
                mean_dynamic_margin_rmse=stats([r['dynamic_margin_rmse'] for r in subset]),
                mean_harmed=stats([r['harmed'] for r in subset]),mean_rescued=stats([r['rescued'] for r in subset])))
    write_csv(out/'summary.csv',summaries)
    np.savez_compressed(out/'paired_queries.npz',shots=args.shots,y=y,val_index=val_idx,
        reference_rival=ref_rival,reference_fixed_margin=ref_full,delta_match=dmarg,
        delta_interaction=diarg,fixed_margin=fixed,current_rival=rivals,
        **{f'{m}_pred':v for m,v in preds.items()},**{f'{m}_margin':v for m,v in dyn.items()})
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start,decomposition=decomp_info)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('DONE:',out,flush=True)


def self_test():
    y=np.repeat(np.arange(3),30)
    r,v,p,o=split_plan(y,3,1,4,[2,5],10,5)
    assert r.shape==(3,10) and v.shape==(3,5) and p.shape==(3,15) and o.shape==(4,3,15)
    for rep in o:
        for c in range(3):
            np.testing.assert_array_equal(np.sort(rep[c]),np.sort(p[c]))
    rng=np.random.default_rng(3)
    x=rng.random((90,8)).astype(np.float32)
    np.testing.assert_allclose(make_mean(x,r),make_mean(sp.csr_matrix(x),r),atol=1e-6)
    D=unit(rng.normal(size=(8,4)).astype(np.float32))
    a,_=attr_bank(x[:12],D);b,br=attr_bank(make_mean(x,r),D)
    e,er=attr_bank(make_mean(x,o[0,:,:2]),D)
    yy=np.arange(12)%3
    ref=(a@D)@br.T;new=(a@D)@er.T
    _,rr,_,_=classify(ref,yy)
    mm=pair_margin(a@(e-b).T,yy,rr)
    ii=pair_margin(((a@D)@D.T-a)@(e-b).T,yy,rr)
    np.testing.assert_allclose(mm+ii,pair_margin(new-ref,yy,rr),atol=1e-5)
    print('Disjoint splits / nested support / sparse means / normalized margin identity: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default=None)
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--shots',type=int,nargs='+',default=[5,10,20,50,100])
    p.add_argument('--reference-per-class',type=int,default=200)
    p.add_argument('--val-per-class',type=int,default=50)
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--stage2-cache',default='output/splice_stage2_cache/cifar100')
    p.add_argument('--output',default='output/splice_stage2_s1a/cifar100')
    p.add_argument('--vocab-size',type=int,default=10000)
    p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128)
    p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.solver='fista'
    if a.repeats<2 or min(a.shots)<1 or sorted(set(a.shots))!=a.shots or min(a.reference_per_class,a.val_per_class,a.decomp_batch,a.max_iter,a.vocab_size,a.batch)<1 or a.penalty<=0 or a.tol<=0 or a.seed<0:
        p.error('Invalid configuration')
    if a.self_test:self_test()
    else:run(a)
