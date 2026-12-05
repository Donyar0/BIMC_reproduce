"""Cross-dataset core H1--H5: attribute matching and interaction.
Reuses phase-one image-only subset features and sparse cache when exact.
Train-only diagnostics; no test scoring, training, tuning, or oracle methods.
Within each fold reference, validation, support pool are disjoint.
Three overlapping folds are sensitivity checks, not independent datasets.
"""
import argparse
import copy
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

from eval_splice_stage2_s1a import unit, make_mean, attr_bank, classify, pair_margin, stats, write_csv
from eval_splice_stage2_s1b import group_readout
from eval_attribute_foundation import dictionary, decompose, normalize_coeff

METHODS=('E0','E1','E2','E3','E3cos')


def fold_split(labels,C,nref,nval,npool,seed,fold,repeats):
    ref=[];val=[];pool=[]
    for c in range(C):
        ids=np.flatnonzero(labels==c)
        if len(ids)<nref+nval+npool:raise ValueError(f'Class {c} too small')
        rng=np.random.default_rng(np.random.SeedSequence([seed,4101,fold,c]))
        ids=rng.permutation(ids)[:nref+nval+npool]
        ref.append(ids[:nref]);val.append(ids[nref:nref+nval]);pool.append(ids[nref+nval:])
    ref,val,pool=map(np.stack,(ref,val,pool))
    flat=np.concatenate([ref.ravel(),val.ravel(),pool.ravel()])
    if len(np.unique(flat))!=len(flat):raise AssertionError('Non-disjoint fold')
    orders=np.stack([np.stack([np.random.default_rng(np.random.SeedSequence([seed,4102,fold,r,c])).permutation(pool[c])
                                for c in range(C)]) for r in range(repeats)])
    return ref,val,pool,orders


def aggregate(rows,keys):
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    out=[]
    for k,rr in groups.items():
        a=dict(zip(keys,k));a['n_rows']=len(rr)
        for f in rr[0]:
            if f in keys or f in ('repeat','fold'):continue
            v=[z[f] for z in rr if z[f] is not None]
            a[f]=stats(v) if v else None
            if len(v)>1 and f in ('accuracy','delta_reference_pp','E2_minus_E0_pp','E2_minus_E1_pp',
                 'E2_minus_E3_pp','E2_minus_E3cos_pp','gain_gap_low_minus_high_pp',
                 'accuracy_change_pp','match_change','interaction_change','total_change'):
                a[f+'_std']=float(np.std(v,ddof=1))
        out.append(a)
    return out


def variance_rows(x,v,mask):
    # x and v shape [repeat, query]; fixed reference rival within each fold.
    x=x[:,mask].astype(np.float64);v=v[:,mask].astype(np.float64)
    vm=x.var(0,ddof=1);vi=v.var(0,ddof=1)
    cov=((x-x.mean(0))*(v-v.mean(0))).sum(0)/(len(x)-1)
    vt=(x+v).var(0,ddof=1)
    np.testing.assert_allclose(vt,vm+vi+2*cov,atol=1e-10,rtol=1e-8)
    bias=(x+v).mean(0)
    mse=stats((x+v)**2)
    # finite R: sample variance has ddof=1; empirical MSE uses ddof=0.
    np.testing.assert_allclose(mse,stats(bias*bias)+stats(vt)*(len(x)-1)/len(x),atol=1e-10)
    a,b,c,d=map(stats,(vm,vi,cov,vt))
    return dict(n_queries=int(mask.sum()),var_match=a,var_interaction=b,cov_match_interaction=c,var_total=d,
                compensation_fraction=-2*c/(a+b) if a+b>0 else None,
                negative_cov_pct=100*stats(cov<0),opposite_sign_pct=100*stats(x*v<0),
                mean_match_error=stats(x),mean_interaction_error=stats(v),mean_total_error=stats(bias),
                mean_squared_query_bias=stats(bias*bias),mean_error_mse=mse)


def self_test():
    y=np.repeat(np.arange(4),28)
    ref,val,pool,orders=fold_split(y,4,10,6,12,1,0,3)
    assert ref.shape==(4,10) and val.shape==(4,6) and pool.shape==(4,12)
    for r in orders:np.testing.assert_array_equal(np.sort(r,axis=1),np.sort(pool,axis=1))
    rng=np.random.default_rng(4)
    x=rng.normal(size=(20,10));v=-x+.1*rng.normal(size=x.shape)
    a=variance_rows(x,v,np.ones(10,bool))
    assert a['compensation_fraction']>.9
    print('Disjoint folds / nested supports / per-query covariance and MSE identity: PASS')


def prepare(args):
    from eval_splice_diagnostics import validate_dataset,split_indices,subset_features
    from eval_clip_failure import config,fingerprint
    from datasets.data_manager import DatasetManager
    cfg=config(args.dataset,args);dm=DatasetManager(cfg)
    C=len(dm.class_names);ty,csv_order=validate_dataset(dm,args.dataset)
    counts=np.bincount(ty,minlength=C)
    ns=min(15,int(counts.min())//2) if args.dataset=='cub200' else 50
    si,vi=split_indices(ty,C,ns,ns,args.seed)
    idx=np.sort(np.r_[si,vi])
    fp=fingerprint(dm,cfg)
    raw,text,feature_path,origin=subset_features(dm,cfg,args,fp,ty,idx)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    centered=unit(raw-mi);tc=unit(text-mt)
    if D.shape!=(args.vocab_size,raw.shape[1]):raise ValueError('Dictionary shape mismatch')
    np.testing.assert_allclose(np.linalg.norm(D,axis=1),1,atol=2e-5)
    # Match exact phase-one cache keys, including features when used originally.
    subset_hash=hashlib.sha256(idx.tobytes()).hexdigest()[:16]
    h=D.tobytes()+mi.tobytes()+mt.tobytes()+fp.encode()+subset_hash.encode()
    if args.dataset!='cifar100' or origin!='full_train_cache':h+=centered.tobytes()+tc.tobytes()
    key=hashlib.sha256(h).hexdigest()[:24]
    folder=Path(args.diagnostic_cache)/key/f'image_p{args.penalty:g}_i{args.max_iter}_tol{args.tol:g}_b{args.decomp_batch}'
    n_batch=(len(idx)+args.decomp_batch-1)//args.decomp_batch
    existing=sum((folder/f'image_{i:07d}.npz').exists() and (folder/f'image_{i:07d}.json').exists()
                 for i in range(0,len(idx),args.decomp_batch))
    print(f'{args.dataset}: {len(idx)} selected train rows, phase-one cache {existing}/{n_batch}',flush=True)
    W,g,it=decompose(centered,D,args,folder,'image')
    W.eliminate_zeros()
    if not np.isfinite(g).all() or (g>args.tol).any() or not np.isfinite(W.data).all() or (W.data<0).any() or (np.diff(W.indptr)==0).any():
        raise ValueError('Sparse cache failed convergence or zero-row quality gate')
    A,R=normalize_coeff(W,D);del W
    base_ids=np.asarray(dm.class_index_in_task[0],int)
    tasks=[np.asarray(t,int) for t in dm.class_index_in_task]
    if not np.array_equal(np.sort(np.concatenate(tasks)),np.arange(C)):raise ValueError('Invalid class partition')
    if len(base_ids)!=(100 if args.dataset=='cub200' else 60):raise ValueError('Unexpected base group')
    meta=dict(dataset=args.dataset,args=vars(args),classes=list(dm.class_names),
       base_ids=base_ids.tolist(),task_classes=[t.tolist() for t in tasks],train_counts=counts.tolist(),
       selected_per_class=2*ns,feature_cache=str(feature_path),feature_origin=origin,attribute_cache=str(folder),
       existing_cache_batches=existing,total_cache_batches=n_batch,solver_gap_max=float(g.max()),n_zero=0,
       mean_reconstruction_cosine=stats((centered*R).sum(1)),complete=False,
       note='Fixed train-only selected subset from stage one. Overlapping folds are sensitivity analyses. No official test scoring; E3 shares E2 reconstruction norm, E3cos controls coefficient norms but still changes score geometry.')
    return idx,ty[idx],raw,centered,A,R,D,base_ids,meta


def evaluate_profile(args,out,profile,spec,idx,labels,raw,centered,A,R,D,base_ids,meta):
    nref,nval,npool,shots=spec
    C=len(meta['classes']);base=np.isin(np.arange(C),base_ids)
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    rows=[];gains=[];gaprows=[];covrows=[];shiftrows=[];geometry=[];splits=[];paired={}
    K0=shots[0];KH=shots[-1];conditions=[f'K{k}' for k in shots]+['B2','B3']
    for fold in range(args.folds):
        refids,valids,pool,orders=fold_split(labels,C,nref,nval,npool,args.seed,fold,args.repeats)
        val=valids.ravel();y=labels[val];n=len(y);g=base[y]
        masks={'all':np.ones(n,bool),'base':g,'novel':~g}
        np.savez_compressed(out/f'{profile}_fold{fold}_split.npz',reference=idx[refids],validation=idx[valids],
                 support_pool=idx[pool],support_orders=idx[orders],val_y=y,base_ids=base_ids,shots=shots)
        av=A[val].toarray().astype(np.float32)
        T=[torch.as_tensor(x,dtype=torch.float32,device=dev) for x in (raw[val],centered[val],R[val],av,unit(av))]
        def bank_scores(ids):
            q=make_mean(A,ids);b,p2=attr_bank(q,D)
            banks=[unit(make_mean(raw,ids)),unit(make_mean(centered,ids)),p2,b,unit(b)]
            with torch.inference_mode():
                s={m:(x@torch.as_tensor(p,dtype=torch.float32,device=dev).T).cpu().numpy() for m,x,p in zip(METHODS,T,banks)}
            return s,banks
        ref,rb=bank_scores(refids)
        refdata={m:group_readout(s,y,base) for m,s in ref.items()}
        jref={'overall':refdata['E2']['rival'],'cross':refdata['E2']['cross_rival']}
        ref_margin={k:{m:pair_margin(ref[m],y,j) for m in ('E2','E3')} for k,j in jref.items()}
        # Independently verify exact decomposition without constructing G.
        h=(av[:32]@D)@D.T-av[:32]
        np.testing.assert_allclose(h@rb[3].T,ref['E2'][:32]-ref['E3'][:32],atol=3e-5,rtol=2e-4)
        de=np.empty((len(conditions),2,args.repeats,n),np.float32);di=np.empty_like(de)
        preds=np.empty((len(conditions),len(METHODS),args.repeats,n),np.int16)
        changes=np.empty((2,2,args.repeats,n),np.float32)
        for r in range(args.repeats):
            banks={};scores={}
            for K in shots:
                scores[K],banks[K]=bank_scores(orders[r,:,:K])
                for mi,m in enumerate(METHODS[:3]):
                    for gn,mask in [('base',base),('novel',~base),('all',np.ones(C,bool))]:
                        direction=1-(banks[K][mi]*rb[mi]).sum(1)
                        geometry.append(dict(profile=profile,fold=fold,repeat=r,shot=K,method=m,group=gn,
                                             mean_direction_error=stats(direction[mask])))
            lo,hi=scores[K0],scores[KH]
            ss=[scores[K] for K in shots]+[
                {m:np.where(base[None,:],hi[m],lo[m]) for m in METHODS},
                {m:np.where(base[None,:],lo[m],hi[m]) for m in METHODS}]
            for ci,cond in enumerate(conditions):
                for mi,m in enumerate(METHODS):
                    v=group_readout(ss[ci][m],y,base);p=v['pred'];preds[ci,mi,r]=p
                    ok=p==y;other=base[p]!=g;own=v['own_pred']==y
                    for gn,mask in masks.items():
                        refok=refdata[m]['pred']==y
                        rows.append(dict(profile=profile,fold=fold,repeat=r,condition=cond,method=m,group=gn,n=int(mask.sum()),
                            accuracy=100*stats(ok[mask]),reference_accuracy=100*stats(refok[mask]),
                            delta_reference_pp=100*stats((ok.astype(float)-refok)[mask]),
                            within_only_accuracy=100*stats(own[mask]),cross_group_error_pct=100*stats(other[mask]),
                            lost_to_other_group_pct=100*stats((own&~ok)[mask]),mean_cross_margin=stats(v['cross'][mask]),
                            mean_dynamic_margin=stats(v['dynamic'][mask]),ties_pct=100*stats(v['ties'][mask])))
                for j,(kind,rv) in enumerate(jref.items()):
                    now2=pair_margin(ss[ci]['E2'],y,rv);now3=pair_margin(ss[ci]['E3'],y,rv)
                    dm=now3-ref_margin[kind]['E3'];dI=(now2-now3)-(ref_margin[kind]['E2']-ref_margin[kind]['E3'])
                    np.testing.assert_allclose(dm+dI,now2-ref_margin[kind]['E2'],atol=2e-6,rtol=2e-4)
                    de[ci,j,r]=dm;di[ci,j,r]=dI
                for gn,mask in masks.items():
                    acc=[100*stats(preds[ci,mi,r,mask]==y[mask]) for mi in range(len(METHODS))]
                    gains.append(dict(profile=profile,fold=fold,repeat=r,condition=cond,group=gn,
                        E2_minus_E0_pp=acc[2]-acc[0],E2_minus_E1_pp=acc[2]-acc[1],
                        E2_minus_E3_pp=acc[2]-acc[3],E2_minus_E3cos_pp=acc[2]-acc[4]))
            # H2: paired low-vs-high increase in full-vs-direct advantage.
            for gn,mask in masks.items():
                for mi in (3,4):
                    d=(preds[0,2,r,mask]==y[mask]).astype(float)-(preds[0,mi,r,mask]==y[mask]).astype(float)
                    h=(preds[len(shots)-1,2,r,mask]==y[mask]).astype(float)-(preds[len(shots)-1,mi,r,mask]==y[mask]).astype(float)
                    gaprows.append(dict(profile=profile,fold=fold,repeat=r,group=gn,control=METHODS[mi],
                          low_shot=K0,high_shot=KH,gain_gap_low_minus_high_pp=100*stats(d-h)))
            # H4: only competitor group gets more supports; target group fixed.
            # Fixed E2 reference cross rival, not dynamic maximum.
            for j,(ci,gn,mask) in enumerate([(len(shots),'novel',~g),(len(shots)+1,'base',g)]):
                dm=de[ci,1,r]-de[0,1,r];dI=di[ci,1,r]-di[0,1,r]
                changes[j,0,r]=dm;changes[j,1,r]=dI
                rival=jref['cross']
                np.testing.assert_allclose(dm+dI,pair_margin(ss[ci]['E2'],y,rival)-pair_margin(lo['E2'],y,rival),atol=2e-6,rtol=2e-4)
                for mi,m in enumerate(METHODS):
                    v0=group_readout(lo[m],y,base);v1=group_readout(ss[ci][m],y,base)
                    np.testing.assert_array_equal(v0['own_pred'][mask],v1['own_pred'][mask])
                    np.testing.assert_array_equal(v0['true_score'][mask],v1['true_score'][mask])
                    ok0=v0['pred']==y;ok1=v1['pred']==y
                    shiftrows.append(dict(profile=profile,fold=fold,repeat=r,condition=conditions[ci],control=conditions[0],group=gn,method=m,
                        accuracy_change_pp=100*stats((ok1.astype(float)-ok0)[mask]),
                        dynamic_cross_margin_change=stats((v1['cross']-v0['cross'])[mask]),
                        match_change=stats(dm[mask]) if m=='E2' else None,
                        interaction_change=stats(dI[mask]) if m=='E2' else None,
                        total_change=stats((dm+dI)[mask]) if m=='E2' else None,
                        both_negative_pct=100*stats(((dm<0)&(dI<0))[mask]) if m=='E2' else None,
                        harmed=int((ok0&~ok1&mask).sum()),rescued=int((~ok0&ok1&mask).sum())))
            if r==0 or r+1==args.repeats:print(f'{args.dataset} {profile} fold {fold+1}/{args.folds} repeat {r+1}/{args.repeats}',flush=True)
        for ci,cond in enumerate(conditions):
            for j,kind in enumerate(jref):
                for gn,mask in masks.items():
                    covrows.append(dict(profile=profile,fold=fold,condition=cond,pair=kind,group=gn,
                                         **variance_rows(de[ci,j],di[ci,j],mask)))
        # Keep paired arrays for later analysis; folds may reuse images.
        np.savez_compressed(out/f'{profile}_fold{fold}_queries.npz',y=y,val_index=idx[val],
            conditions=conditions,methods=METHODS,pair_types=list(jref),reference_rivals=np.stack(list(jref.values())),
            reference_E2_scores=ref['E2'],reference_E3_scores=ref['E3'],pred=preds,
            delta_match=de,delta_interaction=di,competitor_change=changes)
    datasets=[('accuracy',rows,['profile','condition','method','group']),
              ('attribute_advantage',gains,['profile','condition','group']),
              ('interaction_shot_contrast',gaprows,['profile','group','control','low_shot','high_shot']),
              ('margin_covariance',covrows,['profile','condition','pair','group']),
              ('competitor_shift',shiftrows,['profile','condition','control','group','method']),
              ('prototype_geometry',geometry,['profile','shot','method','group'])]
    for name,data,keys in datasets:
        write_csv(out/f'{profile}_{name}_trials.csv',data)
        foldsummary=aggregate(data,['fold']+keys)
        write_csv(out/f'{profile}_{name}_by_fold.csv',foldsummary)
        # Average fold-level means equally; std across folds is descriptive.
        # Avoid treating 60 overlapping fold/repeat runs as independent.
        write_csv(out/f'{profile}_{name}_summary.csv',aggregate(foldsummary,keys))


def run(args):
    start=time.monotonic()
    idx,labels,raw,centered,A,R,D,base_ids,meta=prepare(args)
    out=Path(args.output)/args.dataset/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    profiles={'matched':(10,6,12,[5,10])}
    if args.dataset!='cub200':profiles['extended']=(40,20,40,[5,10,20,30])
    meta['profiles']=profiles
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    for name,spec in profiles.items():
        evaluate_profile(args,out,name,spec,idx,labels,raw,centered,A,R,D,base_ids,meta)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('DONE:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['cub200','miniimagenet','cifar100','all'],default='all')
    p.add_argument('--data-root',default=None)
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=1);p.add_argument('--folds',type=int,default=3);p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--diagnostic-cache',default='output/splice_diagnostic_cache')
    p.add_argument('--output',default='output/splice_stage2_cross_dataset')
    p.add_argument('--vocab-size',type=int,default=10000)
    p.add_argument('--penalty',type=float,default=.025);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--decomp-batch',type=int,default=128)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.repeats<2 or args.folds<1 or args.seed<0:p.error('Invalid repetitions or seed')
    if args.self_test:self_test()
    else:
        for d in (['cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
            a=copy.copy(args);a.dataset=d;run(a)
