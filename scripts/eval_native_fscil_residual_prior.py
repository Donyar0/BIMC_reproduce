"""Residual transfer for text prior estimation, frozen native A1 + SHRINK.
Replace only the prior estimator: affine mean + ridge regression of the
class-specific residual on centered text features. Fixed unit relative
ridge (mean centered text Gram diagonal), no hyperparameter sweep.
Fit and estimate risk by leave-one-class-out on seen supports only.
Three original isolated folds; no official test evaluation.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_native_fscil_support_training import partition,normalized,apply,FOLDS,REPEATS
from eval_splice_fscil_m2_transfer import summarize_scores
from eval_splice_fscil_m2_kernel import mean_moments

METHODS=('B0','B1','B2','B3','SHRINK','RES_FIXED_RISK','RES_SHRINK')
FIELDS=('accuracy','within_accuracy','within_margin','mean_margin','cross_group_error')

def find_archive(args,dataset,fp,orig,blocks,pools,qix):
    hits=[]
    for p in sorted((Path(args.reference_root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('seed')!=args.seed or m.get('feature_fingerprint')!=fp:continue
        if m.get('blocks')!=blocks.tolist() or m.get('folds')!=list(FOLDS) or m.get('repeats')!=REPEATS:continue
        expected=dict(backbone=args.backbone,steps=120,queries_per_class=8,lr=.001,reg=.1,temperature=20.)
        if any(m.get('args',{}).get(k)!=v for k,v in expected.items()):continue
        if not all((p.parent/n).exists() for n in ('split_indices.npz','predictions.npz',*[f'maps_fold{f}.pt' for f in FOLDS])):continue
        with np.load(p.parent/'split_indices.npz',allow_pickle=False) as z:
            if not np.array_equal(z['blocks'],blocks) or not np.array_equal(z['query'],orig[qix]):continue
            if not all(np.array_equal(z[f'pool_{c}'],orig[ix]) for c,ix in enumerate(pools)):continue
        hits.append(p.parent)
    if not hits:raise ValueError('No matching A1 archive: '+dataset)
    if args.reference_run:
        h=Path(args.reference_run).resolve()
        if h not in [p.resolve() for p in hits]:raise ValueError('Requested reference is not compatible')
        return h
    if len(hits)>1:
        with np.load(hits[-1]/'predictions.npz',allow_pickle=False) as ref:
            for h in hits[:-1]:
                with np.load(h/'predictions.npz',allow_pickle=False) as z:
                    if set(z.files)!=set(ref.files) or not all(np.array_equal(z[k],ref[k]) for k in z.files if '_A1_' in k or k in ('y','query_train_indices')):
                        raise ValueError('Multiple differing A1 archives; use --reference-run for one dataset')
    return hits[-1]

@torch.no_grad()
def banks(Z,orders,pools,seen,unseen):
    C=len(pools);is_seen=set(int(c) for c in seen)
    support=[pools[c] if c in is_seen else orders[c][:5] for c in range(C)]
    nested=[pools[c] if c in is_seen else orders[c][:15] for c in range(C)]
    independent=[orders[c][5:] for c in unseen]
    if any(len(ix)<10 for ix in independent):raise ValueError('Insufficient reference support pool')
    m,n,d,diag=mean_moments(Z,support)
    p=normalized(m)
    p15=p.clone();pref=p.clone()
    p15[unseen]=normalized(torch.stack([Z[nested[c]].mean(0) for c in unseen]))
    pref[unseen]=normalized(torch.stack([Z[ix].mean(0) for ix in independent]))
    # Use the same original unnormalized A1 transformed support features
    # as the linear mean-before-normalize baseline. R is exactly the
    # previous kernel norm heuristic, not a new statistical estimator.
    scale=n/d
    return p,p15,pref,scale,diag,support,nested,independent


@torch.no_grad()
def visual_stats(Z,groups):
    mean=[];risk=[]
    for ix in groups:
        x=Z[ix].double();n=len(x)
        if n<2:raise ValueError('Need >=2 support rows')
        m=x.mean(0)
        v=(x-m).square().sum()/(n*(n-1))
        mean.append(m);risk.append(v)
    return torch.stack(mean),torch.stack(risk)

def affine_fit(t,m):
    # Global scalar plus shared offset, no class-specific parameters.
    # Least squares predicts raw visual means from unit text features
    # passed through the same A1 linear map (without re-normalization).
    # Nonnegative scale avoids reversing the semantic direction.
    tx=t-t.mean(0);mx=m-m.mean(0)
    den=tx.square().sum()
    if den<=1e-20:raise ValueError('Degenerate text prior')
    beta=(tx*mx).sum().div(den).clamp_min(0)
    shift=m.mean(0)-beta*t.mean(0)
    return beta,shift

@torch.no_grad()
def fit_prior(T,Z,pools,seen):
    m,v=visual_stats(Z,[pools[c] for c in seen]);t=T[seen].double()
    beta,shift=affine_fit(t,m)
    err=[];raw_err=[]
    # Exclude a class from the affine fit before measuring its residual.
    # A1 itself has seen all these classes, so risk may still be optimistic
    # for novel classes; this is NOT independent end-to-end crossfit.
    for j in range(len(seen)):
        keep=torch.arange(len(seen),device=T.device)!=j
        b,h=affine_fit(t[keep],m[keep])
        err.append((b*t[j]+h-m[j]).square().sum())
        raw_err.append((t[j]-m[j]).square().sum())
    err=torch.stack(err)
    # Finite class-mean estimation error contribution is estimated
    # separately. Nonnegative plug-in expected squared prior error.
    risk=(err-v).mean().clamp_min(0)
    prior=beta*T.double()+shift
    if not torch.isfinite(prior).all() or not torch.isfinite(risk):raise ValueError('Nonfinite prior')
    return prior,risk,dict(beta=float(beta),shift_norm=float(shift.norm()),
        loo_mse=float(err.mean()),mean_reference_noise=float(v.mean()),
        prior_risk=float(risk),raw_text_mse=float(torch.stack(raw_err).mean()))


def residual_fit(t,m):
    # Same scalar affine baseline, fit a single linear correction to its
    # residuals in the span of seen centered text. Dual system C x C.
    # Normalize regularization to mean squared centered text norm;
    # a single predeclared relative strength of 1, not selected on queries.
    beta,shift=affine_fit(t,m)
    center=t.mean(0)
    x=t-center
    residual=m-(beta*t+shift)
    gram=x@x.T
    lam=gram.diag().mean()
    if not torch.isfinite(lam) or lam<=1e-20:raise ValueError('Degenerate residual design')
    dual=torch.linalg.solve(gram+lam*torch.eye(len(t),device=t.device,dtype=t.dtype),residual)
    W=x.T@dual
    if not torch.isfinite(W).all():raise ValueError('Invalid residual fit')
    return beta,shift,center,W,lam

def residual_predict(t,fit):
    beta,shift,center,W,_=fit
    return beta*t+shift+(t-center)@W

@torch.no_grad()
def fit_residual_prior(T,Z,pools,seen):
    m,v=visual_stats(Z,[pools[c] for c in seen])
    t=T[seen].double()
    model=residual_fit(t,m)
    errs=[];affine_errs=[];loo_cos=[];affine_cos=[]
    for j in range(len(seen)):
        keep=torch.arange(len(seen),device=T.device)!=j
        # Refit affine AND residual correction without heldout class.
        fit=residual_fit(t[keep],m[keep])
        h=residual_predict(t[j:j+1],fit)[0]
        beta,shift=affine_fit(t[keep],m[keep])
        a=beta*t[j]+shift
        errs.append((h-m[j]).square().sum())
        affine_errs.append((a-m[j]).square().sum())
        loo_cos.append(torch.nn.functional.cosine_similarity(h[None,:],m[j:j+1])[0])
        affine_cos.append(torch.nn.functional.cosine_similarity(a[None,:],m[j:j+1])[0])
    err=torch.stack(errs);aerr=torch.stack(affine_errs)
    risk=(err-v).mean().clamp_min(0)
    prior=residual_predict(T.double(),model)
    if not torch.isfinite(prior).all() or not torch.isfinite(risk):
        raise ValueError('Nonfinite residual prior')
    return prior,risk,dict(beta=float(model[0]),ridge=float(model[-1]),
        residual_map_norm=float(model[3].norm()),loo_mse=float(err.mean()),
        affine_loo_mse=float(aerr.mean()),mean_reference_noise=float(v.mean()),
        prior_risk=float(risk),loo_cos=float(torch.stack(loo_cos).mean()),
        affine_loo_cos=float(torch.stack(affine_cos).mean()),
        loo_mse_improved_fraction=float((err<aerr).double().mean()))


def shrink(m,v,prior,risk):
    # Minimizer of expected squared error of (1-alpha)m+alpha*prior
    # for conditionally unbiased visual mean with independent/zero
    # cross-error; empirical risk transferred from seen class residuals.
    den=v+risk
    alpha=torch.where(den>0,v/den.clamp_min(torch.finfo(v.dtype).tiny),torch.zeros_like(v))
    return (1-alpha[:,None])*m+alpha[:,None]*prior,alpha


def extra_stats(s,y,seen,unseen,blocks):
    # Full novel group metric complements archived equal-size block metric.
    pred=s.argmax(1);out=[]
    for name,ids,rivals in [('seen',seen,unseen),('unseen',unseen,seen)]:
        mask=np.isin(y,ids);yy=y[mask];ss=s[mask]
        true=ss[np.arange(len(yy)),yy]
        win=ids[ss[:,ids].argmax(1)]==yy
        # Distinguish cross-group competition when the within-group winner
        # is correct from errors already present within that group.
        rival=ss[:,rivals].max(1)
        def macro(v):
            return float(np.mean([np.asarray(v)[yy==c].mean() for c in ids]))
        out.append(dict(group=name,full_group_accuracy=100*macro(win),
            cross_group_margin=macro(true-rival),
            correct_within_lost_cross_pct=100*macro(win&(pred[mask]!=yy)),
            true_score=macro(true),rival_group_max=macro(rival)))
    return out

def aggregate(rows,dataset):
    fold_rows=[];summary=[]
    fields=FIELDS+('full_group_accuracy','cross_group_margin','correct_within_lost_cross_pct','true_score','rival_group_max')
    for f in FOLDS:
        for name in METHODS:
            for g in ('seen','unseen'):
                a=[r for r in rows if (r['fold'],r['method'],r['group'])==(f,name,g)]
                b=[r for r in rows if (r['fold'],r['method'],r['group'])==(f,'B0',g)]
                if len(a)!=REPEATS or len(b)!=REPEATS:raise ValueError('Incomplete fold')
                row=dict(dataset=dataset,fold=f,method=name,group=g)
                for k in fields:
                    row[k]=float(np.mean([r[k] for r in a]))
                    row[k+'_delta_B0']=row[k]-float(np.mean([r[k] for r in b]))
                fold_rows.append(row)
    for name in METHODS:
        for g in ('seen','unseen'):
            a=[r for r in fold_rows if (r['method'],r['group'])==(name,g)]
            row=dict(dataset=dataset,method=name,group=g,folds=len(a))
            for k in fields:
                row[k]=float(np.mean([r[k] for r in a]))
                delta=np.array([r[k+'_delta_B0'] for r in a])
                row[k+'_delta_B0']=float(delta.mean())
                row[k+'_delta_fold_sd']=float(delta.std(ddof=1))
                if k in ('accuracy','within_accuracy','full_group_accuracy'):
                    row[k+'_positive_folds']=int((delta>0).sum())
            summary.append(row)
    return summary,fold_rows

@torch.no_grad()
def run(dataset,args):
    start=time.monotonic();cfg=config(dataset,args);dm=DatasetManager(cfg)
    base=len(dm.class_index_in_task[0]);expected=100 if dataset=='cub200' else 60
    if base!=expected or not np.array_equal(dm.class_index_in_task[0],np.arange(base)):
        raise ValueError('Unexpected base protocol')
    fp=fingerprint(dm,cfg)
    cache=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+'.npz')
    if not cache.exists():raise FileNotFoundError('Existing train CLIP cache required: '+str(cache))
    with np.load(cache,allow_pickle=False) as z:
        y=np.asarray(z['train_y']);raw=np.asarray(z['train'],dtype=np.float32)
        text=np.asarray(z['text'][:base],dtype=np.float32)
    if not np.array_equal(y,dm.train_targets):raise ValueError('Train label mismatch')
    orig=np.flatnonzero(y<base);y=y[orig];raw=raw[orig]
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    X=normalized(torch.as_tensor(raw,device=dev));del raw
    T=normalized(torch.as_tensor(text,device=dev))
    if T.shape!=(base,X.shape[1]):raise ValueError('Text feature class mapping mismatch')
    blocks,pools,queries=partition(y,base,args.seed);qix=np.concatenate(queries);yy=y[qix]
    if np.intersect1d(qix,np.concatenate(pools)).size:raise ValueError('Support query leakage')
    source=find_archive(args,dataset,fp,orig,blocks,pools,qix)
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,reference=str(source),blocks=blocks.tolist(),
        note='Fixed archived A1 and original SHRINK. Only prior changes: scalar affine baseline plus ridge regression of seen class residuals on centered adapted text. Dual ridge lambda equals mean diagonal of centered text Gram, fixed rule not optimality claim. Both affine and residual model refit per LOO risk fold. RES_FIXED_RISK uses residual prior but original affine risk; RES_SHRINK uses its own LOO risk. Same five-shot samples, risk formula and cosine; old logits unchanged. B1/B3 privileged separate controls. No official test, query fitting, extra novel samples in estimator, score ensemble, covariance classifier or parameter sweep. A1 has seen all seen classes, so inner LOO is not end-to-end class crossfit. Three outer folds overlap training classes and repeat same validation partition as earlier experiments.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];moments=[];direction=[];checks=[];preds={};paired=[];prior_rows=[];estimate_rows=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as ref:
        if not np.array_equal(ref['y'],yy) or not np.array_equal(ref['query_train_indices'],orig[qix]):
            raise ValueError('Archived query mismatch')
        for f in FOLDS:
            unseen=np.sort(blocks[f]);seen=np.sort(np.delete(blocks,f,axis=0).ravel())
            B=torch.load(source/f'maps_fold{f}.pt',map_location=dev,weights_only=True)['A1']
            if B.shape!=(X.shape[1],X.shape[1]) or not torch.isfinite(B).all():raise ValueError('Invalid A1 map')
            Z=apply(X,B);Q=normalized(Z[qix]);TT=apply(T,B)
            prior,risk,stat=fit_prior(TT,Z,pools,seen)
            resprior,resrisk,resstat=fit_residual_prior(TT,Z,pools,seen)
            prior_rows.append(dict(fold=f,method='SHRINK',**stat))
            prior_rows.append(dict(fold=f,method='RES_SHRINK',**resstat))
            np.savez_compressed(out/f'prior_fold{f}.npz',prior=prior.cpu().numpy(),risk=float(risk),
                residual_prior=resprior.cpu().numpy(),residual_risk=float(resrisk),seen=seen,unseen=unseen)
            for r in range(REPEATS):
                orders=[np.random.default_rng(np.random.SeedSequence([args.seed,1209,r,c])).permutation(p) for c,p in enumerate(pools)]
                p,p15,pref,scale,diag,support,nested,independent=banks(Z,orders,pools,seen,unseen)
                # Reproduce archived A1 computation order exactly for B0.
                baseline=normalized(apply(torch.stack([X[ix].mean(0) for ix in support]),B))
                torch.testing.assert_close(baseline,p,atol=2e-6,rtol=2e-5)
                p15[seen]=baseline[seen];pref[seen]=baseline[seen]
                s0=Q@baseline.T
                ss={'B0':s0,'B1':Q@p15.T,'B2':s0*scale,'B3':Q@pref.T}
                m,v=visual_stats(Z,[support[c] for c in unseen])
                h=prior[unseen]
                estimate,alpha=shrink(m,v,h,risk)
                rh=resprior[unseen]
                fixed,fa=shrink(m,v,rh,risk)
                re,ra=shrink(m,v,rh,resrisk)
                new={'SHRINK':estimate.to(X.dtype),'RES_FIXED_RISK':fixed.to(X.dtype),
                     'RES_SHRINK':re.to(X.dtype)}
                for name,z in new.items():
                    bank=baseline.clone();bank[unseen]=normalized(z)
                    ss[name]=Q@bank.T
                # Privileged independent reference directions are used ONLY
                # for post-hoc assessment; never in fit, shrink or scores.
                for j,cl in enumerate(unseen):
                    row=dict(fold=f,repeat=r,class_id=int(cl),visual_noise=float(v[j]),
                        prior_risk=float(risk),alpha=float(alpha[j]),
                        residual_risk=float(resrisk),residual_alpha=float(ra[j]),
                        residual_fixed_alpha=float(fa[j]),
                        prior_cosine_ref=float((normalized(h[j:j+1].to(X.dtype))[0]*pref[cl]).sum()),
                        residual_prior_cosine_ref=float((normalized(rh[j:j+1].to(X.dtype))[0]*pref[cl]).sum()),
                        prior_mse_independent=float((h[j]-Z[independent[j]].double().mean(0)).square().sum()),
                        residual_prior_mse_independent=float((rh[j]-Z[independent[j]].double().mean(0)).square().sum()),
                        prior_visual_cos=float((normalized(h[j:j+1].to(X.dtype))[0]*baseline[cl]).sum()),
                        cosine_B0_ref=float((baseline[cl]*pref[cl]).sum()))
                    for name,z in new.items():
                        row['cosine_'+name+'_ref']=float((normalized(z[j:j+1])[0]*pref[cl]).sum())
                    estimate_rows.append(row)
                for name,s in ss.items():
                    if not torch.isfinite(s).all():raise ValueError('Nonfinite scores')
                    if name!='B2' and not torch.allclose(s[:,seen],s0[:,seen],atol=1e-6,rtol=1e-5):
                        raise ValueError('Old class logits unexpectedly changed')
                old=ref[f'f{f}_A1_mixed5_r{r}']
                ok0=s0.argmax(1).cpu().numpy()==yy
                for name,s in ss.items():
                    v=s.cpu().numpy()
                    data,pr,_=summarize_scores(v,yy,seen,unseen,blocks,'mixed5')
                    extra=extra_stats(v,yy,seen,unseen,blocks)
                    for row,ex in zip(data,extra):
                        if row['group']!=ex['group']:raise ValueError('Group mismatch')
                        rows.append(dict(fold=f,repeat=r,method=name,**row,**{k:a for k,a in ex.items() if k!='group'}))
                    preds[f'f{f}_{name}_r{r}']=pr.astype(np.int16)
                    ok=pr==yy
                    for g,ids in [('seen',seen),('unseen',unseen)]:
                        mask=np.isin(yy,ids)
                        paired.append(dict(fold=f,repeat=r,method=name,group=g,n=int(mask.sum()),
                            rescued=int((ok&~ok0&mask).sum()),harmed=int((~ok&ok0&mask).sum())))
                    if name=='B0':checks.append(dict(fold=f,repeat=r,agreement=float((pr==old).mean())))
                for c,row in enumerate(diag):
                    moments.append(dict(fold=f,repeat=r,class_id=c,group='unseen' if c in unseen else 'seen',**row))
                for c,extra_ids in zip(unseen,independent):
                    direction.append(dict(fold=f,repeat=r,class_id=int(c),reference_count=len(extra_ids),
                        cosine_5_vs_independent=float((baseline[c]*pref[c]).sum()),
                        cosine_15_vs_reference=float((p15[c]*pref[c]).sum()),
                        cosine_5_vs_15=float((baseline[c]*p15[c]).sum()),
                        scale_R=float(scale[c])))
            print(dataset,'fold',f,[(m,round(np.mean([r['accuracy'] for r in rows if r['fold']==f and r['method']==m and r['group']=='unseen']),3)) for m in METHODS],flush=True)
            write_csv(out/'evaluation.csv',rows);write_csv(out/'reference_agreement.csv',checks)
    summary,fold_rows=aggregate(rows,dataset)
    for table in (summary,fold_rows):
        for row in table:
            refrow=next(r for r in table if r['method']=='SHRINK' and r['group']==row['group'] and r.get('fold')==row.get('fold'))
            for k in ('accuracy','within_accuracy','full_group_accuracy','cross_group_error','mean_margin'):
                row[k+'_delta_SHRINK']=row[k]-refrow[k]
    write_csv(out/'summary.csv',summary);write_csv(out/'fold_summary.csv',fold_rows)
    write_csv(out/'moments.csv',moments);write_csv(out/'direction.csv',direction);write_csv(out/'paired_effects.csv',paired)
    write_csv(out/'prior_fit.csv',prior_rows);write_csv(out/'estimation.csv',estimate_rows)
    np.savez_compressed(out/'predictions.npz',y=yy,query_train_indices=orig[qix],**preds)
    minimum=min(r['agreement'] for r in checks)
    if minimum<.999:raise ValueError('Archived A1 baseline mismatch')
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,min_reference_agreement=minimum)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    rng=np.random.default_rng(1);y=np.repeat(np.arange(10),30)
    Z=normalized(torch.from_numpy((np.eye(10)[y]+.2*rng.normal(size=(len(y),10))).astype(np.float32)))
    blocks,pools,queries=partition(y,10,1)
    unseen=np.sort(blocks[0]);seen=np.sort(blocks[1:].ravel())
    orders=[rng.permutation(p) for p in pools]
    p,p15,pref,scale,diag,support,nested,ind=banks(Z,orders,pools,seen,unseen)
    assert torch.equal(p15[seen],p[seen]) and torch.equal(pref[seen],p[seen])
    assert all(not np.intersect1d(support[c],ix).size for c,ix in zip(unseen,ind))
    assert all(len(nested[c])==15 for c in unseen)
    assert (scale>=1-1e-6).all() and (scale<=2**.5+1e-6).all()
    qix=np.concatenate(queries);s=(normalized(Z[qix])@p.T).numpy()
    extra=extra_stats(s,y[qix],seen,unseen,blocks)
    assert all(0<=a['correct_within_lost_cross_pct']<=a['full_group_accuracy'] for a in extra)
    t=torch.eye(10,dtype=torch.float64)
    h=2*t+.3
    b,shift=affine_fit(t,h)
    torch.testing.assert_close(b,torch.tensor(2.,dtype=torch.float64))
    torch.testing.assert_close(shift,torch.full((10,),.3,dtype=torch.float64))
    m=torch.eye(2,dtype=torch.float64);prior=torch.flip(m,[1])
    v=torch.tensor([0.,2.],dtype=torch.float64)
    e,a=shrink(m,v,prior,torch.tensor(2.,dtype=torch.float64))
    torch.testing.assert_close(a,torch.tensor([0.,.5],dtype=torch.float64))
    torch.testing.assert_close(e[1],torch.tensor([.5,.5],dtype=torch.float64))
    e,a=shrink(m,v,prior,torch.tensor(0.,dtype=torch.float64))
    assert torch.isfinite(e).all() and a.tolist()==[0.,1.]
    # A pure affine target requires no additional correction.
    fit=residual_fit(t,2*t+.3)
    torch.testing.assert_close(residual_predict(t,fit),2*t+.3)
    assert float(fit[3].norm())<1e-10
    # Direction-specific residuals are fitted without a separate optimizer.
    target=t.clone();target[:,0]*=3
    fit=residual_fit(t,target)
    assert float(fit[3].norm())>0
    beta,shift=affine_fit(t,target)
    assert float((residual_predict(t,fit)-target).square().sum())<float((beta*t+shift-target).square().sum())
    assert torch.isfinite(residual_predict(t[:2],fit)).all()
    print('Original shrinkage / residual ridge / affine identity / independent supports PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--data-root',default=None)
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--reference-root',default='output/native_fscil_support_training')
    p.add_argument('--reference-run',default=None)
    p.add_argument('--output',default='output/native_fscil_residual_prior')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and (args.data_root or args.reference_run):p.error('Single dataset required for --data-root/--reference-run')
        summary=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:summary.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,summary);print('Combined summary:',path,flush=True)
