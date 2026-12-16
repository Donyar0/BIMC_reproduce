"""S6 mechanism audit: isolate space, covariance, orientation, normalization,
and base-to-novel transfer. No new method or test-based hyperparameter selection.
Run from repository root. Only offline global CLIP cache is reused.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,DATASETS
from scripts.eval_semantic_subspace_fscil import norm,avg,acc,atomic,span,strongest,pair_margin,label_check
from scripts.eval_semantic_subspace_s5_s8 import covariance
from datasets.data_manager import DatasetManager

EPS=1e-12
# EXACT previous base-validation-selected S6; frozen before this audit.
SETTINGS={'cifar100':('span',.2,.5),'cub200':('diff',.2,.25),'miniimagenet':('span',.2,.5)}

def metric_weights(S,ridge,power):
    e,E=np.linalg.eigh((S+S.T)/2);e=np.maximum(e,0)
    w=(e+ridge*max(float(e.mean()),EPS))**(-power)
    # Global metric scale cancels in cosine; mean squared weight = 1 for
    # meaningful raw numerator/denominator counterfactual comparisons.
    w=w/np.sqrt(np.mean(w*w))
    return e,E,w

def cos_score(q,v,score):
    return score(norm(q),norm(v))

def audit_readouts(q,v,t,S,T,ridge,power,tag,score,seed):
    D=t.shape[1];U,_=span(t);Ud,_=span(t-t.mean(0))
    P=U if tag=='span' else Ud
    rng=np.random.default_rng(seed+961)
    R=np.linalg.qr(rng.standard_normal((D,P.shape[1])))[0].astype(np.float32)
    Uv,_=span(v)
    results={};projectors={'full':None,'span':U,'diff':Ud,'random':R,'visualspan':Uv}
    for name,J in projectors.items():
        z=q if J is None else q@J;b=v if J is None else v@J
        A=S if J is None else J.T@S@J
        results[name+'_identity']=cos_score(z,b,score)
        e,E,w=metric_weights(A,ridge,power)
        results[name+'_within']=cos_score((z@E)*w,(b@E)*w,score)
    z=q@P;b=v@P;A=P.T@S@P
    e,E,w=metric_weights(A,ridge,power)
    Z=z@E;V=b@E
    ref=results[tag+'_identity'];target=results[tag+'_within']
    results['matched_identity']=ref;results['S6_exact']=target
    # Same subspace and same covariance regularization; only covariance type
    # changes. Total covariance also contains between-class variation.
    _,Et,wt=metric_weights(P.T@T@P,ridge,power)
    results['total_cov']=cos_score((z@Et)*wt,(b@Et)*wt,score)
    # Exact same eigenvalues and weight spectrum; disrupt alignment only.
    for k in range(3):
        O=np.linalg.qr(rng.standard_normal((len(e),len(e))))[0].astype(np.float32)
        results[f'rotated_{k}']=cos_score((z@O)*w,(b@O)*w,score)
        perm=w[rng.permutation(len(w))]
        results[f'permuted_{k}']=cos_score(Z*perm,V*perm,score)
    results['reversed']=cos_score(Z*w[::-1],V*w[::-1],score)
    # Diagonal covariance depends on text SVD coordinate basis; tests whether
    # covariance correlations are needed, not a basis-independent operation.
    _,Ed,wd=metric_weights(np.diag(np.diag(A)),ridge,power)
    results['diagonal_cov']=cos_score((z@Ed)*wd,(b@Ed)*wd,score)
    # Same full metric, then project into the original text subspace.
    # Not equivalent to projection followed by within-subspace whitening.
    _,Ef,wf=metric_weights(S,ridge,power)
    Awhite=(Ef*wf)@Ef.T
    results['whiten_then_project']=cos_score(q@Awhite@P,v@Awhite@P,score)
    # Match the entire weight spectrum while varying strength; identity is
    # power=0, previous S6 is power=.25/.5. No selection on test.
    for exponent in (.125,.25,.5):
        _,_,ww=metric_weights(A,ridge,exponent)
        results[f'power_{exponent:g}']=cos_score(Z*ww,V*ww,score)
    # Exact factorial split of weighted numerator and two normalizers.
    n0=score(Z,V);n1=score(Z*w,V*w)
    q0=np.maximum(np.linalg.norm(Z,axis=1),EPS);v0=np.maximum(np.linalg.norm(V,axis=1),EPS)
    q1=np.maximum(np.linalg.norm(Z*w,axis=1),EPS);v1=np.maximum(np.linalg.norm(V*w,axis=1),EPS)
    def divide(n,a,b):return n/a[:,None]/b[None,:]
    for ni,N in enumerate((n0,n1)):
        for qi,Q in enumerate((q0,q1)):
            for vi,B in enumerate((v0,v1)):
                results[f'factor_N{ni}Q{qi}V{vi}']=divide(N,Q,B)
    assert np.allclose(results['factor_N0Q0V0'],ref,atol=2e-5)
    assert np.allclose(results['factor_N1Q1V1'],target,atol=2e-5)
    # Counterfactual fusion-scale control, independent per query.
    def rms(s):return np.sqrt(np.mean((s-s.mean(1,keepdims=True))**2,axis=1,keepdims=True))
    results['S6_scale_matched']=target*rms(ref)/np.maximum(rms(target),1e-6)
    return results,(P,e,E,w,Z,V,q0,v0,q1,v1)

def base_total(x,groups):
    z=x[np.concatenate(groups)].astype(np.float64);z-=z.mean(0)
    return (z.T@z/max(len(z)-1,1)).astype(np.float32)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);label_check(dm,ds)
    data=features(dm,cfg,a);x,ty,q,y,t=[data[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    C,D=t.shape;B=len(dm.class_index_in_task[0]);ends=[int(j[-1])+1 for j in dm.class_index_in_task]
    assert np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(C))
    tag,ridge,power=SETTINGS[ds];device=torch.device(a.device)
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    def score(q,v):
        return (torch.as_tensor(q,dtype=torch.float32,device=device)@torch.as_tensor(v,dtype=torch.float32,device=device).T).cpu().numpy()
    rows=[];classes=[];pairs=[];bands=[];covrows=[];transfer=[];references=[];competition=[]
    def metrics(name,s,yy,B,seed,session,mode,ref):
        p=s.argmax(1);ok=p==yy;good=ref.argmax(1)==yy
        ba=acc(ok[yy<B]);na=acc(ok[yy>=B])
        rows.append(dict(seed=seed,session=session,method=name,mode=mode,acc=acc(ok),base_acc=ba,novel_acc=na,
            harmonic=2*ba*na/max(ba+na,EPS) if (yy>=B).any() else np.nan,
            novel_to_base=acc(p[yy>=B]<B),base_to_novel=acc(p[yy<B]>=B),
            rescue=acc(ok[~good]),harm=acc(~ok[good]),gain=acc(ok)-acc(good)))
        # Keep class-level records for interpretable controls, not every
        # redundant factorial/rotation replicate. All methods have session rows.
        if name not in ('matched_identity','S6_exact','full_identity','full_within','span_identity','span_within',
                        'diff_identity','diff_within','random_identity','random_within','total_cov','diagonal_cov',
                        'rotated_0','permuted_0','reversed','S6_scale_matched'):return
        for c in np.unique(yy):
            m=yy==c
            classes.append(dict(seed=seed,session=session,method=name,mode=mode,class_id=int(c),cohort='base' if c<B else 'novel',
                n=int(m.sum()),acc=acc(ok[m]),gain=acc(ok[m])-acc(good[m]),
                rescue=acc(ok[m&~good]),harm=acc(~ok[m&good])))
    for seed in range(a.seed,a.seed+a.repeats):
        # Exactly match previous repo-order support sampling.
        rng=np.random.RandomState(seed);orders=[]
        for c in range(C):
            ids=np.flatnonzero(ty==c);n=cfg.DATASET.NUM_BASE_SHOT if c<B else cfg.DATASET.NUM_INC_SHOT
            orders.append(ids if n==-1 or n>len(ids) else rng.choice(ids,n,replace=False))
        assert all(len(j)==5 for j in orders[B:])
        S=covariance(x,orders[:B]);T=base_total(x,orders[:B])
        means=[];prev=0
        for session,end in enumerate(ends):
            for c in range(prev,end):means.append(x[orders[c]].mean(0))
            v=norm(np.stack(means));ts=t[:end];ids=np.flatnonzero(y<end);yy=y[ids];qq=q[ids]
            txt=score(qq,ts)
            results,parts=audit_readouts(qq,v,ts,S,T,ridge,power,tag,score,seed)
            ref=results['matched_identity'];target=results['S6_exact']
            # All three score modes use exactly the same visual methods.
            # 0.8 included for ALL datasets as fixed fusion control.
            for mode,alpha in [('visual',1.),('equal',.5),('visual80',.8)]:
                baseline=alpha*ref+(1-alpha)*txt
                for name,z in results.items():
                    if not np.isfinite(z).all():raise RuntimeError('nonfinite '+name)
                    metrics(name,alpha*z+(1-alpha)*txt,yy,B,seed,session,mode,baseline)
            P,e,E,w,Z,V,q0,v0,q1,v1=parts
            # Exact spectral contribution to normalized cosine: each band
            # shares the SAME full metric denominator. Sum equals score.
            idxs=np.array_split(np.arange(len(e)),min(4,len(e)))
            refparts=[];s6parts=[]
            for idx in idxs:
                refparts.append(score(Z[:,idx],V[:,idx])/q0[:,None]/v0[None,:])
                s6parts.append(score(Z[:,idx]*w[idx],V[:,idx]*w[idx])/q1[:,None]/v1[None,:])
            assert np.allclose(np.sum(refparts,axis=0),ref,atol=2e-5)
            assert np.allclose(np.sum(s6parts,axis=0),target,atol=2e-5)
            # Audit test covariance is used ONLY for post-hoc measurements,
            # never as a classifier input. Pair ratios use fixed support rival.
            means_q=np.stack([Z[yy==c].mean(0) for c in range(end)])
            vars_q=np.stack([Z[yy==c].var(0,ddof=1) if np.sum(yy==c)>1 else np.zeros(len(e)) for c in range(end)])
            sim=norm(V)@norm(V).T;np.fill_diagonal(sim,-np.inf);fixed=sim.argmax(1)[yy]
            for mode,alpha in [('visual',1.),('equal',.5),('visual80',.8)]:
                base_score=alpha*ref+(1-alpha)*txt;s6_score=alpha*target+(1-alpha)*txt
                good=base_score.argmax(1)==yy;ok=s6_score.argmax(1)==yy
                pred0=base_score.argmax(1);pred1=s6_score.argmax(1)
                for source,src in [('base',yy<B),('novel',yy>=B)]:
                    for dest,dst in [('base',pred0<B),('novel',pred0>=B)]:
                        mm=src&dst&~good
                        if mm.any():
                            competition.append(dict(seed=seed,session=session,mode=mode,source=source,baseline_wrong_to=dest,
                                n=int(mm.sum()),rescued=int((mm&ok).sum()),
                                rescue_pct=acc(ok[mm]),still_wrong_to_base=acc((pred1<B)[mm&~ok]),
                                still_wrong_to_novel=acc((pred1>=B)[mm&~ok])))
                for rival_name,k in [('support_fixed',fixed),('baseline_strongest',strongest(base_score,yy))]:
                    m0=pair_margin(base_score,yy,k);m1=pair_margin(s6_score,yy,k)
                    mp0=np.stack([pair_margin(s,yy,k) for s in refparts],1)
                    mp1=np.stack([pair_margin(s,yy,k) for s in s6parts],1)
                    for c in range(end):
                        mask=yy==c
                        for subset,mm in [('all',mask),('rescue',mask&~good&ok),('harm',mask&good&~ok)]:
                            if not mm.any():continue
                            pairs.append(dict(seed=seed,session=session,mode=mode,rival_type=rival_name,class_id=c,
                                cohort='base' if c<B else 'novel',subset=subset,n=int(mm.sum()),margin_before=avg(m0[mm]),
                                margin_after=avg(m1[mm]),visual_margin_delta=avg((mp1-mp0)[mm].sum(1))))
                            for j,idx in enumerate(idxs):
                                bands.append(dict(seed=seed,session=session,mode=mode,rival_type=rival_name,class_id=c,
                                    cohort='base' if c<B else 'novel',subset=subset,band=j,n=int(mm.sum()),
                                    before=avg(mp0[mm,j]),after=avg(mp1[mm,j]),delta=avg((mp1-mp0)[mm,j]),
                                    mean_base_eigenvalue=avg(e[idx]),mean_metric_weight=avg(w[idx]**2)))
            for c in range(end):
                k=int(fixed[np.flatnonzero(yy==c)[0]])
                for j,idx in enumerate(idxs):
                    diff=means_q[c,idx]-means_q[k,idx]
                    var=(vars_q[c,idx]+vars_q[k,idx])/2
                    covrows.append(dict(seed=seed,session=session,class_id=c,cohort='base' if c<B else 'novel',
                        rival=k,band=j,n_dims=len(idx),base_variance=avg(e[idx]),test_within_variance=avg(vars_q[c,idx]),
                        test_pair_between=avg(diff**2),test_pair_variance=avg(var),
                        test_pair_fisher_ratio=float(np.sum(diff**2)/max(np.sum(var),EPS)),
                        support_pair_between=avg((V[c,idx]-V[k,idx])**2),mean_metric_weight=avg(w[idx]**2)))
            # S6 is a shared metric; examine whether 5-shot directional error
            # is reduced or amplified relative to independent remaining train
            # samples. Offline reference only, not used in classifier.
            if session==len(ends)-1:
                novel_groups=[np.setdiff1d(np.flatnonzero(ty==c),orders[c]) for c in range(B,end)]
                if all(len(j)>1 for j in novel_groups):
                    novel_cov=covariance(x,novel_groups)
                    A=P.T@S@P;N=P.T@novel_cov@P
                    # Trace-match to isolate covariance shape, same ridge/power.
                    N=N*max(float(np.trace(A)),EPS)/max(float(np.trace(N)),EPS)
                    for name,M in [('base',A),('novel_oracle',N),('mix25_oracle',.75*A+.25*N),
                                   ('mix50_oracle',.5*A+.5*N),('identity',np.eye(len(e),dtype=np.float32))]:
                        _,EE,ww=metric_weights(M,ridge,power)
                        sb=cos_score((qq@P@EE)*ww,(v@P@EE)*ww,score)
                        for mode,alpha in [('visual',1.),('equal',.5),('visual80',.8)]:
                            sp=alpha*sb+(1-alpha)*txt;ok=sp.argmax(1)==yy
                            transfer.append(dict(seed=seed,method=name,mode=mode,acc=acc(ok),base_acc=acc(ok[yy<B]),
                                novel_acc=acc(ok[yy>=B]),novel_to_base=acc(sp.argmax(1)[yy>=B]<B)))
                    vf=v.copy();vf[B:]=norm(np.stack([x[j].mean(0) for j in novel_groups]))
                    Vref=vf@P@E
                    for c in range(B,end):
                        k=int(fixed[np.flatnonzero(yy==c)[0]])
                        for name,ww in [('identity',np.ones_like(w)),('S6',w)]:
                            # Normalize class prototypes exactly as classifier.
                            h=norm(V*ww);f=norm(Vref*ww)
                            d=h[c]-h[k];d0=f[c]-f[k]
                            references.append(dict(seed=seed,class_id=c,rival=k,method=name,
                                prototype_cos=float(h[c]@f[c]),prototype_error=float(np.linalg.norm(h[c]-f[c])),
                                pair_direction_cos=float(norm(d[None])[0]@norm(d0[None])[0]),
                                pair_relative_error=float(np.linalg.norm(d-d0)/max(np.linalg.norm(d0),EPS))))
            prev=end
            print(ds,'seed',seed,'session',session,'identity',round(acc(((ref+txt)/2).argmax(1)==yy),3),
                'S6',round(acc(((target+txt)/2).argmax(1)==yy),3),flush=True)
            for fn,rr in [('sessions',rows),('class_audit',classes),('pair_margins',pairs),('band_margins',bands),
                          ('band_geometry',covrows),('transfer_oracle',transfer),('reference_error',references),('competition_errors',competition)]:
                atomic(out/(fn+'.csv'),rr)
        np.savez_compressed(out/f'support_ids_seed{seed}.npz',**{f'c{c}':j for c,j in enumerate(orders)})
    summary=[]
    for seed in range(a.seed,a.seed+a.repeats):
        for name in sorted(set(r['method'] for r in rows)):
            for mode in ('visual','equal','visual80'):
                rr=[r for r in rows if r['seed']==seed and r['method']==name and r['mode']==mode]
                if not rr:continue
                f=rr[-1];summary.append(dict(seed=seed,method=name,mode=mode,final=f['acc'],avg=avg([r['acc'] for r in rr]),
                    final_base=f['base_acc'],final_novel=f['novel_acc'],final_harmonic=f['harmonic'],
                    novel_to_base=f['novel_to_base'],base_to_novel=f['base_to_novel']))
    atomic(out/'summary.csv',summary)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),space=tag,ridge=ridge,power=power,session_ends=ends,
        notes=['Exact previous base-selected S6; no parameter search on test.',
        'All methods share support IDs, text scores and query sets.',
        'Full-space and random-space covariance use same relative ridge/power, not same spectrum; rotated and permuted controls match spectrum exactly.',
        'Factorial counterfactual scores may lie outside cosine range, visual-only query norm cannot change ranking.',
        'Band 0 is lowest within-class base covariance eigenvalues, not Fourier frequency.',
        'Test within/between statistics and independent remaining novel train covariance are OFFLINE diagnostics only.',
        'Oracle covariance never used in main sessions; reference error uses remaining train means, not population truth.']),indent=2))
    print(ds,'S6 audit complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/s6_mechanism_audit')
    a=p.parse_args()
    if a.repeats<1 or a.batch<1:p.error('positive counts required')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
