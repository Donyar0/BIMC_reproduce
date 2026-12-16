"""S5-S8: uncertainty-aware normalization, discriminative semantic metric,
structured visual residuals, and fusion calibration. Frozen CLIP FSCIL.
Only seen class means/counts/scalar scatter and shared base covariance retained.
All grids and combined choices selected on base pseudo-incremental validation.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,DATASETS
from scripts.eval_semantic_subspace_fscil import (norm,avg,acc,atomic,span,projection,
    pair_margin,strongest,label_check,bimc_settings,encode_bimc_text)
from datasets.data_manager import DatasetManager

EPS=1e-12

def class_stats(z):
    m=z.mean(0)
    # Scalar unbiased within-class scatter, no historical feature replay.
    tr=float(np.sum((z-m)**2)/max(len(z)-1,1))
    return m,len(z),tr

def covariance(x,groups):
    D=x.shape[1];S=np.zeros((D,D),np.float64);df=0
    for j in groups:
        z=x[j].astype(np.float64);z-=z.mean(0)
        S+=z.T@z;df+=max(len(j)-1,0)
    S/=max(df,1)
    return S.astype(np.float32)

def confidence(s):
    if s.shape[1]<2:return np.zeros(len(s),np.float32)
    top=np.partition(s,-2,axis=1)[:,-2:]
    # Centered score RMS is query-specific, uses no other test images.
    scale=np.sqrt(np.mean((s-s.mean(1,keepdims=True))**2,axis=1))
    return np.maximum(top[:,1]-top[:,0],0)/np.maximum(scale,1e-6)

def readouts(q,means,counts,traces,S,t,base,score,seed,visual_override=None):
    """Train/support statistics only. q may be a single test image.
    Return visual score candidates, auxiliary diagnostic arrays, text scores.
    """
    v=norm(means) if visual_override is None else norm(visual_override)
    U,_=span(t);Ud,_=span(t-t.mean(0))
    Q=q@U;V=v@U
    tv=score(q,t)
    visual={'visual':score(q,v)}
    def add(name,z,b):
        visual[name]=score(norm(z),norm(b))
    add('S0',Q,V)
    add('S1',q@Ud,v@Ud)
    qp=projection(q,U);vp=projection(v,U);qr=q-qp;vr=v-vp
    add('S2_0.1',qp+.1*qr,vp+.1*vr)
    # S5: projected mean uncertainty from pooled BASE covariance shape
    # and class-specific total scatter, shrunk toward shared base trace.
    # For normalized mean v, divide noise by squared unnormalized mean norm.
    # This is a first-order plug-in proxy, not a posterior variance theorem.
    prior=max(float(np.trace(S)),EPS)
    # n-1 degrees of freedom + 10 pseudo degrees of freedom.
    scatter=((counts-1)*traces+10*prior)/(counts-1+10)
    projected_trace=max(float(np.trace(U.T@S@U)),EPS)
    unc=projected_trace*(scatter/prior)/np.maximum(counts*np.sum(means**2,1),EPS)
    energy=np.sum(V**2,1);den=np.sqrt(np.maximum(energy,EPS))
    raw=score(norm(Q),V)
    # All rows share the same query normalization; compare denominator controls.
    for gamma in (.5,1.,2.,4.):
        visual[f'S5_unc_{gamma:g}']=raw/np.sqrt(np.maximum(energy+gamma*unc,EPS))[None,:]
    # Class-agnostic ridge and count-only uncertainty controls.
    for frac in (.05,.2):
        visual[f'S5_ridge_{frac:g}']=raw/np.sqrt(np.maximum(energy+frac*np.median(energy),EPS))[None,:]
    count_unc=projected_trace/np.maximum(counts*np.sum(means**2,1),EPS)
    visual['S5_count']=raw/np.sqrt(np.maximum(energy+count_unc,EPS))[None,:]
    # Alternative to reducing a class logit: shrink the projected visual
    # direction toward its own text prior and renormalize. Constant shrink
    # is a matched control; adaptive shrink is estimated from support noise.
    b0=norm(V);text_direction=norm(t@U)
    for gamma in (1.,4.):
        rel=energy/np.maximum(energy+gamma*unc,EPS)
        add(f'S5_prior_{gamma:g}',Q,rel[:,None]*b0+(1-rel[:,None])*text_direction)
    add('C5_constant_prior',Q,.9*b0+.1*text_direction)
    # A count-only cohort penalty is not evidence of class-specific
    # reliability; compare against within-cohort mean uncertainty.
    cohort_unc=unc.copy()
    for start,stop in ((0,base),(base,len(v))):
        if stop>start:cohort_unc[start:stop]=unc[start:stop].mean()
    visual['C5_cohort_unc']=raw/np.sqrt(np.maximum(energy+cohort_unc,EPS))[None,:]
    # Permute uncertainty within base/novel cohorts, preserving shot distribution.
    rng=np.random.default_rng(seed+550)
    perm=np.arange(len(v))
    for a,b in ((0,base),(base,len(v))):
        perm[a:b]=rng.permutation(perm[a:b])
    visual['C5_shuffled_unc']=raw/np.sqrt(np.maximum(energy+unc[perm],EPS))[None,:]
    # S6: improve discriminative metric with regularized within-class base scatter.
    # In the difference space, no direction solely common to all text prototypes.
    for tag,P in [('span',U),('diff',Ud)]:
        zz=q@P;bb=v@P
        e,E=np.linalg.eigh(P.T@S@P)
        e=np.maximum(e,0);scale=max(float(e.mean()),EPS)
        for ridge in (.2,1.):
            w=(e+ridge*scale)**(-.5)
            add(f'S6_{tag}_{ridge:g}',(zz@E)*w,(bb@E)*w)
        # Mild whitening, half the exponent of standard whitening.
        w=(e+.2*scale)**(-.25)
        add(f'S6_{tag}_mild',(zz@E)*w,(bb@E)*w)
    # S7: between-class residual structure. Centered seen means only.
    # Estimate noise level of each residual mean using base scatter, count,
    # and scalar scatter; spectral shrink weights are heuristic.
    residual=vr-vr.mean(0)
    _,sv,vt=np.linalg.svd(residual,full_matrices=False)
    valid=sv>max(float(sv[0])*1e-5,EPS)
    W=vt[valid].T;sv=sv[valid]
    if W.shape[1]:
        # Orthogonalize numerically against text subspace.
        W=W-U@(U.T@W)
        W=np.linalg.qr(W,mode='reduced')[0]
        for rank in (8,32):
            k=min(rank,W.shape[1]);P=W[:,:k]
            # Compare residual directions selected from class means vs the
            # same number of random orthogonal residual directions.
            rz=rng.standard_normal((q.shape[1],k)).astype(np.float32)
            rz-=U@(U.T@rz);R=np.linalg.qr(rz,mode='reduced')[0]
            for amp in (.25,.5):
                add(f'S7_rank{rank}_{amp:g}',np.concatenate([Q,amp*(q@P)],1),np.concatenate([V,amp*(v@P)],1))
                add(f'C7_random{rank}_{amp:g}',np.concatenate([Q,amp*(q@R)],1),np.concatenate([V,amp*(v@R)],1))
        # Noise threshold based on expected residual noise summed over classes.
        # Each component has direction-specific within-class noise estimate.
        noise_scale=np.sum(scatter/prior/np.maximum(counts*np.sum(means**2,1),EPS))
        noise=np.maximum(np.sum(W*(S@W),axis=0),0)*noise_scale
        signal=np.maximum(sv**2-noise,0)
        gain=np.sqrt(signal/np.maximum(sv**2,EPS))
        for amp in (.5,1.):
            add(f'S7_shrink_{amp:g}',np.concatenate([Q,amp*(q@W)*gain],1),np.concatenate([V,amp*(v@W)*gain],1))
    # uniform residual counterpart, no rank selection
    for amp in (.25,.5):
        add(f'C7_uniform_{amp:g}',qp+amp*qr,vp+amp*vr)
    diagnostics=dict(energy=energy,uncertainty=unc,reliability=energy/np.maximum(energy+unc,EPS),
        scatter=scatter,counts=counts,rank=U.shape[1],residual_rank=W.shape[1])
    # Keep candidate identities fixed even in a degenerate zero-residual case.
    for rank in (8,32):
        for amp in (.25,.5):
            for prefix in ('S7_rank','C7_random'):
                visual.setdefault(f'{prefix}{rank}_{amp:g}',visual['S0'])
    for amp in (.5,1.):
        visual.setdefault(f'S7_shrink_{amp:g}',visual['S0'])
    return visual,tv,diagnostics

def fusion_grid(v,t):
    # Fixed weights; and per-query confidence gate. No test set statistics.
    result={'visual':v,'equal':(v+t)/2}
    for w in (.25,.65,.8):
        result[f'fixed_{w:g}']=w*v+(1-w)*t
    # Confidence gaps normalized by within-query class score RMS.
    # Gates only when the two branches disagree, with bounded visual weights.
    cv=confidence(v);ct=confidence(t)
    diff=np.clip(cv-ct,-10,10)
    disagree=v.argmax(1)!=t.argmax(1)
    for strength in (.5,1.):
        w=.5+.3*np.tanh(strength*diff)
        w=np.where(disagree,w,.5)
        result[f'gate_{strength:g}']=w[:,None]*v+(1-w[:,None])*t
    # Margin-scale normalization is a separate control, not combined by default.
    def standard(s):
        z=s-s.mean(1,keepdims=True)
        return z/np.maximum(np.sqrt(np.mean(z*z,axis=1,keepdims=True)),1e-6)
    result['scale_equal']=(standard(v)+standard(t))/2
    return result

def base_fold(x,y,t,B,seed,fold,score):
    rng=np.random.default_rng(seed+510+fold)
    order=rng.permutation(B);nold=max(2,2*B//3)
    stats=[];query=[];labels=[];old=[]
    for c,orig in enumerate(order):
        ids=rng.permutation(np.flatnonzero(y==orig))
        nv=min(20,max(2,len(ids)//5),len(ids)-5)
        if nv<1:raise RuntimeError('insufficient base pseudo samples')
        hold=ids[:nv];sup=ids[nv:] if c<nold else ids[nv:nv+5]
        stats.append(class_stats(x[sup]));query.append(x[hold]);labels.extend([c]*len(hold))
        if c<nold:old.append(sup)
    m=np.stack([s[0] for s in stats]);n=np.array([s[1] for s in stats]);tr=np.array([s[2] for s in stats])
    S=covariance(x,old);q=np.concatenate(query);yy=np.asarray(labels)
    vis,txt,_=readouts(q,m,n,tr,S,t[order],nold,score,seed+fold)
    return vis,txt,yy,nold

def metrics(s,y,B):
    pred=s.argmax(1);ok=pred==y
    ba=acc(ok[y<B]);na=acc(ok[y>=B])
    h=2*ba*na/max(ba+na,EPS) if (y>=B).any() else np.nan
    return dict(acc=acc(ok),base_acc=ba,novel_acc=na,harmonic=h)

def select_base(x,y,t,B,a,score):
    # Three fixed selection folds and two held-out pseudo-task folds as
    # a robustness audit (not independent classes; no novel/test labels).
    folds=[base_fold(x,y,t,B,a.seed,f,score) for f in range(5)]
    records=[];merits={}
    def log(f,name,s,yy,b):
        r=metrics(s,yy,b);records.append(dict(fold=f,phase='select' if f<3 else 'audit',method=name,**r))
        if f<3:merits.setdefault(name,[]).append(r['harmonic'])
    for f,(vis,txt,yy,b) in enumerate(folds):
        for name,v in vis.items():
            log(f,name+'__equal',(v+txt)/2,yy,b)
            log(f,name+'__visual',v,yy,b)
    families={}
    for family in ('S5','S6','S7'):
        candidates=[k for k in merits if k.startswith(family+'_') and k.endswith('__equal') and len(merits[k])==3]
        if not candidates:raise RuntimeError('missing family '+family)
        families[family]=max(candidates,key=lambda k:avg(merits[k])).split('__')[0]
    # Stage 1 selects visual readout under equal fusion; includes strong S0/S1/S2.
    names=['S0','S1','S2_0.1']+list(families.values())
    selected_visual=max(names,key=lambda k:avg(merits[k+'__equal']))
    # Stage 2 calibrates score fusion only on the selected visual readout;
    # also calibrate original S0 as a strong fusion-only control.
    fusion_choices={}
    for tag,name in [('S0','S0'),('selected',selected_visual)]+list(families.items()):
        for f,(vis,txt,yy,b) in enumerate(folds):
            for key,s in fusion_grid(vis[name],txt).items():
                log(f,'S8_'+tag+'__'+key,s,yy,b)
        ks=[k for k in merits if k.startswith('S8_'+tag+'__') and len(merits[k])==3]
        fusion_choices[tag]=max(ks,key=lambda k:avg(merits[k])).split('__')[1]
    return families,selected_visual,fusion_choices,records

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);label_check(dm,ds)
    cache=features(dm,cfg,a);x,ty,q,y,t=[cache[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    C,D=t.shape;B=len(dm.class_index_in_task[0]);ends=[int(j[-1])+1 for j in dm.class_index_in_task]
    assert np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(C))
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True);device=torch.device(a.device)
    def score(q,b):
        return (torch.as_tensor(q,dtype=torch.float32,device=device)@torch.as_tensor(b,dtype=torch.float32,device=device).T).cpu().numpy()
    families,best,fc,cal=select_base(x,ty,t[:B],B,a,score)
    atomic(out/'base_validation.csv',cal)
    print(ds,'base choices',families,best,fc,flush=True)
    bcfg,binfo=bimc_settings(cfg,a)
    print(ds,'BiMC config:',binfo,flush=True)
    if bcfg is not None:bt,bd=encode_bimc_text(dm,bcfg,a)
    rows=[];classes=[];audit=[];conflicts=[];mem=[]
    for seed in range(a.seed,a.seed+a.repeats):
        if a.support_order=='repo':
            rng=np.random.RandomState(seed);orders=[]
            for c in range(C):
                ids=np.flatnonzero(ty==c);n=cfg.DATASET.NUM_BASE_SHOT if c<B else cfg.DATASET.NUM_INC_SHOT
                orders.append(ids if n==-1 or n>len(ids) else rng.choice(ids,n,replace=False))
        else:
            orders=sample_orders(ty,C,seed)
            orders=[j if c<B and cfg.DATASET.NUM_BASE_SHOT==-1 else j[:cfg.DATASET.NUM_BASE_SHOT if c<B else cfg.DATASET.NUM_INC_SHOT] for c,j in enumerate(orders)]
        assert all(len(j)==5 for j in orders[B:])
        S=covariance(x,orders[:B])
        stats=[];calibrated=[];prev_end=0;previous={}
        for session,end in enumerate(ends):
            for c in range(prev_end,end):
                m,n,tr=class_stats(x[orders[c]]);stats.append((m,n,tr))
                if bcfg is not None:
                    v=norm(m[None])[0]
                    if c>=B:
                        vb=norm(np.stack([s[0] for s in stats[:B]]))
                        w=(v@vb.T)*bcfg.TRAINER.BiMC.TAU;w=np.exp(w-w.max());w/=w.sum()
                        lam=bcfg.TRAINER.BiMC.LAMBDA_I
                        v=norm(((1-lam)*v+lam*norm((w@vb)[None])[0])[None])[0]
                    calibrated.append(v)
            m=np.stack([s[0] for s in stats]);n=np.array([s[1] for s in stats]);tr=np.array([s[2] for s in stats])
            ids=np.flatnonzero(y<end);yy=y[ids];qq=q[ids];ts=t[:end]
            vis,txt,d=readouts(qq,m,n,tr,S,ts,B,score,seed)
            scores={'text':txt,'plain_fusion':(vis['visual']+txt)/2}
            for name,v in vis.items():
                scores[name+'__visual']=v;scores[name+'__equal']=(v+txt)/2
            for family,name in families.items():scores['selected_'+family]=scores[name+'__equal']
            scores['selected_visual_equal']=scores[best+'__equal']
            for tag,name in [('S0','S0'),('selected',best)]+list(families.items()):
                grid=fusion_grid(vis[name],txt)
                for key,s in grid.items():scores['S8_'+tag+'__'+key]=s
                scores['selected_S8_'+tag]=grid[fc[tag]]
            if bcfg is not None:
                vc=np.stack(calibrated);beta=bcfg.DATASET.BETA;lam=bcfg.TRAINER.BiMC.LAMBDA_T
                tc=(1-lam)*bt[:end]+lam*bd[:end];tt=score(qq,tc)
                scores['BiMC_noensemble_cached']=score(qq,norm(beta*tc+(1-beta)*vc))
                # Same original beta, same text branch, same calibrated visual
                # prototypes; S5 uncertainty is based on RAW support statistics,
                # so transferred uncertainty is only a heuristic here.
                bv,_,_=readouts(qq,m,n,tr,S,ts,B,score,seed,visual_override=vc)
                for name in dict.fromkeys(['visual','S0','S1',best]+list(families.values())):
                    scores['BiMC_split_'+name]=beta*tt+(1-beta)*bv[name]
            baseline=scores['plain_fusion'];ref=scores['S0__equal']
            ok0=baseline.argmax(1)==yy;ok1=ref.argmax(1)==yy
            r=strongest(ref,yy);mv=pair_margin(vis['S0'],yy,r);mt=pair_margin(txt,yy,r)
            selected_s5_pred=scores['selected_S5'].argmax(1)
            for c in range(end):
                use=yy==c
                audit.append(dict(seed=seed,session=session,class_id=c,cohort='base' if c<B else 'novel',
                    n_support=int(n[c]),projected_energy=float(d['energy'][c]),uncertainty=float(d['uncertainty'][c]),
                    reliability=float(d['reliability'][c]),scatter=float(d['scatter'][c]),
                    S0_acc=acc(ok1[use]),S5_acc=acc(selected_s5_pred[use]==c)))
                for tag,name in [('S0','S0'),('selected',best)]:
                    v=vis[name];pv=v.argmax(1);pt=txt.argmax(1)
                    ss=scores['selected_S8_'+tag];p=ss.argmax(1)
                    disagree=pv!=pt;cv=confidence(v);ct=confidence(txt)
                    conflicts.append(dict(seed=seed,session=session,class_id=c,readout=tag,n=int(use.sum()),
                        disagree=acc(disagree[use]),visual_only_correct=acc(((pv==yy)&(pt!=yy))[use]),
                        text_only_correct=acc(((pt==yy)&(pv!=yy))[use]),
                        visual_correct_fusion_wrong=acc((p!=yy)[use&(pv==yy)]),
                        fusion_rescue_visual_errors=acc((p==yy)[use&(pv!=yy)]),
                        visual_confidence=avg(cv[use]),text_confidence=avg(ct[use]),
                        S0_visual_margin=avg(mv[use]),text_margin=avg(mt[use])))
            for name,s in scores.items():
                if not np.isfinite(s).all():raise RuntimeError('nonfinite '+name)
                pred=s.argmax(1);ok=pred==yy
                row=dict(seed=seed,session=session,classes=end,method=name,**metrics(s,yy,B),
                    novel_to_base=acc(pred[yy>=B]<B),base_to_novel=acc(pred[yy<B]>=B),
                    rescue=acc(ok[~ok0]),harm=acc(~ok[ok0]),
                    rescue_vs_S0=acc(ok[~ok1]),harm_vs_S0=acc(~ok[ok1]))
                if session and name in previous:
                    old=yy<prev_end;old_ok=previous[name][ids[old]]==yy[old]
                    row['old_correct_to_wrong']=acc(~ok[old][old_ok])
                    row['old_wrong_to_correct']=acc(ok[old][~old_ok])
                rows.append(row)
                for c in range(end):
                    use=yy==c
                    classes.append(dict(seed=seed,session=session,class_id=c,method=name,n=int(use.sum()),
                        cohort='base' if c<B else 'novel',acc=acc(ok[use]),gain_vs_S0=acc(ok[use])-acc(ok1[use]),
                        rescue_vs_S0=acc(ok[use&~ok1]),harm_vs_S0=acc(~ok[use&ok1])))
                pp=np.full(len(y),-1,np.int16);pp[ids]=pred;previous[name]=pp
            mem.append(dict(seed=seed,session=session,classes=end,text_rank=int(d['rank']),residual_rank=int(d['residual_rank']),
                class_stats_bytes=int(m.nbytes+n.nbytes+tr.nbytes),base_cov_bytes=int(S.nbytes),text_bytes=int(ts.nbytes)))
            print(ds,'seed',seed,'session',session,'S0',round(acc(ok1),2),'S5',round(acc(scores['selected_S5'].argmax(1)==yy),2),
                'S6',round(acc(scores['selected_S6'].argmax(1)==yy),2),'S7',round(acc(scores['selected_S7'].argmax(1)==yy),2),
                'combined',round(acc(scores['selected_S8_selected'].argmax(1)==yy),2),flush=True)
            atomic(out/'sessions.csv',rows);atomic(out/'class_audit.csv',classes);atomic(out/'reliability.csv',audit)
            atomic(out/'fusion_conflicts.csv',conflicts);atomic(out/'memory.csv',mem)
            prev_end=end
        np.savez_compressed(out/f'support_ids_seed{seed}.npz',**{f'c{c}':j for c,j in enumerate(orders)})
    summary=[]
    for seed in range(a.seed,a.seed+a.repeats):
        for name in sorted(set(r['method'] for r in rows)):
            rr=[r for r in rows if r['seed']==seed and r['method']==name]
            if not rr:continue
            f=rr[-1];summary.append(dict(seed=seed,method=name,final=f['acc'],avg=avg([r['acc'] for r in rr]),
                final_base=f['base_acc'],final_novel=f['novel_acc'],final_harmonic=f['harmonic'],
                novel_to_base=f['novel_to_base'],base_to_novel=f['base_to_novel']))
    atomic(out/'summary.csv',summary)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),families=families,selected_visual=best,fusion_choices=fc,
        bimc_config=binfo,bimc_resolved_config=bcfg.dump() if bcfg is not None else None,session_ends=ends,
        class_names=list(dm.class_names),notes=[
        'Strict seen-only classifier construction; offline global CLIP cache reused.',
        'Same support sampling as S0-S4. No additional novel labels or old support replay.',
        'Shared base covariance and class mean/count/scalar scatter retained.',
        'S5 uncertainty is an approximate plug-in variance, S7 shrinkage heuristic.',
        'S6 uses within-class base covariance, regularized metric in text span.',
        'Five pseudo-task folds share base classes; first three select, last two audit, no test labels.',
        'Selected visual readout and selected fusion only; grid maxima exploratory.',
        'S5 count control includes raw mean norm; cohort and shuffled controls distinguish class-specific effects.',
        'First three base folds use the same seed policy as S0-S4; later folds can overlap in samples/classes.',
        'BiMC cached FP32 algebra, not an exact original Runner execution; original beta fixed.',
        'BiMC transferred S5 uncertainty uses raw support statistics, not calibrated covariance.']),indent=2))
    print(ds,'S5-S8 complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--support-order',choices=('repo','nested'),default='repo')
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/semantic_subspace_s5_s8')
    p.add_argument('--bimc-cfg',default=None);p.add_argument('--skip-bimc',action='store_true')
    a=p.parse_args()
    if min(a.batch,a.repeats)<1:p.error('positive counts required')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
