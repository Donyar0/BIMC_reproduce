"""E15-E17: local geometry, feature spectra, and image frequency.
Frozen CLIP diagnostics, not an incremental training method.
Geometry and spectral bases use TRAIN data only; full-novel reference is offline.
No large new caches. Run from repository root.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,make_bank,write_csv,DATASETS
from scripts.eval_mentor_extended import groups_and_splits,load_image,summarize
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu

EPS=1e-12
def norm(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),EPS)
def avg(z):
    return float(np.mean(z)) if np.size(z) else float('nan')
def cos(a,b):
    return float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),EPS))
def rival(s,y):
    z=s.copy();z[np.arange(len(y)),y]=-np.inf
    return z.argmax(1)
def pair(s,y,k):
    n=np.arange(len(y));return s[n,y]-s[n,k]
def basis(z,r):
    _,_,vt=np.linalg.svd(z,full_matrices=False)
    return vt[:r].T
def proj(z,u):
    return (z@u)@u.T
def tangent_distance(u,v):
    r=u.shape[1]
    return float(np.sqrt(np.clip(1-np.sum((u.T@v)**2)/r,0,1)))
def spherical(v,d,theta):
    # d is projected into the unit sphere tangent plane, NOT a proven data manifold.
    d=d-(d@v)*v
    if np.linalg.norm(d)<1e-8:return v.copy()
    return norm((np.cos(theta)*v+np.sin(theta)*norm(d))[None])[0]
def atomic_csv(path,rows):
    if not rows:return
    tmp=path.with_suffix('.tmp.csv');write_csv(tmp,rows);tmp.replace(path)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);cache=features(dm,cfg,a)
    x,ty,q,y,t=[cache[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    if ds=='miniimagenet':
        def label_order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert label_order('train')==label_order('test'),'miniImageNet mapping mismatch'
    C,D=t.shape;B=len(dm.class_index_in_task[0]);novel=np.arange(B,C)
    rng=np.random.default_rng(a.seed+1517);device=torch.device(a.device)
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    def score(z,b):
        return (torch.as_tensor(z,dtype=torch.float32,device=device)@torch.as_tensor(b,dtype=torch.float32,device=device).T).cpu().numpy()
    rank,groups,rankmask=groups_and_splits(dm,x,ty,q,y,t,B,a,score)
    audit=~rankmask;qq=q[audit];yy=y[audit];qids=np.flatnonzero(audit)
    seeds=list(range(a.seed+3,a.seed+3+a.repeats))
    orders={s:sample_orders(ty,C,s) for s in seeds}
    full,_=make_bank(x,orders[seeds[0]],B,cfg.DATASET.NUM_BASE_SHOT,-1)
    fullsim=full@full.T;np.fill_diagonal(fullsim,-np.inf)
    fixed_class=fullsim.argmax(1);fixed=fixed_class[yy]
    ref5,_=make_bank(x,orders[seeds[0]],B,cfg.DATASET.NUM_BASE_SHOT,5)
    T=score(qq,t);reference=rival((score(qq,ref5)+T)/2,yy)
    rows=[];overall=[];band_rows=[];frequency_rows=[]
    def add(exp,var,c,seed=0,**kw):
        rows.append(dict(experiment=exp,variant=var,class_id=int(c),group=groups.get(int(c),'base'),rank_acc=float(rank[c]),seed=int(seed),**kw))
    def evaluate(exp,var,s,base,seed,labels=yy,k=fixed):
        p=s.argmax(1);old=base.argmax(1);ok=p==labels;good=old==labels
        m=pair(s,labels,k);m0=pair(base,labels,k)
        for c in np.unique(labels):
            ii=labels==c;right=ii&good;wrong=ii&~good
            add(exp,var,c,seed,n=int(ii.sum()),acc=avg(ok[ii]),baseline=avg(good[ii]),
                gain=avg(ok[ii])-avg(good[ii]),rescue=avg(ok[wrong]),harm=avg(~ok[right]),
                fixed_pair_acc=avg(m[ii]>0),fixed_pair_margin=avg(m[ii]),fixed_pair_margin_change=avg((m-m0)[ii]))
        ba=avg(ok[labels<B]);na=avg(ok[labels>=B])
        overall.append(dict(experiment=exp,variant=var,seed=int(seed),acc=avg(ok),base_acc=ba,novel_acc=na,
            harmonic=2*ba*na/max(ba+na,EPS),novel_to_base=avg(p[labels>=B]<B),base_to_novel=avg(p[labels<B]>=B),
            baseline=avg(good),rescue=avg(ok[~good]),harm=avg(~ok[good])))
    def flush():
        atomic_csv(out/'class_audit.csv',rows);atomic_csv(out/'overall.csv',overall)
        atomic_csv(out/'band_contributions.csv',band_rows);atomic_csv(out/'frequency_samples.csv',frequency_rows)
    # One fixed, centered, BASE TRAIN covariance basis. No novel/test fitting.
    bx=x[ty<B];mu=bx.mean(0);xc=bx-mu
    eig,U=np.linalg.eigh(xc.T@xc/max(len(xc)-1,1))
    eig=np.maximum(eig[::-1],0);U=U[:,::-1].copy()
    splits=np.array_split(np.arange(D),a.bands)
    if len(splits)<3 or any(len(j)==0 for j in splits):raise ValueError('invalid number of bands')
    P=[U[:,j] for j in splits]
    write_csv(out/'spectrum.csv',[dict(index=i,eigenvalue=float(e),band=next(k for k,j in enumerate(splits) if i in j)) for i,e in enumerate(eig)])
    status={e:'not requested' for e in ('E15','E16','E17')}
    if 'E15' in a.experiments:
        # E15a: equal-count within-class neighborhoods. Local PCA and graph
        # measurements are geometric proxies, not intrinsic curvature estimates.
        n=min(a.geometry_samples,min(np.sum(ty==c) for c in range(C)))
        if n<10:raise RuntimeError('too few training examples for geometry')
        for rep,seed in enumerate(seeds):
            ix=[np.random.default_rng(np.random.SeedSequence([seed,c,151])).choice(np.flatnonzero(ty==c),n,replace=False) for c in range(C)]
            X=x[np.concatenate(ix)];lab=np.repeat(np.arange(C),n)
            sim=score(X,X);np.fill_diagonal(sim,-np.inf)
            for K in (5,8,12):
                K=min(K,n-2)
                glob=np.argsort(sim,axis=1)[:,-K:]
                for c in range(C):
                    Z=x[ix[c]];distance=np.sqrt(np.maximum(2-2*np.clip(Z@Z.T,-1,1),0))
                    np.fill_diagonal(distance,np.inf)
                    nn=np.argsort(distance,axis=1)[:,:K]
                    us=[];err=[];density=[];quad=[];heldout_err=[]
                    r=min(3,K-1)
                    for j in range(n):
                        local=Z[nn[j]]-Z[j]
                        u=basis(local,r);us.append(u)
                        res=local-proj(local,u)
                        # Leave the farthest neighbor out of the local fit.
                        # Fixed rank, one held-out residual, same count by class.
                        ul=basis(local[:-1],r)
                        hres=local[-1]-proj(local[-1],ul)
                        heldout_err.append(np.sum(hres**2)/max(np.sum(local[-1]**2),EPS))
                        err.append(np.sum(res**2)/max(np.sum(local**2),EPS))
                        density.append(np.mean(distance[j,nn[j]]))
                        quad.append(np.mean(np.linalg.norm(res,axis=1)/np.maximum(np.linalg.norm(local,axis=1)**2,EPS)))
                    td=[tangent_distance(us[j],us[k]) for j in range(n) for k in nn[j]]
                    # Symmetric class-local kNN graph. Disconnected pairs excluded
                    # from path ratios but their proportion reported.
                    graph=np.zeros((n,n),dtype=np.float64)
                    for j in range(n):graph[j,nn[j]]=distance[j,nn[j]]
                    graph=np.maximum(graph,graph.T)
                    geod=shortest_path(graph,directed=False)
                    off=~np.eye(n,dtype=bool);valid=off&np.isfinite(geod)&(distance>1e-8)
                    add('E15_geometry',f'knn{K}',c,seed,n=n,tangent_variation=avg(td),
                        pca_residual=avg(err),heldout_pca_residual=avg(heldout_err),local_radius=avg(density),normal_over_radius_squared=avg(quad),
                        connected_fraction=avg(np.isfinite(geod[off])),geodesic_chord_ratio=avg(geod[valid]/distance[valid]),
                        global_neighbor_mixing=avg(lab[glob[c*n:(c+1)*n]]!=c))
            print(ds,'E15 geometry seed',seed,'done',flush=True)
        # E15b: alter NOVEL classifier directions only. Base classifiers held
        # at normalized visual/text mean in all angular interventions.
        # Same angle per class for full/tangent/normal/random interventions.
        for seed in seeds:
            for shot in (5,10,20,-1):
                b,picked=make_bank(x,orders[seed],B,cfg.DATASET.NUM_BASE_SHOT,shot)
                original=(score(qq,b)+T)/2
                base=norm((b+t)/2);base[B:]=b[B:]
                s0=score(qq,base)
                evaluate('E15_move',f'{shot}_raw_fusion',original,s0,seed)
                evaluate('E15_move',f'{shot}_novel_visual',s0,s0,seed)
                for angle_mode in ('midpoint','fixed'):
                    banks={k:base.copy() for k in ('full','tangent','normal','random','toward_nearest_sample')}
                    for c in novel:
                        v=b[c];target=t[c]
                        # Local affine PCA on up to 20 seen support points nearest
                        # to the current visual prototype, projected to sphere tangent.
                        ix=picked[c];local_ix=ix[np.argsort(x[ix]@v)[-min(20,len(ix)):]]
                        local=x[local_ix]-v
                        local=local-(local@v)[:,None]*v
                        r=min(3,len(local_ix)-1)
                        u=basis(local,r)
                        d=target-(target@v)*v;dt=proj(d,u);dn=d-dt
                        ang=float(np.arccos(np.clip(v@target,-1,1)))/2
                        theta=ang if angle_mode=='midpoint' else min(a.angle,ang)
                        random=np.random.default_rng(np.random.SeedSequence([seed,c,153])).normal(size=D).astype(np.float32)
                        nearest=x[local_ix[-1]]
                        directions=dict(full=d,tangent=dt,normal=dn,random=random,toward_nearest_sample=nearest-v)
                        for name,dd in directions.items():
                            banks[name][c]=spherical(v,dd,theta)
                            actual=float(np.arccos(np.clip(v@banks[name][c],-1,1)))
                            add('E15_angle',f'{shot}_{angle_mode}_{name}',c,seed,requested_angle=theta,
                                actual_angle=actual,angle_error=abs(actual-theta),direction_norm=float(np.linalg.norm(dd)))
                        if angle_mode=='midpoint':
                            # Disjoint reference where available; full-shot has none.
                            held=np.setdiff1d(np.flatnonzero(ty==c),ix)
                            ur=None
                            if len(held)>=r+1:
                                hj=held[np.argsort(x[held]@v)[-min(20,len(held)):]]
                                l=x[hj]-v;l=l-(l@v)[:,None]*v;ur=basis(l,r)
                            add('E15_support',str(shot),c,seed,n=len(ix),
                                normal_fraction=float(np.sum(dn**2)/max(np.sum(d**2),EPS)),
                                tangent_fraction=float(np.sum(dt**2)/max(np.sum(d**2),EPS)),
                                midpoint_angle=ang,independent_tangent_distance=tangent_distance(u,ur) if ur is not None else np.nan,
                                independent_count=len(held))
                    for name,bank in banks.items():
                        evaluate('E15_move',f'{shot}_{angle_mode}_{name}',score(qq,bank),s0,seed)
                print(ds,'E15 move',seed,shot,'done',flush=True)
        status['E15']='equal-count local PCA/graph proxies; novel angular interventions, base fixed; no topology proof'
        flush()
    if 'E16' in a.experiments:
        # E16a: independently normalized band classifiers vs exact additive scores.
        # Basis is centered BASE covariance; scores themselves use original
        # uncentered features so exact decomposition includes all original terms.
        Q=[qq@u for u in P];QC=[(qq-mu)@u for u in P];TP=[t@u for u in P];FP=[full@u for u in P]
        Tparts=[score(z,b) for z,b in zip(Q,TP)]
        full_v_parts=[score(z,b) for z,b in zip(Q,FP)]
        for seed in seeds:
            # Rank-matched orthogonal random partition, same random basis across shots.
            R=np.linalg.qr(np.random.default_rng(seed+160).normal(size=(D,D)))[0].astype(np.float32)
            for shot in (1,5,10,20,-1):
                b,_=make_bank(x,orders[seed],B,cfg.DATASET.NUM_BASE_SHOT,shot)
                V=score(qq,b);G=(V+T)/2
                VP=[b@u for u in P];vparts=[score(z,p) for z,p in zip(Q,VP)]
                fparts=[(v+t0)/2 for v,t0 in zip(vparts,Tparts)]
                if not np.allclose(np.sum(vparts,axis=0),V,atol=2e-5,rtol=1e-4):raise RuntimeError('spectral visual sum mismatch')
                if not np.allclose(np.sum(fparts,axis=0),G,atol=2e-5,rtol=1e-4):raise RuntimeError('spectral fusion sum mismatch')
                evaluate('E16_classifier',f'{shot}_global',G,G,seed)
                for j,u in enumerate(P):
                    # Band normalized classifier is a new readout; raw removal
                    # preserves exact additive decomposition, no renormalization.
                    vb=score(norm(Q[j]),norm(VP[j]));tb=score(norm(Q[j]),norm(TP[j]))
                    evaluate('E16_classifier',f'{shot}_band{j}_visual',vb,G,seed)
                    evaluate('E16_classifier',f'{shot}_band{j}_fusion',(vb+tb)/2,G,seed)
                    evaluate('E16_classifier',f'{shot}_drop{j}_raw',G-fparts[j],G,seed)
                    ur=R[:,splits[j]];qr=norm(qq@ur)
                    random_score=(score(qr,norm(b@ur))+score(qr,norm(t@ur)))/2
                    evaluate('E16_classifier',f'{shot}_random{j}_fusion',random_score,G,seed)
                    rand_part=(score(qq@ur,b@ur)+score(qq@ur,t@ur))/2
                    evaluate('E16_classifier',f'{shot}_randomdrop{j}_raw',G-rand_part,G,seed)
                    evaluate('E16_classifier',f'{shot}_drop{j}_visual_raw',V-vparts[j],V,seed)
                    evaluate('E16_classifier',f'{shot}_drop{j}_text_raw',T-Tparts[j],T,seed)
                    for c in range(C):
                        m=yy==c;vf=VP[j][c];ff=FP[j][c]
                        add('E16_estimation',f'{shot}_band{j}',c,seed,n=int(m.sum()),
                            projected_norm=float(np.linalg.norm(vf)),full_projected_norm=float(np.linalg.norm(ff)),
                            absolute_error=float(np.linalg.norm(vf-ff)),
                            relative_error=float(np.linalg.norm(vf-ff)/max(np.linalg.norm(ff),EPS)),
                            direction_cos=cos(vf,ff),query_energy=avg(np.sum(Q[j][m]**2,axis=1)),centered_query_energy=avg(np.sum(QC[j][m]**2,axis=1)))
                for n in sorted(set([1,max(1,len(P)//2),len(P)-1])):
                    evaluate('E16_classifier',f'{shot}_drop_head{n}_raw',G-np.sum(fparts[:n],axis=0),G,seed)
                    evaluate('E16_classifier',f'{shot}_drop_tail{n}_raw',G-np.sum(fparts[-n:],axis=0),G,seed)
                # Base eigenvalues provide fixed regularized spectral scaling.
                # Not tuned on test; two predeclared strengths, equal treatment.
                for power in (.25,.5):
                    w=(eig+max(.1*eig.mean(),EPS))**(-power)
                    w=w/np.sqrt(np.mean(w*w))
                    z=norm((qq@U)*w);bv=norm((b@U)*w);bt=norm((t@U)*w)
                    evaluate('E16_classifier',f'{shot}_whiten{power}_fusion',(score(z,bv)+score(z,bt))/2,G,seed)
                # Fixed pair reference across shots, and baseline 5-shot rival
                # fixed across shots. A selected actual rival is not an independent cause.
                for kind,k in [('train_fixed',fixed),('ref5_fixed',reference)]:
                    vm=pair(V,yy,k);tm=pair(T,yy,k);gm=(vm+tm)/2
                    vp=np.stack([pair(s,yy,k) for s in vparts],1)
                    tp=np.stack([pair(s,yy,k) for s in Tparts],1)
                    fp=(vp+tp)/2
                    vp_full=np.stack([pair(s,yy,k) for s in full_v_parts],1)
                    if not np.allclose(fp.sum(1),gm,atol=2e-5,rtol=1e-4):raise RuntimeError('pair decomposition mismatch')
                    harm=(vm>0)&(gm<=0);tail=slice(len(P)//2,None);head=slice(None,len(P)//2)
                    actual_harm=(V.argmax(1)==yy)&(G.argmax(1)!=yy)
                    tail_v=vp[:,tail].sum(1);head_f=fp[:,head].sum(1);tail_f=fp[:,tail].sum(1)
                    for c in range(C):
                        m=yy==c;h=m&harm
                        add('E16_pair',f'{shot}_{kind}',c,seed,n=int(m.sum()),
                            visual_pair_acc=avg(vm[m]>0),text_pair_acc=avg(tm[m]>0),fusion_pair_acc=avg(gm[m]>0),
                            visual_to_fusion_harm=avg(harm[m]),multiclass_visual_to_fusion_harm=avg(actual_harm[m]),tail_visual_positive=avg(tail_v[m]>0),
                            tail_positive_head_negative_on_harm=avg((tail_v[h]>0)&(head_f[h]<0)),
                            tail_fusion_positive_head_negative_on_harm=avg((tail_f[h]>0)&(head_f[h]<0)),
                            tail_only_rescue_on_harm=avg(tail_f[h]>0))
                        for j in range(len(P)):
                            vv=vp[m,j];tt=tp[m,j];ff=fp[m,j];err=vv-vp_full[m,j]
                            band_rows.append(dict(class_id=c,group=groups.get(c,'base'),seed=seed,shot=shot,rival_type=kind,band=j,n=int(m.sum()),
                                visual_margin=avg(vv),text_margin=avg(tt),fusion_margin=avg(ff),
                                visual_positive=avg(vv>0),text_positive=avg(tt>0),fusion_positive=avg(ff>0),
                                sign_conflict=avg(vv*tt<0),shot_margin_mae=avg(np.abs(err)),shot_margin_bias=avg(err),
                                visual_abs_share=avg(np.abs(vv)/np.maximum(np.abs(vp[m]).sum(1),EPS)),
                                fusion_abs_share=avg(np.abs(ff)/np.maximum(np.abs(fp[m]).sum(1),EPS)),
                                harm_count=int(h.sum()),visual_margin_on_harm=avg(vp[h,j]),text_margin_on_harm=avg(tp[h,j]),
                                fusion_margin_on_harm=avg(fp[h,j])))
                # Actual session expansion with fixed banks and same seen sample.
                # Compare each source class at entry and final; changing strongest
                # competitor is separated from fixed-pair analysis above.
                for session,task in enumerate(dm.class_index_in_task):
                    end=int(task[-1])+1
                    use=yy<end
                    if not use.any():continue
                    sy=yy[use];ss=G[use,:end];k=rival(ss,sy)
                    v=pair(V[use,:end],sy,k);tt=pair(T[use,:end],sy,k)
                    vv=np.stack([pair(s[use,:end],sy,k) for s in vparts],1)
                    for c in np.unique(sy):
                        m=sy==c
                        add('E16_session',f'{shot}_s{session}',c,seed,n=int(m.sum()),acc=avg(ss[m].argmax(1)==c),
                            strongest_pair_conflict=avg(v[m]*tt[m]<0),tail_visual_margin=avg(vv[m,len(P)//2:].sum(1)),
                            tail_abs_share=avg(np.abs(vv[m,len(P)//2:]).sum(1)/np.maximum(np.abs(vv[m]).sum(1),EPS)))
                print(ds,'E16',seed,shot,'done',flush=True)
            flush()
        status['E16']='centered base covariance basis; exact uncentered additive logits; matched random subspaces; fixed rival and session expansion'
    if 'E17' in a.experiments:
        # E17: image frequency manipulations in normalized pixel coordinates.
        # Same DC preserved; smooth low/high components; RMS-matched ablations.
        # No clipping: processed images can be off natural-image distribution.
        model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
        irng=np.random.default_rng(a.seed+170)
        ids=np.concatenate([irng.choice(np.flatnonzero((y==c)&audit),min(a.image_per_class,np.sum((y==c)&audit)),replace=False) for c in range(C)])
        fy=y[ids];fq=q[ids];fk=fixed_class[fy]
        variants={}
        rms={}
        with torch.inference_mode():
            for start in range(0,len(ids),a.batch):
                batch=ids[start:start+a.batch]
                inp=torch.stack([dm.test_transform(load_image(dm.test_data[int(i)])) for i in batch]).to(device)
                h,w=inp.shape[-2:]
                rad=torch.sqrt(torch.fft.fftfreq(h,device=device)[:,None]**2+torch.fft.rfftfreq(w,device=device)[None,:]**2)
                fft=torch.fft.rfft2(inp,dim=(-2,-1))
                ops={'original':inp}
                for cutoff in (.04,.10,.20):
                    low=torch.exp(-.5*(rad/cutoff)**2);high=1-low
                    low=low.clone();low[0,0]=0 # Preserve DC in both ablations.
                    dl=torch.fft.irfft2(fft*low,s=(h,w),dim=(-2,-1))
                    dh=torch.fft.irfft2(fft*high,s=(h,w),dim=(-2,-1))
                    def mag(z):return z.square().mean((1,2,3),keepdim=True).sqrt()
                    ml,mh=mag(dl),mag(dh);target=torch.minimum(ml,mh)
                    noise=torch.as_tensor(irng.standard_normal(tuple(inp.shape)),device=device,dtype=inp.dtype)
                    noise=noise-noise.mean((2,3),keepdim=True)
                    label=str(cutoff)
                    ops['drop_low_'+label]=inp-dl
                    ops['drop_high_'+label]=inp-dh
                    ops['matched_low_'+label]=inp-dl*(target/ml.clamp_min(1e-8))
                    ops['matched_high_'+label]=inp-dh*(target/mh.clamp_min(1e-8))
                    ops['matched_noise_'+label]=inp-noise*(target/mag(noise).clamp_min(1e-8))
                for name,img in ops.items():
                    zz=F.normalize(model.encode_image(img).float(),dim=-1).cpu().numpy()
                    variants.setdefault(name,[]).append(zz)
                    rms.setdefault(name,[]).append((img-inp).square().mean((1,2,3)).sqrt().cpu().numpy())
                if start==0 or start//a.batch%20==0:print(ds,'E17 images',min(start+a.batch,len(ids)),'/',len(ids),flush=True)
        variants={k:np.concatenate(v) for k,v in variants.items()};rms={k:np.concatenate(v) for k,v in rms.items()}
        if np.min(np.sum(variants['original']*fq,axis=1))<.999:raise RuntimeError('E17 original/cache mismatch')
        for name,z in variants.items():
            delta=z-variants['original'];ener=np.stack([np.sum((delta@u)**2,axis=1) for u in P],1)
            total=np.sum(delta**2,axis=1);share=ener/np.maximum(total[:,None],EPS)
            for c in range(C):
                m=fy==c
                add('E17_feature',name,c,n=int(m.sum()),input_rms=avg(rms[name][m]),feature_shift=avg(np.sqrt(total[m])),
                    head_energy_share=avg(share[m,:len(P)//2].sum(1)),tail_energy_share=avg(share[m,len(P)//2:].sum(1)))
                for j in range(len(P)):
                    add('E17_band',f'{name}_band{j}',c,n=int(m.sum()),shift_energy=avg(ener[m,j]),shift_share=avg(share[m,j]))
            # compact per-query frequency statistics, no images or embeddings.
            for i in range(len(ids)):
                frequency_rows.append(dict(test_index=int(ids[i]),class_id=int(fy[i]),variant=name,input_rms=float(rms[name][i]),
                    feature_shift=float(np.sqrt(total[i])),band_energy=' '.join(f'{v:.6g}' for v in ener[i])))
        for seed in seeds:
            for shot in (5,-1):
                b,_=make_bank(x,orders[seed],B,cfg.DATASET.NUM_BASE_SHOT,shot)
                for mod,bank in [('visual',b),('text',t),('fusion',(b+t)/2)]:
                    orig=score(variants['original'],bank)
                    for name,z in variants.items():
                        s=score(z,bank)
                        evaluate('E17_classifier',f'{shot}_{mod}_{name}',s,orig,seed,labels=fy,k=fk)
                print(ds,'E17 classifier',seed,shot,'done',flush=True)
        status['E17']='smooth Fourier ablation, DC preserved, per-image RMS matched and noise control; normalized input, no clipping; OOD caveat'
        flush()
    atomic_csv(out/'groups.csv',[dict(class_id=int(c),class_name=dm.class_names[c],group=groups[c],rank_acc=float(rank[c])) for c in novel])
    summarize(rows,out)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),status=status,audit_indices=qids.tolist(),fixed_train_rivals=fixed_class.tolist(),
        spectrum_fit='centered base TRAIN covariance',notes=['Fixed full-novel rival and full-shot reference are diagnostic oracles.',
        'Geometry proxies are density/noise dependent; no actual intrinsic curvature or topology proof.',
        'All angular movements change classifier directions, not image features; base held fixed.',
        'Spectral variance ordering is not image Fourier frequency.',
        'E16 raw band deletion preserves additive logits; normalized bands are different classifiers.',
        'E17 equal RMS does not imply equal perceptual distortion; filtering at normalized 224 input.',
        'Static session expansion not parameter forgetting.']),indent=2))
    print(ds,'E15-E17 complete',status,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=24);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--geometry-samples',type=int,default=24);p.add_argument('--image-per-class',type=int,default=10)
    p.add_argument('--bands',type=int,default=8);p.add_argument('--angle',type=float,default=.15)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/mentor_geometry_spectrum')
    p.add_argument('--experiments',nargs='+',choices=('E15','E16','E17'),default=['E15','E16','E17'])
    a=p.parse_args()
    if min(a.batch,a.repeats,a.image_per_class)<1 or a.geometry_samples<10 or a.bands<3 or not 0<a.angle<1:p.error('invalid counts/angle')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
