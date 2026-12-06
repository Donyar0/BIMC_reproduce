"""M1 visual-only class estimation by cross-fitted affine structure shrinkage.
L0 original J4; L1 coefficient mean prior; L2 equal-rank random affine prior;
L3 shared concept affine prior; L4 shared classifier-feature affine prior.
Real base class means and within-class residual energies only. No synthetic
episodes, LLM text, covariance classifier, new networks or test tuning.
All encoders/M2 weights and historical prototypes frozen.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,emb,normalize_sparse
from eval_splice_fscil_m2_base import base_means
from eval_splice_fscil_m1_classification import raw_coeff,REFINE_STEPS
from eval_splice_fscil_m1_budget import capped_raw

VARIANTS=('L0','L1','L2','L3','L4')
RANK_RTOL=1e-7

def source_run(root,dataset,args,fp,picked,dev,dim,vocab):
    candidates=[]
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if m.get('refine_steps')!=REFINE_STEPS:continue
        if not all((p.parent/n).exists() for n in ('J4_map.npz','J4_weights.npz','predictions.npz','support_indices.npz')):continue
        with np.load(p.parent/'support_indices.npz') as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        candidates.append(p.parent)
    if len(candidates)!=1:raise ValueError(f'Expected one matching completed J4 source, found {candidates}')
    p=candidates[0]
    with np.load(p/'J4_map.npz') as z:B=torch.as_tensor(z['B'],device=dev,dtype=torch.float32)
    with np.load(p/'J4_weights.npz') as z:w=torch.as_tensor(z['w'],device=dev,dtype=torch.float32)
    if B.shape!=(dim,dim) or w.shape!=(vocab,) or not torch.isfinite(B).all() or not torch.isfinite(w).all():
        raise ValueError('Invalid J4 parameters')
    return B,w,p

def affine_basis(means):
    # Compute basis using a small class-by-class Gram, not a covariance
    # classifier. Use double precision for rank and orthogonality.
    X=means.double()
    center=X.mean(0,keepdim=True)
    A=X-center
    ev,V=torch.linalg.eigh(A@A.T)
    keep=ev>max(float(ev[-1])*RANK_RTOL,1e-15)
    U=(A.T@V[:,keep])/ev[keep].sqrt()[None,:]
    return center.float(),U.float()

def perpendicular(x,U):
    return x-(x@U)@U.T if U.shape[1] else x

def alpha_for(V,S,n):
    if n<=0 or V<0 or S<0:raise ValueError('Invalid moments')
    return V/(V+n*S) if V+n*S>0 else 0.

def rows_dense(X,ix,dev):
    a=X[ix]
    if hasattr(a,'toarray'):a=a.toarray()
    return torch.as_tensor(a,device=dev,dtype=torch.float32)

@torch.no_grad()
def fit_structure(X,means,groups,kind,seed):
    # Each held-out real class uses ALL its available images. There are no
    # simulated few-shot supports, classifiers, or incremental tasks.
    # Conditional on independent other-class basis, unbiased within scatter
    # estimates V; subtract V/n from held-out mean residual energy for S.
    dev=means.device;C,Vdim=means.shape
    if C<3:raise ValueError('Need at least 3 real base classes')
    g,U=affine_basis(means)
    random=None
    if kind=='random':
        gen=torch.Generator(device='cpu');gen.manual_seed(seed+61206)
        R=torch.randn(Vdim,U.shape[1],generator=gen).to(dev)
        random=torch.linalg.qr(R,mode='reduced').Q
    if kind=='mean':U=U[:,:0]
    elif kind=='random':U=random
    vals=[]
    for c,ix in enumerate(groups):
        n=len(ix)
        if n<2:raise ValueError('Base class needs at least two images')
        mask=torch.arange(C,device=dev)!=c
        gc,Uc=affine_basis(means[mask])
        if kind=='mean':Uc=Uc[:,:0]
        elif kind=='random':Uc=random[:,:Uc.shape[1]]
        r=rows_dense(X,ix,dev)
        # Recompute actual class mean from the same rows for unbiased scatter.
        mu=r.mean(0,keepdim=True)
        e=perpendicular(r-mu,Uc)
        noise=float(e.square().sum()/(n-1))
        observed=float(perpendicular(mu-gc,Uc).square().sum())
        signal=observed-noise/n
        vals.append(dict(class_id=c,n=n,rank=int(Uc.shape[1]),noise=noise,
                         mean_residual_energy=observed,corrected_signal=signal))
    V=float(np.mean([z['noise'] for z in vals]))
    Sraw=float(np.mean([z['corrected_signal'] for z in vals]))
    S=max(Sraw,0.)
    if not np.isfinite([V,Sraw]).all():raise ValueError('Nonfinite moment estimates')
    log=dict(kind=kind,rank=int(U.shape[1]),noise=V,signal_raw=Sraw,signal=S,
             alpha_5=alpha_for(V,S,5),alpha_30=alpha_for(V,S,30),
             alpha_500=alpha_for(V,S,500))
    return (g,U,V,S),log,vals

@torch.no_grad()
def shrink(b,model,counts,nonnegative):
    g,U,V,S=model
    a=torch.as_tensor([alpha_for(V,S,int(n)) for n in counts],device=b.device,dtype=b.dtype)[:,None]
    before=b-a*perpendicular(b-g,U)
    out=before.clamp_min(0) if nonnegative else before
    if not torch.isfinite(out).all():raise ValueError('Invalid shrinkage')
    return out,a[:,0],before

def diag_rows(tag,branch,t,ids,b,q,alpha,pre,D=None):
    # For coefficient variants record actual unweighted reconstructed
    # direction, not just coefficient displacement. For L4 this is already
    # the classifier-feature representation.
    u=b@D if D is not None else b
    v=q@D if D is not None else q
    cos=F.cosine_similarity(u,v)
    rows=[]
    for j,c in enumerate(ids):
        row=dict(method=tag,branch=branch,session=t,class_id=int(c),alpha=float(alpha[j]),
            estimate_shift_norm=float((q[j]-b[j]).norm()),
            representation_shift_norm=float((v[j]-u[j]).norm()),
            representation_cos=float(cos[j]),negative_before_clamp=int((pre[j]<0).sum()) if D is not None else None,
            clamp_shift_norm=float((q[j]-pre[j]).norm()))
        if D is not None:
            added=(b[j]==0)&(q[j]>0)
            row.update(original_nnz=int((b[j]>0).sum()),new_nnz=int((q[j]>0).sum()),
                       added_mass_fraction=float(q[j,added].sum()/q[j].sum().clamp_min(1e-12)))
        rows.append(row)
    return rows

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL protocol')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet class mapping mismatch')
    z=features(dm,cfg,args);ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature label mismatch')
    picked=support_indices(dm,args.seed)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c) or len(ids)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32));del z
    fp=fingerprint(dm,cfg)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
    cache=Path(args.formal_cache)/dataset
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    centered_all=unit(raw-mi);test_center=unit(test-mi)
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    B,w,source=source_run(args.source_root,dataset,args,fp,picked,dev,D.shape[1],len(D))
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),rank_rtol=RANK_RTOL,
        note='Fixed archived J4 and M2. L0 original mean; L1 mean-only coefficient shrinkage; L2 random equal-rank affine coefficient shrinkage; L3 learned base affine coefficient shrinkage; L4 same affine shrinkage directly in the actual reconstructed classifier feature space (separately E2 and M2). For each geometry/prior fit scalar noise V and signal S from leave-one-real-base-class-out full sample moments: within residual sum squares/(n-1), held-out mean residual energy minus V/n. Equally average classes; truncate aggregate S at zero. Final affine basis on all base class means, freeze. Alpha=V/(V+n*S). Concept variants clamp negative entries to zero, which is nonexpansive in coefficient Euclidean distance to nonnegative truth, not guaranteed in reconstructed geometry. Visual control uses linear per-sample reconstruction before averaging, including weighted dictionary for M2. All base means unchanged; correct only current 5-shot novel means; no synthetic episodes, LLM descriptions, covariance classifier, test tuning or replay. Risk formula assumes exchangeable novel structure/noise, and is not a classification guarantee.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={}
    def encode(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        Z=capped_raw(W,x,Dt,B,L,args)
        A,zero=normalize_sparse(Z,D,split)
        if zero.any():raise ValueError('Unexpected zero J4 encoding')
        diags[split]=d
        return A
    A=encode(centered_all[:cuts[base]],'base')
    bbase=base_means(A,groups[:base],dev)
    weights={'E2':torch.ones_like(w),'M2':w}
    dicts={m:Dt*ww[:,None] for m,ww in weights.items()}
    models={};fitlogs=[];momentlogs=[]
    for tag,kind in [('L1','mean'),('L2','random'),('L3','shared')]:
        mdl,log,vals=fit_structure(A,bbase,groups[:base],kind,args.seed)
        models[tag]=mdl;fitlogs.append(dict(method=tag,branch='concept',**log))
        momentlogs.extend(dict(method=tag,branch='concept',**v) for v in vals)
    for m,DD in dicts.items():
        X=np.asarray(A@DD.cpu().numpy())
        mdl,log,vals=fit_structure(X,bbase@DD,groups[:base],'shared',args.seed)
        models['L4_'+m]=mdl;fitlogs.append(dict(method='L4',branch=m,**log))
        momentlogs.extend(dict(method='L4',branch=m,**v) for v in vals)
        del X
    del A
    write_csv(out/'structure_fit.csv',fitlogs);write_csv(out/'base_moments.csv',momentlogs)
    print(dataset,'structure fit',fitlogs,flush=True)
    np.savez_compressed(out/'structure_parameters.npz',**{f'{k}_{nm}':v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        for k,model in models.items() for nm,v in zip(('g','U','V','S'),model)})
    Q=encode(test_center,'test')
    qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
         for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for m,ww in weights.items()}
    del Q
    rows=[];cohorts=[];preds={};summary=[];proto_rows=[];banks={}
    methods=[tag+'_'+m for tag in VARIANTS for m in weights]
    acc={m:[] for m in methods}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        counts=[len(ix) for ix in local]
        if t==0:b=bbase
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev);del A
        bs={'L0':b}
        for tag in ('L1','L2','L3'):
            if t==0:bs[tag]=b
            else:
                q,aa,pre=shrink(b,models[tag],counts,True)
                bs[tag]=q
                proto_rows.extend(diag_rows(tag,'concept',t,ids,b,q,aa,pre,Dt))
        ps={}
        for tag,bb in bs.items():
            for m,ww in weights.items():ps[tag+'_'+m]=emb(bb,Dt,ww,strict=True)
        for m,DD in dicts.items():
            if t==0:ps['L4_'+m]=ps['L0_'+m]
            else:
                rawp=b@DD
                q,aa,pre=shrink(rawp,models['L4_'+m],counts,False)
                if (q.norm(dim=1)<=1e-12).any():raise ValueError('Zero feature prototype')
                ps['L4_'+m]=F.normalize(q,dim=1)
                proto_rows.extend(diag_rows('L4',m,t,ids,rawp,q,aa,pre))
        if proto_rows:write_csv(out/'prototype_diagnostics.csv',proto_rows)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for name,p in ps.items():
                m=name.split('_')[-1]
                banks[name]=torch.cat([banks[name],p]) if t else p
                s=(qfeat[m][ix]@banks[name].T).cpu().numpy()
                pr=s.argmax(1);ok=pr==yy
                other=s.copy();other[ar,yy]=-np.inf
                margin=s[ar,yy]-other.max(1)
                acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
                for group,mask in masks.items():
                    if not mask.any():continue
                    row=dict(method=name,session=t,group=group,n=int(mask.sum()),
                        accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                        novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                        base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                        within_group_accuracy=None,cross_group_margin=None)
                    if group=='novel':
                        row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                        row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,:base].max(1)).mean())
                    elif group=='base':
                        row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                        if end>base:row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,base:].max(1)).mean())
                    rows.append(row)
                for j in range(t+1):
                    mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                    cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],
                           avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(source/'predictions.npz') as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for m in weights:
            for t in range(len(tasks)):
                a=preds[f'L0_{m}_s{t}'];b=old[f'J4_{m}_s{t}']
                checks.append(dict(method='L0_'+m,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
                structure_fit=fitlogs)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    rng=np.random.default_rng(11)
    X=rng.uniform(.01,1,size=(24,32)).astype(np.float32)
    groups=[np.arange(i*6,(i+1)*6) for i in range(4)]
    means=torch.from_numpy(np.stack([X[ix].mean(0) for ix in groups]))
    A=sp.csr_matrix(X)
    for kind in ('mean','random','shared'):
        model,log,rows=fit_structure(A,means,groups,kind,1)
        g,U,V,S=model
        if U.shape[1]:
            torch.testing.assert_close(U.T@U,torch.eye(U.shape[1]),atol=2e-5,rtol=2e-5)
        q,a,pre=shrink(means,model,[5]*4,True)
        assert (q>=0).all() and ((a>=0)&(a<=1)).all()
        assert alpha_for(V,S,30)<=alpha_for(V,S,5)+1e-12
        torch.testing.assert_close(perpendicular(pre-g,U),
            (1-a[:,None])*perpendicular(means-g,U),atol=2e-6,rtol=1e-5)
    assert abs(alpha_for(2.,1.,5)-2/7)<1e-12
    # Verify the analytic risk minimizer against a grid.
    grid=np.linspace(0,1,1001);risk=(1-grid)**2*2/5+grid**2
    assert abs(grid[risk.argmin()]-alpha_for(2.,1.,5))<.001
    print('Affine basis / cross-fitted moments / nonnegative estimate / analytic risk minimizer PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--formal-cache',default='output/splice_fscil_cache')
    p.add_argument('--output',default='output/splice_fscil_m1_structure')
    p.add_argument('--source-root',default='output/splice_fscil_m1_budget')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1);p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
