"""M1 reconstruction-geometry-aware concept shrinkage.
O0 original J4; O1 previous L3 coefficient Euclidean risk; O2 previous L4
reconstructed-space affine shrinkage; O3 same L3 concept direction with
unweighted reconstructed risk alpha; O4_M2 uses M2-weighted risk alpha.
All fits use full actual base-class data. No fake tasks, LLM descriptions,
new networks, covariance classifier, replay or test fitting.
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

from eval_splice_fscil_m1_structure import (
    source_run,affine_basis,perpendicular,rows_dense,fit_structure,shrink,diag_rows,RANK_RTOL)

VARIANTS=('O0','O1','O2','O3')

def alpha_geometry(A,B,S,n):
    if not np.isfinite([A,B,S,n]).all() or B<0 or S<0 or n<=0:
        raise ValueError('Invalid risk moments')
    den=B+n*S
    # If denominator vanishes, Cauchy-Schwarz implies A=0 in the exact
    # population model; choose no correction in the degenerate case.
    return float(np.clip(A/den,0.,1.)) if den>1e-15 else 0.

@torch.no_grad()
def fit_geometry(X,means,groups,dicts):
    # The held-out class never defines its own reference affine structure.
    # Class-balanced unbiased sample scatter and finite-n correction.
    # No large coefficient covariance or Gram DD^T is materialized.
    dev=means.device;C=len(groups)
    if C<3:raise ValueError('Need at least 3 actual base classes')
    g,U=affine_basis(means)
    records={m:[] for m in dicts}
    for c,ix in enumerate(groups):
        n=len(ix)
        if n<2:raise ValueError('Base class needs at least two images')
        gc,Uc=affine_basis(means[torch.arange(C,device=dev)!=c])
        r=rows_dense(X,ix,dev)
        mu=r.mean(0,keepdim=True)
        e=r-mu;eq=perpendicular(e,Uc)
        mq=perpendicular(mu-gc,Uc)
        for m,D in dicts.items():
            z=e@D;zq=eq@D
            A=float((z.double()*zq.double()).sum()/(n-1))
            B=float(zq.double().square().sum()/(n-1))
            V=float(z.double().square().sum()/(n-1))
            observed=float((mq@D).double().square().sum())
            Sraw=observed-B/n
            records[m].append(dict(class_id=c,n=n,rank=int(Uc.shape[1]),
                A=A,B=B,V=V,observed_signal=observed,corrected_signal=Sraw))
    models={};logs=[];rows=[]
    for m,recs in records.items():
        A,B,V,Sraw=(float(np.mean([r[k] for r in recs])) for k in ('A','B','V','corrected_signal'))
        if not np.isfinite([A,B,V,Sraw]).all():raise ValueError('Nonfinite geometry moments')
        S=max(Sraw,0.)
        a=alpha_geometry(A,B,S,5)
        delta=-2*a*A/5+a*a*(B/5+S)
        models[m]=(g,U,A,B,S)
        logs.append(dict(branch=m,rank=int(U.shape[1]),A=A,B=B,V=V,S_raw=Sraw,S=S,
            alpha_5=a,alpha_30=alpha_geometry(A,B,S,30),alpha_500=alpha_geometry(A,B,S,500),
            predicted_risk_5=V/5+delta,baseline_risk_5=V/5,predicted_risk_change_5=delta))
        rows.extend(dict(branch=m,**r) for r in recs)
    return models,logs,rows

@torch.no_grad()
def shrink_geometry(b,model,counts):
    g,U,A,B,S=model
    aa=torch.as_tensor([alpha_geometry(A,B,S,int(n)) for n in counts],device=b.device,dtype=b.dtype)
    pre=b-aa[:,None]*perpendicular(b-g,U)
    out=pre.clamp_min(0)
    if not torch.isfinite(out).all():raise ValueError('Nonfinite geometry estimate')
    return out,aa,pre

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
        note='O0 J4. O1 same as L3. O2 same as L4 separately per branch. O3 retains L3 coefficient affine residual but selects alpha=clip(A/(B+n*S),0,1) using unweighted D reconstruction risk; identical corrected concept codes for E2 and M2. O4_M2 uses the weighted dictionary WD to compute A,B,S for the same coefficient residual, diagnostic of metric alignment to fixed M2. No O4_E2 duplicate. A and B computed with unbiased sample-centered cross and squared energies in each real held-out base class, S estimated by subtracting B/n from held-out mean residual energy and clipping aggregate S at zero. Final basis on all base class means. Quadratic risk is pre-clamp and pre-normalization, not classification loss or guaranteed novel risk. Historical and base prototypes unchanged. No test fitting, pseudo tasks, LLM descriptions, or new learned parameters.')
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
    mdl,log,vals=fit_structure(A,bbase,groups[:base],'shared',args.seed)
    models['O1']=mdl;fitlogs.append(dict(method='O1',branch='concept',**log))
    momentlogs.extend(dict(method='O1',branch='concept',**v) for v in vals)
    geom,glogs,grows=fit_geometry(A,bbase,groups[:base],dicts)
    for m,DD in dicts.items():
        X=np.asarray(A@DD.cpu().numpy())
        mdl,log,vals=fit_structure(X,bbase@DD,groups[:base],'shared',args.seed)
        models['O2_'+m]=mdl;fitlogs.append(dict(method='O2',branch=m,**log))
        momentlogs.extend(dict(method='O2',branch=m,**v) for v in vals)
        del X
    del A
    write_csv(out/'structure_fit.csv',fitlogs);write_csv(out/'base_moments.csv',momentlogs)
    write_csv(out/'geometry_fit.csv',glogs);write_csv(out/'geometry_base_moments.csv',grows)
    print(dataset,'geometry fit',glogs,flush=True)
    params={f'{k}_{nm}':v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        for k,model in models.items() for nm,v in zip(('g','U','V','S'),model)}
    params.update({f'geometry_{k}_{nm}':v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        for k,model in geom.items() for nm,v in zip(('g','U','A','B','S'),model)})
    np.savez_compressed(out/'structure_parameters.npz',**params)
    Q=encode(test_center,'test')
    qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
         for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for m,ww in weights.items()}
    del Q
    rows=[];cohorts=[];preds={};summary=[];proto_rows=[];banks={}
    methods=[tag+'_'+m for tag in VARIANTS for m in weights]+['O4_M2']
    acc={m:[] for m in methods}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        counts=[len(ix) for ix in local]
        if t==0:b=bbase
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev);del A
        ps={}
        if t==0:
            for name in methods:
                m=name.split('_')[-1]
                ps[name]=emb(b,Dt,weights[m],strict=True)
        else:
            c1,a1,pre1=shrink(b,models['O1'],counts,True)
            c3,a3,pre3=shrink_geometry(b,geom['E2'],counts)
            c4,a4,pre4=shrink_geometry(b,geom['M2'],counts)
            for m,DD in dicts.items():
                ps['O0_'+m]=emb(b,Dt,weights[m],strict=True)
                for tag,q,aa,pre in [('O1',c1,a1,pre1),('O3',c3,a3,pre3)]:
                    ps[tag+'_'+m]=emb(q,Dt,weights[m],strict=True)
                    proto_rows.extend(diag_rows(tag,m,t,ids,b,q,aa,pre,DD))
                rawp=b@DD
                q,aa,pre=shrink(rawp,models['O2_'+m],counts,False)
                if (q.norm(dim=1)<=1e-12).any():raise ValueError('Zero reconstructed prototype')
                ps['O2_'+m]=F.normalize(q,dim=1)
                proto_rows.extend(diag_rows('O2',m,t,ids,rawp,q,aa,pre))
            ps['O4_M2']=emb(c4,Dt,w,strict=True)
            proto_rows.extend(diag_rows('O4','M2',t,ids,b,c4,a4,pre4,dicts['M2']))
            write_csv(out/'prototype_diagnostics.csv',proto_rows)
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
                a=preds[f'O0_{m}_s{t}'];b=old[f'J4_{m}_s{t}']
                checks.append(dict(method='O0_'+m,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
                structure_fit=fitlogs,geometry_fit=glogs)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    rng=np.random.default_rng(11)
    X=rng.uniform(.01,1,size=(24,32)).astype(np.float32)
    groups=[np.arange(i*6,(i+1)*6) for i in range(4)]
    means=torch.from_numpy(np.stack([X[ix].mean(0) for ix in groups]))
    D=F.normalize(torch.from_numpy(rng.normal(size=(32,8)).astype(np.float32)),dim=1)
    A=sp.csr_matrix(X)
    models,logs,rows=fit_geometry(A,means,groups,{'E2':D,'identity':torch.eye(32)})
    eu,_,_=fit_structure(A,means,groups,'shared',1)
    # Identity dictionary reduces exactly to original coefficient risk.
    for n in (5,30,500):
        _,_,a,b,ss=models['identity']
        torch.testing.assert_close(torch.tensor(alpha_geometry(a,b,ss,n)),
            torch.tensor(eu[2]/(eu[2]+n*eu[3])),atol=2e-6,rtol=2e-5)
    for model in models.values():
        g,U,a,b,ss=model
        q,alpha,pre=shrink_geometry(means,model,[5]*len(means))
        assert (q>=0).all() and ((alpha>=0)&(alpha<=1)).all()
        torch.testing.assert_close(pre,means-alpha[:,None]*perpendicular(means-g,U))
        grid=np.linspace(0,1,10001)
        risk=-2*grid*a/5+grid**2*(b/5+ss)
        assert abs(grid[risk.argmin()]-alpha_geometry(a,b,ss,5))<.00011
    assert alpha_geometry(-1.,2.,1.,5)==0.
    assert alpha_geometry(8.,1.,.1,5)==1.
    assert alpha_geometry(0.,0.,0.,5)==0.
    print('Geometry moments / identity reduction / clipped analytic minimizer / nonnegative output PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_metric_risk')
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
