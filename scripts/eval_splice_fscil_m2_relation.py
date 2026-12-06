"""M2 relation-conditioned concept matching, frozen J4 M1.
R0 J4 cosine; R1 archived global concept weight M2; R2 one global
cross-relation multiplier; R3 separate positive/negative net relation
multipliers; R4 conditional multipliers based on direct code cosine.
All fits use actual full-base prototypes and exact own-sample LOO.
No M1 changes, O2/O3, pseudo tasks, replay, external descriptions,
score ensemble, test fitting, covariance classifier, or M3.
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
from eval_splice_fscil_m1_structure import source_run
METHODS=('R0','R1','R2','R3','R4')
REL_BATCH=256

def norm_coeff(a,D):
    n=(a@D).norm(dim=1,keepdim=True)
    if (n<=1e-12).any() or not torch.isfinite(n).all():raise ValueError('Invalid reconstruction norm')
    return a/n

@torch.no_grad()
def relation_bank(b,D):
    bn=norm_coeff(b,D)
    v=bn@D
    r=v@D.T-bn
    return bn,v,r.clamp_min(0),(-r).clamp_min(0),F.normalize(bn,dim=1)

@torch.no_grad()
def relation_features(a,bank,D,own=None,y=None):
    # Features already use the original reconstruction cosine denominator.
    # Net cross relation is split by sign AFTER summing over prototype atoms.
    # This is NOT a sign split of individual G_ij entries.
    an=norm_coeff(a,D)
    av=an@D
    bn,bv,rp,rn,bu=bank
    au=F.normalize(an,dim=1)
    f=torch.stack([an@bn.T,an@rp.T,an@rn.T,(au@bu.T).clamp(0,1)],dim=-1)
    ref=av@bv.T
    if own is not None:
        # Actual own LOO prototype. Other classes unchanged.
        ob=norm_coeff(own,D);ov=ob@D
        rr=ov@D.T-ob
        of=torch.stack([(an*ob).sum(1),(an*rr.clamp_min(0)).sum(1),
                (an*(-rr).clamp_min(0)).sum(1),
                (au*F.normalize(ob,dim=1)).sum(1).clamp(0,1)],dim=-1)
        ids=torch.arange(len(a),device=a.device)
        f[ids,y]=of
        ref[ids,y]=(av*ov).sum(1)
    err=float((f[:,:,0]+f[:,:,1]-f[:,:,2]-ref).abs().max())
    if err>5e-5 or not torch.isfinite(f).all():raise ValueError(f'Relation identity failed {err}')
    return f,ref,err

def multipliers(f,theta,tag):
    # Bounded [0,2], identity initialization, no per-class parameters.
    h=f[...,3]*2-1
    if tag=='R2':
        p=2*torch.sigmoid(theta[0]);return p.expand_as(h),p.expand_as(h)
    if tag=='R3':
        return (2*torch.sigmoid(theta[0])).expand_as(h),(2*torch.sigmoid(theta[1])).expand_as(h)
    if tag=='R4':
        return 2*torch.sigmoid(theta[0]+theta[2]*h),2*torch.sigmoid(theta[1]+theta[3]*h)
    raise ValueError(tag)

def scores(f,theta,tag):
    p,n=multipliers(f,theta,tag)
    return f[...,0]+p*f[...,1]-n*f[...,2]

@torch.no_grad()
def training_features(A,b,groups,D,dev):
    y=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(y))):raise ValueError('Base index order')
    counts=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=torch.float32)
    if (counts<2).any():raise ValueError('Need two base samples')
    bank=relation_bank(b,D);parts=[];maxerr=0.
    for i in range(0,len(y),REL_BATCH):
        ix=np.arange(i,min(i+REL_BATCH,len(y)))
        a=dense(A,ix,dev);yy=torch.as_tensor(y[ix],device=dev)
        own=(b[yy]*counts[yy,None]-a)/(counts[yy,None]-1)
        # Float32 cancellation of exact zeros only; coefficients nonnegative.
        if float(own.min()) < -1e-6:raise ValueError('Negative LOO coefficient')
        f,_,err=relation_features(a,bank,D,own.clamp_min(0),yy)
        parts.append(f);maxerr=max(maxerr,err)
    return torch.cat(parts),torch.as_tensor(y,device=dev),maxerr

def fit_relation(f,y,args,tag):
    size={'R2':1,'R3':2,'R4':4}[tag]
    theta=torch.zeros(size,device=f.device,requires_grad=True)
    opt=torch.optim.Adam([theta],lr=args.lr)
    rng=np.random.default_rng(args.seed)
    batch=8*f.shape[1];cursor=len(y);seen=np.zeros(len(y),dtype=bool)
    logs=[]
    for step in range(args.steps):
        if cursor>=len(y):order=rng.permutation(len(y));cursor=0
        ix=order[cursor:cursor+batch];cursor+=len(ix);seen[ix]=True
        ff=f[ix];yy=y[ix];s=scores(ff,theta,tag)
        pp,nn=multipliers(ff,theta,tag)
        ce=F.cross_entropy(args.temperature*s,yy)
        reg=((pp-1).square().mean()+(nn-1).square().mean())*.5
        loss=ce+args.reg*reg
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(theta.grad).all():raise ValueError('Nonfinite gradient')
        opt.step()
        if not torch.isfinite(theta).all():raise ValueError('Nonfinite parameters')
        if step==0 or (step+1)%20==0 or step+1==args.steps:
            logs.append(dict(method=tag,step=step+1,loss=float(loss.detach()),ce=float(ce.detach()),
                regularizer=float(reg.detach()),train_acc=float(100*(s.argmax(1)==yy).float().mean()),
                unique_base_seen=int(seen.sum()),total_base=len(y),theta=json.dumps(theta.detach().cpu().tolist())))
    return theta.detach(),logs

@torch.no_grad()
def relation_eval(Q,b,D,dev):
    bank=relation_bank(b,D);parts=[];ref=[];maxerr=0.
    for i in range(0,Q.shape[0],REL_BATCH):
        ix=np.arange(i,min(i+REL_BATCH,Q.shape[0]))
        f,s,err=relation_features(dense(Q,ix,dev),bank,D)
        parts.append(f);ref.append(s);maxerr=max(maxerr,err)
    return torch.cat(parts),torch.cat(ref),maxerr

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
        j4_source=str(source),note='Frozen J4. R0 original reconstruction cosine. R1 archived J4_M2 global concept weights (actual base LOO fit). R2 one multiplier on signed net off-diagonal contribution; R3 positive/negative net contributions separately weighted; R4 same but conditional on direct coefficient cosine h in [0,1], 2 sigmoid(intercept+slope*(2h-1)). Not individual pair sign or proof of relation utility. Query-to-class directional split. Original reconstruction denominator unchanged; new scores not necessarily bounded cosine or PSD metric. All new parameters identity-initialized, same nominal optimizer steps/lr/temperature/regularizer and ordinary batch size/order as archived M2. Regularizer on multipliers, not same parameter geometry. Actual full base prototypes, exact own-sample leave-one-out, no simulated task or shot subsampling. Frozen after base. No M1/O2/O3 changes, no new descriptions, score ensemble, test fitting, or M3. Seed1 exploratory; previous official test results already inspected.')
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
    ff,by,trainerr=training_features(A,bbase,groups[:base],Dt,dev)
    del A
    params={};logs=[]
    for tag in METHODS[2:]:
        theta,log=fit_relation(ff,by,args,tag)
        params[tag]=theta;logs.extend(log)
        print(dataset,tag,log[-1],flush=True)
    write_csv(out/'training.csv',logs)
    np.savez_compressed(out/'relation_parameters.npz',**{k:v.cpu().numpy() for k,v in params.items()})
    del ff,by
    # All parameters frozen before reading test codes.
    Q=encode(test_center,'test')
    ones=torch.ones(len(D),device=dev)
    qfeat={tag:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
        for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
        for tag,ww in [('R0',ones),('R1',w)]}
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in METHODS}
    mechanism=[];paired=[];all_f=None;maxerr=trainerr
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:b=bbase
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev);del A
        # Evaluate only newly arrived class columns, then append.
        f,r,err=relation_eval(Q,b,Dt,dev)
        maxerr=max(maxerr,err)
        all_f=f if t==0 else torch.cat([all_f,f],dim=1)
        for tag,ww in [('R0',ones),('R1',w)]:
            p=emb(b,Dt,ww,strict=True)
            banks[tag]=p if t==0 else torch.cat([banks[tag],p])
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        f=all_f[ix]
        ss={tag:(qfeat[tag][ix]@banks[tag].T).cpu().numpy() for tag in ('R0','R1')}
        err=float(np.max(np.abs((f[...,0]+f[...,1]-f[...,2]).cpu().numpy()-ss['R0'])))
        if err>5e-5:raise ValueError('Archived cosine identity mismatch')
        maxerr=max(maxerr,err)
        ss.update({tag:scores(f,theta,tag).cpu().numpy() for tag,theta in params.items()})
        ref=ss['R0'].copy();ref[ar,yy]=-np.inf;rival=ref.argmax(1)
        refok=ss['R0'].argmax(1)==yy
        fcpu=f.cpu().numpy()
        for name,s in ss.items():
            pr=s.argmax(1);ok=pr==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
            if name=='R0':
                pp=nn=np.ones_like(s)
            elif name in params:
                p0,n0=multipliers(f,params[name],name);pp=p0.cpu().numpy();nn=n0.cpu().numpy()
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
                paired.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    rescued=int((ok&~refok&mask).sum()),harmed=int((~ok&refok&mask).sum()),
                    delta_accuracy=float(100*(ok[mask].mean()-refok[mask].mean()))))
                if name!='R1':
                    # Fixed rival from original J4, true labels only for reporting.
                    m,p,n,h=(fcpu[:,:,j] for j in range(4))
                    mean=lambda z:float(z[mask].mean())
                    gap=lambda z:mean(z[ar,yy]-z[ar,rival])
                    mechanism.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                        direct_margin=gap(m),positive_margin=gap(p*pp),negative_margin=-gap(n*nn),
                        fixed_rival_margin=gap(s),true_overlap=mean(h[ar,yy]),rival_overlap=mean(h[ar,rival]),
                        true_lambda_pos=mean(pp[ar,yy]),rival_lambda_pos=mean(pp[ar,rival]),
                        true_lambda_neg=mean(nn[ar,yy]),rival_lambda_neg=mean(nn[ar,rival])))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'relation_diagnostics.csv',mechanism);write_csv(out/'paired_effects.csv',paired)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for tag,ref in [('R0','J4_E2'),('R1','J4_M2')]:
            for t in range(len(tasks)):
                a=preds[f'{tag}_s{t}'];b=old[f'{ref}_s{t}']
                checks.append(dict(method=tag,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('J4 reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        max_relation_identity_error=maxerr,min_reference_agreement=min(r['agreement'] for r in checks),
        parameters={k:v.cpu().tolist() for k,v in params.items()})
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    torch.manual_seed(11)
    D=F.normalize(torch.randn(24,8),dim=1)
    a=torch.rand(12,24);a[a<.65]=0
    a=norm_coeff(a,D);groups=[np.arange(i*4,(i+1)*4) for i in range(3)]
    A=sp.csr_matrix(a.numpy());b=base_means(A,groups,D.device)
    f,yy,err=training_features(A,b,groups,D,D.device)
    assert err<5e-5
    for i in range(len(a)):
        c=int(yy[i]);bb=b.clone();bb[c]=(a[groups[c]].sum(0)-a[i])/3
        ff,ref,_=relation_features(a[i:i+1],relation_bank(bb,D),D)
        torch.testing.assert_close(f[i],ff[0],atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(ref[0],F.normalize(a[i:i+1]@D,dim=1)[0]@F.normalize(bb@D,dim=1).T,atol=3e-5,rtol=3e-5)
    args=argparse.Namespace(seed=1,steps=3,lr=.01,temperature=20.,reg=.1)
    for tag,size in [('R2',1),('R3',2),('R4',4)]:
        z=scores(f,torch.zeros(size),tag)
        torch.testing.assert_close(z,f[...,0]+f[...,1]-f[...,2],atol=1e-6,rtol=1e-6)
        theta,log=fit_relation(f,yy,args,tag)
        assert torch.isfinite(theta).all() and len(log)>0
    print('Relation identity / exact LOO / identity-initialized gates / training PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_relation')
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
