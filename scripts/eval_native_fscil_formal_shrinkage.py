"""Formal FSCIL migration of the predeclared A1 + SHRINK mechanism.
Keep the original A1 objective, 120 updates and all hyperparameters.
Fit the original scalar affine text prior and LOO risk on full base only.
At class arrival, estimate visual mean/risk from exactly five supports.
All variants share support IDs and frozen A1; no tuning on official test.
No new module, score ensemble, replay or covariance classifier.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_v0 import support_indices
from eval_native_fscil_support_training import normalized,apply,episodes
from eval_native_fscil_prior_shrinkage import visual_stats,affine_fit,fit_prior,shrink
from eval_splice_fscil_m2_kernel import mean_moments

METHODS=('A0','A1','A1_R','A1_SHRINK')

def fit_a1(X,pools,args):
    # Exact A1 branch of train_all; episodes preserves the old RNG draws.
    seen=np.arange(len(pools))
    d=X.shape[1]
    B=torch.zeros(d,d,device=X.device,dtype=X.dtype,requires_grad=True)
    opt=torch.optim.AdamW([B],lr=args.lr,weight_decay=.01)
    logs=[]
    for step,(q,y,banks) in enumerate(episodes(X,pools,seen,args),1):
        raw=apply(q,B);p=apply(banks['A1'],B)
        s=normalized(raw)@normalized(p).T
        ce=F.cross_entropy(args.temperature*s,y)
        drift=(raw-q).square().sum(1).mean()
        loss=ce+args.reg*drift
        opt.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(B.grad).all():
            raise ValueError('Nonfinite A1 training')
        opt.step()
        if not torch.isfinite(B).all():raise ValueError('Nonfinite A1 map')
        if step==1 or step%20==0 or step==args.steps:
            logs.append(dict(method='A1',step=step,ce=float(ce.detach()),
                drift=float(drift.detach()),loss=float(loss.detach()),
                episode_accuracy=float(100*(s.argmax(1)==y).float().mean()),
                map_norm=float(B.detach().norm()),queries=len(y),
                abundant_support_mean=float(np.mean([len(ix)-args.queries_per_class for ix in pools]))))
            print('A1 training',logs[-1],flush=True)
    return B.detach(),logs

@torch.no_grad()
def fit_base_prior(T,Z,groups):
    # Calling unchanged risk code on base text only, not all future classes.
    _,risk,stats=fit_prior(T,Z,groups,np.arange(len(groups)))
    m,_=visual_stats(Z,groups)
    beta,shift=affine_fit(T.double(),m)
    return beta,shift,risk,stats

@torch.no_grad()
def arrival(X,T,B,beta,shift,risk,groups,is_base):
    Z=apply(X,B)
    p_raw=normalized(torch.stack([X[ix].mean(0) for ix in groups]))
    # Baseline uses exactly the previous mean-before-normalize A1 order.
    p=normalized(apply(torch.stack([X[ix].mean(0) for ix in groups]),B))
    _,norm,den,rd=mean_moments(Z,groups)
    m,v=visual_stats(Z,groups)
    if is_base:
        bank=p.clone()
        alpha=torch.zeros_like(v)
        # No prior correction applied to abundant base prototypes.
    else:
        if any(len(ix)!=5 for ix in groups):raise ValueError('Non-five-shot novel support')
        prior=beta*apply(T,B).double()+shift
        estimate,alpha=shrink(m,v,prior,risk)
        bank=normalized(estimate.to(X.dtype))
    diagnostics=[dict(n=len(ix),visual_noise=float(v[j]),prior_risk=float(risk),
        alpha=float(alpha[j]),R_scale=float((norm/den)[j]),
        cosine_to_A1=float((p[j]*bank[j]).sum())) for j,ix in enumerate(groups)]
    return {'A0':p_raw,'A1':p,'A1_SHRINK':bank},norm/den,diagnostics

def run(dataset,args):
    start=time.monotonic();cfg=config(dataset,args);dm=DatasetManager(cfg)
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
    z=features(dm,cfg,args)
    ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature label mismatch')
    picked=support_indices(dm,args.seed)
    for c,ix in enumerate(picked):
        if not np.all(ty[ix]==c) or len(ix)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    # Offline feature cache may contain future classes but fit reads only
    # base support rows. Future image/text rows are accessed at arrival.
    xb=np.concatenate(picked[:base])
    cuts=np.r_[0,np.cumsum([len(ix) for ix in picked[:base]])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(base)]
    X=normalized(torch.as_tensor(z['train'][xb],device=dev,dtype=torch.float32))
    Tb=normalized(torch.as_tensor(z['text'][:base],device=dev,dtype=torch.float32))
    if X.shape[1]!=512 or Tb.shape!=(base,512) or z['text'].shape!=(C,512):
        raise ValueError('Expected aligned ViT-B/16 features')
    fp=fingerprint(dm,cfg)
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        note='Locked A1 + SHRINK migrated from class-isolated validation to actual base training. A1 branch of original episodes/CE+drift, 120 updates. Same prior fit and shrink equations as isolated experiment. A1 map, beta, shift and prior risk fitted once on base only; no updates afterward. Base prototypes unchanged under SHRINK, novel prototypes estimated once with exactly five supports and current class text. No historical images used by incremental method. A1_R is separate prior heuristic control, not part of SHRINK. No future classes in fitting, no official test fitting or parameter selection, no score ensemble or additional module. Offline feature cache precomputes frozen embeddings. Official benchmark has been explored by previous methods; seed1 result is not an independent final confirmatory test.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    B,logs=fit_a1(X,groups,args)
    write_csv(out/'training.csv',logs)
    beta,shift,risk,stat=fit_base_prior(apply(Tb,B),apply(X,B),groups)
    write_csv(out/'prior_fit.csv',[stat])
    torch.save(dict(A1=B.cpu(),beta=beta.cpu(),shift=shift.cpu(),risk=risk.cpu()),out/'base_parameters.pt')
    # All parameter fitting ends before reading query features.
    test=normalized(torch.as_tensor(z['test'],device=dev,dtype=torch.float32))
    q1=normalized(apply(test,B));q0=test
    banks={};scales=None;rows=[];cohorts=[];per=[];diag=[];preds={}
    acc={m:[] for m in METHODS};taskacc={m:[] for m in METHODS}
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        if t==0:
            xx=X;tt=Tb;local=groups
        else:
            flat=np.concatenate([picked[c] for c in ids])
            xx=normalized(torch.as_tensor(z['train'][flat],device=dev,dtype=torch.float32))
            tt=normalized(torch.as_tensor(z['text'][ids],device=dev,dtype=torch.float32))
            local=[np.arange(5*j,5*(j+1)) for j in range(len(ids))]
        new,scale,dd=arrival(xx,tt,B,beta,shift,risk,local,t==0)
        for name,p in new.items():banks[name]=append(banks.get(name),p)
        scales=append(scales,scale)
        diag.extend(dict(session=t,class_id=int(c),group='base' if t==0 else 'novel',**r) for c,r in zip(ids,dd))
        if t==0:del X,Tb
        del xx,tt
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        s1=q1[ix]@banks['A1'].T
        sh=q1[ix]@banks['A1_SHRINK'].T
        if not torch.allclose(sh[:,:base],s1[:,:base],atol=1e-6,rtol=1e-5):
            raise ValueError('SHRINK changed base logits')
        if t==0 and not torch.equal(sh.argmax(1),s1.argmax(1)):
            raise ValueError('Base identity mismatch')
        ss={'A0':q0[ix]@banks['A0'].T,'A1':s1,'A1_R':s1*scales,'A1_SHRINK':sh}
        for name,score in ss.items():
            if not torch.isfinite(score).all():raise ValueError('Nonfinite score')
            s=score.cpu().numpy();pr=s.argmax(1);ok=pr==yy
            other=s.copy();other[ar,yy]=-np.inf;mar=s[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
            for g,mask in masks.items():
                if not mask.any():continue
                row=dict(method=name,session=t,group=g,n=int(mask.sum()),accuracy=float(100*ok[mask].mean()),
                    mean_margin=float(mar[mask].mean()),within_group_accuracy=None,
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if g=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if g=='base' else None)
                if g=='base':row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                if g=='novel':row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                rows.append(row)
            ca=[]
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                v=float(100*ok[mask].mean());ca.append(v)
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=v,n=int(mask.sum())))
            taskacc[name].append(ca)
            for c in range(end):
                mask=yy==c
                per.append(dict(method=name,session=t,class_id=c,n=int(mask.sum()),accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'per_class.csv',per);write_csv(out/'estimation.csv',diag)
    summary=[dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],
        avg=float(np.mean(v)),session_acc=json.dumps(v),taskwise_acc=json.dumps(taskacc[m])) for m,v in acc.items()]
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,prior_stats=stat)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    from types import SimpleNamespace
    from eval_native_fscil_support_training import train_all
    rng=np.random.default_rng(1);y=np.repeat(np.arange(6),20)
    X=normalized(torch.from_numpy((np.eye(6)[y]+.2*rng.normal(size=(len(y),6))).astype(np.float32)))
    groups=[np.flatnonzero(y==c) for c in range(6)]
    args=SimpleNamespace(seed=1,steps=2,queries_per_class=3,lr=.001,reg=.1,temperature=20.)
    B,_=fit_a1(X,groups,args)
    ref,_=train_all(X,groups,np.arange(6),args)
    torch.testing.assert_close(B,ref['A1'],atol=1e-7,rtol=1e-6)
    T=normalized(torch.eye(6))
    beta,shift,risk,_=fit_base_prior(apply(T,B),apply(X,B),groups)
    banks,scale,d=arrival(X,T,B,beta,shift,risk,groups,True)
    assert torch.equal(banks['A1'],banks['A1_SHRINK'])
    assert all(r['alpha']==0 for r in d)
    new,_,dd=arrival(X[:5],T[:1],B,beta,shift,risk,[np.arange(5)],False)
    assert all(0<=r['alpha']<=1 for r in dd)
    torch.testing.assert_close(new['A1_SHRINK'].norm(dim=1),torch.ones(1))
    print('Original A1 equivalence / base identity / five-shot shrinkage PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/native_fscil_formal_shrinkage')
    # Locked settings from isolated validation; no formal test sweep.
    p.add_argument('--steps',type=int,default=120,choices=[120])
    p.add_argument('--queries-per-class',type=int,default=8,choices=[8])
    p.add_argument('--lr',type=float,default=.001,choices=[.001])
    p.add_argument('--reg',type=float,default=.1,choices=[.1])
    p.add_argument('--temperature',type=float,default=20.,choices=[20.])
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        summary=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:summary.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,summary);print('Combined summary:',path,flush=True)
