"""Three-dataset V0 under BiMC DatasetManager FSCIL splits.

Frozen CLIP, all configured base examples, 5-shot incremental supports,
official cumulative test, eight fixed module combinations + raw visual/text.
No official test-based fitting/selection. Cache extraction is deterministic
per image; no unselected novel training rows enter attribute decomposition,
fitting, prototype construction or adaptation. Feature cache may contain
independently encoded unused rows. Seeded support sampling follows the
DatasetManager's per-class np.random.choice rule with a dedicated RNG;
not claimed to reproduce an arbitrary BiMC run's global RNG state.
"""
import argparse, hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, PROMPT, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, decompose, unit
from eval_splice_stage3_v0 import FLAGS, shrink, adapt, self_test as old_self_test
from eval_splice_stage3_m2 import score

METHODS=('text','E0',*FLAGS.keys())

def support_indices(dm,seed):
    rng=np.random.RandomState(seed)
    out=[]
    for t,classes in enumerate(dm.class_index_in_task):
        shot=dm.num_base_shot if t==0 else dm.num_inc_shot
        for c in classes:
            ids=np.flatnonzero(dm.train_targets==c)
            if t and len(ids)<shot:raise ValueError('Insufficient novel support')
            # The official config uses all 500/500 base rows for CIFAR/mini.
            out.append(ids if shot==-1 or shot>=len(ids) else rng.choice(ids,shot,replace=False))
    return out

def normalize_sparse(W,D,tag):
    W=W.tocsr();W.eliminate_zeros()
    R=np.asarray(W@D)
    n=np.linalg.norm(R,axis=1)
    if not np.isfinite(W.data).all() or not np.isfinite(n).all():raise ValueError('Nonfinite '+tag)
    zero=n<=1e-12
    if np.any(zero & (W.getnnz(axis=1)>0)):raise ValueError('Nonzero coefficient cancellation '+tag)
    scale=np.zeros_like(n);np.divide(1,n,out=scale,where=~zero)
    print(tag,'zero coefficient rows:',int(zero.sum()),'/',len(n),flush=True)
    return W.multiply(scale[:,None]).tocsr(),zero

def dense(A,ids,device):
    return torch.as_tensor(A[ids].toarray(),device=device,dtype=torch.float32)

def get_coeff(x,D,args,root,tag,identity):
    key=hashlib.sha256(D.tobytes()+x.tobytes()+identity.encode()+
          json.dumps([args.penalty,args.max_iter,args.tol,args.decomp_batch,'fscil-v0']).encode()).hexdigest()[:24]
    folder=root/key
    W,g,it=decompose(x,D,args,folder,tag)
    if not np.isfinite(g).all() or float(g.max())>args.tol:
        raise ValueError(f'{tag}: solver gap max {g.max()} exceeds tolerance; increase --max-iter')
    A,zero=normalize_sparse(W,D,tag)
    return A,zero,dict(cache=str(folder),max_gap=float(g.max()),zero=int(zero.sum()),rows=len(x))

def fit_prior(A,base_groups,T,dev,text_valid):
    # Same V0 reliability model, generalized to unequal full base class sizes.
    qs=[];vs=[];ns=[]
    for ids in base_groups:
        X=dense(A,ids,dev)
        qs.append(X.mean(0));vs.append(X.var(0,unbiased=True));ns.append(len(ids))
    q=torch.stack(qs);vv=torch.stack(vs)
    # Exclude invalid text rows from text calibration only.
    valid=torch.as_tensor(text_valid,device=dev,dtype=torch.bool)
    if int(valid.sum())<2:raise ValueError('Insufficient valid base text priors')
    diff=q[valid]-T[valid]
    offset=diff.mean(0);loo=(diff.sum(0)-diff)/(len(diff)-1)
    v=vv.mean(0);v=.9*v+.1*v.mean()
    err=(q[valid]-(T[valid]+loo).clamp_min(0)).square().mean(0)
    n=torch.as_tensor(ns,device=dev,dtype=q.dtype)
    tau=(err-v*(1/n[valid]).mean()).clamp_min(0)
    tau=.9*tau+.1*tau.mean()
    return offset,v.clamp_min(1e-10),tau.clamp_min(1e-10)

def fit_dictionary(A,groups,D,args,dev):
    # All base classes and all full-base rows are eligible. CUB has varying
    # counts: cap high-shot at class size minus 8 disjoint query rows.
    w=torch.ones(D.shape[0],device=dev,requires_grad=True)
    opt=torch.optim.Adam([w],lr=args.lr)
    rng=np.random.default_rng(args.seed)
    labels=torch.arange(len(groups),device=dev).repeat_interleave(8)
    logs=[]
    for step in range(args.steps):
        high=set(rng.permutation(len(groups))[:len(groups)//2].tolist())
        banks=[];queries=[]
        for c,ids in enumerate(groups):
            if len(ids)<13:raise ValueError('Base class needs >=13 samples for pseudo episode')
            pick=rng.permutation(ids)
            k=min(50 if c in high else 5,len(ids)-8)
            # Sparse mean on CPU reduces peak dense memory.
            banks.append(np.asarray(A[pick[:k]].mean(0)).ravel())
            queries.extend(pick[k:k+8])
        b=torch.as_tensor(np.stack(banks),device=dev,dtype=torch.float32)
        a=dense(A,np.asarray(queries),dev)
        s=score(a,b,D,w,'weighted_dictionary')
        ce=F.cross_entropy(args.temperature*s,labels)
        reg=(1-w).square().mean();loss=ce+args.reg*reg
        if not torch.isfinite(loss):raise ValueError('Nonfinite dictionary loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(w.grad).all():raise ValueError('Nonfinite dictionary gradient')
        opt.step()
        with torch.no_grad():w.clamp_(.05,1.)
        if step==0 or (step+1)%20==0 or step+1==args.steps:
            logs.append(dict(step=step+1,loss=float(loss.detach()),ce=float(ce.detach()),
                             regularizer=float(reg.detach()),episode_acc=100*float((s.argmax(1)==labels).float().mean())))
    return w.detach(),logs

def emb(a,D,w,strict=False):
    z=(a*w)@D
    n=z.norm(dim=-1,keepdim=True)
    if not torch.isfinite(z).all() or (strict and (n<=1e-12).any()):
        raise ValueError('Invalid/zero class or LOO prototype')
    return z/n.clamp_min(1e-12)

def complete_bank(q,t,n,prior,valid,m1):
    if not m1:return q
    b,_=shrink(q,t,n,prior)
    return torch.where(valid[:,None],b,q)

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected BiMC task protocol')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet train/test class mapping mismatch')
    z=features(dm,cfg,args)
    ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature labels mismatch')
    picked=support_indices(dm,args.seed)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c):raise ValueError('Support label mismatch')
        if c<base and len(ids)!=len(np.flatnonzero(ty==c)):
            raise ValueError('This run requires all base examples')
        if c>=base and len(ids)!=5:raise ValueError('Novel must be exactly 5-shot')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(x) for x in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32))
    text=unit(z['text'].astype(np.float32))
    del z
    root=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True)
    np.savez_compressed(root/'support_indices.npz',**{f'class_{c}':ids for c,ids in enumerate(picked)})
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
    fp=fingerprint(dm,cfg)
    cache=Path(args.formal_cache)/dataset
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),class_names=list(dm.class_names),
              task_classes=[t.tolist() for t in tasks],session_ends=ends.tolist(),
              support_counts=[len(i) for i in picked],n_test=len(y),complete=False,
              prompt=PROMPT,methods=METHODS,feature_fingerprint=fp,
              note='Official test, configured class split and full base supports. Dedicated RNG reproduces per-class sampling rule, not global BiMC RNG state. Frozen base fit; no test-based hyperparameter selection. Zero coefficient queries receive zero attribute scores, ties by argmax; zero text priors use visual only. Frozen previous classifier rows. M3 guard empirical.')
    (root/'metadata.json').write_text(json.dumps(info,indent=2))
    # Base and each increment are solved separately, preserving visibility.
    # Formal sparse caches are keyed by exact feature content and solver settings.
    # No unselected row enters learned statistics.
    base_end=cuts[base]
    A0,z0,d0=get_coeff(unit(raw[:base_end]-mi),D,args,cache,'base',fp)
    Tsp,tzero,dt=get_coeff(unit(text-mt),D,args,cache,'text',fp)
    T=dense(Tsp,np.arange(C),dev)
    prior=fit_prior(A0,groups[:base],T[:base],dev,~tzero[:base])
    w,logs=fit_dictionary(A0,groups[:base],Dt,args,dev)
    weights={0:torch.ones_like(w),1:w}
    np.savez_compressed(root/'base_parameters.npz',w=w.cpu().numpy(),
        offset=prior[0].cpu().numpy(),v=prior[1].cpu().numpy(),tau=prior[2].cpu().numpy())
    write_csv(root/'training.csv',logs)
    # Official test features are only used AFTER all shared parameters fitted.
    Q,qzero,dq=get_coeff(unit(test-mi),D,args,cache,'test',fp)
    qfeat={m:torch.cat([emb(dense(Q,ids,dev),Dt,ww)
                      for ids in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
           for m,ww in weights.items()}
    banks={};means={};radii={};coeffbanks={};rawbank=[]
    rows=[];cohorts=[];adaptrows=[];mechanisms=[];predictions={}
    allacc={m:[] for m in METHODS}
    diagnostics={'base':d0,'text':dt,'test':dq}
    for t,ids in enumerate(tasks):
        start_i=cuts[ids[0]];end_i=cuts[ids[-1]+1]
        if t==0:At=A0
        else:
            At,zz,dd=get_coeff(unit(raw[start_i:end_i]-mi),D,args,cache,f'session{t}',fp)
            diagnostics[f'session{t}']=dd
        local=[groups[c]-start_i for c in ids]
        q=torch.stack([torch.as_tensor(np.asarray(At[ii].mean(0)).ravel(),device=dev,dtype=torch.float32) for ii in local])
        n=torch.as_tensor([len(ii) for ii in local],device=dev,dtype=torch.float32)[:,None]
        valid=torch.as_tensor(~tzero[ids],device=dev)
        text_t=T[ids]
        rawbank.extend([unit(raw[groups[c]].mean(0,keepdims=True))[0] for c in ids])
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix]
        fs={'text':test[ix]@text[:end].T,'E0':test[ix]@np.stack(rawbank).T}
        construct={}
        for m1 in (0,1):
            b=complete_bank(q,text_t,n,prior,valid,m1)
            for m2,ww in weights.items():
                p=emb(b,Dt,ww,strict=True)
                hm=[];hr=[];xs=[];lps=[]
                for j,ii in enumerate(local):
                    X=dense(At,ii,dev);x=emb(X,Dt,ww)
                    mu=x.mean(0);hm.append(mu);hr.append((x-mu).norm(dim=1).max())
                    if t:
                        lq=(X.sum(0,keepdim=True)-X)/(len(ii)-1)
                        lq=complete_bank(lq,text_t[j:j+1].expand(len(ii),-1),len(ii)-1,prior,valid[j:j+1].expand(len(ii)),m1)
                        # Zero leave-one-out prototype is undefined; stop rather
                        # than silently choose a different adaptation rule.
                        lps.append(emb(lq,Dt,ww,strict=True));xs.append(x)
                hm=torch.stack(hm);hr=torch.stack(hr)
                construct[m1,m2]=(p,hm,hr,torch.cat(xs) if t else None,torch.cat(lps) if t else None)
                cb=b/((b*ww)@Dt).norm(dim=1,keepdim=True)
                coeffbanks[m1,m2]=torch.cat([coeffbanks[m1,m2],cb]) if t else cb
        for name,(m1,m2,m3) in FLAGS.items():
            p,hm,hr,x,lp=construct[m1,m2]
            if t and m3:
                lab=torch.arange(len(ids),device=dev).repeat_interleave(5)
                p,g,guard,rec=adapt(p,banks[name],means[name],radii[name],x,lp,lab,args)
                for gg,ce,ub,feasible in rec:
                    adaptrows.append(dict(method=name,session=t,gamma=gg,loo_ce=ce,guard_bound=ub,
                                         feasible=int(feasible),selected=int(gg==g)))
            banks[name]=torch.cat([banks[name],p]) if t else p
            means[name]=torch.cat([means[name],hm]) if t else hm
            radii[name]=torch.cat([radii[name],hr]) if t else hr
            fs[name]=(qfeat[m2][ix]@banks[name].T).cpu().numpy()
        ref=fs['E2'].argmax(1)==yy
        previous_end=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(yy),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=previous_end,'previous':yy<previous_end}
        for name in METHODS:
            s=fs[name];pr=s.argmax(1);ok=pr==yy
            predictions[f'{name}_s{t}']=pr.astype(np.int16)
            other=s.copy();other[np.arange(len(yy)),yy]=-np.inf
            rival=other.argmax(1);margin=s[np.arange(len(yy)),yy]-other.max(1)
            allacc[name].append(float(100*ok.mean()))
            for group,mask in masks.items():
                if not mask.any():continue
                rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    accuracy=float(100*ok[mask].mean()),delta_E2=float(100*(ok.astype(float)-ref)[mask].mean()),
                    rescue_pct=float(100*(ok&~ref)[mask].mean()),harm_pct=float(100*(~ok&ref)[mask].mean()),
                    mean_margin=float(margin[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
            for c in range(t+1):
                mask=(yy>= (ends[c-1] if c else 0))&(yy<ends[c])
                cohorts.append(dict(method=name,session=t,cohort=c,accuracy=float(100*ok[mask].mean())))
            if name in ('E2','M1','M2','M1_M2'):
                m1,m2,_=FLAGS[name];ww=weights[m2];parts=[]
                for jj in np.array_split(ix,max(1,(len(ix)+511)//512)):
                    a=dense(Q,jj,dev)
                    a=a/((a*ww)@Dt).norm(dim=1,keepdim=True).clamp_min(1e-12)
                    parts.append(((a*ww.square())@coeffbanks[m1,m2].T).cpu().numpy())
                match=np.concatenate(parts);ar=np.arange(len(yy));mm=match[ar,yy]-match[ar,rival]
                for group,mask in masks.items():
                    if mask.any():mechanisms.append(dict(method=name,session=t,group=group,
                        direct_margin=float(mm[mask].mean()),interaction_margin=float((margin-mm)[mask].mean())))
        print(dataset,'session',t,{m:round(allacc[m][-1],3) for m in METHODS},flush=True)
        write_csv(root/'session.csv',rows);write_csv(root/'taskwise.csv',cohorts)
        write_csv(root/'adaptation.csv',adaptrows);write_csv(root/'mechanism.csv',mechanisms)
        # Drop base attribute matrix after session 0; only stats and classifiers persist.
        if t==0:del A0
        del At,construct
    summary=[dict(dataset=dataset,seed=args.seed,method=m,final=allacc[m][-1],
                  avg=float(np.mean(allacc[m])),final_delta_E2=allacc[m][-1]-allacc['E2'][-1],
                  avg_delta_E2=float(np.mean(allacc[m])-np.mean(allacc['E2'])),
                  session_acc=json.dumps(allacc[m])) for m in METHODS]
    write_csv(root/'summary.csv',summary)
    np.savez_compressed(root/'predictions.npz',y=y,**predictions)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diagnostics)
    (root/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',root,flush=True)
    return summary

def self_test():
    old_self_test()
    from types import SimpleNamespace
    dm=SimpleNamespace(class_index_in_task=[np.arange(2),np.array([2])],
        num_base_shot=-1,num_inc_shot=5,train_targets=np.repeat(np.arange(3),[20,27,9]))
    groups=support_indices(dm,1);assert list(map(len,groups))==[20,27,5]
    assert len(np.unique(np.concatenate(groups)))==52
    rng=np.random.default_rng(1);D=unit(rng.normal(size=(24,8)).astype(np.float32))
    A=sp.csr_matrix(rng.random((47,24)).astype(np.float32))
    Dt=torch.from_numpy(D);T=torch.rand(2,24)
    prior=fit_prior(A,groups[:2],T,torch.device('cpu'),np.ones(2,bool))
    args=SimpleNamespace(seed=1,steps=2,lr=.01,temperature=20.,reg=.1)
    w,logs=fit_dictionary(A,groups[:2],Dt,args,torch.device('cpu'))
    assert torch.isfinite(w).all() and len(logs)==2
    print('FSCIL support selection, variable base counts, prior and dictionary fit: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_v0')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01)
    p.add_argument('--steps',type=int,default=80);p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--temperature',type=float,default=20.);p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--neighbors',type=int,default=3);p.add_argument('--guard',type=float,default=.05)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires a single dataset')
        if min(args.steps,args.lr,args.temperature,args.neighbors,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or min(args.reg,args.guard)<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:
            results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
