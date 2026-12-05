"""M2 without pseudo-incremental episodes, three formal FSCIL datasets.

Train on ordinary shuffled base batches with fixed full-base coefficient means.
Two fixed variants: full prototype CE and exact leave-one-out own-logit CE.
No class partition, no pseudo novel classes, no synthetic shot imbalance.
Archived M2 weights are loaded for comparison, never retrained here.
Reuse formal V0 feature/attribute caches and exact support sampling.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, PROMPT, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb

METHODS=('text','E0','E2','M2_pseudo_archived','M2_base','M2_base_loo')

def find_reference(dataset,args,fp,picked):
    root=Path(args.reference_dir)/dataset
    for path in sorted(root.glob('*/metadata.json'),reverse=True):
        meta=json.loads(path.read_text())
        if not meta.get('complete') or meta.get('seed')!=args.seed or meta.get('feature_fingerprint')!=fp:
            continue
        settings=('penalty','max_iter','tol','decomp_batch','vocab_size','steps','lr','temperature','reg')
        if any(meta.get('args',{}).get(k)!=getattr(args,k) for k in settings):continue
        with np.load(path.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        with np.load(path.parent/'base_parameters.npz',allow_pickle=False) as z:
            w=z['w'].copy()
        return path.parent,w
    raise ValueError(f'No completed matching V0 archive in {root}; check seed, support and solver/optimizer settings')

def base_means(A,groups,dev):
    return torch.as_tensor(np.stack([np.asarray(A[ix].mean(0)).ravel() for ix in groups]),
                           dtype=torch.float32,device=dev)

def base_logits(a,y,b,counts,D,w,loo):
    z=(a*w)@D
    p=(b*w)@D
    x=F.normalize(z,dim=1)
    s=x@F.normalize(p,dim=1).T
    if loo:
        # Exact own-class mean with this example removed; division by n-1
        # is immaterial to cosine, but retained for clarity.
        q=(counts[y,None]*p[y]-z)/(counts[y,None]-1)
        true=(x*F.normalize(q,dim=1)).sum(1)
        s=s.scatter(1,y[:,None],true[:,None])
    return s

def fit_base(A,groups,D,args,dev,loo):
    b=base_means(A,groups,dev)
    counts=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=torch.float32)
    if (counts<2).any():raise ValueError('At least two base samples per class required')
    labels=np.empty(A.shape[0],dtype=np.int64)
    for c,ix in enumerate(groups):labels[ix]=c
    assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(A.shape[0]))
    w=torch.ones(D.shape[0],device=dev,requires_grad=True)
    opt=torch.optim.Adam([w],lr=args.lr)
    rng=np.random.default_rng(args.seed)
    batch=8*len(groups) # same nominal number of queries/step as prior M2
    cursor=len(labels);order=None;seen=np.zeros(len(labels),dtype=bool)
    logs=[]
    for step in range(args.steps):
        # Normal shuffled minibatches, cycling complete passes over base data.
        # Keep final smaller batch rather than resample or fabricate a task.
        if cursor>=len(labels):
            order=rng.permutation(len(labels));cursor=0
        ids=order[cursor:cursor+batch];cursor+=len(ids);seen[ids]=True
        a=dense(A,ids,dev);y=torch.as_tensor(labels[ids],device=dev)
        s=base_logits(a,y,b,counts,D,w,loo)
        ce=F.cross_entropy(args.temperature*s,y)
        reg=(1-w).square().mean();loss=ce+args.reg*reg
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(w.grad).all():raise ValueError('Nonfinite gradient')
        opt.step()
        with torch.no_grad():w.clamp_(.05,1.)
        if step==0 or (step+1)%20==0 or step+1==args.steps:
            logs.append(dict(step=step+1,loss=float(loss.detach()),ce=float(ce.detach()),
                regularizer=float(reg.detach()),train_acc=100*float((s.argmax(1)==y).float().mean()),
                batch_size=len(ids),unique_base_seen=int(seen.sum()),total_base=len(labels)))
    return w.detach(),logs

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected task protocol')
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
        raise ValueError('Feature labels mismatch')
    picked=support_indices(dm,args.seed)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c) or len(ids)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    fp=fingerprint(dm,cfg)
    ref,wold=find_reference(dataset,args,fp,picked)
    print(dataset,'matched archived M2:',ref,flush=True)
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32))
    text=unit(z['text'].astype(np.float32));del z
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
    cache=Path(args.formal_cache)/dataset
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),methods=METHODS,reference=str(ref),
        feature_fingerprint=fp,session_ends=ends.tolist(),complete=False,prompt=PROMPT,
        note='Fixed full-base means and ordinary supervised batches. LOO only corrects own training logit. Archived pseudo M2 is inference only. Same 80-step budget by default, not identical batch composition or total sample exposures. No test-based fitting or selection. M1/M3 disabled.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    A,zero,db=get_coeff(unit(raw[:cuts[base]]-mi),D,args,cache,'base',fp)
    if wold.shape!=(len(D),) or not np.isfinite(wold).all():raise ValueError('Archived weight mismatch')
    weights={'E2':torch.ones(len(D),device=dev),'M2_pseudo_archived':torch.as_tensor(wold,device=dev,dtype=torch.float32)}
    logrows=[]
    for name,loo in [('M2_base',False),('M2_base_loo',True)]:
        w,logs=fit_base(A,groups[:base],Dt,args,dev,loo)
        weights[name]=w
        logrows.extend(dict(method=name,**row) for row in logs)
        print(dataset,name,logs[-1],flush=True)
    write_csv(out/'training.csv',logrows)
    np.savez_compressed(out/'weights.npz',**{k:v.cpu().numpy() for k,v in weights.items()})
    Q,qzero,dq=get_coeff(unit(test-mi),D,args,cache,'test',fp)
    qfeat={name:torch.cat([emb(dense(Q,ix,dev),Dt,w)
          for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
          for name,w in weights.items()}
    banks={};cbanks={};rawbank=[]
    rows=[];cohorts=[];mechanisms=[];predictions={};acc={m:[] for m in METHODS}
    diagnostics={'base':db,'test':dq}
    near_ties=0
    with np.load(ref/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Archived test labels mismatch')
        for t,ids in enumerate(tasks):
            start_i=cuts[ids[0]];end_i=cuts[ids[-1]+1]
            if t==0:At=A
            else:
                At,zz,dd=get_coeff(unit(raw[start_i:end_i]-mi),D,args,cache,f'session{t}',fp)
                diagnostics[f'session{t}']=dd
            local=[groups[c]-start_i for c in ids]
            b=base_means(At,local,dev)
            rawbank.extend([unit(raw[groups[c]].mean(0,keepdims=True))[0] for c in ids])
            end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix]
            fs={'text':test[ix]@text[:end].T,'E0':test[ix]@np.stack(rawbank).T}
            for name,w in weights.items():
                p=emb(b,Dt,w,strict=True)
                cb=b/((b*w)@Dt).norm(dim=1,keepdim=True)
                banks[name]=torch.cat([banks[name],p]) if t else p
                cbanks[name]=torch.cat([cbanks[name],cb]) if t else cb
                fs[name]=(qfeat[name][ix]@banks[name].T).cpu().numpy()
            refok=fs['E2'].argmax(1)==yy
            oldok=fs['M2_pseudo_archived'].argmax(1)==yy
            prev=int(ends[t-1]) if t else 0
            masks={'all':np.ones(len(yy),bool),'base':yy<base,'novel':yy>=base,
                   'current':yy>=prev,'previous':yy<prev}
            ar=np.arange(len(yy))
            for name in METHODS:
                s=fs[name];pr=s.argmax(1);ok=pr==yy
                if name in ('E0','E2','M2_pseudo_archived','text'):
                    key=('M2' if name=='M2_pseudo_archived' else name)+f'_s{t}'
                    prior=old[key];bad=prior!=pr
                    if bad.any():
                        gap=s[ar,pr]-s[ar,prior]
                        if (gap[bad]>3e-6).any():raise ValueError('Archived prediction mismatch '+key)
                        near_ties+=int(bad.sum())
                predictions[f'{name}_s{t}']=pr.astype(np.int16)
                other=s.copy();other[ar,yy]=-np.inf;rival=other.argmax(1)
                margin=s[ar,yy]-s[ar,rival]
                acc[name].append(float(100*ok.mean()))
                for group,mask in masks.items():
                    if not mask.any():continue
                    rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                        accuracy=float(100*ok[mask].mean()),delta_E2=float(100*(ok.astype(float)-refok)[mask].mean()),
                        delta_old_M2=float(100*(ok.astype(float)-oldok)[mask].mean()),
                        rescue_old_pct=float(100*(ok&~oldok)[mask].mean()),harm_old_pct=float(100*(~ok&oldok)[mask].mean()),
                        mean_margin=float(margin[mask].mean()),
                        novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                        base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
                for c in range(t+1):
                    mask=(yy>=(ends[c-1] if c else 0))&(yy<ends[c])
                    cohorts.append(dict(method=name,session=t,cohort=c,accuracy=float(100*ok[mask].mean())))
                if name in weights:
                    w=weights[name];parts=[]
                    for jj in np.array_split(ix,max(1,(len(ix)+511)//512)):
                        a=dense(Q,jj,dev)
                        a=a/((a*w)@Dt).norm(dim=1,keepdim=True).clamp_min(1e-12)
                        parts.append(((a*w.square())@cbanks[name].T).cpu().numpy())
                    match=np.concatenate(parts);mm=match[ar,yy]-match[ar,rival]
                    for group,mask in masks.items():
                        if mask.any():mechanisms.append(dict(method=name,session=t,group=group,
                            direct_margin=float(mm[mask].mean()),interaction_margin=float((margin-mm)[mask].mean())))
            print(dataset,'session',t,{m:round(acc[m][-1],3) for m in METHODS},flush=True)
            write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
            write_csv(out/'mechanism.csv',mechanisms)
            if t==0:del A
            del At
    summary=[dict(dataset=dataset,seed=args.seed,method=m,final=acc[m][-1],avg=float(np.mean(acc[m])),
                  final_delta_E2=acc[m][-1]-acc['E2'][-1],avg_delta_E2=float(np.mean(acc[m])-np.mean(acc['E2'])),
                  final_delta_old_M2=acc[m][-1]-acc['M2_pseudo_archived'][-1],
                  avg_delta_old_M2=float(np.mean(acc[m])-np.mean(acc['M2_pseudo_archived'])),
                  session_acc=json.dumps(acc[m])) for m in METHODS]
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,**predictions)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diagnostics,near_ties=near_ties)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    from types import SimpleNamespace
    rng=np.random.default_rng(1);D=torch.from_numpy(unit(rng.normal(size=(32,8)).astype(np.float32)))
    A=sp.csr_matrix(rng.random((47,32)).astype(np.float32))
    groups=[np.arange(20),np.arange(20,47)];dev=torch.device('cpu')
    b=base_means(A,groups,dev);counts=torch.tensor([20.,27.]);ids=np.array([0,20,21])
    a=dense(A,ids,dev);y=torch.tensor([0,1,1]);w=torch.rand(32).clamp_min(.05)
    s=base_logits(a,y,b,counts,D,w,True)
    for j,c in enumerate(y.tolist()):
        keep=groups[c][groups[c]!=ids[j]]
        true=emb(a[j:j+1],D,w)@emb(base_means(A,[keep],dev),D,w).T
        torch.testing.assert_close(s[j,c],true.squeeze(),atol=1e-6,rtol=1e-5)
    args=SimpleNamespace(seed=1,steps=4,lr=.01,temperature=20.,reg=.1)
    for loo in (False,True):
        w,logs=fit_base(A,groups,D,args,dev,loo)
        assert torch.isfinite(w).all() and (w>=.05).all() and (w<=1).all()
        assert logs[-1]['unique_base_seen']==47
    print('M2 base training / exact LOO / unequal class sizes / coverage: PASS')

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
    p.add_argument('--reference-dir',default='output/splice_fscil_v0')
    p.add_argument('--output',default='output/splice_fscil_m2_base')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01)
    p.add_argument('--steps',type=int,default=80);p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--temperature',type=float,default=20.);p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires a single dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
