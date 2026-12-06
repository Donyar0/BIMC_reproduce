"""H3 follow-up: exact per-image concept-count controls and visual linear adapter.
I0 H0; I1 H3; I2 H0 and I3 H3 matched at min(nnz(H0),nnz(H3)).
I4 relaxed unsupervised LASSO, I5 I4 and I6 H3 matched at min(nnz(I4),nnz(H3)).
V0 centered visual cosine; V1 direct visual linear adapter (same 512x512 map).
Reuse completed H3 checkpoint. No new model modules, no test fitting.
Matched truncation arms are diagnostics, not candidate methods.
"""
import argparse, json, time, copy
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit
from eval_splice_fscil_v0 import support_indices, dense, emb, normalize_sparse
from eval_splice_fscil_m2_base import fit_base, base_means
from eval_splice_fscil_m1_classification import (raw_coeff, refine, prototype_logits,
    TRAIN_BATCH, TRAIN_EPOCHS, TRAIN_LR, REFINE_STEPS)
VARIANTS=('I0','I1','I2','I3','I4','I5','I6','V0','V1')
RELAX_RATIO=.25

def load_h3(root,dataset,args,fp,picked,dev,dim):
    # Explicit source is the single completed run with matching protocol.
    matches=[]
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        info=json.loads(p.read_text())
        keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
        if not info.get('complete') or info.get('feature_fingerprint')!=fp:continue
        if any(info['args'].get(k)!=getattr(args,k) for k in keys):continue
        if info.get('refine_steps')!=REFINE_STEPS or not (p.parent/'H3_map.npz').exists():continue
        with np.load(p.parent/'support_indices.npz') as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        matches.append(p.parent)
    if len(matches)!=1:
        raise ValueError(f'Expected exactly one matching completed H3 source in {root}/{dataset}; found {matches}. Supply a source root containing only the intended run.')
    p=matches[0]
    with np.load(p/'H3_map.npz') as z:B=torch.as_tensor(z['B'],device=dev,dtype=torch.float32)
    if B.shape!=(dim,dim) or not torch.isfinite(B).all():raise ValueError('Invalid H3 map')
    return B,p

@torch.inference_mode()
def refined_raw(W,x,D,B,L,args):
    parts=[]
    for i in range(0,len(x),args.decomp_batch):
        ix=np.arange(i,min(i+args.decomp_batch,len(x)))
        a=dense(W,ix,D.device);xx=torch.as_tensor(x[ix],device=D.device,dtype=torch.float32)
        b=refine(xx,a,D,B,L,args.penalty)
        if not torch.isfinite(b).all():raise ValueError('Nonfinite H3 refinement')
        parts.append(sp.csr_matrix(b.cpu().numpy()))
    Z=sp.vstack(parts,format='csr');Z.eliminate_zeros()
    return Z

def top_count(W,k):
    W=W.tocsr();W.eliminate_zeros()
    k=np.asarray(k,dtype=np.int64)
    if len(k)!=W.shape[0] or np.any(k<0) or np.any(k>W.getnnz(axis=1)):raise ValueError('Invalid matched budget')
    ptr=np.r_[0,np.cumsum(k)];v=np.empty(int(ptr[-1]),dtype=W.dtype)
    j=np.empty(int(ptr[-1]),dtype=W.indices.dtype)
    for i,ki in enumerate(k):
        if not ki:continue
        a,b=W.indptr[i:i+2];row=W.data[a:b]
        select=np.arange(len(row)) if ki==len(row) else np.argpartition(row,-int(ki))[-int(ki):]
        select=select[np.argsort(W.indices[a:b][select])]
        v[ptr[i]:ptr[i+1]]=row[select];j[ptr[i]:ptr[i+1]]=W.indices[a:b][select]
    result=sp.csr_matrix((v,j,ptr),shape=W.shape)
    if not np.array_equal(result.getnnz(axis=1),k):raise ValueError('Count match failed')
    return result

def coeff_stats(W,original,D,tag,split,labels):
    counts=W.getnnz(axis=1);old=original.getnnz(axis=1)
    mass=np.asarray(W.sum(1)).ravel();mass0=np.asarray(original.sum(1)).ravel()
    sq=np.asarray(W.multiply(W).sum(1)).ravel()
    eff=mass**2/np.maximum(sq,1e-20)
    a,zero=normalize_sparse(W,D,tag+'/'+split)
    oldrec=np.asarray(original@D);newrec=np.asarray(a@D)
    oldrec=oldrec/np.maximum(np.linalg.norm(oldrec,axis=1,keepdims=True),1e-12)
    cos=(oldrec*newrec).sum(1)
    rows=[]
    for g,m in [('all',np.ones(len(counts),bool)),('base',labels==0),('novel',labels==1)]:
        if not m.any():continue
        rows.append(dict(variant=tag,split=split,group=g,n=int(m.sum()),
            mean_nnz=float(counts[m].mean()),mean_effective_nnz=float(eff[m].mean()),
            original_mean_nnz=float(old[m].mean()),mean_retained_mass=float((mass/np.maximum(mass0,1e-20))[m].mean()),
            mean_cos_to_unpruned=float(cos[m].mean()),zero_rows=int(zero[m].sum())))
    return a,rows

def make_coeff(x,D,Dt,W0,W3,WL,tag,split,labels):
    if tag=='I0':source=W0;W=W0
    elif tag=='I1':source=W3;W=W3
    elif tag=='I4':source=WL;W=WL
    elif tag in ('I2','I3'):
        k=np.minimum(W0.getnnz(axis=1),W3.getnnz(axis=1))
        source=W0 if tag=='I2' else W3;W=top_count(source,k)
    elif tag in ('I5','I6'):
        k=np.minimum(WL.getnnz(axis=1),W3.getnnz(axis=1))
        source=WL if tag=='I5' else W3;W=top_count(source,k)
    else:raise ValueError(tag)
    return coeff_stats(W,source,D,tag,split,labels)

def visual_rep(x,B):
    return F.normalize(x+x@B,dim=1)

def train_visual(x,groups,args,dev):
    X=torch.as_tensor(x,device=dev,dtype=torch.float32)
    yy=torch.as_tensor(np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)]),device=dev)
    B=torch.zeros(X.shape[1],X.shape[1],device=dev,requires_grad=True)
    opt=torch.optim.Adam([B],lr=TRAIN_LR);rng=np.random.default_rng(args.seed)
    logs=[]
    for epoch in range(TRAIN_EPOCHS+1):
        with torch.no_grad():
            R=visual_rep(X,B);sums=torch.stack([R[ix].sum(0) for ix in groups])
            logits=prototype_logits(R,yy,R,sums)
            row=dict(epoch=epoch,ce=float(F.cross_entropy(args.temperature*logits,yy)),
                     loo_accuracy=float(100*(logits.argmax(1)==yy).float().mean()),
                     mean_shift=float((X@B).norm(dim=1).mean()),map_frobenius=float(B.norm()))
            logs.append(row);print('visual adapter',row,flush=True)
        if epoch==TRAIN_EPOCHS:break
        order=rng.permutation(len(X))
        for i in range(0,len(X),TRAIN_BATCH):
            ix=order[i:i+TRAIN_BATCH];xx=X[ix];r=xx+xx@B
            logits=prototype_logits(r,yy[ix],R[ix],sums)
            # Same normalized prototype CE and raw squared reconstruction
            # fidelity, but no coefficient L1 because no dictionary is used.
            loss=(r-xx).square().sum(1).mean()+F.cross_entropy(args.temperature*logits,yy[ix])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if not torch.isfinite(B).all():raise ValueError('Nonfinite visual adapter')
    return B.detach(),logs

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
    B,source=load_h3(args.source_root,dataset,args,fp,picked,dev,D.shape[1])
    V,vl=train_visual(centered_all[:cuts[base]],groups[:base],args,dev)
    write_csv(out/'visual_training.csv',vl)
    np.savez_compressed(out/'visual_map.npz',B=V.cpu().numpy())
    relaxed=copy.copy(args);relaxed.penalty=args.penalty*RELAX_RATIO
    # Smaller L1 penalty can require more iterations. Keep the same gap tolerance
    # and original solver/checkpoint settings; only extend the relaxed solve budget.
    relaxed.max_iter=max(args.max_iter,args.relaxed_max_iter)
    print(dataset,'relaxed solver',dict(penalty=relaxed.penalty,max_iter=relaxed.max_iter,tol=relaxed.tol),flush=True)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        h3_source=str(source),relaxed_penalty=relaxed.penalty,relaxed_max_iter=relaxed.max_iter,refine_steps=REFINE_STEPS,
        note='I2/I3 exact per-image common count=min(H0,H3); I5/I6 exact common count=min(relaxed,H3). Retain largest nonnegative raw coefficients then normalize with original D. Relaxed penalty pre-fixed at lambda/4, not tuned; actual count matched using paired truncation. Count-matched arms depend on both encodings of each input, not test labels, and are diagnostic only. H3 reused unchanged; no sparse retraining. V0 centered visual features; V1 same 512x512 parameter count, epochs, batch size, lr, prototype CE with raw L2 fidelity but no coefficient sparsity loss. Visual adapter controls capacity but not identical hypothesis class or regularization. M2 refit per concept representation. No pseudo tasks, test fitting, replay or new modules.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];cohorts=[];preds={};summary=[];training=[];sparse_rows=[];diags={}
    # Cache raw decomposition and H3 once per split; do not use labels for count matching.
    def triplet(x,split):
        W0,d0=raw_coeff(x,D,args,cache,fp,split)
        W3=refined_raw(W0,x,Dt,B,L,args)
        WL,dl=raw_coeff(x,D,relaxed,cache,fp,split)
        diags[split]={'original':d0,'relaxed':dl}
        return W0,W3,WL
    base_trip=triplet(centered_all[:cuts[base]],'base')
    test_trip=triplet(test_center,'test')
    # Only actual increment support samples are decomposed at their session.
    # Precompute coefficient representations independent of historical classifier.
    inc_trips={}
    for t,ids in enumerate(tasks[1:],1):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        inc_trips[t]=triplet(centered_all[i0:i1],f'session{t}')
    for tag in VARIANTS:
        t0=time.monotonic();visual=tag.startswith('V')
        if visual:
            BB=torch.zeros_like(V) if tag=='V0' else V
            weights={'VIS':None}
            with torch.no_grad():qfeat={'VIS':visual_rep(torch.as_tensor(test_center,device=dev),BB)}
        else:
            A,stats=make_coeff(centered_all[:cuts[base]],D,Dt,*base_trip,tag,'base',np.zeros(cuts[base],int))
            sparse_rows.extend(stats)
            w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
            training.extend(dict(variant=tag,**z) for z in logs)
            np.savez_compressed(out/(tag+'_weights.npz'),w=w.cpu().numpy())
            Q,stats=make_coeff(test_center,D,Dt,*test_trip,tag,'test',(y>=base).astype(int))
            sparse_rows.extend(stats)
            weights={'E2':torch.ones_like(w),'M2':w}
            qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
                    for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
                    for m,ww in weights.items()}
            del Q
        banks={};acc={m:[] for m in weights}
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
            local=[groups[c]-i0 for c in ids]
            if visual:
                with torch.no_grad():
                    rr=visual_rep(torch.as_tensor(centered_all[i0:i1],device=dev),BB)
                    b=F.normalize(torch.stack([rr[ix].mean(0) for ix in local]),dim=1)
            else:
                if t==0:At=A
                else:
                    At,stats=make_coeff(centered_all[i0:i1],D,Dt,*inc_trips[t],tag,f'session{t}',np.ones(i1-i0,int))
                    sparse_rows.extend(stats)
                b=base_means(At,local,dev)
            end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
            prev=int(ends[t-1]) if t else 0
            masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
                   'current':yy>=prev,'previous':yy<prev}
            for m,ww in weights.items():
                name=tag+'_'+m
                p=b if visual else emb(b,Dt,ww,strict=True)
                banks[m]=torch.cat([banks[m],p]) if t else p
                s=(qfeat[m][ix]@banks[m].T).cpu().numpy()
                pr=s.argmax(1);ok=pr==yy
                other=s.copy();other[ar,yy]=-np.inf
                margin=s[ar,yy]-other.max(1)
                acc[m].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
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
            print(dataset,tag,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
            if not visual:
                if t==0:del A
                del At
        for m,v in acc.items():
            summary.append(dict(dataset=dataset,seed=args.seed,method=tag+'_'+m,final=v[-1],
                           avg=float(np.mean(v)),session_acc=json.dumps(v)))
        write_csv(out/'summary.csv',summary);write_csv(out/'session.csv',rows)
        write_csv(out/'taskwise.csv',cohorts);write_csv(out/'sparsity.csv',sparse_rows)
        write_csv(out/'training.csv',training)
        print(dataset,tag,'seconds',time.monotonic()-t0,flush=True)
        del qfeat,banks
    # H3 and H0 reference reproduction using the previous predictions, not tuning.
    checks=[]
    with np.load(source/'predictions.npz') as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for tag,ref in [('I0','H0'),('I1','H3')]:
            for m in ('E2','M2'):
                for t in range(len(tasks)):
                    a=preds[f'{tag}_{m}_s{t}'];b=old[f'{ref}_{m}_s{t}']
                    checks.append(dict(method=tag+'_'+m,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    W=sp.csr_matrix(np.array([[1.,0.,3.,2.],[0.,2.,0.,1.],[0.,0.,0.,0.]],np.float32))
    k=np.array([2,1,0]);Z=top_count(W,k)
    np.testing.assert_array_equal(Z.getnnz(axis=1),k)
    np.testing.assert_allclose(Z.toarray(),[[0,0,3,2],[0,2,0,0],[0,0,0,0]])
    rng=np.random.default_rng(11)
    x=unit(rng.normal(size=(12,8)).astype(np.float32))
    groups=[np.arange(4),np.arange(4,8),np.arange(8,12)]
    args=argparse.Namespace(seed=1,temperature=20.)
    B,logs=train_visual(x,groups,args,torch.device('cpu'))
    assert B.shape==(8,8) and len(logs)==TRAIN_EPOCHS+1
    np.testing.assert_allclose(visual_rep(torch.from_numpy(x),B).norm(dim=1).numpy(),1,atol=1e-6)
    print('Exact count control / visual adapter / ordinary real-base LOO: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_sparsity')
    p.add_argument('--source-root',default='output/splice_fscil_m1_classification')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--relaxed-max-iter',type=int,default=24000,help='Only the relaxed LASSO control: maximum FISTA iterations; same strict tolerance')
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1);p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.relaxed_max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
