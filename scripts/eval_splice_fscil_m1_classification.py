"""M1 classification-driven concept decomposition, formal FSCIL.
H0 original; H1 extra 32 fixed FISTA steps; H2 learned reconstruction only;
H3 learned reconstruction + actual concept prototype CE.
Real base classes only. Snapshot concept banks refreshed once per epoch,
own sample excluded from reference sum, stop gradient through references.
Same 32-step sparse refinement and 512x512 linear map for matched controls.
No pseudo tasks, replay, predicted labels or official test fitting.
"""
import argparse, json, time, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit, decompose, fista
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb, normalize_sparse
from eval_splice_fscil_m2_base import fit_base, base_means

import scipy.sparse as sp
from eval_splice_fscil_m1_fidelity import subspaces,error_stats
VARIANTS=('H0','H1','H2','H3')
REFINE_STEPS=32
TRAIN_EPOCHS=3
TRAIN_BATCH=128
TRAIN_LR=.001
ETA=1.

def raw_coeff(x,D,args,cache,fp,split):
    key=hashlib.sha256(D.tobytes()+x.tobytes()+fp.encode()+
        json.dumps([args.penalty,args.max_iter,args.tol,args.decomp_batch,'fscil-v0']).encode()).hexdigest()[:24]
    W,g,it=decompose(x,D,args,cache/key,split)
    if not np.isfinite(g).all() or float(g.max())>args.tol:
        raise ValueError(f'{split}: original solver gap {g.max()} exceeds tolerance')
    return W,dict(cache=str(cache/key),max_gap=float(g.max()),max_iter_used=max(it),rows=len(x))

def refine(x,a,D,B,L,penalty,steps=REFINE_STEPS):
    # Exact same finite unrolled nonnegative proximal iterations during train and inference.
    # B adjusts only the reconstruction target; atoms remain unchanged.
    target=x+x@B
    target_dot=target@D.T-penalty/2
    w=a;v=a;t=1.
    for _ in range(steps):
        new=(v-((v@D)@D.T-target_dot)/L).clamp_min(0)
        nt=(1+(1+4*t*t)**.5)/2
        v=new+(t-1)/nt*(new-w)
        w,t=new,nt
    return w

@torch.no_grad()
def snapshot(W,X,groups,D,B,L,args):
    # A detached snapshot of all real base sample unit reconstructions.
    # No synthetic tasks, no shot subsampling, no test-derived information.
    r=[];recon=[];nnz=[]
    for i in range(0,len(X),TRAIN_BATCH):
        ix=np.arange(i,min(i+TRAIN_BATCH,len(X)))
        a=dense(W,ix,D.device)
        aa=refine(X[ix],a,D,B,L,args.penalty)
        raw=aa@D
        r.append(F.normalize(raw,dim=1))
        recon.append((X[ix]-raw).square().sum(1)+args.penalty*aa.sum(1))
        nnz.append((aa>0).sum(1))
    R=torch.cat(r)
    sums=torch.stack([R[ix].sum(0) for ix in groups])
    if (sums.norm(dim=1)<=1e-12).any():raise ValueError('Zero snapshot class')
    return R,sums,torch.cat(recon),torch.cat(nnz)

def prototype_logits(r,y,reference,sums):
    # Same cosine classifier as E2, using previous snapshot of the map.
    # Own reference contribution is subtracted exactly, even when the query
    # map has changed within the epoch. No gradient through reference bank.
    r=F.normalize(r,dim=1)
    p=F.normalize(sums,dim=1)
    own=F.normalize(sums[y]-reference,dim=1)
    logits=r@p.T
    return logits.scatter(1,y[:,None],(r*own).sum(1,keepdim=True))

@torch.no_grad()
def assess(W,X,yy,groups,D,B,L,args,tag,epoch,initial=None):
    R,sums,recon,nnz=snapshot(W,X,groups,D,B,L,args)
    logits=prototype_logits(R,yy,R,sums)
    ce=F.cross_entropy(args.temperature*logits,yy)
    own=logits.gather(1,yy[:,None]).squeeze(1)
    rival=logits.masked_fill(F.one_hot(yy,len(groups)).bool(),-torch.inf).max(1).values
    row=dict(variant=tag,epoch=epoch,base_snapshot_ce=float(ce),
        base_snapshot_accuracy=float(100*(logits.argmax(1)==yy).float().mean()),
        base_snapshot_margin=float((own-rival).mean()),original_objective=float(recon.mean()),
        mean_nnz=float(nnz.float().mean()),map_frobenius=float(B.norm()),
        target_shift_norm=float((X@B).norm(dim=1).mean()),
        mean_cos_to_initial=float((R*initial).sum(1).mean()) if initial is not None else 1.)
    return R,sums,row

def train_map(W,x,groups,D,L,args,tag):
    dev=D.device;dim=D.shape[1]
    B=torch.zeros(dim,dim,device=dev)
    if tag in ('H0','H1'):return B,[]
    B.requires_grad_(True)
    opt=torch.optim.Adam([B],lr=TRAIN_LR)
    X=torch.as_tensor(x,device=dev,dtype=torch.float32)
    labels=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(x))):raise ValueError('Base index order')
    yy=torch.as_tensor(labels,device=dev)
    rng=np.random.default_rng(args.seed)
    R,sums,initial_row=assess(W,X,yy,groups,D,B,L,args,tag,0)
    initial=R
    initial_row.update(online_loss=None,online_ce=None,online_recon=None,mean_grad_norm=None)
    logs=[initial_row]
    print('Map initial',initial_row,flush=True)
    for epoch in range(TRAIN_EPOCHS):
        order=rng.permutation(len(x));stats=np.zeros(4)
        for i in range(0,len(order),TRAIN_BATCH):
            ix=order[i:i+TRAIN_BATCH];xx=X[ix];a=dense(W,ix,dev)
            aa=refine(xx,a,D,B,L,args.penalty)
            r=aa@D
            recon=((xx-r).square().sum(1)+args.penalty*aa.sum(1)).mean()
            logits=prototype_logits(r,yy[ix],R[ix],sums)
            ce=F.cross_entropy(args.temperature*logits,yy[ix])
            loss=recon+ETA*ce if tag=='H3' else recon
            opt.zero_grad(set_to_none=True);loss.backward()
            gn=float(B.grad.norm())
            if not np.isfinite(gn):raise ValueError('Nonfinite gradient')
            opt.step()
            if not torch.isfinite(B).all():raise ValueError('Nonfinite learned map')
            stats+=len(ix)*np.array([float(loss.detach()),float(ce.detach()),float(recon.detach()),gn])
        R,sums,row=assess(W,X,yy,groups,D,B,L,args,tag,epoch+1,initial)
        row.update(online_loss=stats[0]/len(x),online_ce=stats[1]/len(x),
                   online_recon=stats[2]/len(x),mean_grad_norm=stats[3]/len(x))
        logs.append(row)
        print('Map training',row,flush=True)
    return B.detach(),logs

@torch.inference_mode()
def apply(W,x,D,B,L,args,tag,split,labels,disc):
    if tag=='H0':Z=W
    else:
        parts=[]
        for i in range(0,len(x),args.decomp_batch):
            ix=np.arange(i,min(i+args.decomp_batch,len(x)))
            xx=torch.as_tensor(x[ix],device=D.device,dtype=torch.float32)
            a=dense(W,ix,D.device)
            aa=refine(xx,a,D,B,L,args.penalty)
            if not torch.isfinite(aa).all():raise ValueError('Nonfinite refinement')
            parts.append(sp.csr_matrix(aa.cpu().numpy()))
        Z=sp.vstack(parts,format='csr')
    d=D.cpu().numpy()
    rawrec=np.asarray(Z@d)
    A,zero=normalize_sparse(Z,d,tag+'/'+split)
    stats=error_stats(x,rawrec,np.asarray(A@d),disc,labels,tag,split)
    for row in stats:
        mask=np.ones(len(x),bool) if row['group']=='all' else labels==(0 if row['group']=='base' else 1)
        row.update(mean_nnz=float(Z.getnnz(axis=1)[mask].mean()),zero_rows=int(zero[mask].sum()),
                   original_objective=float((np.square(x-rawrec).sum(1)+args.penalty*np.asarray(Z.sum(1)).ravel())[mask].mean()))
    return A,dict(zero=int(zero.sum()),rows=len(x),refine_steps=0 if tag=='H0' else REFINE_STEPS),stats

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
    U,R,sv=subspaces(centered_all[:cuts[base]],groups[:base],args.seed)
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        eta=ETA,refine_steps=REFINE_STEPS,train_epochs=TRAIN_EPOCHS,train_lr=TRAIN_LR,train_batch=TRAIN_BATCH,
        note='H0 original exact cached FISTA. H1 32 extra FISTA steps with zero map. H2 shared target correction trained on LASSO objective. H3 same architecture and iterations, adds temperature-scaled CE of normalized reconstructed query against actual concept prototypes. Reference bank refreshed at each epoch start from all real base images; own snapshot contribution removed from own reference sum. Stop gradient through snapshot: not exact end-to-end joint prototype gradient. All class labels only used during real base training. Same finite unroll during support and query inference, no labels. No pseudo tasks, replay, test fitting or M3. M2 refit independently with unchanged base LOO protocol. Original solver gap checked, not claimed for finite refinement. Base CE/accuracy/margin are in-sample LOO snapshot diagnostics, not heldout accuracy.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];cohorts=[];preds={};summary=[];training=[];recon_rows=[];margin_rows=[];diags={};map_logs=[]
    refbank=unit(np.stack([centered_all[ix].mean(0) for ix in groups]))
    W0,raw_db=raw_coeff(centered_all[:cuts[base]],D,args,cache,fp,'base')
    # All learning of M1 uses the true base images alone.
    maps={}
    for tag in VARIANTS:
        B,logs=train_map(W0,centered_all[:cuts[base]],groups[:base],Dt,L,args,tag)
        maps[tag]=B;map_logs.extend(logs)
        np.savez_compressed(out/(tag+'_map.npz'),B=B.cpu().numpy())
    write_csv(out/'map_training.csv',map_logs)
    Q0,raw_dq=raw_coeff(test_center,D,args,cache,fp,'test')
    for tag in VARIANTS:
        t0=time.monotonic();B=maps[tag]
        A,db,stats=apply(W0,centered_all[:cuts[base]],Dt,B,L,args,tag,'base',
                         np.zeros(cuts[base],dtype=int),U)
        recon_rows.extend(stats)
        w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
        training.extend(dict(variant=tag,**z) for z in logs)
        np.savez_compressed(out/(tag+'_weights.npz'),w=w.cpu().numpy())
        Q,dq,stats=apply(Q0,test_center,Dt,B,L,args,tag,'test',(y>=base).astype(int),U)
        recon_rows.extend(stats)
        diag={'base':db,'test':dq,'raw_base':raw_db,'raw_test':raw_dq}
        weights={'E2':torch.ones_like(w),'M2':w}
        qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
                for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
                for m,ww in weights.items()}
        normrec=np.asarray(Q@D)
        del Q
        banks={};acc={m:[] for m in weights}
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
            local=[groups[c]-i0 for c in ids]
            if t==0:At=A
            else:
                V0,raw_dd=raw_coeff(centered_all[i0:i1],D,args,cache,fp,f'session{t}')
                At,dd,stats=apply(V0,centered_all[i0:i1],Dt,B,L,args,tag,f'session{t}',
                                  np.ones(i1-i0,dtype=int),U)
                diag[f'session{t}']=dd;diag[f'raw_session{t}']=raw_dd;recon_rows.extend(stats)
                del V0
            b=base_means(At,local,dev)
            end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
            prev=int(ends[t-1]) if t else 0
            masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
                   'current':yy>=prev,'previous':yy<prev}
            # Fixed reference rivals chosen using original features, not each
            # method's own scores. Compare signed and absolute margin errors.
            ref=test_center[ix]@refbank[:end].T
            other=ref.copy();other[ar,yy]=-np.inf;rival=other.argmax(1)
            diff=refbank[yy]-refbank[rival]
            old=(test_center[ix]*diff).sum(1)
            new=(normrec[ix]*diff).sum(1)
            delta=new-old
            for group,mask in masks.items():
                if mask.any():margin_rows.append(dict(variant=tag,session=t,group=group,n=int(mask.sum()),
                    original_margin=float(old[mask].mean()),reconstructed_margin=float(new[mask].mean()),
                    mean_delta=float(delta[mask].mean()),mae=float(np.abs(delta[mask]).mean()),
                    positive_to_nonpositive_pct=float(100*((old[mask]>0)&(new[mask]<=0)).mean())))
            for m,ww in weights.items():
                name=tag+'_'+m
                p=emb(b,Dt,ww,strict=True)
                banks[m]=torch.cat([banks[m],p]) if t else p
                s=(qfeat[m][ix]@banks[m].T).cpu().numpy()
                pr=s.argmax(1);ok=pr==yy
                other=s.copy();other[ar,yy]=-np.inf
                margin=s[ar,yy]-other.max(1)
                acc[m].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
                for group,mask in masks.items():
                    if mask.any():rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                        accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                        novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                        base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
                for j in range(t+1):
                    mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                    cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
            print(dataset,tag,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
            if t==0:del A
            del At
        for m,v in acc.items():
            summary.append(dict(dataset=dataset,seed=args.seed,method=tag+'_'+m,final=v[-1],
                           avg=float(np.mean(v)),session_acc=json.dumps(v)))
        diags[tag]=diag
        write_csv(out/'summary.csv',summary);write_csv(out/'session.csv',rows)
        write_csv(out/'taskwise.csv',cohorts);write_csv(out/'training.csv',training)
        write_csv(out/'reconstruction.csv',recon_rows);write_csv(out/'fixed_margin.csv',margin_rows)
        print(dataset,tag,'seconds',time.monotonic()-t0,flush=True)
        del qfeat,banks,normrec,w
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    rng=np.random.default_rng(1);torch.manual_seed(1)
    D=torch.from_numpy(unit(rng.normal(size=(32,8)).astype(np.float32)))
    x=torch.from_numpy(unit(rng.normal(size=(12,8)).astype(np.float32)))
    L=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    a,g,it=fista(x,D,.025,L,6000,.001)
    assert float(g.max())<=.001
    B=torch.zeros(8,8,requires_grad=True)
    r=refine(x,a,D,B,L,.025)
    assert (r>=0).all()
    groups=[np.arange(4),np.arange(4,8),np.arange(8,12)]
    y=torch.arange(3).repeat_interleave(4)
    reference=F.normalize(r.detach()@D,dim=1)
    sums=torch.stack([reference[ix].sum(0) for ix in groups])
    logits=prototype_logits(r@D,y,reference,sums)
    for i in range(len(x)):
        for j in range(len(groups)):
            ids=[k for k in groups[j] if k!=i]
            expected=(reference[i]*F.normalize(reference[ids].mean(0),dim=0)).sum()
            torch.testing.assert_close(logits[i,j],expected,atol=1e-6,rtol=1e-5)
    F.cross_entropy(20*logits,y).backward()
    assert B.grad is not None and torch.isfinite(B.grad).all() and B.grad.norm()>0
    W=sp.csr_matrix(a.numpy())
    args=argparse.Namespace(penalty=.025,decomp_batch=4,seed=1,temperature=20.)
    learned,logs=train_map(W,x.numpy(),groups,D,L,args,'H3')
    assert len(logs)==TRAIN_EPOCHS+1 and torch.isfinite(learned).all()
    U=np.eye(8,dtype=np.float32)[:,:2]
    A,diag,stats=apply(W,x.numpy(),D,learned,L,args,'H3','selftest',np.zeros(len(x),int),U)
    assert A.shape==W.shape and diag['rows']==len(x)
    print('Classification-driven M1: exact snapshot LOO logits / CE gradient / shared refinement / train-inference PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_classification')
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
