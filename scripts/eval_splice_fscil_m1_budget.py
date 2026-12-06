"""M1 budget-aware discriminative concept representation.
J0 original; J1 archived H3; J2 archived H3 terminal budget; J3 budget reconstruction-only training;
J4 budget classification training. V0 centered visual; V1 trained visual adapter;
V2 direct visual output of archived H3 map; V3 direct visual output of J4 map.
Hard per-image budget from original SpLiCE nonzero count, terminal top-k in training AND inference.
No new losses, no pseudo tasks, no future label fitting. Same 32-step finite refinement.
"""
import argparse, json, time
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
from eval_splice_fscil_m1_sparsity import load_h3, refined_raw, coeff_stats, visual_rep, train_visual
VARIANTS=('J0','J1','J2','J3','J4','V0','V1','V2','V3')
ETA=1.

def budget_project(a,k):
    # Euclidean projection onto nonnegative vectors with at most k positives.
    # For fixed active set, gather/scatter has the exact piecewise derivative;
    # selection itself is discontinuous at ties. No straight-through estimator.
    if a.ndim!=2 or k.shape!=(len(a),):raise ValueError('Budget shape mismatch')
    m=int(k.max())
    if m==0:return a*0.
    v,ix=torch.topk(a,m,dim=1,sorted=True)
    keep=torch.arange(m,device=a.device)[None,:]<k[:,None]
    return torch.zeros_like(a).scatter(1,ix,v*keep)

def budget_refine(x,a,D,B,L,penalty):
    return budget_project(refine(x,a,D,B,L,penalty),(a>0).sum(1))

@torch.no_grad()
def snapshot(W,X,groups,D,B,L,args):
    # A detached snapshot of all real base sample unit reconstructions.
    # No synthetic tasks, no shot subsampling, no test-derived information.
    r=[];recon=[];nnz=[]
    for i in range(0,len(X),TRAIN_BATCH):
        ix=np.arange(i,min(i+TRAIN_BATCH,len(X)))
        a=dense(W,ix,D.device)
        aa=budget_refine(X[ix],a,D,B,L,args.penalty)
        raw=aa@D
        r.append(F.normalize(raw,dim=1))
        recon.append((X[ix]-raw).square().sum(1)+args.penalty*aa.sum(1))
        nnz.append((aa>0).sum(1))
    R=torch.cat(r)
    sums=torch.stack([R[ix].sum(0) for ix in groups])
    if (sums.norm(dim=1)<=1e-12).any():raise ValueError('Zero snapshot class')
    return R,sums,torch.cat(recon),torch.cat(nnz)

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
            aa=budget_refine(xx,a,D,B,L,args.penalty)
            r=aa@D
            recon=((xx-r).square().sum(1)+args.penalty*aa.sum(1)).mean()
            logits=prototype_logits(r,yy[ix],R[ix],sums)
            ce=F.cross_entropy(args.temperature*logits,yy[ix])
            loss=recon+ETA*ce if tag=='J4' else recon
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
def capped_raw(W,x,D,B,L,args):
    parts=[]
    for i in range(0,len(x),args.decomp_batch):
        ix=np.arange(i,min(i+args.decomp_batch,len(x)))
        a=dense(W,ix,D.device)
        xx=torch.as_tensor(x[ix],device=D.device,dtype=torch.float32)
        z=budget_refine(xx,a,D,B,L,args.penalty)
        if not torch.isfinite(z).all() or ((z>0).sum(1)>(a>0).sum(1)).any():
            raise ValueError('Invalid budgeted coefficients')
        parts.append(sp.csr_matrix(z.cpu().numpy()))
    Z=sp.vstack(parts,format='csr');Z.eliminate_zeros()
    return Z

def make_coeff(x,D,Dt,W0,W3,tag,maps,L,args,split,labels):
    if tag=='J0':source=W0;W=W0
    elif tag=='J1':source=W3;W=W3
    elif tag=='J2':
        source=W3;W=capped_raw(W0,x,Dt,maps['J2'],L,args)
    elif tag in ('J3','J4'):
        W=capped_raw(W0,x,Dt,maps[tag],L,args);source=W
    else:raise ValueError(tag)
    counts=W.getnnz(axis=1);budget=W0.getnnz(axis=1)
    A,rows=coeff_stats(W,source,D,tag,split,labels)
    for row in rows:
        mask=np.ones(len(counts),bool) if row['group']=='all' else labels==(0 if row['group']=='base' else 1)
        row.update(mean_budget=float(budget[mask].mean()),
            budget_violation_pct=float(100*(counts[mask]>budget[mask]).mean()),
            budget_saturation_pct=float(100*(counts[mask]==budget[mask]).mean()))
    if tag in ('J2','J3','J4') and np.any(counts>budget):raise ValueError('Hard budget violated')
    return A,rows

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
    W0,db=raw_coeff(centered_all[:cuts[base]],D,args,cache,fp,'base')
    W0.eliminate_zeros()
    maps={'J1':B,'J2':B}
    map_logs=[]
    for tag in ('J3','J4'):
        BB,logs=train_map(W0,centered_all[:cuts[base]],groups[:base],Dt,L,args,tag)
        maps[tag]=BB;map_logs.extend(logs)
        np.savez_compressed(out/(tag+'_map.npz'),B=BB.cpu().numpy())
    write_csv(out/'map_training.csv',map_logs)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        h3_source=str(source),refine_steps=REFINE_STEPS,train_epochs=TRAIN_EPOCHS,
        note='J0 original, J1 archived H3, J2 frozen H3 with terminal top-k, J3 and J4 trained from zero map with identical terminal top-k in training and inference; J3 reconstruction only, J4 original reconstruction plus cosine concept prototype CE. K equals each input original LASSO nonzero count; upper bound, not exact positive count. No new penalty or straight-through gradient. Nonconvex terminal projection is not a global constrained solver. Snapshot references detached, true base labels only, same actual base images and original LOO. V1 independently trained direct visual adapter, V2 and V3 bypass concept stage with exactly J1 and J4 maps respectively; bypass is not independently optimized, so retain V1. M2 refit per concept representation. No pseudo tasks, replay, test fitting or M3.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];cohorts=[];preds={};summary=[];training=[];sparse_rows=[];diags={'base':db}
    def pair(x,split):
        A,d=raw_coeff(x,D,args,cache,fp,split);A.eliminate_zeros()
        diags[split]=d
        return A,refined_raw(A,x,Dt,B,L,args)
    base_trip=(W0,refined_raw(W0,centered_all[:cuts[base]],Dt,B,L,args))
    test_trip=pair(test_center,'test')
    inc_trips={}
    for t,ids in enumerate(tasks[1:],1):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        inc_trips[t]=pair(centered_all[i0:i1],f'session{t}')
    for tag in VARIANTS:
        t0=time.monotonic();visual=tag.startswith('V')
        if visual:
            BB={'V0':torch.zeros_like(V),'V1':V,'V2':maps['J1'],'V3':maps['J4']}[tag]
            weights={'VIS':None}
            with torch.no_grad():qfeat={'VIS':visual_rep(torch.as_tensor(test_center,device=dev),BB)}
        else:
            A,stats=make_coeff(centered_all[:cuts[base]],D,Dt,*base_trip,tag,maps,L,args,'base',np.zeros(cuts[base],int))
            sparse_rows.extend(stats)
            w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
            training.extend(dict(variant=tag,**z) for z in logs)
            np.savez_compressed(out/(tag+'_weights.npz'),w=w.cpu().numpy())
            Q,stats=make_coeff(test_center,D,Dt,*test_trip,tag,maps,L,args,'test',(y>=base).astype(int))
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
                    At,stats=make_coeff(centered_all[i0:i1],D,Dt,*inc_trips[t],tag,maps,L,args,f'session{t}',np.ones(i1-i0,int))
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
        for tag,ref in [('J0','H0'),('J1','H3')]:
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
    a=torch.tensor([[1.,0.,3.,2.],[0.,2.,0.,1.],[0.,0.,0.,0.]],requires_grad=True)
    k=torch.tensor([2,1,0]);Z=budget_project(a,k)
    torch.testing.assert_close(Z,torch.tensor([[0.,0.,3.,2.],[0.,2.,0.,0.],[0.,0.,0.,0.]]))
    Z.sum().backward()
    torch.testing.assert_close(a.grad,torch.tensor([[0.,0.,1.,1.],[0.,1.,0.,0.],[0.,0.,0.,0.]]))
    from eval_attribute_foundation import fista
    rng=np.random.default_rng(11)
    x=unit(rng.normal(size=(12,8)).astype(np.float32))
    D=torch.from_numpy(unit(rng.normal(size=(32,8)).astype(np.float32)))
    X=torch.from_numpy(x);L=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    w,g,it=fista(X,D,.025,L,6000,.001)
    assert float(g.max())<=.001
    W=sp.csr_matrix(w.numpy());groups=[np.arange(4),np.arange(4,8),np.arange(8,12)]
    args=argparse.Namespace(penalty=.025,decomp_batch=4,seed=1,temperature=20.)
    B,logs=train_map(W,x,groups,D,L,args,'J4')
    assert B.shape==(8,8) and len(logs)==TRAIN_EPOCHS+1
    Q=capped_raw(W,x,D,B,L,args)
    assert np.all(Q.getnnz(axis=1)<=W.getnnz(axis=1))
    print('Hard budget / piecewise gradient / same train-inference operator / real-base LOO: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_budget')
    p.add_argument('--source-root',default='output/splice_fscil_m1_classification')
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
