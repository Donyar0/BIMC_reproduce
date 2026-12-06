"""M1 discriminative fidelity decomposition (DFD), formal FSCIL.
F0 original; F1 trace-matched isotropic; F2 equal-rank random; F3 base discriminative.
Same SpLiCE atoms; change only reconstruction objective, then normalize in original
centered CLIP space. M2 architecture unchanged and refitted per representation.
No synthetic incremental tasks, no replay, no test fitting, no M3.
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

ETA=1.
VARIANTS=('F0','F1','F2','F3')

def subspaces(x,groups,seed):
    # Pairwise differences of unit centered visual prototypes span centered rows.
    p=unit(np.stack([x[ix].mean(0) for ix in groups]))
    a=p.astype(np.float64);a-=a.mean(0)
    _,sv,v=np.linalg.svd(a,full_matrices=False)
    rank=int((sv>sv[0]*1e-7).sum())
    if rank<1:raise ValueError('Empty discriminative subspace')
    U=v[:rank].T
    R,_=np.linalg.qr(np.random.default_rng(seed+20261206).normal(size=U.shape))
    return U.astype(np.float32),R.astype(np.float32),sv

def transform(x,U,tag,rank):
    if tag=='F0':return x
    if tag=='F1':return (x*np.sqrt(1+ETA*rank/x.shape[1])).astype(np.float32)
    return (x+(np.sqrt(1+ETA)-1)*((x@U)@U.T)).astype(np.float32)

def error_stats(x,rawrec,normrec,U,labels,tag,split):
    er=x-rawrec;en=x-normrec
    rows=[]
    for group,mask in [('all',np.ones(len(x),bool)),('base',labels==0),('novel',labels==1)]:
        if mask.any():
            rows.append(dict(variant=tag,split=split,group=group,n=int(mask.sum()),
                raw_mse=float(np.square(er[mask]).sum(1).mean()),
                raw_disc_mse=float(np.square(er[mask]@U).sum(1).mean()),
                unit_mse=float(np.square(en[mask]).sum(1).mean()),
                unit_disc_mse=float(np.square(en[mask]@U).sum(1).mean())))
    return rows

def coeff(x,D,Dt,tag,U,rank,args,cache,fp,split,labels,disc):
    # decompose() returns raw nonnegative coefficients (never normalize with Dt).
    # Distinct cache identity includes transformed dictionary, inputs, and solver.
    if tag=='F0':
        key=hashlib.sha256(D.tobytes()+x.tobytes()+fp.encode()+
              json.dumps([args.penalty,args.max_iter,args.tol,args.decomp_batch,'fscil-v0']).encode()).hexdigest()[:24]
        folder=cache/key
        xx=x
    else:
        xx=transform(x,U,tag,rank)
        key=hashlib.sha256(Dt.tobytes()+xx.tobytes()+fp.encode()+
             json.dumps([args.penalty,args.max_iter,args.tol,args.decomp_batch,'dfd-v1']).encode()).hexdigest()[:24]
        folder=cache/'dfd'/key
    W,g,it=decompose(xx,Dt,args,folder,split)
    if not np.isfinite(g).all() or float(g.max())>args.tol:
        raise ValueError(f'{tag}/{split}: gap {g.max()} exceeds tolerance; increase --max-iter')
    rawrec=np.asarray(W@D)
    A,zero=normalize_sparse(W,D,tag+'/'+split)
    stats=error_stats(x,rawrec,np.asarray(A@D),disc,labels,tag,split)
    for row in stats:
        row.update(mean_nnz=float(W.getnnz(axis=1).mean()),zero_rows=int(zero.sum()))
    return A,dict(cache=str(folder),max_gap=float(g.max()),zero=int(zero.sum()),rows=len(x),max_iter_used=max(it)),stats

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
    rank=U.shape[1]
    np.savez_compressed(out/'subspaces.npz',discriminative=U,random=R,singular_values=sv)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        rank=rank,eta=ETA,note='Base subspace spans all pairwise differences of centered unit visual class prototypes. Random subspace matched rank and eta; isotropic metric matches mean eigenvalue. Equivalent Euclidean solver uses xT and DT, where T=sqrt(I+eta P); coefficients normalized with original D. F0 uses prior exact cache. Fixed eta=1, original penalty. Both support and query use same fixed transform. M2 refit independently with unchanged ordinary base LOO training. Fixed raw centered visual banks used only for margin preservation diagnostics; official test not used for fitting. No pseudo tasks, replay or M3.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];cohorts=[];preds={};summary=[];training=[];recon_rows=[];margin_rows=[];diags={}
    # Reference classifier uses only supports, no test-derived parameters.
    refbank=unit(np.stack([centered_all[ix].mean(0) for ix in groups]))
    for tag in VARIANTS:
        t0=time.monotonic()
        basis=R if tag=='F2' else U
        DD=transform(D,basis,tag,rank)
        A,db,stats=coeff(centered_all[:cuts[base]],D,DD,tag,basis,rank,args,cache,fp,'base',
                         np.zeros(cuts[base],dtype=int),U)
        recon_rows.extend(stats)
        w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
        training.extend(dict(variant=tag,**z) for z in logs)
        np.savez_compressed(out/(tag+'_weights.npz'),w=w.cpu().numpy())
        Q,dq,stats=coeff(test_center,D,DD,tag,basis,rank,args,cache,fp,'test',(y>=base).astype(int),U)
        recon_rows.extend(stats)
        diag={'base':db,'test':dq}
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
                At,dd,stats=coeff(centered_all[i0:i1],D,DD,tag,basis,rank,args,cache,fp,f'session{t}',
                                  np.ones(i1-i0,dtype=int),U)
                diag[f'session{t}']=dd;recon_rows.extend(stats)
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
    rng=np.random.default_rng(1)
    D=unit(rng.normal(size=(32,8)).astype(np.float32))
    x=unit(rng.normal(size=(12,8)).astype(np.float32))
    U,R,sv=subspaces(x,[np.arange(4),np.arange(4,8),np.arange(8,12)],1)
    rank=U.shape[1]
    assert rank==2
    np.testing.assert_allclose(U.T@U,np.eye(rank),atol=1e-6)
    np.testing.assert_allclose(R.T@R,np.eye(rank),atol=1e-6)
    a=rng.random((12,32)).astype(np.float32)
    e=x-a@D
    xx=transform(x,U,'F3',rank);dd=transform(D,U,'F3',rank)
    np.testing.assert_allclose(np.square(xx-a@dd).sum(1),
        np.square(e).sum(1)+ETA*np.square(e@U).sum(1),rtol=2e-6,atol=2e-5)
    for tag in VARIANTS:
        basis=R if tag=='F2' else U
        dt=torch.from_numpy(transform(D,basis,tag,rank))
        xt=torch.from_numpy(transform(x,basis,tag,rank))
        L=float(torch.linalg.eigvalsh(dt.T@dt).max())*1.001
        w,g,it=fista(xt,dt,.025,L,6000,.001)
        assert float(g.max())<=.001
        assert (w>=0).all()
        A,zero=normalize_sparse(__import__('scipy.sparse',fromlist=['csr_matrix']).csr_matrix(w.numpy()),D,tag)
        np.testing.assert_allclose(np.linalg.norm(A@D,axis=1)[~zero],1,atol=1e-6)
    print('DFD objective equivalence / orthonormal subspaces / convergence / original-space normalization: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_fidelity')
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
