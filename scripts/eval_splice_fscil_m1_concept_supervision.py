"""M1 concept-space discriminative acquisition, CKA0-CKA2.
Same fixed semantic dictionary, J4 budget and 32-step refinement.
CKA0 archived J4 reconstructed-space supervision.
CKA1 replace reconstructed CE with direct coefficient-space CE.
CKA2 one CE on equal mean of coefficient and reconstructed logits, TRAINING ONLY.
All deployed classifiers use the same single reconstructed cosine, no M2.
Actual full base samples, no pseudo tasks, no test fitting.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,emb,normalize_sparse
from eval_splice_fscil_m2_base import base_means
from eval_splice_fscil_m1_classification import raw_coeff,prototype_logits,REFINE_STEPS,TRAIN_BATCH,TRAIN_EPOCHS,TRAIN_LR
from eval_splice_fscil_m1_budget import capped_raw,budget_refine
from eval_splice_fscil_m1_structure import source_run
METHODS=('CKA0','CKA1','CKA2')

@torch.no_grad()
def snapshot(W,X,groups,D,B,L,args):
    codes=[];rs=[]
    for i in range(0,len(X),TRAIN_BATCH):
        ix=np.arange(i,min(i+TRAIN_BATCH,len(X)))
        a=budget_refine(X[ix],dense(W,ix,D.device),D,B,L,args.penalty)
        r=a@D;n=r.norm(dim=1,keepdim=True)
        if (n<=1e-12).any():raise ValueError('Zero reconstruction in snapshot')
        rs.append(F.normalize(r,dim=1))
        codes.append(sp.csr_matrix((a/n).cpu().numpy()))
    A=sp.vstack(codes,format='csr')
    R=torch.cat(rs)
    # Coefficients share the exact reconstruction-unit scaling used in
    # deployed class means. LOO subtracts the same snapshot sample.
    cs=base_means(A,groups,D.device)*torch.tensor([len(ix) for ix in groups],device=D.device)[:,None]
    vs=torch.stack([R[ix].sum(0) for ix in groups])
    return A,R,cs,vs

def train_map(W,x,groups,D,L,args,tag):
    X=torch.as_tensor(x,device=D.device,dtype=torch.float32)
    B=torch.zeros(D.shape[1],D.shape[1],device=D.device,requires_grad=True)
    yy=torch.as_tensor(np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)]),device=D.device)
    if not np.array_equal(np.concatenate(groups),np.arange(len(X))):raise ValueError('Base order mismatch')
    opt=torch.optim.Adam([B],lr=TRAIN_LR);rng=np.random.default_rng(args.seed)
    logs=[]
    for epoch in range(TRAIN_EPOCHS+1):
        A,R,cs,vs=snapshot(W,X,groups,D,B,L,args)
        with torch.no_grad():
            totals=np.zeros(4)
            for i in range(0,len(X),TRAIN_BATCH):
                ix=np.arange(i,min(i+TRAIN_BATCH,len(X)))
                a=dense(A,ix,D.device)
                lc=prototype_logits(a,yy[ix],a,cs)
                lv=prototype_logits(R[ix],yy[ix],R[ix],vs)
                totals+=len(ix)*np.array([float(F.cross_entropy(args.temperature*lc,yy[ix])),
                    float(F.cross_entropy(args.temperature*lv,yy[ix])),
                    float((lc.argmax(1)==yy[ix]).float().mean()),
                    float((lv.argmax(1)==yy[ix]).float().mean())])
            row=dict(method=tag,epoch=epoch,concept_loo_ce=totals[0]/len(X),visual_loo_ce=totals[1]/len(X),
                concept_loo_acc=100*totals[2]/len(X),visual_loo_acc=100*totals[3]/len(X),
                map_norm=float(B.norm()),mean_nnz=float(A.getnnz(axis=1).mean()))
            logs.append(row);print(row,flush=True)
        if epoch==TRAIN_EPOCHS:break
        order=rng.permutation(len(X))
        for i in range(0,len(X),TRAIN_BATCH):
            ix=order[i:i+TRAIN_BATCH];xx=X[ix]
            a=budget_refine(xx,dense(W,ix,D.device),D,B,L,args.penalty);r=a@D
            lc=prototype_logits(a,yy[ix],dense(A,ix,D.device),cs)
            lv=prototype_logits(r,yy[ix],R[ix],vs)
            logits=lc if tag=='CKA1' else (lc+lv)*.5
            recon=((xx-r).square().sum(1)+args.penalty*a.sum(1)).mean()
            loss=recon+F.cross_entropy(args.temperature*logits,yy[ix])
            opt.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(B.grad).all():raise ValueError('Nonfinite gradient')
            opt.step()
            if not torch.isfinite(B).all():raise ValueError('Nonfinite map')
        del A,R,cs,vs
    return B.detach(),logs

@torch.no_grad()
def code_scores(A,ids,bank,dev):
    p=F.normalize(bank,dim=1)
    return torch.cat([F.normalize(dense(A,ix,dev),dim=1)@p.T for ix in np.array_split(ids,max(1,(len(ids)+255)//256))]).cpu().numpy()

@torch.no_grad()
def class_diagnostics(A,groups,D,dev,classes,tag,t):
    rows=[]
    for c,ix in zip(classes,groups):
        a=dense(A,ix,dev)
        u=F.normalize(a,dim=1);v=F.normalize(a@D,dim=1)
        n=len(ix)
        # Mean pairwise cosine among the ACTUAL supports; not population risk.
        pair=lambda z:float((z.sum(0).square().sum()-n)/(n*(n-1))) if n>1 else None
        rows.append(dict(method=tag,session=t,class_id=int(c),n=n,
            mean_nnz=float((a>0).sum(1).float().mean()),union_nnz=int((a>0).any(0).sum()),
            concept_pair_cos=pair(u),visual_pair_cos=pair(v)))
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
        j4_source=str(source),
        note='CKA0=archived J4_E2. CKA1 replaces J4 visual cosine CE with direct coefficient cosine CE. CKA2 uses one CE with the arithmetic mean of the two normalized logit vectors during training only, fixed equal coefficients. Identical 512x512 map capacity, zero initialization, actual base training samples, optimizer, batch, temperature, reconstruction loss, 32-step budgeted refinement and terminal per-image budget. All class coefficients use unit reconstruction scaling before averaging; direct cosine uses L2-normalized coefficient mean. Detached snapshots and exact leave-own-snapshot-out. Every deployed prediction uses only reconstructed cosine against original-dictionary concept means; code-space scores saved only as diagnostics, never fused or used to choose parameters. No M2, O3, pseudo tasks, external descriptions, replay or test fitting. Single-seed exploratory, not untouched test data.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    ng=cuts[base]
    W0,db=raw_coeff(centered_all[:ng],D,args,cache,fp,'base');W0.eliminate_zeros()
    models={'CKA0':B};logs=[]
    for tag in METHODS[1:]:
        M,log=train_map(W0,centered_all[:ng],groups[:base],Dt,L,args,tag)
        models[tag]=M;logs.extend(log)
        np.savez_compressed(out/(tag+'_map.npz'),B=M.cpu().numpy())
        write_csv(out/'train.csv',logs)
    rows=[];cohorts=[];preds={};summary=[];code_rows=[];structure=[];diags={'base':db}
    ones=torch.ones(len(D),device=dev)
    Wtest,dq=raw_coeff(test_center,D,args,cache,fp,'test');Wtest.eliminate_zeros();diags['test']=dq
    def encode(W,x,M,split):
        Z=capped_raw(W,x,Dt,M,L,args)
        A,zero=normalize_sparse(Z,D,split)
        if zero.any():raise ValueError('Zero reconstructed code')
        return A
    for tag,M in models.items():
        Q=encode(Wtest,test_center,M,tag+'/test')
        qfeat=torch.cat([emb(dense(Q,ix,dev),Dt,ones) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
        acc=[];bank=None;cbank=None
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1];local=[groups[c]-i0 for c in ids]
            x=centered_all[i0:i1]
            if t==0:W=W0
            else:
                W,d=raw_coeff(x,D,args,cache,fp,f'session{t}');W.eliminate_zeros();diags[f'session{t}']=d
            A=encode(W,x,M,tag+f'/session{t}')
            b=base_means(A,local,dev)
            p=emb(b,Dt,ones,strict=True)
            structure.extend(class_diagnostics(A,local,Dt,dev,ids,tag,t))
            del A
            bank=p if t==0 else torch.cat([bank,p])
            cbank=b if t==0 else torch.cat([cbank,b])
            end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
            prev=int(ends[t-1]) if t else 0
            masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
                   'current':yy>=prev,'previous':yy<prev}
            s=(qfeat[ix]@bank.T).cpu().numpy()
            pr=s.argmax(1);ok=pr==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc.append(float(100*ok.mean()));preds[f'{tag}_s{t}']=pr.astype(np.int16)
            sc=code_scores(Q,ix,cbank,dev)
            pc=sc.argmax(1);oc=sc.copy();oc[ar,yy]=-np.inf
            cm=sc[ar,yy]-oc.max(1)
            for group,mask in masks.items():
                if not mask.any():continue
                row=dict(method=tag,session=t,group=group,n=int(mask.sum()),
                    accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                    within_group_accuracy=None,cross_group_margin=None)
                cr=dict(method=tag,session=t,group=group,n=int(mask.sum()),
                    diagnostic_code_acc=float(100*(pc[mask]==yy[mask]).mean()),code_margin=float(cm[mask].mean()))
                if group=='novel':
                    row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                    row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,:base].max(1)).mean())
                    cr['within_novel_code_acc']=float(100*((sc[mask,base:].argmax(1)+base)==yy[mask]).mean())
                elif group=='base':
                    row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                    if end>base:row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,base:].max(1)).mean())
                rows.append(row);code_rows.append(cr)
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=tag,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
            print(dataset,tag,'session',t,round(acc[-1],3),flush=True)
            write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
            write_csv(out/'concept_diagnostic.csv',code_rows);write_csv(out/'support_structure.csv',structure)
        summary.append(dict(dataset=dataset,seed=args.seed,method=tag,final=acc[-1],avg=float(np.mean(acc)),session_acc=json.dumps(acc)))
        write_csv(out/'summary.csv',summary)
        del Q,qfeat,bank,cbank
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for t in range(len(tasks)):
            a=preds[f'CKA0_s{t}'];b=old[f'J4_E2_s{t}']
            checks.append(dict(method='CKA0',session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('J4 reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(11)
    D=F.normalize(torch.randn(24,8),dim=1);x=F.normalize(torch.randn(12,8),dim=1)
    a=torch.rand(12,24);a[:,12:]=0
    W=sp.csr_matrix(a.numpy());groups=[np.arange(i*4,(i+1)*4) for i in range(3)]
    L=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    args=argparse.Namespace(penalty=.025,seed=1,temperature=20.)
    for tag in METHODS[1:]:
        B,log=train_map(W,x.numpy(),groups,D,L,args,tag)
        assert B.shape==(8,8) and torch.isfinite(B).all() and len(log)==TRAIN_EPOCHS+1
        A,R,cs,vs=snapshot(W,x,groups,D,B,L,args)
        assert len(R)==12
        torch.testing.assert_close(cs@D,vs,atol=3e-5,rtol=3e-5)
        aa=dense(A,np.arange(12),D.device);y=torch.repeat_interleave(torch.arange(3),4)
        lc=prototype_logits(aa,y,aa,cs)
        for i in range(12):
            own=aa[groups[int(y[i])]].sum(0)-aa[i]
            torch.testing.assert_close(lc[i,y[i]],F.cosine_similarity(aa[i],own,dim=0),atol=2e-6,rtol=2e-6)
    print('Coefficient / reconstruction snapshots, LOO, matched training PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_concept_supervision')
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
