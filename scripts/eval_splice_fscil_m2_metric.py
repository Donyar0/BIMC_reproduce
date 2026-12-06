"""M2 unified concept relation metric and finite-support distance diagnostic.
K0 archived J4 cosine; K1/K2 fixed relation ordinary/U distance;
K3/K4 learned low-rank relation ordinary/U distance.
Only actual full base samples, no simulated tasks, no replay,
no external descriptions, no ensemble, no covariance classifier.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,emb,normalize_sparse
from eval_splice_fscil_m1_classification import raw_coeff
from eval_splice_fscil_m1_budget import capped_raw
from eval_splice_fscil_m1_structure import source_run
METHODS=('K0','K1','K2','K3','K4')
RANK=16
EPOCHS=3
BATCH=256
LR=1e-3

class Metric(nn.Module):
    def __init__(self,vocab,dim,dev,seed):
        super().__init__()
        gen=torch.Generator(device='cpu').manual_seed(seed)
        v=torch.linalg.qr(torch.randn(dim,RANK,generator=gen),mode='reduced')[0].T
        self.U=nn.Parameter(torch.zeros(vocab,RANK,device=dev))
        self.V=nn.Parameter(v.to(dev))
    def forward(self,a,x):
        return F.normalize(x+(a@self.U)@self.V,dim=1)

def fixed_features(A,D,dev):
    x=torch.as_tensor(np.asarray(A@D),device=dev,dtype=torch.float32)
    if not torch.isfinite(x).all() or (x.norm(dim=1)<=1e-12).any():
        raise ValueError('Invalid original reconstruction')
    return F.normalize(x,dim=1)

@torch.no_grad()
def encode_metric(A,x,model,dev):
    if model is None:return x
    return torch.cat([model(dense(A,ix,dev),x[ix])
        for ix in np.array_split(np.arange(len(x)),max(1,(len(x)+BATCH-1)//BATCH))])

def statistics(z,groups):
    mu=torch.stack([z[ix].mean(0) for ix in groups])
    n=torch.as_tensor([len(ix) for ix in groups],device=z.device,dtype=z.dtype)
    second=torch.stack([z[ix].square().sum(1).mean() for ix in groups])
    return mu,n,second

def penalty(mu,n,second,correct):
    norm=mu.square().sum(-1)
    if not correct:return norm
    if (n<2).any():raise ValueError('U statistic requires at least two supports')
    # Exact pairwise cross inner product; deliberately do not clamp negatives.
    return (n*norm-second)/(n-1)

def distance_logits(q,mu,n,second,correct):
    # -distance/2, omitting common -||q||^2/2.
    return q@mu.T-.5*penalty(mu,n,second,correct)[None,:]

def loo_logits(q,labels,snapshot,mu,n,second,correct):
    s=distance_logits(q,mu,n,second,correct)
    count=n[labels]
    own=(mu[labels]*count[:,None]-snapshot)/(count[:,None]-1)
    own_second=(second[labels]*count-snapshot.square().sum(1))/(count-1)
    val=(q*own).sum(1)-.5*penalty(own,count-1,own_second,correct)
    return s.scatter(1,labels[:,None],val[:,None])

def fit(A,x,groups,args,dev,correct):
    model=Metric(A.shape[1],x.shape[1],dev,args.seed)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    labels=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(labels))):raise ValueError('Base order')
    if min(map(len,groups))<3:raise ValueError('At least 3 base examples for LOO U statistic')
    rng=np.random.default_rng(args.seed);logs=[]
    for epoch in range(EPOCHS):
        # Full actual base bank, refreshed at each epoch. Exact own LOO
        # relative to this detached snapshot, not the changing online map.
        snapshot=encode_metric(A,x,model,dev)
        mu,n,second=statistics(snapshot,groups)
        ce_sum=0.;ok=0;seen=0
        order=rng.permutation(len(labels))
        for i in range(0,len(order),BATCH):
            ix=order[i:i+BATCH];yy=torch.as_tensor(labels[ix],device=dev)
            q=model(dense(A,ix,dev),x[ix])
            s=loo_logits(q,yy,snapshot[ix],mu,n,second,correct)
            loss=F.cross_entropy(args.temperature*s,yy)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite metric gradient')
            opt.step()
            ce_sum+=float(loss.detach())*len(ix);ok+=int((s.argmax(1)==yy).sum());seen+=len(ix)
        logs.append(dict(epoch=epoch+1,ce=ce_sum/seen,train_acc=100*ok/seen,base_seen=seen))
    model.eval()
    return model,logs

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
        j4_source=str(source),rank=RANK,epochs=EPOCHS,lr=LR,batch=BATCH,
        note='K0 original J4 cosine; K1/K2 fixed dictionary ordinary / U-stat squared distance; K3/K4 independent low-rank relation maps D+UV trained on ordinary / U-stat distance respectively. U initialized zero, V seeded orthonormal rows; unit per-image embeddings. Scores -distance/2 omit query-only constant. Exact U-stat class squared mean norm under independent iid supports, no clipping, not a per-instance error bound or guaranteed accuracy improvement. K2-K1 and same-map corrected-minus-ordinary logits are class-only offsets equal to half the estimated noise in the squared mean norm. No covariance matrix, synthetic shot tasks, new text, replay or test fitting. Actual full base shuffled passes; detached class statistics refreshed once per epoch; exact own-example LOO relative to snapshot, not current parameters. Three epochs, rank16, lr .001 chosen a priori as exploratory fixed settings, no hyperparameter search. CE only. One seed, previously inspected test sets.')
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
    x=fixed_features(A,D,dev)
    models={};train=[]
    for tag,correct in [('K3',False),('K4',True)]:
        model,logs=fit(A,x,groups[:base],args,dev,correct)
        models[tag]=model;train.extend(dict(method=tag,**r) for r in logs)
        torch.save(model.state_dict(),out/(tag+'_metric.pt'))
        print(dataset,tag,logs[-1],flush=True)
    write_csv(out/'training.csv',train)
    # Only aggregate statistics of historical classes retained for inference.
    bank0={tag:statistics(encode_metric(A,x,model,dev),groups[:base])
        for tag,model in [('fixed',None),*models.items()]}
    del A,x
    Q=encode(test_center,'test');xq=fixed_features(Q,D,dev)
    qfeat={tag:encode_metric(Q,xq,model,dev) for tag,model in [('fixed',None),*models.items()]}
    del Q,xq
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moments=[];paired=[];banks={}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:part=bank0
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            x=fixed_features(A,D,dev)
            part={tag:statistics(encode_metric(A,x,model,dev),local)
                for tag,model in [('fixed',None),*models.items()]}
            del A,x
        for tag,(mu,n,second) in part.items():
            banks[tag]=(mu,n,second) if t==0 else tuple(torch.cat([a,b]) for a,b in zip(banks[tag],(mu,n,second)))
            rawp=penalty(mu,n,second,False)
            up=penalty(mu,n,second,True)
            for c,k,r,u in zip(ids,n,rawp,up):
                moments.append(dict(space=tag,session=t,class_id=int(c),n=int(k),
                    observed_mean_norm_sq=float(r),u_mean_norm_sq=float(u),
                    class_logit_offset=float((r-u)*.5)))
        write_csv(out/'class_moments.csv',moments)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        mu,n,second=banks['fixed']
        ss={'K0':(qfeat['fixed'][ix]@F.normalize(mu,dim=1).T).cpu().numpy()}
        for tag,space,correct in [('K1','fixed',False),('K2','fixed',True),('K3','K3',False),('K4','K4',True)]:
            mu,n,second=banks[space]
            ss[tag]=distance_logits(qfeat[space][ix],mu,n,second,correct).cpu().numpy()
        refok=ss['K0'].argmax(1)==yy
        for name,s in ss.items():
            if not np.isfinite(s).all():raise ValueError('Nonfinite test score')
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
                paired.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    rescued=int((ok&~refok&mask).sum()),harmed=int((~ok&refok&mask).sum())))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts);write_csv(out/'paired_effects.csv',paired)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for t in range(len(tasks)):
            a=preds[f'K0_s{t}'];b=old[f'J4_E2_s{t}']
            checks.append(dict(method='K0',session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('J4 reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        min_reference_agreement=min(r['agreement'] for r in checks),parameters=sum(p.numel() for p in models['K4'].parameters()))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(7)
    a=torch.rand(12,24);D=F.normalize(torch.randn(24,32),dim=1)
    x=F.normalize(a@D,dim=1);groups=[np.arange(i*4,(i+1)*4) for i in range(3)]
    m=Metric(24,32,x.device,1)
    torch.testing.assert_close(m(a,x),x,atol=1e-6,rtol=1e-6)
    mu,n,second=statistics(x,groups)
    for i,ix in enumerate(groups):
        G=x[ix]@x[ix].T
        p=(G.sum()-G.diag().sum())/(len(ix)*(len(ix)-1))
        torch.testing.assert_close(penalty(mu,n,second,True)[i],p,atol=2e-6,rtol=2e-6)
    yy=torch.arange(3).repeat_interleave(4)
    for correct in (False,True):
        s=loo_logits(x,yy,x,mu,n,second,correct)
        for i in range(len(x)):
            gg=[ix[ix!=i] for ix in groups]
            mm,nn,ss=statistics(x,gg)
            ref=distance_logits(x[i:i+1],mm,nn,ss,correct)
            torch.testing.assert_close(s[i],ref[0],atol=2e-6,rtol=2e-6)
    s0=distance_logits(x,mu,n,second,False)
    s1=distance_logits(x,mu,n,second,True)
    torch.testing.assert_close(s1-s0,((second-mu.square().sum(1))/(2*(n-1)))[None,:].expand_as(s0),atol=2e-6,rtol=2e-6)
    loss=F.cross_entropy(20*loo_logits(m(a,x),yy,x,mu,n,second,True),yy)
    loss.backward();assert torch.isfinite(m.U.grad).all()
    print('Identity map / pairwise U statistic / exact snapshot LOO / offset / gradient PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_metric')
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
