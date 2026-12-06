"""Formal FSCIL migration of residual text prior shrinkage.
Reuse archived A1, original affine prior and exact support IDs.
Fit only the replacement residual prior and LOO risk on base classes.
Same shrink formula, five-shot novel supports and cosine classification.
Compare archived baseline predictions at every session. No test tuning.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_v0 import support_indices
from eval_native_fscil_support_training import normalized,apply
from eval_native_fscil_prior_shrinkage import visual_stats,affine_fit,fit_prior,shrink
from eval_native_fscil_residual_prior import residual_fit,residual_predict,fit_residual_prior
from eval_native_fscil_formal_shrinkage import arrival,fit_base_prior

METHODS=('A0','A1','A1_R','A1_SHRINK','RES_FIXED_RISK','A1_RES_SHRINK')

def find_reference(args,dataset,fp,tasks,picked):
    hits=[]
    root=Path(args.reference_root)/dataset
    for p in sorted(root.glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('dataset')!=dataset or m.get('seed')!=args.seed or m.get('feature_fingerprint')!=fp:
            continue
        if m.get('task_classes')!=[t.tolist() for t in tasks] or m.get('support_counts')!=[len(ix) for ix in picked]:
            continue
        expected=dict(backbone=args.backbone,steps=120,queries_per_class=8,lr=.001,reg=.1,temperature=20.)
        if any(m.get('args',{}).get(k)!=v for k,v in expected.items()):continue
        if not all((p.parent/n).is_file() for n in ('support_indices.npz','base_parameters.pt','predictions.npz')):
            continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if set(z.files)!={f'class_{i}' for i in range(len(picked))}:continue
            if not all(np.array_equal(z[f'class_{i}'],ix) for i,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if args.reference_run:
        hits=[p for p in hits if p.resolve()==Path(args.reference_run).resolve()]
    if len(hits)!=1:
        raise ValueError(f'Expected one compatible archived formal run for {dataset}; got {hits}. Use --reference-run if needed.')
    return hits[0]

@torch.no_grad()
def fit_base_residual(T,Z,groups):
    # Use unchanged isolated-validation estimator and risk rule.
    _,risk,stats=fit_residual_prior(T,Z,groups,np.arange(len(groups)))
    m,_=visual_stats(Z,groups)
    model=residual_fit(T.double(),m)
    return model,risk,stats

@torch.no_grad()
def residual_arrival(X,T,B,model,risk,groups,is_base,baseline):
    if is_base:
        return baseline.clone(),torch.zeros(len(groups),device=X.device,dtype=torch.float64)
    if any(len(ix)!=5 for ix in groups):raise ValueError('Non-five-shot novel support')
    m,v=visual_stats(apply(X,B),groups)
    prior=residual_predict(apply(T,B).double(),model)
    estimate,alpha=shrink(m,v,prior,risk)
    return normalized(estimate.to(X.dtype)),alpha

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
    source=find_reference(args,dataset,fp,tasks,picked)
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        reference=str(source),
        note='Reuse exact archived A1 map and affine prior. Only new fit is residual prior and LOO risk using unchanged base-only estimator with fixed ridge rule. Same five supports, class names, original shrink formula and cosine classifier. RES_FIXED_RISK uses the residual prior with the original affine risk to isolate prior replacement. No historical image use in incremental method, no additional module or formal test tuning. Prior official benchmark exploration means this is not a fresh confirmatory test.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})

    archived=torch.load(source/'base_parameters.pt',map_location=dev,weights_only=True)
    B,beta,shift,risk=(archived[k] for k in ('A1','beta','shift','risk'))
    if B.shape!=(512,512) or shift.shape!=(512,) or beta.ndim!=0 or risk.ndim!=0 or not all(torch.isfinite(v).all() for v in (B,beta,shift,risk)):
        raise ValueError('Invalid archived parameters')
    if float(risk)<0:raise ValueError('Invalid archived risk')
    b0,d0,r0,stat=fit_base_prior(apply(Tb,B),apply(X,B),groups)
    for archived_v,computed in ((beta,b0),(shift,d0),(risk,r0)):
        torch.testing.assert_close(archived_v,computed,atol=1e-7,rtol=1e-5)
    model,resrisk,resstat=fit_base_residual(apply(Tb,B),apply(X,B),groups)
    write_csv(out/'prior_fit.csv',[dict(method='A1_SHRINK',**stat),dict(method='A1_RES_SHRINK',**resstat)])
    torch.save(dict(A1=B.cpu(),beta=beta.cpu(),shift=shift.cpu(),risk=risk.cpu(),
        residual_model=tuple(t.cpu() for t in model),residual_risk=resrisk.cpu()),out/'base_parameters.pt')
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
        new['A1_RES_SHRINK'],ra=residual_arrival(xx,tt,B,model,resrisk,local,t==0,new['A1'])
        new['RES_FIXED_RISK'],fa=residual_arrival(xx,tt,B,model,risk,local,t==0,new['A1'])
        for j,row in enumerate(dd):
            if abs(float(fa[j])-row['alpha'])>1e-9:raise ValueError('Fixed risk changed fusion weight')
            row.update(residual_risk=float(resrisk),residual_alpha=float(ra[j]),residual_fixed_alpha=float(fa[j]),
                residual_cosine_to_A1=float((new['A1'][j]*new['A1_RES_SHRINK'][j]).sum()))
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
        rs=q1[ix]@banks['A1_RES_SHRINK'].T
        fr=q1[ix]@banks['RES_FIXED_RISK'].T
        for score in (sh,rs,fr):
            if not torch.allclose(score[:,:base],s1[:,:base],atol=1e-6,rtol=1e-5):
                raise ValueError('SHRINK changed base logits')
            if t==0 and not torch.equal(score.argmax(1),s1.argmax(1)):
                raise ValueError('Base identity mismatch')
        ss={'A0':q0[ix]@banks['A0'].T,'A1':s1,'A1_R':s1*scales,'A1_SHRINK':sh,'RES_FIXED_RISK':fr,'A1_RES_SHRINK':rs}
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
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as ref:
        if not np.array_equal(ref['y'],y):raise ValueError('Archived test labels mismatch')
        for t in range(len(tasks)):
            for m in ('A0','A1','A1_R','A1_SHRINK'):
                k=f'{m}_s{t}'
                if ref[k].shape!=preds[k].shape:raise ValueError('Archived prediction shape mismatch')
                checks.append(dict(method=m,session=t,agreement=float((ref[k]==preds[k]).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    minimum=min(r['agreement'] for r in checks)
    if minimum<.999:raise ValueError('Archived baseline prediction mismatch')
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,prior_stats=stat,
        residual_prior_stats=resstat,min_reference_agreement=minimum)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    rng=np.random.default_rng(1)
    y=np.repeat(np.arange(6),20)
    X=normalized(torch.from_numpy((np.eye(6)[y]+.2*rng.normal(size=(len(y),6))).astype(np.float32)))
    T=normalized(torch.eye(6))
    B=torch.zeros(6,6)
    groups=[np.flatnonzero(y==i) for i in range(6)]
    model,risk,_=fit_base_residual(T,X,groups)
    base=normalized(torch.stack([X[ix].mean(0) for ix in groups]))
    p,a=residual_arrival(X,T,B,model,risk,groups,True,base)
    assert torch.equal(p,base) and torch.equal(a,torch.zeros_like(a))
    m,v=visual_stats(X[:5],[np.arange(5)])
    expected,aa=shrink(m,v,residual_predict(T[:1].double(),model),risk)
    p,a=residual_arrival(X[:5],T[:1],B,model,risk,[np.arange(5)],False,normalized(m.float()))
    torch.testing.assert_close(p,normalized(expected.float()))
    torch.testing.assert_close(a,aa)
    assert torch.isfinite(p).all() and (a>=0).all() and (a<=1).all()
    _,arisk,_=fit_prior(T,X,groups,np.arange(6))
    fixed,fa=residual_arrival(X[:5],T[:1],B,model,arisk,[np.arange(5)],False,normalized(m.float()))
    expected,aa=shrink(m,v,residual_predict(T[:1].double(),model),arisk)
    torch.testing.assert_close(fixed,normalized(expected.float()))
    torch.testing.assert_close(fa,aa)
    print('Residual prior migration / base identity / fixed risk / five-shot shrinkage PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--reference-root',default='output/native_fscil_formal_shrinkage')
    p.add_argument('--reference-run',default=None)
    p.add_argument('--output',default='output/native_fscil_formal_residual_prior')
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
        if args.dataset=='all' and (args.data_root or args.reference_run):p.error('Single dataset required for --data-root/--reference-run')
        summary=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:summary.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,summary);print('Combined summary:',path,flush=True)
