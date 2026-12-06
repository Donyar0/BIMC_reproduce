"""M1 V2: base-guided concept prevalence estimation, formal FSCIL.
Original SpLiCE, per-image decomposition, fixed base-LOO M2.
B0 raw mean; B1 uniform Beta prior; B2 pooled empirical prevalence;
B3 concept-specific empirical prevalence; B4 text-conditioned prevalence.
Base prototypes unchanged in every arm. Only observed novel concepts are adjusted.
No pseudo episodes, no replay, no test fitting, no M3.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb
from eval_splice_fscil_m2_base import fit_base, base_means
from eval_splice_fscil_fixed_dict import load_descriptions, descriptions_for, desc_features

VARIANTS=('B0','B1','B2','B3','B4')
COVERAGE_SMOOTH=10.
RATIO_MIN=.5
RATIO_MAX=2.
TEXT_BANDWIDTH_FLOOR=.03
TEXT_KERNEL_FLOOR=.1

def counts(A,groups,dev):
    # Count exact positive coefficients of the nonnegative, normalized sparse representation.
    # Zero rows count as no observed concepts, not missing data.
    return torch.as_tensor(np.stack([np.asarray((A[ix]>0).sum(0)).ravel() for ix in groups]),
                           device=dev,dtype=torch.float32)

def fit_prevalence(A,groups,r,dev):
    m=counts(A,groups,dev)
    n=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=torch.float32)[:,None]
    p=(m+.5)/(n+1.)
    coverage=(m>0).sum(0).float()
    confidence=coverage/(coverage+COVERAGE_SMOOTH)
    pooled=p.flatten()
    h=r.std(0,unbiased=False).clamp_min(TEXT_BANDWIDTH_FLOOR)
    return p,confidence,pooled,r,h,coverage

def posterior(p,m,n,logprior=None):
    logl=m*p.log()+(n-m)*torch.log1p(-p)
    if logprior is not None:logl=logl+logprior
    return (torch.softmax(logl,dim=0)*p).sum(0)

@torch.inference_mode()
def estimate(b,m,n,r,prior):
    p,conf,pooled,rb,h,coverage=prior
    f=m/n
    cache={}
    results={tag:[] for tag in VARIANTS}
    stats={tag:[] for tag in VARIANTS}
    for i in range(len(b)):
        ni=int(n[i].item())
        mi=m[i]
        if ni not in cache:
            cache[ni]=torch.stack([posterior(pooled,torch.tensor(float(k),device=b.device),ni)
                                    for k in range(ni+1)])
        shared=cache[ni][mi.long()]
        specific=posterior(p,mi[None,:],ni)
        # Text changes mixture weights, not coefficient amplitudes.
        logprior=(-.5*((rb-r[i])/h).square()).clamp_min(float(np.log(TEXT_KERNEL_FLOOR)))
        conditional=posterior(p,mi[None,:],ni,logprior)
        estimates={'B0':f[i], 'B1':(mi+1)/(ni+2),
                   'B2':f[i]+conf*(shared-f[i]),
                   'B3':f[i]+conf*(specific-f[i]),
                   'B4':f[i]+conf*(conditional-f[i])}
        for tag,phat in estimates.items():
            ratio=torch.where(mi>0,(phat/f[i].clamp_min(1e-12)).clamp(RATIO_MIN,RATIO_MAX),
                              torch.ones_like(mi))
            bb=b[i]*ratio
            if not torch.isfinite(bb).all() or (bb<0).any():raise ValueError('Invalid concept estimate')
            results[tag].append(bb)
            stats[tag].append(ratio)
    return {k:torch.stack(v) for k,v in results.items()},{k:torch.stack(v) for k,v in stats.items()}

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
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
              complete=False,task_classes=[t.tolist() for t in tasks],
              support_counts=[len(ix) for ix in picked],class_names=list(dm.class_names),
              coverage_smooth=COVERAGE_SMOOTH,ratio_bounds=[RATIO_MIN,RATIO_MAX],
              text_bandwidth_floor=TEXT_BANDWIDTH_FLOOR,text_kernel_floor=TEXT_KERNEL_FLOOR,
              note='B0 original mean of unit-reconstruction sample coefficients. All base prototypes exactly B0. Novel concepts decompose mean into observed frequency times conditional positive amplitude; only frequency adjusted, no absent concept injection. B1 uniform Beta(1,1) support-only; B2 pooled base prior; B3 concept-specific prior; B4 text-conditioned prior. B2-B4 use identical coverage shrinkage toward local frequency. Fixed bounded ratios for all. Base frequencies are smoothed plug-in empirical components, not integrated Beta posterior. Save base class/concept rates and text statistics only, no image replay. M2 fitted once on original base means and shared. No pseudo tasks, official test fitting or M3.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    table=load_descriptions(cfg.DATASET.GPT_PATH)
    names=list(dm.class_names)
    from models.bimc import load_clip_to_cpu
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    textroot=Path(args.text_cache)/dataset
    def text_prior(ids):
        desc=desc_features(model,descriptions_for([names[c] for c in ids],table),args,textroot)
        T=torch.as_tensor(unit(desc-mt),device=dev,dtype=torch.float32)
        return (T@Dt.T).clamp(0,1)

    # All shared fitting completes before scoring official test images.
    A,zero,db=get_coeff(unit(raw[:cuts[base]]-mi),D,args,cache,'base',fp)
    r0=text_prior(tasks[0])
    prior=fit_prevalence(A,groups[:base],r0,dev)
    p,conf,pooled,rb,h,coverage=prior
    w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
    write_csv(out/'training.csv',logs)
    np.savez_compressed(out/'base_parameters.npz',w=w.cpu().numpy(),
        prevalence=p.cpu().numpy(),confidence=conf.cpu().numpy(),
        base_text_relevance=rb.cpu().numpy(),bandwidth=h.cpu().numpy(),
        active_classes=coverage.cpu().numpy(),words=np.asarray(words))
    write_csv(out/'concept_reliability.csv',[dict(concept=word,mean_prevalence=float(pp),
        std_prevalence=float(ss),active_classes=int(aa),confidence=float(cf),text_bandwidth=float(hh))
        for word,pp,ss,aa,cf,hh in zip(words,p.mean(0).cpu().numpy(),p.std(0,unbiased=False).cpu().numpy(),
        coverage.cpu().numpy(),conf.cpu().numpy(),h.cpu().numpy())])
    print(dataset,'mean coverage confidence',float(conf.mean()),flush=True)
    weights={'E2':torch.ones_like(w),'M2':w}
    methods=[a+'_'+m for a in VARIANTS for m in weights]
    # Test only used for inference and reporting.
    Q,qzero,dq=get_coeff(unit(test-mi),D,args,cache,'test',fp)
    qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
         for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
         for m,ww in weights.items()}
    del Q
    banks={};coef_banks={};rows=[];cohorts=[];preds={};proto_rows=[]
    acc={m:[] for m in methods};diags={'base':db,'test':dq}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        centered=unit(raw[i0:i1]-mi)
        local=[groups[c]-i0 for c in ids]
        if t==0:At=A;r=r0
        else:
            At,zz,dd=get_coeff(centered,D,args,cache,f'session{t}',fp)
            diags[f'session{t}']=dd
            r=text_prior(ids)
        b=base_means(At,local,dev)
        u=torch.as_tensor(unit(np.stack([centered[ix].mean(0) for ix in local])),
                          device=dev,dtype=torch.float32)
        n=torch.as_tensor([len(ix) for ix in local],device=dev,dtype=torch.float32)[:,None]
        m=counts(At,local,dev)
        if t==0:
            bs={tag:b for tag in VARIANTS}
            ratios={tag:torch.ones_like(b) for tag in VARIANTS}
        else:
            bs,ratios=estimate(b,m,n,r,prior)
        if not torch.equal(bs['B0'],b):raise ValueError('Baseline changed')
        for tag,bb in bs.items():
            if not torch.equal(bb>0,b>0):raise ValueError('Concept support changed')
            coef_banks[tag]=torch.cat([coef_banks[tag],bb.cpu()]) if t else bb.cpu()
            recon=emb(bb,Dt,weights['E2'],strict=True)
            original=emb(b,Dt,weights['E2'],strict=True)
            nnz=(bb>0).sum(1).cpu().numpy()
            cos=(recon*u).sum(1).cpu().numpy()
            change=(recon*original).sum(1).cpu().numpy()
            for j,c in enumerate(ids):
                mask=b[j]>0
                rr=ratios[tag][j,mask]
                proto_rows.append(dict(method=tag,session=t,class_id=int(c),n_support=len(local[j]),
                    nnz=int(nnz[j]),visual_mean_cos=float(cos[j]),cos_to_B0=float(change[j]),
                    mean_ratio=float(rr.mean()),fraction_down=float((rr<1-1e-6).float().mean()),
                    fraction_up=float((rr>1+1e-6).float().mean()),
                    fraction_lower_cap=float((rr<=RATIO_MIN+1e-6).float().mean()),
                    fraction_upper_cap=float((rr>=RATIO_MAX-1e-6).float().mean()),
                    mean_abs_ratio_change=float((rr-1).abs().mean()),
                    mean_ratio_singleton=float(ratios[tag][j,m[j]==1].mean()) if (m[j]==1).any() else None,
                    mean_ratio_all_present=float(ratios[tag][j,m[j]==n[j]].mean()) if (m[j]==n[j]).any() else None,
                    mean_coverage_confidence=float(conf[mask].mean())))
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];prev=int(ends[t-1]) if t else 0
        scores={}
        for tag,bb in bs.items():
            for m,ww in weights.items():
                name=tag+'_'+m
                p=emb(bb,Dt,ww,strict=True)
                banks[name]=torch.cat([banks[name],p]) if t else p
                scores[name]=(qfeat[m][ix]@banks[name].T).cpu().numpy()
        for name,s in scores.items():
            pr=s.argmax(1);ok=pr==yy;ar=np.arange(len(yy))
            baseline=scores['B0_'+name.split('_')[-1]].argmax(1)==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()))
            preds[f'{name}_s{t}']=pr.astype(np.int16)
            for group,mask in [('all',np.ones(len(yy),bool)),('base',yy<base),('novel',yy>=base),('current',yy>=prev),('previous',yy<prev)]:
                if mask.any():rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                    rescue_pct=float(100*(ok&~baseline)[mask].mean()),harm_pct=float(100*(~ok&baseline)[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'prototype_diagnostics.csv',proto_rows)
        if t==0:del A
        del At
    summary=[dict(dataset=dataset,seed=args.seed,method=m,final=acc[m][-1],avg=float(np.mean(acc[m])),
                  session_acc=json.dumps(acc[m])) for m in methods]
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    np.savez_compressed(out/'concept_banks.npz',**{k:v.numpy() for k,v in coef_banks.items()})
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
                mean_coverage_confidence=float(conf.mean()),concepts_no_base_evidence=int((coverage==0).sum()))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    dev=torch.device('cpu')
    A=sp.csr_matrix(np.array([[1,0,0],[2,1,0],[1,0,0],[0,1,0],[0,0,0],[0,1,0]],dtype=np.float32))
    groups=[np.arange(3),np.arange(3,6)]
    r=torch.tensor([[.3,.0,.2],[.0,.4,.1]])
    prior=fit_prevalence(A,groups,r,dev)
    p,conf,pooled,rb,h,coverage=prior
    torch.testing.assert_close(p,torch.tensor([[.875,.375,.125],[.125,.625,.125]]))
    assert conf[2]==0
    m=torch.tensor([[2.,1.,0.]])
    n=torch.tensor([[5.]])
    b=torch.tensor([[.3,.2,.0]])
    likelihood=p.square()*(1-p).pow(3)
    torch.testing.assert_close(posterior(p,torch.tensor(2.),5),(likelihood*p).sum(0)/likelihood.sum(0))
    bs,ratios=estimate(b,m,n,r[:1],prior)
    assert torch.equal(bs['B0'],b)
    for tag in VARIANTS:
        assert torch.equal(bs[tag]>0,b>0)
        assert ((ratios[tag]>=RATIO_MIN)&(ratios[tag]<=RATIO_MAX)).all()
    b2=torch.tensor([[.3,.2,.1]]);m2=torch.tensor([[2.,1.,1.]])
    bs2,_=estimate(b2,m2,n,r[:1],prior)
    for tag in ('B2','B3','B4'):assert bs2[tag][0,2]==b2[0,2]
    pp=list(prior);pp[3]=torch.zeros_like(rb)
    b3,_=estimate(b,m,n,torch.zeros_like(r[:1]),tuple(pp))
    torch.testing.assert_close(b3['B3'],b3['B4'])
    print('M1 V2 counts / posterior / bounded corrections / unseen support / neutral text: PASS')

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
    p.add_argument('--text-cache',default='output/splice_task_text_cache')
    p.add_argument('--output',default='output/splice_fscil_m1_prevalence')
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
