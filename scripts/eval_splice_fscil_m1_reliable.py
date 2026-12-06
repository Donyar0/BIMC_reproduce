"""M1: semantic guided class decomposition + transferable base reliability.
Formal FSCIL; original SpLiCE D, ordinary base-only M2 LOO, no pseudo tasks.
A0 mean of per-image coefficients; A1 decompose centered visual mean;
A2 class-text guided weighted L1; A3 base reliability gated guidance;
A4 class-matched uniform attenuation control (same total penalty reduction).
All five x unweighted/fixed M2. No test fitting or model selection.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit, fista
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb
from eval_splice_fscil_m2_base import fit_base, base_means
from eval_splice_fscil_fixed_dict import load_descriptions, descriptions_for, desc_features

VARIANTS=('A0','A1','A2','A3','A4')
CONF_PSEUDOCOUNT=10.0  # shrink reliability toward neutral, NOT pseudo samples
RHO_MAX=.5
ANCHOR_SHOTS=5.

def reliability(r,q):
    """Pearson across real base classes, equally weighted classes.
    q is normalized per-image coefficient mean, not a category label.
    Conservative shrinkage toward g=1 (no suppression) for sparse evidence.
    """
    r=r.double();q=q.double()
    rr=r-r.mean(0);qq=q-q.mean(0)
    rn=rr.square().sum(0).sqrt();qn=qq.square().sum(0).sqrt()
    valid=(rn>1e-8)&(qn>1e-8)
    corr=((rr*qq).sum(0)/(rn*qn).clamp_min(1e-12)).clamp(-1,1)
    corr=torch.where(valid,corr,torch.zeros_like(corr))
    active=(q>1e-6).sum(0)
    conf=active.double()/(active.double()+CONF_PSEUDOCOUNT)
    conf=conf*valid
    g=1-conf*(1-corr.clamp(0,1))
    return g.float(),corr.float(),active,conf.float()

def penalties(r,n,g,lam):
    rho=RHO_MAX*(ANCHOR_SHOTS/n).clamp(max=1)
    rg=r*g
    # Same summed reduction per class for A3 and A4, no concept-level ordering from g.
    factor=torch.where(r.sum(1,keepdim=True)>0,
                       rg.sum(1,keepdim=True)/r.sum(1,keepdim=True).clamp_min(1e-12),
                       torch.ones_like(n))
    out={'A1':torch.full_like(r,lam),'A2':lam*(1-rho*r),
         'A3':lam*(1-rho*rg),'A4':lam*(1-rho*r*factor)}
    return out,rho,factor

@torch.inference_mode()
def weighted_fista(x,D,penalty,L,max_iter,tol):
    # Objective ||x-bD||^2 + sum_k penalty_ck*b_ck, b>=0.
    # Dual feasibility for half-scaled objective: uD^T <= penalty/2.
    alpha=penalty/2
    b=torch.zeros_like(alpha);v=b.clone();t=1.
    for it in range(1,max_iter+1):
        new=(v-((v@D-x)@D.T+alpha)/L).clamp_min_(0)
        nt=(1+(1+4*t*t)**.5)/2
        v=new+((t-1)/nt)*(new-b);b,t=new,nt
        if it%25==0 or it==max_iter:
            res=x-b@D
            scale=((res@D.T)/alpha).amax(1,keepdim=True).clamp_min(1)
            u=res/scale
            primal=.5*res.square().sum(1)+(alpha*b).sum(1)
            dual=(x*u).sum(1)-.5*u.square().sum(1)
            gap=(primal-dual).clamp_min(0)/primal.clamp_min(1e-12)
            if float(gap.max())<=tol:break
    if not torch.isfinite(b).all() or not torch.isfinite(gap).all() or float(gap.max())>tol:
        raise ValueError(f'Weighted FISTA did not converge: gap={float(gap.max())}; increase --max-iter')
    if ((b@D).norm(dim=1)<=1e-12).any():raise ValueError('Zero class reconstruction')
    return b,gap,it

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
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    cache=Path(args.formal_cache)/dataset
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
              complete=False,task_classes=[t.tolist() for t in tasks],
              support_counts=[len(ix) for ix in picked],class_names=list(dm.class_names),
              rho_max=RHO_MAX,anchor_shots=ANCHOR_SHOTS,confidence_pseudocount=CONF_PSEUDOCOUNT,
              note='Fixed original dictionary. A0 is mean of reconstruction-normalized sample coefficients. A1-A4 decompose mean of centered unit support features, normalized once. A2 shot-dependent text guidance. A3 uses base Pearson correlation shrinkage toward neutral g=1. A4 matches A3 summed penalty reduction per class. Only base training images/descriptions enter shared reliability and M2. Base reliability is in-sample for base classes. Existing description JSON read per arrived task. No test fitting, pseudo tasks, historical image replay or M3. M2 trained once on original A0 base means and fixed for all variants.')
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
    b0=base_means(A,groups[:base],dev)
    r0=text_prior(tasks[0])
    g,corr,active,conf=reliability(r0,b0)
    w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
    write_csv(out/'training.csv',logs)
    np.savez_compressed(out/'base_parameters.npz',w=w.cpu().numpy(),g=g.cpu().numpy(),
        correlation=corr.cpu().numpy(),active_classes=active.cpu().numpy(),
        confidence=conf.cpu().numpy(),words=np.asarray(words))
    write_csv(out/'concept_reliability.csv',[dict(concept=word,correlation=float(cc),active_classes=int(aa),
        confidence=float(cf),gate=float(gg)) for word,cc,aa,cf,gg in zip(words,corr.cpu().numpy(),
        active.cpu().numpy(),conf.cpu().numpy(),g.cpu().numpy())])
    print(dataset,'base gate mean',float(g.mean()),'active gate count',int((g<.999).sum()),flush=True)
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
        ps,rho,factor=penalties(r,n,g,args.penalty)
        bs={'A0':b}
        for tag,pen in ps.items():
            bs[tag],gap,it=weighted_fista(u,Dt,pen,L,args.max_iter,args.tol)
            diags[f'{tag}_s{t}']=dict(max_gap=float(gap.max()),iterations=it)
        for tag,bb in bs.items():
            coef_banks[tag]=torch.cat([coef_banks[tag],bb.cpu()]) if t else bb.cpu()
            recon=emb(bb,Dt,weights['E2'],strict=True)
            original=emb(b,Dt,weights['E2'],strict=True)
            nnz=(bb>1e-8).sum(1).cpu().numpy()
            cos=(recon*u).sum(1).cpu().numpy()
            change=(recon*original).sum(1).cpu().numpy()
            reduction=(1-ps[tag]/args.penalty).mean(1).cpu().numpy() if tag in ps else np.zeros(len(ids))
            for j,c in enumerate(ids):
                proto_rows.append(dict(method=tag,session=t,class_id=int(c),n_support=len(local[j]),
                    nnz=int(nnz[j]),visual_mean_cos=float(cos[j]),cos_to_A0=float(change[j]),
                    mean_penalty_reduction=float(reduction[j]),rho=float(rho[j,0]),matched_factor=float(factor[j,0])))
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
            baseline=scores['A0_'+name.split('_')[-1]].argmax(1)==yy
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
                mean_gate=float(g.mean()),gate_non_neutral=int((g<.999).sum()))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    rng=np.random.default_rng(1)
    D=torch.from_numpy(unit(rng.normal(size=(32,8)).astype(np.float32)))
    x=torch.from_numpy(unit(rng.normal(size=(8,8)).astype(np.float32)))
    L=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    r=torch.rand(8,32);q=r.clone();q[:,1]=1-r[:,1];q[:,2]=0
    g,c,active,conf=reliability(r,q)
    assert abs(float(g[0])-1)<1e-6 and g[1]<1 and g[2]==1
    n=torch.tensor([[5.],[500.]]).repeat(4,1)
    ps,rho,f=penalties(r,n,g,.025)
    torch.testing.assert_close(ps['A3'].sum(1),ps['A4'].sum(1),atol=1e-6,rtol=1e-6)
    assert (ps['A3']>=.0125-1e-8).all() and (ps['A3']<=.025+1e-8).all()
    a,ga,ia=weighted_fista(x,D,ps['A1'],L,6000,.001)
    b,gb,ib=fista(x,D,.025,L,6000,.001)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
    for p in ps.values():weighted_fista(x,D,p,L,6000,.001)
    print('M1 reliability / matched control / weighted solver / original solver equivalence: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_reliable')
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
