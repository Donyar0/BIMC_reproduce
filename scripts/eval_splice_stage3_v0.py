"""V0 factorial: reliable attributes, weighted dictionary, local incremental adaptation.
CIFAR100 C2 train-only diagnostic, not official FSCIL. No test/validation tuning.
M2 exactly reuses its prior training routine. Historical raw samples are not used
by M3; it retains only class means and radii. Text features are precomputed offline
but only visible class rows enter each session. All eight combinations are fixed.
"""
import argparse, hashlib, json, time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from eval_splice_stage2_s1b import read_cache
from eval_splice_stage2_s1a import unit, make_mean, attr_bank, stats, write_csv
from eval_splice_stage3_t1 import aggregate
from eval_splice_stage3_m2 import fit
from eval_attribute_foundation import fista, normalize_coeff

METHODS=('E0','E2','M1','M2','M3','M1_M2','M1_M3','M2_M3','Full')
FLAGS={'E2':(0,0,0),'M1':(1,0,0),'M2':(0,1,0),'M3':(0,0,1),
       'M1_M2':(1,1,0),'M1_M3':(1,0,1),'M2_M3':(0,1,1),'Full':(1,1,1)}

def norm(x):
    if not torch.isfinite(x).all() or (x.norm(dim=-1)<=1e-12).any():
        raise ValueError('Invalid feature norm')
    return F.normalize(x,dim=-1)

def estimate_prior(X,T):
    # Empirical Bayes with leave-one-class-out offset calibration on fit base.
    # X: C,K,V unit-reconstruction coefficient rows; T: C,V text coefficients.
    C,K,V=X.shape
    q=X.mean(1)
    v=X.var(1,unbiased=True).mean(0)
    offset=(q-T).mean(0)
    loo=((q-T).sum(0)-(q-T))/(C-1)
    err=(q-(T+loo).clamp_min(0)).square().mean(0)
    # Finite-class smoothing towards global noise scales, fixed in advance.
    v=.9*v+.1*v.mean()
    tau=(err-v/K).clamp_min(0)
    tau=.9*tau+.1*tau.mean()
    return offset,v.clamp_min(1e-10),tau.clamp_min(1e-10)

def shrink(q,t,n,prior):
    offset,v,tau=prior
    alpha=v/(v+n*tau)
    return (1-alpha)*q+alpha*(t+offset).clamp_min(0),alpha

def embed(a,D,w):
    return norm((a*w)@D)

def directions(p,old,k):
    # Select only previous classes, not future class prototypes.
    sims=p@old.T
    idx=sims.topk(min(k,len(old)),dim=1).indices
    d=p-old[idx].mean(1)
    # Tangent update: avoid using radial rescaling as apparent score gain.
    return d-(d*p).sum(1,keepdim=True)*p

def adapt(p,old,oldmean,oldradius,queries,loo,y,args):
    # Shared session scalar chosen from current support LOO loss, subject to
    # a historical score-increase guard. LOO prototypes exclude each query.
    d=directions(p,old,args.neighbors)
    ld=directions(loo,old,args.neighbors)
    nold=len(old)
    best=None; records=[]
    for g in (0.,.05,.1,.2):
        cand=norm(p+g*d); lc=norm(loo+g*ld)
        delta=cand-p
        # For historical unit x with ||x-m||<=r, x dot delta <= this bound.
        # Radii come from finite support sets, not a population guarantee.
        upper=oldmean@delta.T+oldradius[:,None]*delta.norm(dim=1)[None,:]
        guard=float(upper.max())
        ss=queries@torch.cat([old,cand]).T
        ix=torch.arange(len(y),device=y.device)
        ss[ix,nold+y]=(queries*lc).sum(1)
        ce=float(F.cross_entropy(args.temperature*ss,nold+y))
        feasible=guard<=args.guard+1e-7
        records.append((g,ce,guard,feasible))
        if feasible and (best is None or ce<best[0]-1e-8):
            best=(ce,g,cand,guard)
    assert best is not None
    return best[2],best[1],best[3],records

def self_test():
    torch.manual_seed(3)
    D=norm(torch.randn(24,8));w=torch.ones(24)
    X=torch.rand(6,12,24);T=torch.rand(6,24)
    prior=estimate_prior(X,T)
    q=X.mean(1)
    b,a=shrink(q,T,5,prior);_,aa=shrink(q,T,100,prior)
    assert (a>=aa).all() and (b>=0).all()
    p=embed(b,D,w);old=p[:4];new=p[4:]
    Q=embed(X[4:,:5].reshape(10,24),D,w);y=torch.arange(2).repeat_interleave(5)
    loo=embed((X[4:,:5].sum(1)[:,None,:]-X[4:,:5]).reshape(10,24)/4,D,w)
    args=SimpleNamespace(neighbors=3,guard=.05,temperature=20.)
    hist=old.clone()
    u,g,guard,rec=adapt(new,old,old,torch.zeros(4),Q,loo,y,args)
    torch.testing.assert_close(old,hist);torch.testing.assert_close(u.norm(dim=1),torch.ones(2))
    assert guard<=args.guard+1e-7
    assert len(rec)==4
    print('V0 shrinkage, normalization, LOO adaptation, guard, frozen old bank: PASS')

def run(args):
    from eval_clip_failure import config,fingerprint
    from datasets.data_manager import DatasetManager
    from eval_attribute_foundation import normalize_coeff
    start=time.monotonic();csrc=Path(args.source_dir)
    cmeta=json.loads((csrc/'metadata.json').read_text())
    if not cmeta.get('complete') or not cmeta.get('reproduced_A_B'):raise ValueError('S2/S3 incomplete')
    bsrc=Path(cmeta['source_B'])
    bmeta=json.loads((bsrc/'metadata.json').read_text())
    if not bmeta.get('complete') or not bmeta.get('reproduced_A'):
        raise ValueError('S1-B is incomplete or unverified')
    src=Path(bmeta['source_dir'])
    meta=json.loads((src/'metadata.json').read_text())
    if not meta.get('complete'):raise ValueError('S1-A incomplete')
    opt=SimpleNamespace(**meta['args']);opt.device=args.device
    cfg=config('cifar100',opt);dm=DatasetManager(cfg);fp=fingerprint(dm,cfg)
    yall=np.asarray(dm.train_targets,dtype=np.int64);C=len(dm.class_names)
    if C!=100 or list(dm.class_names)!=meta['class_names'] or len(yall)!=50000:
        raise ValueError('Dataset/class order differs from S1-A')
    base_ids=np.asarray(dm.class_index_in_task[0],dtype=int)
    novel_ids=np.concatenate(dm.class_index_in_task[1:]).astype(int)
    if len(base_ids)!=60 or len(novel_ids)!=40 or not np.array_equal(np.sort(np.r_[base_ids,novel_ids]),np.arange(C)):
        raise ValueError('Unexpected FSCIL class groups')
    base=np.isin(np.arange(C),base_ids)
    with np.load(src/'split_indices.npz',allow_pickle=False) as z:
        refs,vals,pools,orders,shots,y=[z[k] for k in ('reference','validation','support_pool','support_orders','shots','val_y')]
    val=vals.ravel();n=len(y);R=len(orders)
    if not np.array_equal(yall[val],y) or R!=opt.repeats or not {5,100}.issubset(set(shots.tolist())):
        raise ValueError('Prior labels/shots/repeats mismatch')
    flat=np.r_[refs.ravel(),vals.ravel(),pools.ravel()]
    if not np.array_equal(np.sort(flat),np.arange(len(yall))):raise ValueError('Prior partition invalid')
    for c in range(C):
        if not all(np.all(yall[x[c]]==c) for x in [refs,vals,pools]):raise ValueError('Class split mismatch')
        if not np.all(np.sort(orders[:,c,:],axis=1)==np.sort(pools[c])[None,:]):
            raise ValueError('Prior support orders mismatch')
    with np.load(meta['feature_cache'],allow_pickle=False) as z:
        if not np.array_equal(z['train_y'],yall):raise ValueError('Feature labels mismatch')
        raw=unit(z['train'].astype(np.float32))
    root=Path(opt.attribute_cache)
    words=[s.strip() for s in (root/'vocab/laion.txt').read_text(encoding='utf-8').splitlines() if s.strip()][-opt.vocab_size:]
    key=hashlib.sha256(('ViT-B/16-fp32-v1\n'+'\n'.join(words)).encode()).hexdigest()[:16]
    with np.load(root/f'dictionary_{key}.npz',allow_pickle=False) as z:D,mt=z['D'],z['mu_t']
    mi=torch.load(root/'means/clip_ViT-B-16_image.pt',map_location='cpu',weights_only=True).float().reshape(-1).numpy()
    centered=unit(raw-mi)
    key=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+centered.tobytes()+
         json.dumps([fp,opt.penalty,opt.max_iter,opt.tol,opt.decomp_batch,'s1-full-v1']).encode()).hexdigest()[:24]
    if Path(meta['attribute_cache']).name!=key or Path(meta['feature_cache']).stem!=fp:
        raise ValueError('S1-A cache identity mismatch')
    print('Reading S1-A sparse cache without solving:',meta['attribute_cache'],flush=True)
    W=read_cache(Path(meta['attribute_cache']),len(yall),len(D),opt.decomp_batch,opt.tol)
    A,recon=normalize_coeff(W,D);del W

    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    if [len(t) for t in tasks]!=[60]+[5]*8 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected class order')
    ends=np.cumsum([len(t) for t in tasks]);ns=len(ends)
    task_of=np.repeat(np.arange(ns),[len(t) for t in tasks]);birth=task_of[y]
    with np.load(csrc/'paired_queries.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['val_index'],val)
        np.testing.assert_array_equal(z['conditions'],['C0','C1','C2','C3'])
        np.testing.assert_array_equal(z['methods'],['E0','E1','E2','E3'])
        prior=z['pred'][2].copy()
    if prior.shape!=(4,R,ns,n):raise ValueError('Prior prediction shape')
    if not np.array_equal(np.sort(np.concatenate([refs.ravel(),vals.ravel(),pools.ravel()])),np.arange(len(yall))):
        raise ValueError('Invalid partition')
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False

    Dt=torch.as_tensor(D,dtype=torch.float32,device=dev)

    # Load exact CLIP text cache and solve only the small text dictionary batch.
    with np.load(meta['feature_cache'],allow_pickle=False) as z:
        tx=unit(unit(z['text'].astype(np.float32))-mt)
    if tx.shape!=(C,D.shape[1]):raise ValueError('Text cache shape mismatch')
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    wt,gg,_=fista(torch.as_tensor(tx,device=dev),Dt,opt.penalty,L,opt.max_iter,opt.tol)
    if float(gg.max())>opt.tol:raise ValueError('Text sparse solver not converged')
    T,_=normalize_coeff(wt.cpu().numpy(),D)
    T=torch.as_tensor(T,device=dev,dtype=torch.float32)
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    info=dict(args=vars(args),source_C=str(csrc),source_A=str(src),methods=METHODS,
        repeats=R,complete=False,task_classes=[t.tolist() for t in tasks],
        note='Train-only C2 diagnostic. 40 fit base classes, 100 supports each. M1 and M2 fit on those only; M3 selects a shared session step by current support LOO and fixed historical guard, not validation. Text rows used only when class is visible. Historical support radii are empirical, not guaranteed population coverage. No formal FSCIL claim.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];cohorts=[];trials=[];adaptrows=[];mechanism=[];trainrows=[]
    allpred=np.full((len(METHODS),R,ns,n),-1,np.int16)
    # Only validation features are cached here for evaluation, never fitting.
    for r in range(R):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,9301,r]))
        fit_ids=np.sort(rng.permutation(60)[:40])
        X=torch.as_tensor(A[orders[r,fit_ids,:100].ravel()].toarray().reshape(40,100,-1),device=dev,dtype=torch.float32)
        prior_m1=estimate_prior(X,T[fit_ids])
        w,log=fit(X,Dt,'weighted_dictionary',args,args.seed+1000*r)
        for row in log:trainrows.append(dict(repeat=r,**row))
        del X
        np.savez_compressed(out/f'weights_repeat{r:02d}.npz',fit_classes=fit_ids,weighted_dictionary=w.cpu().numpy(),
            offset=prior_m1[0].cpu().numpy(),v=prior_m1[1].cpu().numpy(),tau=prior_m1[2].cpu().numpy())
        weights={0:torch.ones_like(w),1:w}
        qfeat={}
        for flag,ww in weights.items():
            qfeat[flag]=torch.cat([embed(torch.as_tensor(A[ids].toarray(),device=dev,dtype=torch.float32),Dt,ww)
                for ids in np.array_split(val,max(1,(len(val)+511)//512))])
        banks={};means={};radii={};coeffbanks={}
        rawbank=np.empty((C,D.shape[1]),np.float32)
        for t,end in enumerate(ends):
            ids=tasks[t];k=100 if t==0 else 5
            spids=orders[r,ids,:k]
            # Only this session's supports are materialized for construction.
            X=torch.as_tensor(A[spids.ravel()].toarray().reshape(len(ids),k,-1),device=dev,dtype=torch.float32)
            q=X.mean(1)
            rawbank[ids]=unit(make_mean(raw,spids))
            idx=np.flatnonzero(birth<=t);yy=y[idx]
            fs={'E0':raw[val[idx]]@rawbank[:end].T}
            # Cache the four M1/M2 constructions for reuse across M3 flags.
            construct={}
            for m1 in (0,1):
                if m1:
                    b,alpha=shrink(q,T[ids],k,prior_m1)
                else:b=q
                for m2,ww in weights.items():
                    p=embed(b,Dt,ww)
                    x=embed(X.reshape(-1,X.shape[-1]),Dt,ww).reshape(len(ids),k,-1)
                    hm=x.mean(1);hr=(x-hm[:,None,:]).norm(dim=2).amax(1)
                    if t:
                        lq=(X.sum(1)[:,None,:]-X).reshape(-1,X.shape[-1])/(k-1)
                        if m1:lq,_=shrink(lq,T[ids].repeat_interleave(k,dim=0),k-1,prior_m1)
                        lp=embed(lq,Dt,ww)
                    else:lp=None
                    construct[m1,m2]=(p,x,hm,hr,lp)
                    cb=b/((b*ww)@Dt).norm(dim=1,keepdim=True)
                    coeffbanks[m1,m2]=torch.cat([coeffbanks[m1,m2],cb]) if t else cb
            for name,(m1,m2,m3) in FLAGS.items():
                p,x,hm,hr,lp=construct[m1,m2]
                if t and m3:
                    lab=torch.arange(len(ids),device=dev).repeat_interleave(k)
                    p,g,guard,rec=adapt(p,banks[name],means[name],radii[name],x.reshape(-1,x.shape[-1]),lp,lab,args)
                    for gg,ce,ub,feasible in rec:
                        adaptrows.append(dict(method=name,repeat=r,session=t,gamma=gg,loo_ce=ce,guard_bound=ub,feasible=int(feasible),selected=int(gg==g)))
                if t:
                    banks[name]=torch.cat([banks[name],p])
                    means[name]=torch.cat([means[name],hm])
                    radii[name]=torch.cat([radii[name],hr])
                else:
                    banks[name]=p;means[name]=hm;radii[name]=hr
                fs[name]=(qfeat[m2][idx]@banks[name].T).cpu().numpy()
            refok=fs['E2'].argmax(1)==yy
            for mi,name in enumerate(METHODS):
                s=fs[name];pr=s.argmax(1);allpred[mi,r,t,idx]=pr
                if name in ('E0','E2'):
                    old=prior[0 if name=='E0' else 2,r,t,idx];bad=old!=pr
                    if bad.any() and (s[np.arange(len(idx)),pr][bad]-s[np.arange(len(idx)),old][bad]>3e-6).any():
                        raise ValueError('C2 baseline mismatch')
                ok=pr==yy
                rival=s.copy();rival[np.arange(len(idx)),yy]=-np.inf
                margin=s[np.arange(len(idx)),yy]-rival.max(1)
                groups={'all':np.ones(len(idx),bool),'base':yy<60,'novel':yy>=60,'current':birth[idx]==t,'previous':birth[idx]<t}
                for group,mask in groups.items():
                    if not mask.any():continue
                    rows.append(dict(method=name,repeat=r,session=t,group=group,n=int(mask.sum()),accuracy=100*stats(ok[mask]),
                        delta_E2=100*stats((ok.astype(float)-refok)[mask]),rescue_pct=100*stats((ok&~refok)[mask]),
                        harm_pct=100*stats((~ok&refok)[mask]),novel_to_base_pct=100*stats((pr<60)[mask]) if group=='novel' else None,
                        base_to_novel_pct=100*stats((pr>=60)[mask]) if group=='base' else None))
                    mechanism.append(dict(method=name,repeat=r,session=t,group=group,mean_margin=float(margin[mask].mean())))
                for c in range(t+1):
                    mask=birth[idx]==c
                    cohorts.append(dict(method=name,repeat=r,session=t,cohort=c,accuracy=100*stats(ok[mask])))
            # Direct matching and interaction contributions under the same
            # weighted reconstruction normalization; fixed full-score rivals.
            for name in ('E2','M1','M2','M1_M2'):
                m1,m2,_=FLAGS[name];ww=weights[m2]
                parts=[]
                for jj in np.array_split(idx,max(1,(len(idx)+511)//512)):
                    a=torch.as_tensor(A[val[jj]].toarray(),device=dev,dtype=torch.float32)
                    a=a/((a*ww)@Dt).norm(dim=1,keepdim=True)
                    parts.append(((a*ww.square())@coeffbanks[m1,m2].T).cpu().numpy())
                match=np.concatenate(parts)
                full=fs[name];other=full.copy();other[np.arange(len(idx)),yy]=-np.inf
                rival=other.argmax(1);ar=np.arange(len(idx))
                mm=match[ar,yy]-match[ar,rival]
                fm=full[ar,yy]-full[ar,rival]
                for group,mask in [('all',np.ones(len(idx),bool)),('novel',yy>=60),('base',yy<60)]:
                    if mask.any():
                        mechanism.append(dict(method=name+'_direct',repeat=r,session=t,group=group,mean_margin=float(mm[mask].mean())))
                        mechanism.append(dict(method=name+'_interaction',repeat=r,session=t,group=group,mean_margin=float((fm-mm)[mask].mean())))
            del X,construct
        for mi,name in enumerate(METHODS):
            acc=[100*stats(allpred[mi,r,t,birth<=t]==y[birth<=t]) for t in range(ns)]
            refacc=[100*stats(allpred[1,r,t,birth<=t]==y[birth<=t]) for t in range(ns)]
            trials.append(dict(method=name,repeat=r,final=acc[-1],avg=stats(acc),final_delta_E2=acc[-1]-refacc[-1],avg_delta_E2=stats(acc)-stats(refacc)))
        write_csv(out/'final_avg_trials.csv',trials)
        print('Repeat',r+1,'/',R,'Full',trials[-1],flush=True)
    for name,data,keys in [('session',rows,['method','session','group']),('taskwise',cohorts,['method','session','cohort']),('final_avg',trials,['method'])]:
        write_csv(out/f'{name}_trials.csv',data);write_csv(out/f'{name}_summary.csv',aggregate(data,keys))
    write_csv(out/'adaptation_trials.csv',adaptrows);write_csv(out/'margin_trials.csv',mechanism);write_csv(out/'training_trials.csv',trainrows)
    np.savez_compressed(out/'paired_predictions.npz',methods=METHODS,y=y,val_index=val,task_of=task_of,pred=allpred)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir');p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='output/splice_stage3_v0/cifar100')
    p.add_argument('--seed',type=int,default=1);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1);p.add_argument('--neighbors',type=int,default=3)
    p.add_argument('--guard',type=float,default=.05);p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif not a.source_dir:p.error('--source-dir required')
    elif min(a.steps,a.lr,a.temperature,a.neighbors)<=0 or min(a.reg,a.guard)<0:p.error('Invalid hyperparameters')
    else:run(a)
