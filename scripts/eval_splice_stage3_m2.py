"""M2: selective attribute interaction, fixed base training and frozen incremental transfer.
C2 training-only diagnostic. No M1/M3, no text fusion, no new sparse solving.
Every repeat uses 40 base classes for fitting, 20 held-out base classes for transfer
checks, and the same C2 100/5-shot prototype banks. No validation-based selection.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from eval_splice_stage2_s1b import read_cache
from eval_splice_stage2_s1a import unit, make_mean, attr_bank, stats, write_csv
from eval_splice_stage3_t1 import aggregate

METHODS=('E0','E2','M2','M2_uniform','weighted_dictionary','feature_lowrank')

def interaction(a,b,D,w):
    # H=W G W + (I-W^2). Compute numerator and both norms without materializing G.
    # Inputs are nonnegative sparse coefficients, but dense minibatches here.
    za=(a*w)@D;zb=(b*w)@D
    diag=1-w.square()
    numerator=za@zb.T+(a*diag)@b.T
    na=za.square().sum(1)+(a.square()*diag).sum(1)
    nb=zb.square().sum(1)+(b.square()*diag).sum(1)
    return numerator/(na.clamp_min(1e-12).sqrt()[:,None]*nb.clamp_min(1e-12).sqrt()[None,:])

def score(a,b,D,param,kind):
    if kind in ('M2','M2_uniform'):
        w=param if kind=='M2' else param.mean().expand_as(param)
        return interaction(a,b,D,w)
    if kind=='weighted_dictionary':
        return F.normalize((a*param)@D,dim=1)@F.normalize((b*param)@D,dim=1).T
    if kind=='feature_lowrank':
        x=a@D;y=b@D
        x=torch.cat((x,x@param),dim=1);y=torch.cat((y,y@param),dim=1)
        return F.normalize(x,dim=1)@F.normalize(y,dim=1).T
    raise ValueError(kind)

def self_test():
    g=torch.Generator().manual_seed(1)
    D=F.normalize(torch.randn(11,5,generator=g),dim=1)
    a=torch.rand(7,11,generator=g);b=torch.rand(3,11,generator=g)
    w=torch.rand(11,generator=g,requires_grad=True)
    H=torch.eye(11)+w[:,None]*(D@D.T-torch.eye(11))*w[None,:]
    n=a@H@b.T;da=(a@H*a).sum(1).sqrt();db=(b@H*b).sum(1).sqrt()
    torch.testing.assert_close(interaction(a,b,D,w),n/(da[:,None]*db[None,:]),atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(interaction(a,b,D,torch.ones_like(w)),F.normalize(a@D,dim=1)@F.normalize(b@D,dim=1).T)
    torch.testing.assert_close(interaction(a,b,D,torch.zeros_like(w)),F.normalize(a,dim=1)@F.normalize(b,dim=1).T)
    assert torch.linalg.eigvalsh(H.detach()).min()>-1e-5
    interaction(a,b,D,w).sum().backward()
    assert torch.isfinite(w.grad).all()
    print('M2 implicit/full Gram, endpoints, PSD and gradient: PASS')

def plan(C,K,steps,seed):
    rng=np.random.default_rng(seed)
    for _ in range(steps):
        idx=np.stack([rng.permutation(K) for c in range(C)])
        high=rng.permutation(C)[:C//2]
        count=np.full(C,5);count[high]=50
        p=idx[:,:50];q=idx[:,50:58]
        mask=(np.arange(50)[None,:]<count[:,None])
        assert not np.any(np.isin(q[0],p[0]))
        yield p,q,mask

def fit(X,D,kind,args,seed):
    C,K,V=X.shape
    if K<58:raise ValueError('Base fitting requires 58 images per class')
    dev=X.device
    if kind=='feature_lowrank':
        gen=torch.Generator(device=dev).manual_seed(seed)
        param=(.005*torch.randn(D.shape[1],20,device=dev,generator=gen)).requires_grad_()
    else:
        # Projected optimization starts exactly at E2; avoids saturated sigmoid.
        param=torch.ones(V,device=dev,requires_grad=True)
    opt=torch.optim.Adam([param],lr=args.lr)
    rows=[]
    c=torch.arange(C,device=dev)[:,None]
    labels=torch.arange(C,device=dev).repeat_interleave(8)
    for step,(p,q,m) in enumerate(plan(C,K,args.steps,seed)):
        p=torch.as_tensor(p,device=dev);q=torch.as_tensor(q,device=dev)
        m=torch.as_tensor(m,device=dev,dtype=X.dtype)
        with torch.no_grad():
            b=(X[c,p]*m[:,:,None]).sum(1)/m.sum(1)[:,None]
            a=X[c,q].reshape(C*8,V)
        s=score(a,b,D,param,kind)
        ce=F.cross_entropy(args.temperature*s,labels)
        # Both penalties anchor the starting identity/E2 metric, not equivalent strengths.
        reg=(param.square().sum()/20 if kind=='feature_lowrank' else (1-param).square().mean())
        loss=ce+args.reg*reg
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(param.grad).all():raise ValueError('Nonfinite gradient')
        opt.step()
        if kind!='feature_lowrank':
            with torch.no_grad():param.clamp_(.05,1.)
        if step==0 or step+1==args.steps or (step+1)%20==0:
            rows.append(dict(step=step+1,loss=float(loss.detach()),ce=float(ce.detach()),
                regularizer=float(reg.detach()),episode_acc=100*float((s.argmax(1)==labels).float().mean())))
    return param.detach(),rows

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
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    info=dict(source_C=str(csrc),source_A=str(src),args=vars(args),repeats=R,methods=METHODS,
        base_shot=100,novel_shot=5,fit_base_classes=40,heldout_base_classes=20,
        task_classes=[x.tolist() for x in tasks],complete=False,
        note='Predeclared training-only diagnostic. Each repetition fits on only 40 base classes (100 supports each), leaving 20 base classes unused in fitting. All base/novel banks unchanged; 40 real novel classes never used in training. No validation-based tuning or model selection. M2 keeps numerator diagonal unchanged but changes norms. M2 and weighted_dictionary use 10000 parameters; feature_lowrank uses 10240 with different hypothesis class and penalty. M2_uniform uses mean of fitted gates, no independent training. No claim of formal FSCIL or exhaustive comparison.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];trials=[];cohorts=[];trainrows=[];gates=[];heldrows=[]
    allpred=np.full((len(METHODS),R,ns,n),-1,np.int16)
    for r in range(R):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,9301,r]))
        fit_ids=np.sort(rng.permutation(60)[:40]);held=np.setdiff1d(np.arange(60),fit_ids)
        support=orders[r,fit_ids,:100]
        assert not np.intersect1d(support.ravel(),val).size
        X=torch.as_tensor(A[support.ravel()].toarray().reshape(40,100,-1),device=dev,dtype=torch.float32)
        learned={}
        for m in ('M2','weighted_dictionary','feature_lowrank'):
            learned[m],log=fit(X,Dt,m,args,args.seed+1000*r)
            for row in log:trainrows.append(dict(method=m,repeat=r,**row))
        del X
        w=learned['M2'].cpu().numpy();gates.append(w)
        np.savez_compressed(out/f'weights_repeat{r:02d}.npz',fit_classes=fit_ids,heldout_classes=held,
            M2=w,weighted_dictionary=learned['weighted_dictionary'].cpu().numpy(),
            feature_lowrank=learned['feature_lowrank'].cpu().numpy())
        # Same exact C2 prototype inputs, no fitting on unseen rows.
        b0,_=attr_bank(make_mean(A,orders[r,:60,:100]),D)
        b1,_=attr_bank(make_mean(A,orders[r,60:,:5]),D)
        b=np.concatenate([b0,b1]);p=unit(b@D)
        rawbank=np.concatenate([unit(make_mean(raw,orders[r,:60,:100])),unit(make_mean(raw,orders[r,60:,:5]))])
        bt=torch.as_tensor(b,device=dev,dtype=torch.float32)
        # Score one query chunk against all class banks offline; slice visible
        # columns for each session. No future bank enters fitting or selection.
        fs={m:[] for m in METHODS}
        with torch.inference_mode():
            for ids in np.array_split(val,max(1,(len(val)+511)//512)):
                a=torch.as_tensor(A[ids].toarray(),device=dev,dtype=torch.float32)
                fs['E0'].append(raw[ids]@rawbank.T)
                fs['E2'].append(recon[ids]@p.T)
                for m in METHODS[2:]:
                    par=learned['M2'] if m=='M2_uniform' else learned[m]
                    fs[m].append(score(a,bt,Dt,par,m).cpu().numpy())
            fs={m:np.concatenate(v,axis=0) for m,v in fs.items()}
        for t,end in enumerate(ends):
            idx=np.flatnonzero(birth<=t);yy=y[idx]
            for mi,m in enumerate(METHODS):
                s=fs[m][idx,:end];pr=s.argmax(1);allpred[mi,r,t,idx]=pr
                if m in ('E0','E2'):
                    old=prior[0 if m=='E0' else 2,r,t,idx];bad=old!=pr
                    if bad.any():
                        gap=s[np.arange(len(idx)),pr]-s[np.arange(len(idx)),old]
                        if (gap[bad]>3e-6).any():raise ValueError('C2 endpoint mismatch')
                        info['near_tie_differences']=info.get('near_tie_differences',0)+int(bad.sum())
                ok=pr==yy;ref=fs['E2'][idx,:end].argmax(1)==yy
                masks={'all':np.ones(len(idx),bool),'base':yy<60,'novel':yy>=60,
                    'current':birth[idx]==t,'previous':birth[idx]<t,
                    'fit_base':np.isin(yy,fit_ids),'heldout_base':np.isin(yy,held)}
                for group,mask in masks.items():
                    if not mask.any():continue
                    rows.append(dict(method=m,repeat=r,session=t,group=group,n=int(mask.sum()),
                        accuracy=100*stats(ok[mask]),delta_E2=100*stats((ok.astype(float)-ref)[mask]),
                        rescue_pct=100*stats((ok&~ref)[mask]),harm_pct=100*stats((~ok&ref)[mask]),
                        novel_to_base_pct=100*stats((~ok&(pr<60))[mask]) if group=='novel' else None,
                        base_to_novel_pct=100*stats((~ok&(pr>=60))[mask]) if group=='base' else None))
                for cohort in range(t+1):
                    mask=birth[idx]==cohort
                    cohorts.append(dict(method=m,repeat=r,session=t,cohort=cohort,accuracy=100*stats(ok[mask])))
        for mi,m in enumerate(METHODS):
            acc=[100*stats(allpred[mi,r,t,birth<=t]==y[birth<=t]) for t in range(ns)]
            e2=[100*stats(allpred[1,r,t,birth<=t]==y[birth<=t]) for t in range(ns)]
            trials.append(dict(method=m,repeat=r,final=acc[-1],avg=stats(acc),
                final_delta_E2=acc[-1]-e2[-1],avg_delta_E2=stats(acc)-stats(e2)))
            # 20 held-out base-only candidates: transfer diagnostic independent of fit classes.
            mask=np.isin(y,held)
            pred=held[fs[m][mask][:,held].argmax(1)]
            heldrows.append(dict(method=m,repeat=r,accuracy=100*stats(pred==y[mask])))
        print(f'Repeat {r+1}/{R}: fixed C2 banks, M2 gate mean={w.mean():.4f}, fit/heldout classes=40/20',flush=True)
        # Checkpoint results incrementally for recoverability.
        write_csv(out/'final_avg_trials.csv',trials)
        write_csv(out/'training_trials.csv',trainrows)
    for name,data,keys in [('session',rows,['method','session','group']),('taskwise',cohorts,['method','session','cohort']),
                           ('final_avg',trials,['method']),('heldout_transfer',heldrows,['method'])]:
        write_csv(out/f'{name}_trials.csv',data);write_csv(out/f'{name}_summary.csv',aggregate(data,keys))
    np.savez_compressed(out/'paired_predictions.npz',methods=METHODS,y=y,val_index=val,
        task_of=task_of,pred=allpred,gates=np.stack(gates))
    info.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='output/splice_stage3_m2/cifar100')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif not a.source_dir:p.error('--source-dir must be completed S2/S3 output')
    elif min(a.steps,a.lr,a.temperature)<=0 or a.reg<0:p.error('Invalid hyperparameters')
    else:run(a)
