"""S1-V1: real FSCIL sessions, no simulated incremental training.
Default: held-out training split, official test only with --split test.
Fixed base-class text directions are a LIMITED semantic proxy, not identified
latent concepts. All fitting consumes only current support and old summaries.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("E0","E1","E2","E3","E4","E5","E6")

def unit(x):
    return F.normalize(x,dim=-1,eps=1e-8)

def ridge(D,reg):
    return torch.linalg.solve(D.T@D+reg*torch.eye(D.shape[1],device=D.device),D.T)

def posterior(A,b,sigma,tau):
    n=len(A)
    w=n*tau/(n*tau+sigma)
    return b+w*(A.mean(0)-b), sigma*tau/(sigma+n*tau),w

def raw_text(t,b,h,D0,D):
    return t+h@D.T-b@D0.T

def raw_visual(v,a,D0,D):
    return v+a@(D-D0).T

def scores(v,a,t,b,h,D0,D):
    return unit(raw_visual(v,a,D0,D))@unit(raw_text(t,b,h,D0,D)).T

def uncertain_logits(q,raw,D,var,y,kappa):
    # Delta-method variance of actual normalized text score, conditioning on q,D.
    # Independent class posterior and diagonal coefficient covariance approximation.
    p=unit(raw)
    s=q@p.T
    # derivative wrt each class coefficient: (q D - s * p D)/||raw||
    g=(q@D)[:,None,:]-s[:,:,None]*(p@D)[None,:,:]
    g=g/raw.norm(dim=1).clamp_min(1e-8)[None,:,None]
    vs=(g.square()*var[None,:,:]).sum(-1)
    vy=vs.gather(1,y[:,None])
    penalty=kappa*(vs+vy+1e-12).sqrt()
    penalty=penalty.scatter(1,y[:,None],0.)
    return s+penalty

def old_error(D,D0,old,target):
    if old is None:return D.new_zeros(())
    v,a,t,b,h=old
    return (scores(v,a,t,b,h,D0,D)-target).square().mean().sqrt()

def fit(D0,prev,bank,current,lo,method,args,rng):
    v,a,t,b,h,var,w=bank
    end=len(t)
    old=None; target=None
    H=b if method=="E4" else h
    if lo:
        old=(v[:lo],a[:lo],t[:lo],b[:lo],H[:lo])
        with torch.no_grad():target=scores(*old,D0,prev)
    D=prev.clone().requires_grad_(True)
    opt=torch.optim.Adam([D],lr=args.lr)
    # Current-session ordinary supervised training; no episodic tasks.
    X=torch.cat([z[0] for z in current])
    A=torch.cat([z[1] for z in current])
    y=torch.arange(lo,end,device=D.device).repeat_interleave(
        torch.tensor([len(z[0]) for z in current],device=D.device))
    counts=torch.tensor([len(z[0]) for z in current],device=D.device,dtype=D.dtype)
    # Leave-one-out positive class response eliminates direct self-prototype leakage.
    # E4 uses text-only classifiers, so does not need LOO.
    own_mean=(a[y]*counts[y-lo,None]-A)/(counts[y-lo,None]-1).clamp_min(1)
    own=b[y]+w[y]*(own_mean-b[y])
    own_var=var[y]*(counts[y-lo,None]/(counts[y-lo,None]-1).clamp_min(1))
    # Recover posterior weights/variance for N-1 using full N posterior.
    n=counts[y-lo,None]
    ww=w[y]
    wloo=ww*(n-1)/(n-ww).clamp_min(1e-8)
    own=b[y]+wloo*(own_mean-b[y])
    own_var=var[y]*n/(n-ww).clamp_min(1e-8)
    logs=[]
    for step in range(args.base_steps if lo==0 else args.inc_steps):
        idx=rng.choice(len(X),min(args.train_batch,len(X)),replace=False)
        idx=torch.as_tensor(idx,device=D.device); yy=y[idx]
        q=unit(raw_visual(X[idx],A[idx],D0,D))
        raw=raw_text(t,b,H,D0,D)
        s=q@unit(raw).T
        if method!="E4":
            ownraw=raw_text(t[yy],b[yy],own[idx],D0,D)
            pos=(q*unit(ownraw)).sum(-1)
            s=s.scatter(1,yy[:,None],pos[:,None])
            if method=="E6":
                # Correct positive-side delta-method variance for LOO classifier.
                # Recompute true/negative variances with LOO positive.
                p=unit(raw); nominal=q@p.T
                g=((q@D)[:,None,:]-nominal[:,:,None]*(p@D)[None,:,:])/raw.norm(dim=1).clamp_min(1e-8)[None,:,None]
                vn=(g.square()*var[None,:,:]).sum(-1)
                op=unit(ownraw)
                gp=((q@D)-pos[:,None]*(op@D))/ownraw.norm(dim=1).clamp_min(1e-8)[:,None]
                vp=(gp.square()*own_var[idx]).sum(-1)
                s=nominal+args.kappa*(vn+vp[:,None]+1e-12).sqrt()
                s=s.scatter(1,yy[:,None],pos[:,None])
        ce=F.cross_entropy(args.scale*s,yy)
        # Mean-squared preservation surrogate is differentiable at identity.
        hist=(scores(*old,D0,D)-target).square().mean() if old is not None else D.new_zeros(())
        loss=ce+args.anchor_reg*(D-D0).square().sum(0).mean()+args.old_reg*hist
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            D.copy_(unit(D.T).T)
            if not torch.isfinite(D).all():raise RuntimeError("nonfinite geometry")
        if step==0 or step+1==(args.base_steps if lo==0 else args.inc_steps):
            logs.append(dict(method=method,step=step+1,ce=float(ce.detach()),loss=float(loss.detach())))
    # Explicit feasibility backtracking: constrain maximum per-atom chord distance
    # from initial geometry and RMS old-old cosine drift relative to previous session.
    with torch.no_grad():
        candidate=D.detach(); frac=1.
        accepted=prev
        for _ in range(25):
            trial=unit((prev+frac*(candidate-prev)).T).T
            if float((trial-D0).norm(dim=0).max())<=args.radius+1e-7 and float(old_error(trial,D0,old,target))<=args.old_tol+1e-7:
                accepted=trial;break
            frac*=.5
        else:frac=0.
        logs[-1].update(accepted_fraction=frac,old_rms=float(old_error(accepted,D0,old,target)),
                        max_atom_delta=float((accepted-D0).norm(dim=0).max()),
                        gram_delta=float((accepted.T@accepted-D0.T@D0).square().mean().sqrt()))
    return accepted.detach(),logs

def metrics(s,y,base,lo,method,session):
    pred=s.argmax(1); ok=pred==y
    def acc(mask):return float(ok[mask].float().mean()*100) if mask.any() else None
    true=s.gather(1,y[:,None]).squeeze(1)
    rival=s.scatter(1,y[:,None],-float("inf")).max(1).values
    b=y<base;n=~b
    return dict(method=method,session=session,classes=s.shape[1],acc=acc(torch.ones_like(b)),
        base_acc=acc(b),novel_acc=acc(n),current_acc=acc(y>=lo),
        base_within=float((s[b,:base].argmax(1)==y[b]).float().mean()*100) if b.any() else None,
        novel_within=float((s[n,base:].argmax(1)+base==y[n]).float().mean()*100) if n.any() else None,
        novel_to_base_pct=float((pred[n]<base).float().mean()*100) if n.any() else None,
        base_to_novel_pct=float((pred[b]>=base).float().mean()*100) if b.any() else None,
        margin=float((true-rival).mean())),pred

def run(ds,args):
    from eval_clip_failure import config,features,write_csv
    from datasets.data_manager import DatasetManager
    from utils.experiment_logger import collect_git_info
    import csv
    start=time.monotonic()
    cfg=config(ds,args);dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task];base=ends[0]
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):
        raise ValueError("Noncontiguous task labels")
    if ds=="miniimagenet":
        def order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                reader=csv.reader(f);next(reader);return list(dict.fromkeys(r[1] for r in reader))
        if order("train")!=order("test"):raise ValueError("MiniImageNet label order mismatch")
    z=features(dm,cfg,args)
    if not np.array_equal(z["train_y"],dm.train_targets) or not np.array_equal(z["test_y"],dm.test_targets):
        raise ValueError("Cache label mismatch")
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(args=vars(args),dataset=ds,ends=ends,base=base,git=collect_git_info(),complete=False,
        note="Base-only class text directions: proxy, not identified concepts. No simulated incremental training. Dev query is held out from actual class schedule; test split uses all allowed base train. Offline cache contains all classes but adaptation only sees current support and historical summaries. Support seed uses independent class RNG, not necessarily identical BiMC support draw.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    dev=torch.device(args.device)
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
    D0=unit(tensor(z["text"][:base])).T.contiguous()
    L=ridge(D0,args.ridge)
    geom={m:D0.clone() for m in ("E4","E5","E6")}
    bank=[];rows=[];logs=[];states={"D0":D0.cpu()};preds={};indices={}
    rngs={m:np.random.default_rng(np.random.SeedSequence([args.seed,392])) for m in geom}
    # Fixed hyperparameters; no tuning on dev or test within this run.
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        current=[]; texts=[]
        for c in range(lo,end):
            ids=np.flatnonzero(z["train_y"]==c)
            ids=np.random.default_rng(np.random.SeedSequence([args.seed,c])).permutation(ids)
            if args.split=="dev":
                nq=min(args.dev_queries,max(1,len(ids)//5))
                indices[f"query_{c}"]=ids[-nq:];ids=ids[:-nq]
            n=cfg.DATASET.NUM_BASE_SHOT if session==0 else 5
            ix=ids if n is None or n==-1 else ids[:n]
            if len(ix)<2 or (session and len(ix)!=5):raise ValueError(f"Insufficient support {c}")
            indices[f"support_{c}"]=ix
            x=unit(tensor(z["train"][ix]));current.append((x,x@L.T))
            texts.append(unit(tensor(z["text"][c:c+1]))[0])
        t=torch.stack(texts);b=t@L.T
        if not session:
            # Base data only. Pooled within-class variance and bias-corrected
            # second moment of text/visual mean disagreement; empirical prior scale.
            sigma=torch.stack([a.var(0,unbiased=True) for x,a in current]).mean(0).clamp_min(1e-6)
            tau=torch.stack([(a.mean(0)-b[j]).square()-a.var(0,unbiased=True)/len(a)
                             for j,(x,a) in enumerate(current)]).mean(0).clamp_min(1e-6)
            states.update(sigma=sigma.cpu(),tau=tau.cpu())
        for j,(x,a) in enumerate(current):
            h,var,w=posterior(a,b[j],sigma,tau)
            bank.append((x.mean(0),a.mean(0),t[j],b[j],h,var,w))
        v,a,t,b,h,var,w=[torch.stack(items) for items in zip(*bank)]
        for m in geom:
            geom[m],ls=fit(D0,geom[m],(v,a,t,b,h,var,w),current,lo,m,args,rngs[m])
            logs.extend(dict(session=session,**r) for r in ls)
            states[f"{m}_D_s{session}"]=geom[m].cpu()
        # Evaluation only, no feedback to training or hyperparameters.
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{c}"] for c in range(end)])
            q=unit(tensor(z["train"][ids]));y=torch.as_tensor(z["train_y"][ids],device=dev,dtype=torch.long)
        else:
            ids=np.flatnonzero(z["test_y"]<end)
            q=unit(tensor(z["test"][ids]));y=torch.as_tensor(z["test_y"][ids],device=dev,dtype=torch.long)
        qa=q@L.T
        with torch.no_grad():
            ss={"E0":q@t.T,"E1":q@unit(t+unit(v)).T,
                "E2":scores(q,qa,t,b,(a+b)/2,D0,D0),
                "E3":scores(q,qa,t,b,h,D0,D0),
                "E4":scores(q,qa,t,b,b,D0,geom["E4"]),
                "E5":scores(q,qa,t,b,h,D0,geom["E5"]),
                "E6":scores(q,qa,t,b,h,D0,geom["E6"])}
            for m,s in ss.items():
                r,p=metrics(s,y,base,lo,m,session);rows.append(r);preds[f"{m}_s{session}"]=p.cpu().numpy()
            preds[f"y_s{session}"]=y.cpu().numpy();preds[f"index_s{session}"]=ids
        print(ds,session,{r["method"]:round(r["acc"],3) for r in rows if r["session"]==session},flush=True)
        write_csv(out/"session.csv",rows);write_csv(out/"training.csv",logs)
        # Keep only compact class means and posterior stats for later fitting.
        del current
    summary=[]
    for m in METHODS:
        r=[r for r in rows if r["method"]==m]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,
            avg=float(np.mean([x["acc"] for x in r])),final=r[-1]["acc"],session_acc=json.dumps([x["acc"] for x in r])))
    write_csv(out/"summary.csv",summary)
    torch.save(states,out/"geometry.pt");np.savez_compressed(out/"predictions.npz",**preds)
    np.savez_compressed(out/"indices.npz",**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True)
    return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(3)
    t=unit(torch.randn(6,12));D=t[:3].T.contiguous();L=ridge(D,.1)
    S=[unit(t[i]+.2*torch.randn(8,12)) for i in range(6)]
    b=t@L.T;sig=torch.ones(3)*.1; tau=torch.ones(3)*.2
    bank=[]
    for i,x in enumerate(S):
        a=x@L.T; h,var,w=posterior(a,b[i],sig,tau)
        bank.append((x.mean(0),a.mean(0),t[i],b[i],h,var,w))
    bank=tuple(torch.stack(z) for z in zip(*bank))
    v,a,t,b,h,var,w=bank
    torch.testing.assert_close(scores(S[0],S[0]@L.T,t,b,b,D,D),S[0]@t.T,atol=1e-6,rtol=1e-6)
    args=SimpleNamespace(lr=.01,base_steps=2,inc_steps=2,train_batch=32,scale=20.,kappa=1.,anchor_reg=1.,old_reg=10.,radius=.15,old_tol=.02)
    for m in ("E4","E5","E6"):
        d,logs=fit(D,D,tuple(x[:3] for x in bank),[(x,x@L.T) for x in S[:3]],0,m,args,np.random.default_rng(1))
        d2,logs=fit(D,d,bank,[(x,x@L.T) for x in S[3:]],3,m,args,np.random.default_rng(1))
        assert torch.isfinite(d2).all()
        assert float((d2-D).norm(dim=0).max())<=args.radius+1e-6
        assert logs[-1]["old_rms"]<=args.old_tol+1e-6
        torch.testing.assert_close(d2.norm(dim=0),torch.ones(3),atol=1e-6,rtol=1e-6)
    print("PASS: identity, posterior, base/current fit, unit directions, trust radius, old score constraint")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/clip_failure_cache");p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/s1_v1");p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--ridge",type=float,default=.1);p.add_argument("--base-steps",type=int,default=120)
    p.add_argument("--inc-steps",type=int,default=30);p.add_argument("--train-batch",type=int,default=256)
    p.add_argument("--lr",type=float,default=.005);p.add_argument("--scale",type=float,default=20.)
    p.add_argument("--kappa",type=float,default=1.);p.add_argument("--anchor-reg",type=float,default=1.)
    p.add_argument("--old-reg",type=float,default=10.);p.add_argument("--radius",type=float,default=.15)
    p.add_argument("--old-tol",type=float,default=.02);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if min(args.ridge,args.base_steps,args.inc_steps,args.train_batch,args.lr,args.scale,args.radius,args.old_tol,args.dev_queries)<=0 or min(args.kappa,args.anchor_reg,args.old_reg)<0:p.error("Invalid hyperparameters")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if args.dataset=="all" and args.data_root:p.error("Single dataset required for data root override")
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
