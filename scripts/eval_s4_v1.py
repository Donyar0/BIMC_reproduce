"""S4-V1: global minimum-perturbation response adaptation and spectral metric.
Real FSCIL schedule, frozen CLIP, class-balanced compact mean-only objective.
No simulation, no old image replay. E2/E3 matched optimizer and chord budget.
E4/E5 shared metric proxy; cannot identify isolated latent concept bridging.
"""
import argparse,json,subprocess,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from eval_s3_v1 import ROOT,unit,tangent,logmap,anchors,prior,classifier,read_knowledge,encode_descriptions
METHODS=("E0","E1","E2","E3","E4","E5")

def objective(v,p,p0,args):
    y=torch.arange(len(v),device=v.device)
    ce=F.cross_entropy(args.scale*(v@p.T),y)
    reg=(p-p0).square().sum(-1).mean()
    return ce+args.reg*reg,ce

def basis_for(local,p0):
    # Each class has at most seven candidate knowledge directions.
    # Orthonormalize only their span; discard near-zero singular directions.
    A=tangent(local,p0[:,None,:])
    _,s,V=torch.linalg.svd(A,full_matrices=False)
    keep=s>torch.maximum(s[:,:1]*1e-4,s.new_tensor(1e-6))
    return V*keep[:,:,None]

def project(g,p0,U):
    g=tangent(g,p0)
    if U is not None:
        g=((U@g[:,:,None])*U).sum(1)
    return g

def cap(z,rho):
    # p=unit(p0+z), z perpendicular p0. Exact chord radius rho:
    # cos(theta)=1-rho^2/2, ||z||=tan(theta).
    cos=1-rho*rho/2
    limit=np.sqrt(1-cos*cos)/cos
    return z*(limit/z.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)

def adapt(v,p0,local,args):
    U=None if local is None else basis_for(local,p0)
    z=torch.zeros_like(p0)
    logs=[]
    # Full batch class-balanced gradient descent. Same projected ambient
    # gradient and Armijo-like monotone backtracking for both controls.
    for step in range(args.steps):
        z=z.detach().requires_grad_(True)
        p=unit(p0+z)
        loss,ce=objective(v,p,p0,args)
        g=project(torch.autograd.grad(loss,z)[0],p0,U)
        with torch.no_grad():
            # Scale by number of class rows to avoid a schedule-dependent
            # shrinkage of the per-class learning rate from mean reduction.
            rate=args.lr*len(v)
            prev=float(loss)
            accepted=False
            for _ in range(16):
                trial=cap(project(z-rate*g,p0,U),args.rho)
                val,_=objective(v,unit(p0+trial),p0,args)
                if float(val)<=prev+1e-9:
                    z=trial;accepted=True;break
                rate*=.5
            if not accepted:z=z.detach()
        if step==0 or step+1==args.steps:
            logs.append(dict(step=step+1,loss=prev,ce=float(ce.detach()),
                 accepted_lr=rate if accepted else 0.,grad_norm=float(g.norm())))
    with torch.no_grad():
        p=unit(p0+z)
        loss,ce=objective(v,p,p0,args)
        chord=(p-p0).norm(dim=-1)
        assert torch.isfinite(p).all() and float(chord.max())<=args.rho+1e-5
        logs[-1].update(final_loss=float(loss),final_ce=float(ce),max_chord=float(chord.max()),mean_chord=float(chord.mean()),
             mean_rank=float((U.norm(dim=-1)>0).sum(-1).float().mean()) if U is not None else p.shape[-1]-1)
    return p.detach(),logs

def metric_scores(v,p,M):
    # v may be an unnormalized class mean. Preserve its original length
    # as a concentration factor rather than silently normalizing it.
    # This is ||v|| times the cosine of transformed mean and classifier.
    vp=v@M;pp=p@M
    den=(vp*v).sum(-1).clamp_min(1e-12).sqrt()[:,None]*(pp*p).sum(-1).clamp_min(1e-12).sqrt()[None,:]
    return (vp@p.T)/den*v.norm(dim=-1,keepdim=True)

def spectral(v,p,lo,args):
    d=p.shape[-1];I=torch.eye(d,device=p.device,dtype=p.dtype)
    M=I.clone().requires_grad_(True)
    y=torch.arange(len(v),device=v.device)
    ce=F.cross_entropy(args.scale*metric_scores(v,p,M),y)
    G=torch.autograd.grad(ce,M)[0]
    G=(G+G.T)/2
    with torch.no_grad():
        vals,U=torch.linalg.eigh(G)
        ix=vals.abs().argsort(descending=True)[:min(args.rank,d)]
        u=U[:,ix]
        ev=(-args.eta*vals[ix]).clamp(-args.spectral_cap,args.spectral_cap)
        s0=metric_scores(v,p,I)
        m0=s0.diagonal()[:,None]-s0
        frac=1.; accepted=False
        for _ in range(20):
            delta=ev*frac
            mat=I+(u*delta)@u.T
            s=metric_scores(v,p,mat)
            val=F.cross_entropy(args.scale*s,y)
            m=s.diagonal()[:,None]-s
            drop=(m0[:lo]-m[:lo]).clamp_min(0.).max() if lo else s.new_zeros(())
            # Both geometry arms use the same reference-only old-margin guard,
            # including old-vs-new pairs. It is not a test-set line search.
            if float(val)<=float(ce)+1e-8 and float(drop)<=args.old_tol+1e-8:
                accepted=True;break
            frac*=.5
        if not accepted:
            frac=0.;delta=ev*0;val=ce;drop=ce.new_zeros(())
        T=I+(u*(torch.sqrt(1+delta)-1))@u.T
        assert torch.isfinite(T).all()
        log=dict(step=1,ce=float(ce),final_ce=float(val),accepted_fraction=frac,
            max_old_margin_drop=float(drop),spectral_norm=float(delta.abs().max()),
            active_rank=int((delta.abs()>1e-8).sum()),grad_norm=float(G.norm()))
    return T.detach(),log

def run(ds,args):
    from eval_clip_failure import config,features,write_csv
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    import csv
    start=time.monotonic();cfg=config(ds,args);dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task];base=ends[0]
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):
        raise ValueError("Noncontiguous class IDs")
    if ds=="miniimagenet":
        def order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                reader=csv.reader(f);next(reader);return list(dict.fromkeys(r[1] for r in reader))
        if order("train")!=order("test"):raise ValueError("MiniImageNet label order mismatch")
    z=features(dm,cfg,args)
    if not np.array_equal(z["train_y"],dm.train_targets) or not np.array_equal(z["test_y"],dm.test_targets):
        raise ValueError("Cache label mismatch")
    knowledge,digest=read_knowledge(Path(args.knowledge_root)/(ds+".json"),dm.class_names)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    try:git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except Exception:git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,knowledge_sha256=digest,complete=False,
        note="Same real FSCIL split as S1/S3. Descriptions offline, class-gated. Global mean-only objective, no historical images or individual historical features. E2/E3 reinitialize from immutable native fusion at every session, matched projected gradient and chord cap. M2 is a shared metric proxy, not isolated cross-concept bridging. Reference losses are not independent validation.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    dev=torch.device(args.device)
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
    old_v=None; ref=None; fixed=None; bases=None
    rows=[];logs=[];preds={};indices={};states={}
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        current=[]
        for c in range(lo,end):
            ids=np.flatnonzero(z["train_y"]==c)
            ids=np.random.default_rng(np.random.SeedSequence([args.seed,c])).permutation(ids)
            if args.split=="dev":
                nq=min(args.dev_queries,max(1,len(ids)//5));indices[f"query_{c}"]=ids[-nq:];ids=ids[:-nq]
            n=cfg.DATASET.NUM_BASE_SHOT if not session else 5
            ix=ids if n is None or n==-1 else ids[:n]
            if len(ix)<2 or (session and len(ix)!=5):raise ValueError(f"Insufficient support {c}")
            indices[f"support_{c}"]=ix
            current.append(unit(tensor(z["train"][ix])))
        t=unit(tensor(z["text"][lo:end]))
        desc=encode_descriptions(model,knowledge,lo,end,args)
        vm=torch.stack([x.mean(0) for x in current]);v=unit(vm)
        A=anchors(t,desc,vm);w0=prior(t).softmax(-1)
        p0=unit(t+v)
        p1=classifier(t,A,w0,1.)
        # Same sources as S3; re-anchor each of the seven views at native fusion.
        # Tangent basis includes visual and six text descriptions; no global dictionary.
        local=logmap(torch.cat([desc,v[:,None,:]],1),p0[:,None,:])
        if old_v is None:
            old_v=vm[:0];ref=p0[:0];fixed=p1[:0];bases=local[:0]
        old_v=torch.cat([old_v,vm.detach()])
        ref=torch.cat([ref,p0.detach()]);fixed=torch.cat([fixed,p1.detach()])
        bases=torch.cat([bases,local.detach()])
        # E2 and E3 start at the identical reference at every real session.
        # No cumulative adaptation; all classes optimized with equal weight.
        p2,l2=adapt(old_v,ref,None,args)
        p3,l3=adapt(old_v,ref,bases,args)
        for m,ls in (("E2",l2),("E3",l3)):
            logs.extend(dict(session=session,method=m,**zlog) for zlog in ls)
        T4,l4=spectral(old_v,ref,lo,args)
        T5,l5=spectral(old_v,p3,lo,args)
        logs.extend([dict(session=session,method="E4",**l4),dict(session=session,method="E5",**l5)])
        banks={"E0":ref,"E1":fixed,"E2":p2,"E3":p3,"E4":ref,"E5":p3}
        states[f"reference_s{session}"]=ref.cpu()
        states[f"M1_s{session}"]=p3.cpu()
        states[f"basis_s{session}"]=bases.cpu()
        states[f"T4_s{session}"]=T4.cpu()
        states[f"T5_s{session}"]=T5.cpu()
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{c}"] for c in range(end)])
            q=unit(tensor(z["train"][ids]));y=torch.as_tensor(z["train_y"][ids],device=dev,dtype=torch.long)
        else:
            ids=np.flatnonzero(z["test_y"]<end)
            q=unit(tensor(z["test"][ids]));y=torch.as_tensor(z["test_y"][ids],device=dev,dtype=torch.long)
        with torch.no_grad():
            for m in METHODS:
                s=q@banks[m].T if m not in ("E4","E5") else unit(q@(T4 if m=="E4" else T5))@unit(banks[m]@(T4 if m=="E4" else T5)).T
                r,p=metrics(s,y,base,lo,m,session)
                rows.append(r);preds[f"{m}_s{session}"]=p.cpu().numpy()
            preds[f"y_s{session}"]=y.cpu().numpy();preds[f"index_s{session}"]=ids
        print(ds,session,{r["method"]:round(r["acc"],3) for r in rows if r["session"]==session},flush=True)
        write_csv(out/"session.csv",rows);write_csv(out/"training.csv",logs)
        del current
    summary=[]
    for m in METHODS:
        r=[x for x in rows if x["method"]==m]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,
            avg=float(np.mean([x["acc"] for x in r])),final=r[-1]["acc"],session_acc=json.dumps([x["acc"] for x in r])))
    write_csv(out/"summary.csv",summary)
    torch.save(states,out/"geometry.pt");np.savez_compressed(out/"predictions.npz",**preds)
    np.savez_compressed(out/"indices.npz",**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True);return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(2)
    t=unit(torch.randn(7,24));v=unit(t+.3*torch.randn_like(t))*.8
    p0=unit(t+unit(v))
    local=logmap(unit(t[:,None,:]+.2*torch.randn(7,7,24)),p0[:,None,:])
    args=SimpleNamespace(scale=20.,reg=1.,steps=8,lr=.03,rho=.15,rank=4,eta=1.,spectral_cap=.15,old_tol=.02)
    for a in (None,local):
        p,logs=adapt(v,p0,a,args)
        assert logs[-1]["final_loss"]<=logs[0]["loss"]+1e-6
        T,log=spectral(v,p,4,args)
        assert log["max_old_margin_drop"]<=args.old_tol+1e-6
        assert log["final_ce"]<=log["ce"]+1e-6
        q=unit(torch.randn(9,24))
        torch.testing.assert_close(metric_scores(q,p,T@T.T),unit(q@T)@unit(p@T).T,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(p.norm(dim=-1),torch.ones(7),atol=1e-6,rtol=1e-6)
    print("PASS: matched response optimization, chord cap, SPD metric, cosine equivalence, old-margin guard")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/clip_failure_cache");p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/s4_v1");p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--steps",type=int,default=80);p.add_argument("--lr",type=float,default=.03)
    p.add_argument("--scale",type=float,default=20.);p.add_argument("--reg",type=float,default=1.)
    p.add_argument("--rho",type=float,default=.15)
    p.add_argument("--rank",type=int,default=8);p.add_argument("--eta",type=float,default=1.)
    p.add_argument("--spectral-cap",type=float,default=.15);p.add_argument("--old-tol",type=float,default=.02)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if min(args.steps,args.lr,args.scale,args.rank,args.eta,args.dev_queries)<=0 or not 0<args.rho<1 or not 0<args.spectral_cap<1 or min(args.reg,args.old_tol)<0:p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if args.dataset=="all" and args.data_root:p.error("Single dataset required")
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
