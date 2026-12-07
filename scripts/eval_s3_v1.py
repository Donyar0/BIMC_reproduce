"""S3-V1: multi-view tangent anchors + protected geometry, real FSCIL.
No simulated incremental training, no old image replay, no score ensemble.
E0 native text/visual fusion; E1 same-view ambient fusion; E2 fixed tangent
combination; E3 learned weights; E4/E5 fixed E3 weights + text-atom geometry.
E5 alone penalizes deterioration of old-reference vs new-class margins.
Class-local directions are knowledge proxies, not identified shared concepts.
"""
import argparse, hashlib, json, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("E0","E1","E2","E3","E4","E5")
ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("global","local","variation")

def unit(x):
    return F.normalize(x,dim=-1,eps=1e-8)

def tangent(x,t):
    return x-(x*t).sum(-1,keepdim=True)*t

def logmap(z,t):
    # Stable near coincident directions; antipodal directions are undefined.
    z=unit(z); t=unit(t)
    cos=(z*t).sum(-1,keepdim=True).clamp(-1.,1.)
    p=tangent(z,t); sn=p.norm(dim=-1,keepdim=True)
    if ((cos<-.99999)&(sn<.005)).any():raise ValueError("Antipodal knowledge anchor")
    angle=torch.atan2(sn,cos)
    return p*(angle/sn.clamp_min(1e-8))

def anchors(t,desc,vm):
    # Each row is a unit direction scaled by its log-map length.
    return torch.cat([logmap(desc,t[:,None,:]),logmap(unit(vm),t)[:,None,:]],1)

def prior(t):
    # Anchor / six text views / one visual view: equal mass per source group.
    return t.new_tensor([1/3]+[1/18]*6+[1/3]).log().expand(len(t),8).clone()

def bound(u,radius):
    return u*(radius/u.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)

def classifier(t,A,w,radius):
    return unit(t+bound((A*w[:,1:,None]).sum(1),radius))

def loo_visual(X,y,lo,vm,counts,t):
    n=counts[y-lo,None]
    return logmap(unit((vm[y-lo]*n-X)/(n-1)),t[y-lo])

def positives(t,A,w,y,lo,loo,q,radius):
    aa=torch.cat([A[y-lo,:6],loo[:,None,:]],1)
    p=classifier(t[y-lo],aa,w[y-lo],radius)
    return (q*p).sum(1)

def training_data(current,t):
    X=torch.cat(current)
    counts=torch.tensor([len(x) for x in current],device=t.device,dtype=t.dtype)
    y=torch.arange(len(current),device=t.device).repeat_interleave(counts.long())
    vm=torch.stack([x.mean(0) for x in current])
    loo=loo_visual(X,y,0,vm,counts,t)
    return X,y,loo,vm

def fit_weights(t,A,current,old_p,old_v,args,rng,session):
    X,y,loo,_=training_data(current,t)
    lo=len(old_p); w0=prior(t)
    logits=w0.clone().requires_grad_(True)
    opt=torch.optim.Adam([logits],lr=args.weight_lr)
    logs=[]
    for step in range(args.base_steps if not session else args.inc_steps):
        ix=torch.as_tensor(rng.choice(len(X),min(len(X),args.train_batch),replace=False),device=t.device)
        q=X[ix]; yy=y[ix]; w=logits.softmax(-1)
        p=torch.cat([old_p,classifier(t,A,w,args.radius)])
        s=q@p.T
        s=s.scatter(1,(yy+lo)[:,None],positives(t,A,w,yy,0,loo[ix],q,args.radius)[:,None])
        ce=F.cross_entropy(args.scale*s,yy+lo)
        # Old class means are compact summaries, not image replay.
        hist=F.cross_entropy(args.scale*(old_v@p.T),torch.arange(lo,device=t.device)) if lo else ce.new_zeros(())
        kl=(w*(w.clamp_min(1e-8).log()-w0)).sum(-1).mean()
        loss=ce+args.weight_reg*kl+args.history_weight*hist
        opt.zero_grad();loss.backward();opt.step()
        if step==0 or step+1==(args.base_steps if not session else args.inc_steps):
            logs.append(dict(method="E3",step=step+1,ce=float(ce.detach()),history=float(hist.detach()),loss=float(loss.detach())))
    return logits.detach().softmax(-1),logs

def cap_directions(d,d0,t,angle):
    # Exact angular cap relative to original atom, with unit-norm and
    # class-text tangency. Zero-length atoms are excluded by the caller.
    d=unit(tangent(d,t))
    c=(d*d0).sum(-1,keepdim=True).clamp(-1.,1.)
    z=d-c*d0
    sn=z.norm(dim=-1,keepdim=True)
    theta=torch.atan2(sn,c)
    cap=d0*np.cos(angle)+unit(z)*np.sin(angle)
    return torch.where(theta>angle,cap,d)

def geometry(t,A,w,current,old_p,old_v,args,rng,session,protect):
    X,y,loo,_=training_data(current,t)
    lo=len(old_p)
    # Only text atoms are adapted. The visual atom is fixed, including
    # leave-one-out positives; older class directions remain frozen.
    ell=A[:,:6].norm(dim=-1,keepdim=True)
    valid=ell>1e-7
    d0=unit(A[:,:6]);d=d0.clone()
    p0=classifier(t,A,w,args.radius)
    # Protect old reference's own-class score relative to EACH incoming
    # competitor, compared with the same M1 incoming bank before M2.
    if lo:
        own=(old_v*old_p).sum(-1,keepdim=True)
        old_margin0=own-old_v@p0.T
    logs=[]
    steps=args.base_steps if not session else args.inc_steps
    for step in range(steps):
        ix=torch.as_tensor(rng.choice(len(X),min(len(X),args.train_batch),replace=False),device=t.device)
        q=X[ix];yy=y[ix]
        d=d.detach().requires_grad_(True)
        aa=torch.cat([d*ell,A[:,6:]],1)
        pnew=classifier(t,aa,w,args.radius)
        s=q@torch.cat([old_p,pnew]).T
        s=s.scatter(1,(yy+lo)[:,None],positives(t,aa,w,yy,0,loo[ix],q,args.radius)[:,None])
        ce=F.cross_entropy(args.scale*s,yy+lo)
        if lo:
            drift=(old_margin0-(own-old_v@pnew.T)-args.old_tol).clamp_min(0.)
            hist=drift.square().mean()
        else:hist=ce.new_zeros(())
        reg=((d-d0).square().sum(-1)*valid.squeeze(-1)).mean()
        loss=ce+args.geom_reg*reg+(args.old_reg*hist if protect else 0.)
        g=torch.autograd.grad(loss,d)[0]
        with torch.no_grad():
            # Riemannian gradient on intersection of sphere and t-perp.
            g=tangent(tangent(g,t[:,None,:]),d)
            trial=unit(d-args.geom_lr*g)
            trial=cap_directions(trial,d0,t[:,None,:],args.angle)
            d=torch.where(valid,trial,d0).detach()
            if not torch.isfinite(d).all():raise RuntimeError("Nonfinite geometry")
        if step==0 or step+1==steps:
            logs.append(dict(method="E5" if protect else "E4",step=step+1,
                ce=float(ce.detach()),history=float(hist.detach()),loss=float(loss.detach())))
    with torch.no_grad():
        aa=torch.cat([d*ell,A[:,6:]],1)
        p=classifier(t,aa,w,args.radius)
        # Within-class Gram change includes fixed visual atom, not just text.
        da=unit(A); db=unit(aa)
        logs[-1].update(gram_rms=float(((da@da.transpose(1,2)-db@db.transpose(1,2)).square().mean()).sqrt()),
            max_atom_angle=float(torch.atan2((d-(d*d0).sum(-1,keepdim=True)*d0).norm(dim=-1),(d*d0).sum(-1)).max()),
            old_margin_drop_mean=float(((old_v@p.T-old_v@p0.T).clamp_min(0.)).mean()) if lo else 0.,
            old_margin_drop_max=float(((old_v@p.T-old_v@p0.T).clamp_min(0.)).max()) if lo else 0.)
    return p.detach(),aa.detach(),logs

def read_knowledge(path,names):
    data=Path(path).read_bytes(); rows=json.loads(data)
    if [r["class_name"] for r in rows]!=list(names):raise ValueError("Description class names/order mismatch")
    for r in rows:
        for g in GROUPS:
            if len(r[g])!=2 or not all(isinstance(s,str) and s.strip() for s in r[g]):
                raise ValueError("Invalid description group: "+r["class_name"])
    return rows,hashlib.sha256(data).hexdigest()

@torch.no_grad()
def encode_descriptions(model,rows,lo,end,args):
    import models.clip.clip as clip
    prompts=[]
    for c in range(lo,end):
        r=rows[c];name=r["class_name"].replace("_"," ").replace("-"," ")
        for g in GROUPS:
            for phrase in r[g]:
                prompts.append("a photo of a "+name+", showing "+phrase.strip().rstrip(".")+".")
    tokens=clip.tokenize(prompts)
    z=torch.cat([unit(model.encode_text(batch.to(args.device)).float()) for batch in tokens.split(args.batch)])
    return z.reshape(end-lo,6,-1)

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
        note="Same class/sample split as S1. Offline archived class-name descriptions were generated with all names available, but encode/use only arrived classes. No simulated increment. Old means only. Local tangent knowledge directions are proxies; not identified shared latent concepts. E5 soft old-new margin constraint, not guarantee. E4/E5 use independent frozen old classifiers. Visual encoder frozen.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    dev=torch.device(args.device)
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
    banks={m:None for m in METHODS};old_v=None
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
        if old_v is None:
            old_v=t[:0]
            for m in METHODS:banks[m]=t[:0]
        new={"E0":unit(t+v),"E1":unit(t+desc.mean(1)+v),
             "E2":classifier(t,A,w0,args.radius)}
        def rng():return np.random.default_rng(np.random.SeedSequence([args.seed,850,session]))
        w,ls=fit_weights(t,A,current,banks["E3"],old_v,args,rng(),session)
        logs.extend(dict(session=session,**r) for r in ls)
        new["E3"]=classifier(t,A,w,args.radius)
        for m in ("E4","E5"):
            p,aa,ls=geometry(t,A,w,current,banks[m],old_v,args,rng(),session,m=="E5")
            new[m]=p;states[f"{m}_anchors_s{session}"]=aa.cpu()
            logs.extend(dict(session=session,**r) for r in ls)
        states[f"anchors_s{session}"]=A.cpu();states[f"weights_s{session}"]=w.cpu()
        states[f"text_s{session}"]=t.cpu()
        for m in METHODS:banks[m]=torch.cat([banks[m],new[m].detach()])
        old_v=torch.cat([old_v,vm.detach()])
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{c}"] for c in range(end)])
            q=unit(tensor(z["train"][ids]));y=torch.as_tensor(z["train_y"][ids],device=dev,dtype=torch.long)
        else:
            ids=np.flatnonzero(z["test_y"]<end)
            q=unit(tensor(z["test"][ids]));y=torch.as_tensor(z["test_y"][ids],device=dev,dtype=torch.long)
        with torch.no_grad():
            for m in METHODS:
                r,p=metrics(q@banks[m].T,y,base,lo,m,session)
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
    t=unit(torch.randn(5,16)); desc=unit(t[:,None,:]+.4*torch.randn(5,6,16))
    S=[unit(x+.3*torch.randn(8,16)) for x in t]
    vm=torch.stack([x.mean(0) for x in S]);A=anchors(t,desc,vm)
    assert (A*t[:,None]).sum(-1).abs().max()<1e-5
    args=SimpleNamespace(radius=1.,weight_lr=.03,base_steps=3,inc_steps=3,train_batch=32,
        scale=20.,weight_reg=.2,history_weight=1.,geom_reg=.1,geom_lr=.1,angle=.15,old_tol=.005,old_reg=100.)
    rng=lambda:np.random.default_rng(2)
    w,ls=fit_weights(t[:3],A[:3],S[:3],t[:0],t[:0],args,rng(),0)
    p=classifier(t[:3],A[:3],w,args.radius)
    w,ls=fit_weights(t[3:],A[3:],S[3:],p,vm[:3],args,rng(),1)
    pp,aa,ls=geometry(t[3:],A[3:],w,S[3:],p,vm[:3],args,rng(),1,True)
    assert torch.isfinite(pp).all() and torch.isfinite(aa).all()
    torch.testing.assert_close(pp.norm(dim=-1),torch.ones(2),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(aa[:,6],A[3:,6])
    assert ls[-1]["max_atom_angle"]<=args.angle+1e-5
    assert (aa*t[3:,None]).sum(-1).abs().max()<1e-5
    torch.testing.assert_close(w.sum(-1),torch.ones(2))
    print("PASS: tangent anchors, LOO, weight fit, geometry cap, frozen visual atom")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/clip_failure_cache");p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/s3_v1");p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--base-steps",type=int,default=120);p.add_argument("--inc-steps",type=int,default=30)
    p.add_argument("--train-batch",type=int,default=256);p.add_argument("--scale",type=float,default=20.)
    p.add_argument("--radius",type=float,default=1.);p.add_argument("--weight-lr",type=float,default=.03)
    p.add_argument("--weight-reg",type=float,default=.2);p.add_argument("--history-weight",type=float,default=1.)
    p.add_argument("--geom-lr",type=float,default=.1);p.add_argument("--geom-reg",type=float,default=.1)
    p.add_argument("--angle",type=float,default=.15);p.add_argument("--old-tol",type=float,default=.005)
    p.add_argument("--old-reg",type=float,default=100.);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if min(args.base_steps,args.inc_steps,args.train_batch,args.scale,args.radius,args.weight_lr,args.geom_lr,args.angle,args.dev_queries)<=0 or args.angle>=1.57 or min(args.weight_reg,args.history_weight,args.geom_reg,args.old_reg,args.old_tol)<0:p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if args.dataset=="all" and args.data_root:p.error("Single dataset required")
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
