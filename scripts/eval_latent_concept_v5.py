"""V5: conditional cooperation of same-concept matching and cross-concept bridging.
Full-data closed-set classification, no incremental simulation.
A: V2-2; B: conditional full margin; C: conditional targeted gradient;
D: C with groupwise auxiliary gradient projection.
Projection protects group-average evidence to first order in raw gradient space,
not each sample or the actual AdamW update.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from eval_latent_concept_v2 import AdaptiveSAE, capacity
from eval_latent_concept_classification import seed_all, evaluate
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


def margins(full, same, y):
    rival = full.detach().masked_fill(
        F.one_hot(y, full.shape[1]).bool(), -torch.inf).argmax(1)
    i = torch.arange(len(y), device=y.device)
    m = full[i, y] - full[i, rival]
    ms = same[i, y] - same[i, rival]
    mb = m - ms
    # Disjoint groups; same sample/rival selection in B,C,D.
    # Strictly wrong (or insufficient) full margin, opposite-sign evidence.
    return m, ms, mb


def grad(loss, params, retain=True):
    return tuple(g.detach() for g in torch.autograd.grad(
        loss, params, retain_graph=retain))


def dot(a, b):
    return sum((x*y).sum() for x,y in zip(a,b))


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def project(g, h):
    # g and h are gradients of NEGATIVE margins; descending along g
    # must not increase the protected negative margin to first order.
    ip = dot(g,h)
    h2 = dot(h,h)
    coeff = ip.clamp(max=0) / h2.clamp_min(1e-20)
    u = tuple(x-coeff*y for x,y in zip(g,h))
    return u, ip, dot(u,h), dot(tuple(x-y for x,y in zip(u,g)),
                                  tuple(x-y for x,y in zip(u,g))).sqrt()


def step(model, x, y, t, args, mode, opt):
    params = tuple(model.parameters())
    a, v = model(x)
    b, w = model(t)
    full = F.normalize(v,dim=-1) @ F.normalize(w,dim=-1).T
    an = a/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    bn = b/w.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    same = an @ bn.T
    rec = ((v-x).square().sum(-1).mean()+(w-t).square().sum(-1).mean())/2
    ce = F.cross_entropy(full/args.tau,y)
    base = rec + args.cls_weight*ce
    m,ms,mb = margins(full,same,y)
    with torch.no_grad():
        s = (ms<0)&(mb>0)&(m<args.delta)
        bmask = (mb<0)&(ms>0)&(m<args.delta)
        active = s|bmask
    # Same forward auxiliary objective in B,C,D. Divide by whole batch
    # (not active count) to avoid spikes when only one example is selected.
    aux = ((args.delta-m)*active).sum()/len(y)/args.tau
    stats = dict(rec=float(rec.detach()),ce=float(ce.detach()),
                 aux=float(aux.detach()),same_target=int(s.sum()),
                 bridge_target=int(bmask.sum()),groups=0,conflict_groups=0,
                 projected_groups=0,projection_norm=0.,
                 targeted_norm=0.,protected_dot_before=0.,
                 protected_dot_after=0.)
    opt.zero_grad()
    if not torch.isfinite(base+args.aux_weight*aux):
        raise RuntimeError("Nonfinite objective")
    if mode=="A" or not bool(active.any()) or args.aux_weight==0:
        base.backward()
    elif mode=="B":
        (base+args.aux_weight*aux).backward()
    else:
        total=tuple(torch.zeros_like(p) for p in params)
        for mask,target,protected in ((s,ms,mb),(bmask,mb,ms)):
            if not bool(mask.any()):
                continue
            # These are the stop-gradient complementary hinge derivatives.
            # Mask is detached and only positive hinge entries are selected.
            g=grad(-(target*mask).sum()/len(y)/args.tau,params)
            h=grad(-(protected*mask).sum()/len(y)/args.tau,params)
            u,ip,after,shift=project(g,h)
            stats["groups"]+=1
            stats["conflict_groups"]+=int(ip<0)
            stats["targeted_norm"]+=float(dot(g,g).sqrt())
            stats["protected_dot_before"]+=float(ip)
            if mode=="D":
                total=add(total,u)
                stats["projected_groups"]+=int(ip<0)
                stats["projection_norm"]+=float(shift)
                stats["protected_dot_after"]+=float(after)
            else:
                total=add(total,g)
                stats["protected_dot_after"]+=float(ip)
        base.backward()
        for p,g in zip(params,total):
            p.grad.add_(g,alpha=args.aux_weight)
    norm=torch.nn.utils.clip_grad_norm_(params,1.)
    if not torch.isfinite(norm):
        raise RuntimeError("Nonfinite gradient")
    opt.step()
    return stats


def train(x,y,t,args,out,name):
    seed_all(args.seed)
    model=AdaptiveSAE(x.shape[1],args.concepts,min(20,args.concepts),args.rho).to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    hist=[]
    start=time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        totals={}
        n=0
        for idx in torch.randperm(len(x),device=x.device).split(args.train_batch):
            stats=step(model,x[idx],y[idx],t,args,name[-1],opt)
            for k,v in stats.items():
                totals[k]=totals.get(k,0.)+v*(len(idx) if k in ("rec","ce","aux") else 1)
            n+=len(idx)
        sched.step()
        row={k:totals[k]/n for k in ("rec","ce","aux")}
        row.update({k:totals[k] for k in totals if k not in row})
        row.update(epoch=epoch+1,
                   selected_fraction=(totals["same_target"]+totals["bridge_target"])/n,
                   conflict_fraction=totals["conflict_groups"]/max(1,totals["groups"]),
                   relative_projection=totals["projection_norm"]/max(1e-20,totals["targeted_norm"]),
                   elapsed_seconds=time.perf_counter()-start)
        hist.append(row)
        print(name,row,flush=True)
    write_csv(out/(name+"_train.csv"),hist)
    torch.save(dict(model=model.state_dict(),args=vars(args),method=name),out/(name+".pt"))
    return model.eval(),hist[-1]["elapsed_seconds"]


def score_diagnostics(out,name):
    with np.load(out/(name+"_scores.npz")) as z:
        f,s,b,y=(z[k] for k in ("full","same","cross","labels"))
        sf=s.argmax(1)==y
        bf=b.argmax(1)==y
        ff=f.argmax(1)==y
        rival=f.copy()
        i=np.arange(len(y))
        rival[i,y]=-np.inf
        c=rival.argmax(1)
        m=f[i,y]-f[i,c]
        ms=s[i,y]-s[i,c]
        mb=b[i,y]-b[i,c]
        return dict(either_correct_full_wrong=float(((sf|bf)&~ff).mean()),
                    both_wrong_full_correct=float((~sf&~bf&ff).mean()),
                    same_interference=float(((ms<0)&(mb>0)&(m<0)).mean()),
                    bridge_interference=float(((mb<0)&(ms>0)&(m<0)).mean()),
                    both_wrong=float((~sf&~bf).mean()))


def self_test():
    # Pure tensor smoke test for the projection and training step.
    g=(torch.tensor([1.,0.]),)
    h=(torch.tensor([-2.,1.]),)
    u,ip,after,_=project(g,h)
    assert ip<0 and abs(float(after))<1e-6
    assert float(dot(g,u))>=0
    from types import SimpleNamespace
    args=SimpleNamespace(tau=.07,cls_weight=1.,delta=0.,aux_weight=.1)
    seed_all(1)
    x=F.normalize(torch.randn(16,8),dim=-1)
    t=F.normalize(torch.randn(4,8),dim=-1)
    y=torch.arange(16)%4
    for mode in ("A","B","C","D"):
        model=AdaptiveSAE(8,32,8,.9)
        opt=torch.optim.AdamW(model.parameters(),lr=.0005)
        print("self-test",mode,step(model,x,y,t,args,mode,opt),flush=True)
    print("Self-test passed",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--data_root",default=None)
    p.add_argument("--cache_dir",default="output/clip_failure_cache")
    p.add_argument("--rebuild_cache",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--train_batch",type=int,default=256)
    p.add_argument("--concepts",type=int,default=4096)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--lr",type=float,default=5e-4)
    p.add_argument("--tau",type=float,default=.07)
    p.add_argument("--cls_weight",type=float,default=1.)
    p.add_argument("--rho",type=float,default=.9)
    p.add_argument("--delta",type=float,default=0.)
    p.add_argument("--aux_weight",type=float,default=.1)
    p.add_argument("--methods",nargs="+",choices=("A","B","C","D"),default=["B","C","D"])
    p.add_argument("--out",default="output/latent_concept_v5")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.concepts>0 and args.epochs>0 and args.train_batch>0
            and 0<args.rho<=1 and args.tau>0 and args.lr>0
            and args.delta>=0 and args.aux_weight>=0):
        p.error("Invalid parameters")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        seed_all(args.seed)
        cfg=config(dataset,args)
        data=features(DatasetManager(cfg),cfg,args)
        def get(key,dtype):
            return torch.as_tensor(data[key],dtype=dtype,device=args.device)
        x,y,test,ty,t=(get("train",torch.float32),get("train_y",torch.long),
                     get("test",torch.float32),get("test_y",torch.long),
                     get("text",torch.float32))
        x,test,t=(F.normalize(v,dim=-1) for v in (x,test,t))
        if set(y.cpu().tolist())!=set(range(len(t))) or int(ty.min())<0 or int(ty.max())>=len(t):
            raise ValueError("Class label mismatch")
        out=Path(args.out)/dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        (out/"config.json").write_text(json.dumps(dict(vars(args),dataset=dataset),indent=2))
        rows=[]
        for mode in args.methods:
            name="V5-"+mode
            model,seconds=train(x,y,t,args,out,name)
            row=evaluate(model,test,ty,t,out,name,args)
            row.update(score_diagnostics(out,name))
            vc,tc=capacity(model,x,t,args.train_batch)
            row.update(train_visual_active=vc,train_text_active=tc,train_seconds=seconds)
            rows.append(row)
            write_csv(out/"summary.csv",rows)
            (out/"summary.json").write_text(json.dumps(rows,indent=2))
            print(row,flush=True)
            del model
        print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
