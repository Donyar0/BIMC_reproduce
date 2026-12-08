"""V7 frozen V2-2: class-conditioned text response calibration.
No additional training. Fixed angular budget; no test-based selection.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_latent_concept_v6 import load_base, normalized
from eval_latent_concept_classification import seed_all
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


@torch.no_grad()
def statistics(model,x,y,t,args):
    d=F.normalize(model.dictionary,dim=1)
    b,tt=normalized(model(t)[0],d)
    q=torch.zeros_like(b)
    vf=torch.zeros_like(tt)
    zs=tt.new_zeros(len(t))
    zf=zs.clone()
    counts=torch.bincount(y,minlength=len(t)).to(x.dtype)
    for xx,yy in zip(x.split(args.train_batch),y.split(args.train_batch)):
        a,v=normalized(model(xx)[0],d)
        full=v@tt.T
        same=a@b.T
        r=(F.one_hot(yy,len(t)).to(x.dtype)-(full/args.tau).softmax(1))/(len(t)*counts[yy,None])
        q+=r.T@a
        vf+=r.T@v
        zs+=(r*same).sum(0)
        zf+=(r*full).sum(0)
    td=tt@d.T
    gs=q-zs[:,None]*td
    gf=vf@d.T-zf[:,None]*td
    gb=gf-gs
    gv=vf-zf[:,None]*tt
    return d,b,tt,gs,gb,gf,gv


def unit_direction(g):
    return g/g.norm(dim=1,keepdim=True).clamp_min(1e-12)


def gated(g,gf):
    return g*((g*gf)>0)


def calibrate(b,d,g,angle,relative=None):
    # Additive coefficient direction; nonnegative coefficients, unchanged support.
    # Use a ray with a conservative relative step limit. Along the ray the
    # angle from the original feature is monotone until the positive dot vanishes.
    tt=F.normalize(b@d,dim=1)
    delta=b*g if relative is None else b*relative
    delta=unit_direction(delta)
    dz=delta@d
    parallel=(dz*tt).sum(1,keepdim=True)
    tangent=(dz-parallel*tt).norm(dim=1,keepdim=True)
    target=torch.tan(torch.as_tensor(angle,device=b.device,dtype=b.dtype))
    denom=tangent-target*parallel
    limit=torch.where(delta<0,b/(-delta).clamp_min(1e-20),torch.full_like(b,float("inf"))).amin(1,keepdim=True)*.999
    # Also cap coefficient change norm at half original norm.
    limit=torch.minimum(limit,.5*b.norm(dim=1,keepdim=True))
    step=torch.where(denom>1e-12,target/denom.clamp_min(1e-12),limit)
    step=torch.minimum(step,limit)
    step=torch.where(tangent>1e-10,step,torch.zeros_like(step))
    new=(b+step*delta).clamp_min(0)
    return new


def angles(t0,t1):
    # atan2 avoids acos cancellation near zero.
    dot=(t0*t1).sum(1)
    return torch.atan2((t1-dot[:,None]*t0).norm(dim=1),dot)


@torch.no_grad()
def evaluate_all(model,x,y,t,d,b,tt,variants,out,args):
    rows=[]
    buffers={name:[[],[],[]] for name in variants}
    text={}
    for name,(bc,tc) in variants.items():
        if bc is not None:
            bc,tc=normalized(bc,d)
        text[name]=(bc,tc)
    for xx,yy in zip(x.split(args.train_batch),y.split(args.train_batch)):
        a,v=normalized(model(xx)[0],d)
        for name,(bc,tc) in text.items():
            f=v@tc.T
            s=a@bc.T if bc is not None else None
            buffers[name][0].append(f.cpu())
            if s is not None:
                buffers[name][1].append(s.cpu())
                buffers[name][2].append((f-s).cpu())
    labels=y.cpu()
    baseline=torch.cat(buffers["V7-A"][0])
    correct=baseline.argmax(1).eq(labels)
    idx=torch.arange(len(labels))
    def margin(f):
        rival=f.masked_fill(F.one_hot(labels,len(t)).bool(),-torch.inf).argmax(1)
        return f[idx,labels]-f[idx,rival],rival
    m0,_=margin(baseline)
    for name,(bc,tc) in text.items():
        f=torch.cat(buffers[name][0])
        m,rival=margin(f)
        ok=f.argmax(1).eq(labels)
        ang=angles(tt,tc)*180/torch.pi
        row=dict(method=name,accuracy=float(ok.float().mean()*100),
                 full_margin=float(m.mean()),rescued=int((~correct&ok).sum()),
                 damaged=int((correct&~ok).sum()),
                 margin_change_correct=float((m-m0)[correct].mean()) if correct.any() else 0.,
                 margin_change_wrong=float((m-m0)[~correct].mean()) if (~correct).any() else 0.,
                 angle_mean_deg=float(ang.mean()),angle_max_deg=float(ang.max()),
                 same_accuracy=None,cross_accuracy=None,same_margin=None,cross_margin=None)
        scores=dict(full=f.numpy(),labels=labels.numpy())
        if bc is not None:
            s=torch.cat(buffers[name][1]); br=torch.cat(buffers[name][2])
            row.update(same_accuracy=float(s.argmax(1).eq(labels).float().mean()*100),
                       cross_accuracy=float(br.argmax(1).eq(labels).float().mean()*100),
                       same_margin=float((s[idx,labels]-s[idx,rival]).mean()),
                       cross_margin=float((br[idx,labels]-br[idx,rival]).mean()))
            scores.update(same=s.numpy(),cross=br.numpy())
        np.savez_compressed(out/(name+"_scores.npz"),**scores)
        rows.append(row)
        print(row,flush=True)
    write_csv(out/"summary.csv",rows)
    (out/"summary.json").write_text(json.dumps(rows,indent=2))
    torch.save({name:dict(b=None if bc is None else bc.cpu(),text=tc.cpu()) for name,(bc,tc) in text.items()},out/"calibrations.pt")


def self_test():
    from eval_latent_concept_v2 import AdaptiveSAE
    from types import SimpleNamespace
    seed_all(1)
    model=AdaptiveSAE(8,32,8,.9).double()
    x=F.normalize(torch.randn(16,8,dtype=torch.double),dim=1)
    t=F.normalize(torch.randn(4,8,dtype=torch.double),dim=1)
    y=torch.arange(16)%4
    args=SimpleNamespace(train_batch=5,tau=.07)
    d,b,tt,gs,gb,gf,gv=statistics(model,x,y,t,args)
    a,v=normalized(model(x)[0].detach(),d)
    with torch.no_grad():
        r=(F.one_hot(y,4)-(v@tt.T/.07).softmax(1))/16
    z=b.detach().clone().requires_grad_()
    bn,tn=normalized(z,d)
    fs=(r*(a@bn.T)).sum()
    ff=(r*(v@tn.T)).sum()
    s=torch.autograd.grad(fs,z,retain_graph=True)[0]
    f=torch.autograd.grad(ff,z)[0]
    assert torch.allclose(s,gs,atol=1e-9,rtol=1e-7)
    assert torch.allclose(f,gf,atol=1e-9,rtol=1e-7)
    new=calibrate(b,d,gf,.05)
    assert (new>=0).all() and (new[b==0]==0).all()
    assert (angles(tt,normalized(new,d)[1])<=.050001).all()
    print("V7 analytic sensitivity and angle self-test passed",flush=True)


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
    p.add_argument("--rho",type=float,default=.9)
    p.add_argument("--tau",type=float,default=.07)
    p.add_argument("--angle_deg",type=float,default=3.)
    p.add_argument("--baseline_root",default="output/latent_concept_v2")
    p.add_argument("--out",default="output/latent_concept_v7")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0<=args.angle_deg<45 or args.tau<=0:
        p.error("Invalid parameters")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        seed_all(args.seed)
        cfg=config(dataset,args)
        data=features(DatasetManager(cfg),cfg,args)
        def get(k,dtype):
            return torch.as_tensor(data[k],dtype=dtype,device=args.device)
        x,y,test,ty,t=(get("train",torch.float32),get("train_y",torch.long),
                      get("test",torch.float32),get("test_y",torch.long),
                      get("text",torch.float32))
        x,test,t=(F.normalize(v,dim=-1) for v in (x,test,t))
        if set(y.cpu().tolist())!=set(range(len(t))) or int(ty.min())<0 or int(ty.max())>=len(t):
            raise ValueError("Class label mismatch")
        model,path=load_base(args,dataset,x.shape[1])
        out=Path(args.out)/dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        (out/"config.json").write_text(json.dumps(dict(vars(args),dataset=dataset,baseline=str(path)),indent=2))
        d,b,tt,gs,gb,gf,gv=statistics(model,x,y,t,args)
        angle=args.angle_deg*np.pi/180
        # B has exactly one shared multiplicative weight vector, not classwise steps.
        global_g=(b*gf).sum(0)
        rel=global_g/global_g.abs().max().clamp_min(1e-12)
        # Common scalar chosen to satisfy all class angle budgets and positivity.
        dz=(b*rel)@d
        par=(dz*tt).sum(1)
        tan=(dz-par[:,None]*tt).norm(dim=1)
        target=np.tan(angle)
        den=tan-target*par
        limits=torch.where(den>1e-12,target/den.clamp_min(1e-12),torch.full_like(den,float("inf")))
        step=min(.5,float(limits.min()))
        bg=b*(1+step*rel)
        # C,D,E,F use the same coefficient rule. F balances separate
        # direction norms before combining; then uses the same angle cap.
        sd=gated(gs,gf); bd=gated(gb,gf)
        joint=unit_direction(b*sd)+unit_direction(b*bd)
        variants={"V7-A":(b,tt),"V7-B":(bg,None),
                  "V7-C":(calibrate(b,d,gf,angle),None),
                  "V7-D":(calibrate(b,d,sd,angle),None),
                  "V7-E":(calibrate(b,d,bd,angle),None),
                  "V7-F":(calibrate(b,d,gf,angle,relative=torch.where(b>0,joint/b.clamp_min(1e-20),torch.zeros_like(b))),None)}
        # G is a plain feature-space control, outside concept decomposition.
        # Match each class's actual C angle, not just the maximum budget.
        ca=angles(tt,normalized(variants["V7-C"][0],d)[1])
        direction=unit_direction(gv)
        tg=F.normalize(tt*ca.cos()[:,None]+direction*ca.sin()[:,None],dim=1)
        variants["V7-G"]=(None,tg)
        evaluate_all(model,test,ty,t,d,b,tt,variants,out,args)
        torch.save(dict(gs=gs.cpu(),gb=gb.cpu(),gf=gf.cpu(),gv=gv.cpu()),out/"statistics.pt")
        print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
