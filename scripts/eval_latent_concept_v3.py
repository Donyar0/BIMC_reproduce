"""V3 simplex ablation on the full-data V2-2 classifier.
V3-B: L1-normalized codes, Euclidean reconstruction.
V3-C: L1-normalized codes, directional reconstruction.
V3-D: unnormalized codes, directional reconstruction (equivalence check).
V3-A is archived V2-2. No test-based selection.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from eval_latent_concept_v2 import AdaptiveSAE, capacity
from eval_latent_concept_classification import seed_all, evaluate
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


class SimplexSAE(AdaptiveSAE):
    def __init__(self, dim, concepts, rho, simplex=True):
        super().__init__(dim, concepts, min(20, concepts), rho)
        self.simplex = simplex

    def forward(self, x):
        a, z = super().forward(x)
        if self.simplex:
            mass = a.sum(-1, keepdim=True).clamp_min(1e-12)
            a = a / mass
            z = a @ F.normalize(self.dictionary, dim=1)
        return a, z


def objective(model, x, y, t, args, directional):
    a, xv = model(x)
    b, tv = model(t)
    xn, tn = F.normalize(xv, dim=-1), F.normalize(tv, dim=-1)
    vr, tr = (xn, tn) if directional else (xv, tv)
    rec = ((vr-x).square().sum(-1).mean() +
           (tr-t).square().sum(-1).mean()) / 2
    ce = F.cross_entropy((xn @ tn.T) / args.tau, y)
    return rec + args.cls_weight * ce, rec, ce


def train(x, y, t, args, out, name, directional):
    seed_all(args.seed)
    model = SimplexSAE(x.shape[1], args.concepts, args.rho).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = np.zeros(3)
        for idx in torch.randperm(len(x), device=x.device).split(args.train_batch):
            loss, rec, ce = objective(model, x[idx], y[idx], t, args, directional)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss: "+name)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += np.array([loss.item(), rec.item(), ce.item()]) * len(idx)
        sched.step()
        row = dict(zip(("loss","rec","ce"), (total/len(x)).tolist()))
        row["epoch"] = epoch+1
        history.append(row)
        print(name, row, flush=True)
    write_csv(out/(name+"_train.csv"), history)
    torch.save(dict(model=model.state_dict(), directional=directional,
                    args=vars(args)), out/(name+".pt"))
    return model.eval()


def equivalence(model, x, y, t, args):
    # Compare same parameters with and without L1 normalization.
    # Compare loss, gradients and normalized matching terms, not just predictions.
    raw = SimplexSAE(x.shape[1], args.concepts, args.rho, False).to(x.device)
    raw.load_state_dict(model.state_dict())
    params = tuple(model.parameters())
    raw_params = tuple(raw.parameters())
    loss1, _, _ = objective(model,x,y,t,args,True)
    loss2, _, _ = objective(raw,x,y,t,args,True)
    g1 = torch.autograd.grad(loss1, params)
    g2 = torch.autograd.grad(loss2, raw_params)
    result = dict(loss_abs_diff=abs(float(loss1.detach()-loss2.detach())),
                  grad_max_abs_diff=max(float((a-b).abs().max()) for a,b in zip(g1,g2)))
    with torch.no_grad():
        def scores(m):
            a,z=m(x); b,w=m(t)
            full=F.normalize(z,dim=-1)@F.normalize(w,dim=-1).T
            same=(a/z.norm(dim=-1,keepdim=True).clamp_min(1e-12)) @ (
                  b/w.norm(dim=-1,keepdim=True).clamp_min(1e-12)).T
            return full,same,full-same
        for key,v,w in zip(("full","same","cross"),scores(model),scores(raw)):
            result[key+"_max_abs_diff"]=float((v-w).abs().max())
    return result


@torch.no_grad()
def extra_metrics(model, x, t, batch):
    def stats(z):
        mass, norms, errors, zero = [],[],[],0
        for xx in z.split(batch):
            a,r=model(xx)
            mass.append((a.sum(-1)-1).abs().cpu())
            norms.append(r.norm(dim=-1).cpu())
            errors.append((F.normalize(r,dim=-1)-xx).square().sum(-1).cpu())
            zero+=int(r.norm(dim=-1).le(1e-12).sum())
        return dict(simplex_max_error=float(torch.cat(mass).max()),
                    mean_rec_norm=float(torch.cat(norms).mean()),
                    directional_rec=float(torch.cat(errors).mean()),zero_rec=zero)
    return {prefix+"_"+k:v for prefix,z in (("visual",x),("text",t))
            for k,v in stats(z).items()}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    a.add_argument("--device",default="cuda:0")
    a.add_argument("--seed",type=int,default=1)
    a.add_argument("--backbone",default="ViT-B/16")
    a.add_argument("--data_root",default=None)
    a.add_argument("--cache_dir",default="output/clip_failure_cache")
    a.add_argument("--rebuild_cache",action="store_true")
    a.add_argument("--workers",type=int,default=4)
    a.add_argument("--batch",type=int,default=64)
    a.add_argument("--train_batch",type=int,default=256)
    a.add_argument("--concepts",type=int,default=4096)
    a.add_argument("--epochs",type=int,default=30)
    a.add_argument("--lr",type=float,default=5e-4)
    a.add_argument("--tau",type=float,default=.07)
    a.add_argument("--cls_weight",type=float,default=1.)
    a.add_argument("--rho",type=float,default=.9)
    a.add_argument("--out",default="output/latent_concept_v3")
    args=a.parse_args()
    if not (args.concepts>0 and args.epochs>0 and args.train_batch>0
            and 0<args.rho<=1 and args.tau>0 and args.lr>0):
        a.error("Invalid parameters")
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
        for name,directional in (("V3-B",False),("V3-C",True)):
            model=train(x,y,t,args,out,name,directional)
            row=evaluate(model,test,ty,t,out,name,args)
            row.update(extra_metrics(model,test,t,args.train_batch))
            vc,tc=capacity(model,x,t,args.train_batch)
            row.update(train_visual_active=vc,train_text_active=tc)
            rows.append(row)
            write_csv(out/"summary.csv",rows)
            (out/"summary.json").write_text(json.dumps(rows,indent=2))
            print(row,flush=True)
            if directional:
                eq=equivalence(model,x[:args.train_batch],y[:args.train_batch],t,args)
                (out/"V3-CD_equivalence.json").write_text(json.dumps(eq,indent=2))
                print("V3-C/D equivalence:",eq,flush=True)
            del model
        print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
