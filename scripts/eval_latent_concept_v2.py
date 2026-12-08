"""V2 full-data latent concept classification. No incremental simulation.
V2-1 fixed 20; V2-2 cumulative mass; V2-3 dual-modal preservation;
V2-4 direct matching supervision; V2-cap matched fixed capacity control.
All selection uses training data only. V2-0 is archived E2.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_latent_concept_classification import SAE, seed_all, evaluate
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


class AdaptiveSAE(SAE):
    def __init__(self, dim, concepts, k, rho=None):
        super().__init__(dim, concepts, k)
        self.rho = rho

    def forward(self, x):
        raw = self.encoder(x)
        h = raw.relu()
        # All-negative encoder outputs must not produce an all-zero code.
        # Use a differentiable positive response on the largest raw coordinate.
        values, idx = raw.max(dim=-1, keepdim=True)
        fallback = torch.zeros_like(h).scatter(-1, idx, F.softplus(values))
        h = torch.where(h.amax(dim=-1, keepdim=True) > 0, h, fallback)
        if self.rho is None:
            v, i = h.topk(self.k, dim=-1)
            a = torch.zeros_like(h).scatter(-1, i, v)
        else:
            v, i = h.sort(dim=-1, descending=True)
            previous = v.cumsum(dim=-1) - v
            keep = previous < self.rho * v.sum(dim=-1, keepdim=True)
            a = torch.zeros_like(h).scatter(-1, i, v * keep)
        return a, a @ F.normalize(self.dictionary, dim=1)


def class_centers(x, y, n):
    p = x.new_zeros(n, x.shape[1]).index_add_(0, y, x)
    counts = torch.bincount(y, minlength=n).to(x.dtype)
    if (counts == 0).any():
        raise ValueError("Missing training class")
    p = p / counts[:, None]
    return p - p.mean(0)


def objective(model, x, y, t, q, p, args, preserve, direct):
    a, xv = model(x)
    b, tv = model(t)
    xn, tn = F.normalize(xv, dim=-1), F.normalize(tv, dim=-1)
    rec = ((xv-x).square().sum(-1).mean() +
           (tv-t).square().sum(-1).mean()) / 2
    ce = F.cross_entropy((xn @ tn.T) / args.tau, y)
    # Centered cross-modal score preservation, computed against frozen anchors.
    pr = (((xn-x) @ q.T).square().mean() +
          ((tn-t) @ p.T).square().mean()) / 2
    # Same normalization as full cosine; no separate inference branch.
    an = a / xv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    bn = b / tv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    same = F.cross_entropy((an @ bn.T) / args.tau, y)
    loss = rec + args.cls_weight * ce + preserve * pr + direct * same
    return loss, torch.stack((rec, ce, pr, same)).detach()


def train(x, y, t, args, out, name, k, rho, preserve, direct):
    seed_all(args.seed)
    model = AdaptiveSAE(x.shape[1], args.concepts, k, rho).to(x.device)
    q = t - t.mean(0)
    p = class_centers(x, y, len(t))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    hist = []
    for epoch in range(args.epochs):
        model.train()
        total = np.zeros(5)
        for idx in torch.randperm(len(x), device=x.device).split(args.train_batch):
            loss, metrics = objective(model, x[idx], y[idx], t, q, p, args, preserve, direct)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss: " + name)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += np.r_[loss.item(), metrics.cpu().numpy()] * len(idx)
        sched.step()
        row = dict(zip(("loss","rec","ce","preserve","same_ce"), (total/len(x)).tolist()))
        row["epoch"] = epoch + 1
        hist.append(row)
        print(name, row, flush=True)
    write_csv(out / (name+"_train.csv"), hist)
    torch.save(dict(model=model.state_dict(), k=k, rho=rho, preserve=preserve,
                    direct=direct, args=vars(args)), out / (name+".pt"))
    return model.eval()


@torch.no_grad()
def capacity(model, x, t, batch):
    n = sum(int(model(v)[0].gt(0).sum()) for v in x.split(batch))
    visual = n / len(x)
    text = float(model(t)[0].gt(0).sum(-1).float().mean())
    return visual, text


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--dataset", choices=(*DATASETS,"all"), default="all")
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--backbone", default="ViT-B/16")
    a.add_argument("--data_root", default=None)
    a.add_argument("--cache_dir", default="output/clip_failure_cache")
    a.add_argument("--rebuild_cache", action="store_true")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--train_batch", type=int, default=256)
    a.add_argument("--concepts", type=int, default=4096)
    a.add_argument("--k", type=int, default=20)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--tau", type=float, default=.07)
    a.add_argument("--cls_weight", type=float, default=1.)
    a.add_argument("--rho", type=float, default=.9)
    a.add_argument("--preserve_weight", type=float, default=10.)
    a.add_argument("--direct_weight", type=float, default=.1)
    a.add_argument("--out", default="output/latent_concept_v2")
    a.add_argument("--skip_capacity_control", action="store_true")
    args = a.parse_args()
    if not (0 < args.k <= args.concepts and 0 < args.rho <= 1
            and args.epochs > 0 and args.tau > 0 and args.train_batch > 0):
        a.error("Invalid parameters")
    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        seed_all(args.seed)
        cfg = config(dataset, args)
        data = features(DatasetManager(cfg), cfg, args)
        def get(key, dtype):
            return torch.as_tensor(data[key], dtype=dtype, device=args.device)
        x, y, test, ty, t = (get("train",torch.float32), get("train_y",torch.long),
                            get("test",torch.float32), get("test_y",torch.long),
                            get("text",torch.float32))
        x, test, t = (F.normalize(z, dim=-1) for z in (x,test,t))
        if set(y.cpu().tolist()) != set(range(len(t))):
            raise ValueError("Missing/misaligned training classes")
        if int(ty.min()) < 0 or int(ty.max()) >= len(t):
            raise ValueError("Test label out of range")
        out = Path(args.out)/dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        (out/"config.json").write_text(json.dumps(dict(vars(args),dataset=dataset),indent=2))
        print("Output:",out,"shapes:",x.shape,test.shape,t.shape,flush=True)
        rows = [dict(method="E0",accuracy=float((test@t.T).argmax(1).eq(ty).float().mean()*100))]
        plans = [("V2-1",args.k,None,0.,0.),
                 ("V2-2",args.k,args.rho,0.,0.),
                 ("V2-3",args.k,args.rho,args.preserve_weight,0.),
                 ("V2-4",args.k,args.rho,args.preserve_weight,args.direct_weight)]
        for name,k,rho,pr,di in plans:
            model = train(x,y,t,args,out,name,k,rho,pr,di)
            vc,tc = capacity(model,x,t,args.train_batch)
            row = evaluate(model,test,ty,t,out,name,args)
            row.update(train_visual_active=vc,train_text_active=tc,k=k,rho=rho)
            rows.append(row)
            write_csv(out/"summary.csv",rows)
            print(row,flush=True)
            if name=="V2-2" and not args.skip_capacity_control:
                # Match average TRAIN activation count, balanced across modalities.
                mk = max(1,min(args.concepts,round((vc+tc)/2)))
                plans.append(("V2-cap",mk,None,0.,0.))
            del model
        (out/"summary.json").write_text(json.dumps(rows,indent=2))
        print("Saved:",out,flush=True)


if __name__ == "__main__":
    main()
