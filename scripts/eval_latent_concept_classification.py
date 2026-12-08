"""Full-data closed-set CLIP concept classification, independent of FSCIL.
Run from repository root. No test-based model selection.
E1/E2 use per-sample TopK (not exact BatchTopK reproduction).
E3 uses a soft threshold with matched mean activation mass regularization.
"""
import argparse
import json
import random
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


class SAE(nn.Module):
    def __init__(self, dim, concepts, k, soft=False, gamma=.08):
        super().__init__()
        self.encoder = nn.Linear(dim, concepts)
        self.dictionary = nn.Parameter(F.normalize(torch.randn(concepts, dim), dim=1))
        self.k, self.soft, self.gamma = k, soft, gamma

    def forward(self, x):
        h = self.encoder(x).relu()
        values, indices = h.topk(self.k, dim=-1)
        hard = torch.zeros_like(h).scatter(-1, indices, values)
        if self.soft:
            # Relative threshold scale, detached to avoid gradients through order statistic.
            theta = values[:, -1:].detach()
            scale = (self.gamma * values[:, :1].detach()).clamp_min(1e-6)
            gate = torch.sigmoid((h - theta) / scale)
            a = h * gate
            # Match hard TopK L1 mass per input, not exact L0 sparsity.
            a = a * (hard.sum(-1, keepdim=True).detach() /
                     a.sum(-1, keepdim=True).clamp_min(1e-12))
        else:
            a = hard
        d = F.normalize(self.dictionary, dim=1)
        return a, a @ d


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_sae(x, y, t, args, supervised, soft, out, name):
    seed_all(args.seed)
    model = SAE(x.shape[1], args.concepts, args.k, soft, args.gamma).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    history = []
    for epoch in range(args.epochs):
        model.train()
        sums = np.zeros(3)
        count = 0
        for idx in torch.randperm(len(x), device=x.device).split(args.train_batch):
            _, xv = model(x[idx])
            _, tv = model(t)
            rec = ((xv-x[idx]).square().sum(-1).mean() +
                   (tv-t).square().sum(-1).mean()) / 2
            logits = F.normalize(xv, dim=-1) @ F.normalize(tv, dim=-1).T
            ce = F.cross_entropy(logits / args.tau, y[idx])
            loss = rec + args.cls_weight * ce if supervised else rec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            sums += np.array([loss.item(), rec.item(), ce.item()]) * len(idx)
            count += len(idx)
        schedule.step()
        row = dict(epoch=epoch+1, loss=sums[0]/count, rec=sums[1]/count, ce=sums[2]/count)
        history.append(row)
        print(name, row, flush=True)
    torch.save(dict(model=model.state_dict(), args=vars(args), supervised=supervised,
                    soft=soft), out / (name + ".pt"))
    write_csv(out / (name + "_train.csv"), history)
    return model.eval()


@torch.no_grad()
def evaluate(model, x, y, t, out, name, args):
    model.eval()
    bt, tr = model(t)
    bn = bt / tr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    tn = F.normalize(tr, dim=-1)
    sums = dict(rec=0., active=0., shared=0., union=0., same_margin=0.,
                cross_margin=0., full_margin=0., zero_visual=0.)
    used = bt.gt(0).any(0)
    scores, same_scores, cross_scores, labels = [], [], [], []
    for xx, yy in zip(x.split(args.train_batch), y.split(args.train_batch)):
        a, xr = model(xx)
        an = a / xr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        full = F.normalize(xr, dim=-1) @ tn.T
        same = an @ bn.T
        cross = full - same  # exact off-diagonal Gram contribution, no dense K x K matrix
        rival = full.masked_fill(F.one_hot(yy, t.shape[0]).bool(), -torch.inf).argmax(1)
        rows = torch.arange(len(xx), device=x.device)
        mask = a.gt(0)
        target = bt[yy].gt(0)
        used |= mask.any(0)
        sums["rec"] += (xr-xx).square().sum().item()
        sums["active"] += mask.sum().item()
        sums["shared"] += (mask & target).sum().item()
        sums["union"] += (mask | target).sum().item()
        sums["zero_visual"] += xr.norm(dim=-1).le(1e-12).sum().item()
        for key, s in [("same_margin",same),("cross_margin",cross),("full_margin",full)]:
            sums[key] += (s[rows,yy]-s[rows,rival]).sum().item()
        scores.append(full.cpu())
        same_scores.append(same.cpu())
        cross_scores.append(cross.cpu())
        labels.append(yy.cpu())
    full, same, cross, yy = map(torch.cat, (scores,same_scores,cross_scores,labels))
    n = len(yy)
    acc = lambda s: float(s.argmax(1).eq(yy).float().mean()*100)
    row = dict(method=name, accuracy=acc(full), same_accuracy=acc(same),
               cross_accuracy=acc(cross), visual_rec=sums["rec"]/n,
               text_rec=float((tr-t).square().sum(-1).mean()),
               visual_active=sums["active"]/n, text_active=float(bt.gt(0).sum(-1).float().mean()),
               shared_activation_ratio=sums["shared"]/max(sums["union"],1),
               concept_utilization=float(used.float().mean()),
               zero_visual=int(sums["zero_visual"]),
               zero_text=int(tr.norm(dim=-1).le(1e-12).sum()),
               **{k:sums[k]/n for k in ("same_margin","cross_margin","full_margin")})
    np.savez_compressed(out / (name + "_scores.npz"), full=full.numpy(),
                        same=same.numpy(), cross=cross.numpy(), labels=yy.numpy())
    return row


def linear_probe(x,y,test,ty,args,out):
    seed_all(args.seed)
    probe = nn.Linear(x.shape[1], int(y.max())+1).to(x.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-5)
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(x),device=x.device).split(args.train_batch):
            loss = F.cross_entropy(probe(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(probe.state_dict(),out/"E4.pt")
    with torch.no_grad():
        return float(probe(test).argmax(1).eq(ty).float().mean()*100)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default="cifar100")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backbone", default="ViT-B/16")
    p.add_argument("--data_root", default=None)
    p.add_argument("--cache_dir", default="output/clip_failure_cache")
    p.add_argument("--rebuild_cache", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--train_batch", type=int, default=256)
    p.add_argument("--concepts", type=int, default=4096)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--tau", type=float, default=.07)
    p.add_argument("--cls_weight", type=float, default=1.)
    p.add_argument("--gamma", type=float, default=.08)
    p.add_argument("--out", default="output/latent_concept_classification")
    args=p.parse_args()
    if not (0 < args.k <= args.concepts and args.epochs > 0 and args.gamma > 0
            and args.tau > 0 and args.train_batch > 0):
        p.error("Invalid k/concepts/epochs/gamma/tau/train_batch")
    seed_all(args.seed)
    cfg=config(args.dataset,args)
    dm=DatasetManager(cfg)
    data=features(dm,cfg,args)
    def get(key,dtype):
        return torch.as_tensor(data[key],dtype=dtype,device=args.device)
    x,y,test,ty,t=(get("train",torch.float32),get("train_y",torch.long),
                  get("test",torch.float32),get("test_y",torch.long),get("text",torch.float32))
    x,test,t=(F.normalize(z,dim=-1) for z in (x,test,t))
    assert set(y.cpu().tolist()) == set(range(len(t))), "Missing/misaligned training classes"
    assert int(ty.min())>=0 and int(ty.max())<len(t)
    out=Path(args.out)/args.dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    (out/"config.json").write_text(json.dumps(vars(args),indent=2))
    print("Output:",out,"shapes:",x.shape,test.shape,t.shape,flush=True)
    rows=[dict(method="E0",accuracy=float((test@t.T).argmax(1).eq(ty).float().mean()*100))]
    for name,supervised,soft in [("E1",False,False),("E2",True,False),("E3",True,True)]:
        model=train_sae(x,y,t,args,supervised,soft,out,name)
        row=evaluate(model,test,ty,t,out,name,args)
        rows.append(row)
        print(row,flush=True)
        write_csv(out/"summary.csv",rows)
    rows.append(dict(method="E4",accuracy=linear_probe(x,y,test,ty,args,out)))
    e3=next(r for r in rows if r["method"]=="E3")
    rows.extend([dict(method="E5",accuracy=e3["same_accuracy"]),
                 dict(method="E6",accuracy=e3["cross_accuracy"])])
    write_csv(out/"summary.csv",rows)
    (out/"summary.json").write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(r["method"],"accuracy:",r["accuracy"],flush=True)
    print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
