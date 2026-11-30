"""Recurrent prototype flow: conditional straight-path FM and matched controls.

All episode samples come from base training classes. Support, rich-reference,
and query indices are disjoint. Rich-reference samples are never used as
conditioning inputs or at incremental inference.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from single_flow.loop_classifier import UpdateBlock, initial_weights, unit


MODES = ('F2', 'F3', 'F4', 'F5')


def make_flow_episode(groups, texts, rng, shot=5, old_support=128,
                      queries=8, min_classes=20, device='cpu'):
    n = len(groups)
    if n < 3:
        raise ValueError('Need at least three base classes')
    k = int(torch.randint(min(max(3,min_classes),n), n+1, (1,), generator=rng))
    ids = torch.randperm(n, generator=rng)[:k]
    fraction = float(torch.rand((), generator=rng))
    novel = 0 if fraction < .15 else max(1,min(k-1,round(k*(.1+.55*fraction))))
    current = min(novel,max(1,round(.12*k))) if novel else 0
    base = torch.arange(k) < k-novel
    new = torch.arange(k) >= k-current
    visual, rich, counts, disp, qs, ys = [], [], [], [], [], []
    for i,c in enumerate(ids.tolist()):
        x = groups[c]
        if len(x) < shot+queries+2:
            raise ValueError('Insufficient samples for disjoint support/reference/query')
        # Preserve at least two independent reference samples for pseudo-base.
        # For pseudo-novel classes use every remaining reference sample.
        ns = min(old_support, max(shot,(len(x)-queries)//2)) if base[i] else shot
        p = torch.randperm(len(x), generator=rng)
        s = x[p[:ns]]
        q = x[p[ns:ns+queries]]
        ref = x[p[ns+queries:]]
        visual.append(unit(s.mean(0)))
        # Rich target uses the support plus independent extra training evidence.
        rich.append(unit(torch.cat((s,ref)).mean(0)))
        counts.append(ns)
        disp.append((s-s.mean(0)).square().sum(-1).mean())
        qs.append(q)
        ys.extend([i]*len(q))
    return tuple(x.to(device) for x in (torch.stack(visual), texts[ids],
        torch.tensor(counts), base, new, torch.stack(disp),
        torch.cat(qs), torch.tensor(ys), torch.stack(rich)))


class RecurrentFlow(nn.Module):
    def __init__(self, dim, hidden=256, heads=4, depth=4, mode='F4'):
        super().__init__()
        if mode not in MODES or depth < 1 or hidden % heads:
            raise ValueError('Invalid flow architecture')
        self.mode, self.depth = mode, depth
        self.input = nn.Linear(3*dim+7, hidden)
        self.block = UpdateBlock(hidden,heads,mode in ('F4','F5'))
        self.output = nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,dim))
        nn.init.normal_(self.output[-1].weight,std=.001)
        nn.init.zeros_(self.output[-1].bias)

    def velocity(self, x, time, visual, text, counts, is_base, is_current, dispersion):
        # Shared scalar time across classes within an episode.
        time = torch.as_tensor(time,device=x.device,dtype=x.dtype).reshape(1).expand(len(x))
        meta = torch.stack((torch.log1p(counts.float())/math.log(501),
            is_base.float(),is_current.float(),dispersion.float(),time,
            torch.sin(math.pi*time),torch.cos(math.pi*time)),dim=-1)
        h = self.input(torch.cat((x,visual,text,meta),dim=-1))
        return self.output(self.block(h.unsqueeze(0)).squeeze(0))

    def forward(self, visual, text, counts, is_base, is_current, dispersion,
                *, initial=None, steps=None):
        p = initial_weights(visual,text,counts) if initial is None else initial
        cond = (visual,text,counts,is_base,is_current,dispersion)
        if self.mode == 'F2':
            return [unit(p+self.velocity(p,0.,*cond))]
        steps = self.depth if steps is None else steps
        if steps < 1:
            raise ValueError('Positive steps required')
        history = []
        for i in range(steps):
            # Euclidean straight-path FM: do not normalize intermediate states
            # inside the solver. Only normalize classifier readouts.
            p = p+self.velocity(p,i/steps,*cond)/steps
            history.append(unit(p))
        return history


def train_flow(groups,text,*,mode,epochs,iterations,hidden=256,heads=4,
               shot=5,queries=8,old_support=128,lr=2e-4,seed=1,
               device='cuda',depth=4,temperature=.05,ce_weight=.1,min_classes=20):
    torch.manual_seed(seed)
    model = RecurrentFlow(text.shape[-1],hidden,heads,depth,mode).to(device)
    rng = torch.Generator().manual_seed(seed+123)
    time_rng = torch.Generator().manual_seed(seed+456)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    history = []
    for epoch in range(epochs):
        model.train()
        total = [0.]*7
        for _ in range(iterations):
            v,t,n,b,c,d,q,y,rich = make_flow_episode(
                groups,text,rng,shot,old_support,queries,min_classes,device)
            cond = (v,t,n,b,c,d)
            p0 = initial_weights(v,t,n)
            # Pseudo-base anchors already have abundant data. Learn identity
            # for these, and denoise historical/current pseudo-novel classes.
            p1 = torch.where(b[:,None],p0,initial_weights(rich,t,n))
            delta = p1-p0
            if mode == 'F2':
                pred = p0+model.velocity(p0,0.,*cond)
                primary = (pred-p1).square().sum(-1).mean()
            else:
                time = float(torch.rand((),generator=time_rng))
                pt = p0+time*delta
                primary = (model.velocity(pt,time,*cond)-delta).square().sum(-1).mean()
            ce = primary.new_zeros(())
            if mode == 'F5':
                path = model(*cond,initial=p0)
                ce = torch.stack([F.cross_entropy(q@w.T/temperature,y) for w in path]).mean()
                loss = primary+ce_weight*ce
            else:
                loss = primary
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite flow loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            with torch.no_grad():
                w = model(*cond,initial=p0)[-1]
                acc = (q@w.T).argmax(-1).eq(y).float().mean()*100
                drift = (w-p0).norm(dim=-1).mean()
                before = (p0-p1).square().sum(-1).mean()
                after = (w-p1).square().sum(-1).mean()
            for i,x in enumerate((loss,primary,ce,acc,drift,before,after)):
                total[i] += float(x.detach())
        row = dict(epoch=epoch+1,**{k:v/iterations for k,v in zip(
            ('loss','regression_or_fm','real_ce','episode_acc','drift',
             'target_error_before','target_error_after'),total)})
        history.append(row)
        print(f'{mode} epoch={epoch+1} loss={row["loss"]:.5f} acc={row["episode_acc"]:.2f} target={row["target_error_after"]:.5f}',flush=True)
    return model.eval().requires_grad_(False),history
