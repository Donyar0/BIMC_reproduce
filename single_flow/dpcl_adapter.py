"""DPCL-inspired feature-space adaptation, not original pixel-space DPCL.
Reference: Mao et al., CVPR Findings 2026, https://github.com/zl2811/DPCL.
"""
import torch
from torch import nn
from torch.nn import functional as F
from itertools import combinations


class FeatureAdapter(nn.Module):
    def __init__(self,dim,hidden=256,strength=.2):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,hidden),nn.GELU(),nn.Linear(hidden,dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.strength=strength

    def forward(self,x):
        delta=self.net(x)
        delta=delta/delta.norm(dim=-1,keepdim=True).clamp_min(1.)
        return F.normalize(x+self.strength*delta,dim=-1)


def match_virtual(proto,virtual):
    from scipy.optimize import linear_sum_assignment
    sim=F.normalize(proto.detach(),dim=-1)@virtual.T
    # Maximize summed row-normalized similarity as in DPCL assignment.
    row,col=linear_sum_assignment(-sim.softmax(dim=-1).cpu().numpy())
    result=torch.empty(len(proto),dtype=torch.long,device=proto.device)
    result[torch.as_tensor(row,device=proto.device)]=torch.as_tensor(col,device=proto.device)
    return result


def train_adapter(groups,text,*,mode,epochs,iterations,hidden,strength,lr,seed,device,
                  way=30,shot=5,queries=5,mix=3,pseudo_count=10,virtual_count=40,
                  proto_weight=.5,pseudo_weight=.1,anchor_weight=1.,temperature=.05):
    if mode not in ('global','proto','fixed','dynamic'):
        raise ValueError(mode)
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+312)
    dim=text.shape[-1]
    n=len(groups)
    way=min(n,way)
    if not 2<=way or any(len(g)<shot+queries for g in groups):
        raise ValueError('Insufficient base episode samples')
    if mode in ('fixed','dynamic') and (mix>way or pseudo_count>virtual_count or virtual_count>dim or pseudo_count>__import__('math').comb(way,mix)):
        raise ValueError('Invalid pseudo class configuration')
    model=FeatureAdapter(dim,hidden,strength).to(device)
    head=nn.Parameter(text.to(device).clone())
    # Fixed orthogonal slots, independent of global classifier parameters.
    virtual=F.normalize(torch.linalg.qr(torch.randn(dim,min(dim,virtual_count),generator=rng)).Q.T,dim=-1).to(device)
    optimizer=torch.optim.AdamW(list(model.parameters())+[head],lr=lr)
    history=[]
    for epoch in range(epochs):
        sums=[0.]*5
        model.train()
        for _ in range(iterations):
            ids=torch.randperm(n,generator=rng)[:way]
            x=torch.stack([groups[c][torch.randperm(len(groups[c]),generator=rng)[:shot+queries]]
                           for c in ids.tolist()]).to(device)
            z=model(x)
            flat=z.flatten(0,1)
            logits=flat@F.normalize(head,dim=-1).T/temperature
            global_ce=F.cross_entropy(logits,ids.to(device).repeat_interleave(shot+queries))
            anchor=(z-x).square().sum(-1).mean()
            proto_ce=global_ce.new_zeros(())
            pseudo_ce=global_ce.new_zeros(())
            if mode!='global':
                proto=F.normalize(z[:,:shot].mean(1),dim=-1)
                q=z[:,shot:].flatten(0,1)
                proto_ce=F.cross_entropy(q@proto.T/temperature,
                    torch.arange(way,device=device).repeat_interleave(queries))
            if mode in ('fixed','dynamic'):
                # Unique class combinations, sampled without enumerating C(way,mix).
                chosen=set()
                combos=[]
                while len(combos)<pseudo_count:
                    key=tuple(sorted(torch.randperm(way,generator=rng)[:mix].tolist()))
                    if key not in chosen:
                        chosen.add(key)
                        combos.append(key)
                px=F.normalize(x[torch.tensor(combos,device=device)].mean(1),dim=-1)
                pz=model(px)
                slots=(match_virtual(pz[:,:shot].mean(1),virtual) if mode=='dynamic'
                       else torch.arange(pseudo_count,device=device))
                # Include real and virtual competitors for pseudo samples.
                pw=torch.cat([F.normalize(head,dim=-1),virtual],dim=0)
                pseudo_ce=F.cross_entropy(pz.flatten(0,1)@pw.T/temperature,
                    (n+slots).repeat_interleave(shot+queries))
            loss=global_ce+proto_weight*proto_ce+pseudo_weight*pseudo_ce+anchor_weight*anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            for i,v in enumerate((loss,global_ce,proto_ce,pseudo_ce,anchor)):
                sums[i]+=float(v.detach())
        row=dict(epoch=epoch+1,loss=sums[0]/iterations,global_ce=sums[1]/iterations,
            proto_ce=sums[2]/iterations,pseudo_ce=sums[3]/iterations,anchor=sums[4]/iterations)
        history.append(row)
        print(f'Adapter {mode} epoch={epoch+1} loss={row["loss"]:.5f}',flush=True)
    return model.eval().requires_grad_(False),virtual,history


@torch.no_grad()
def transform(model,x,device,chunk=2048):
    if model is None:
        return x
    return torch.cat([model(q.to(device)).cpu() for q in x.split(chunk)])
