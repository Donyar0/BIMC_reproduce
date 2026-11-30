"""Global visual adapter: CE and CLIP feature anchoring."""
import torch
from torch import nn
from torch.nn import functional as F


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


def train_adapter(groups,text,*,epochs,iterations,hidden,strength,lr,seed,device,
                  way=30,shot=5,queries=5,mix=3,pseudo_count=10,virtual_count=40,
                  anchor_weight=1.,temperature=.05):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+312)
    dim=text.shape[-1]
    n=len(groups)
    way=min(n,way)
    if not 2<=way or any(len(g)<shot+queries for g in groups):
        raise ValueError('Insufficient base episode samples')
    model=FeatureAdapter(dim,hidden,strength).to(device)
    head=nn.Parameter(text.to(device).clone())
    # Preserve original seeded episode sampling after removing unused virtual slots.
    torch.randn(dim,min(dim,virtual_count),generator=rng)
    optimizer=torch.optim.AdamW(list(model.parameters())+[head],lr=lr)
    history=[]
    for epoch in range(epochs):
        sums=[0.]*3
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
            loss=global_ce+anchor_weight*anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            for i,v in enumerate((loss,global_ce,anchor)):
                sums[i]+=float(v.detach())
        row=dict(epoch=epoch+1,loss=sums[0]/iterations,global_ce=sums[1]/iterations,
            anchor=sums[2]/iterations)
        history.append(row)
        print(f'Global Adapter epoch={epoch+1} loss={row["loss"]:.5f}',flush=True)
    return model.eval().requires_grad_(False),history


@torch.no_grad()
def transform(model,x,device,chunk=2048):
    if model is None:
        return x
    return torch.cat([model(q.to(device)).cpu() for q in x.split(chunk)])
