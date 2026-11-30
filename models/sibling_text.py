"""SCHK-HTC-inspired sibling-aware text enhancement, independently implemented.
Reference: https://github.com/happywinder/SCHK-HTC
Semantic nearest neighbors are pseudo-siblings, not a true taxonomy.
No BERT, Wikidata or original broken sibling-loss implementation is copied.
"""
import torch
from torch import nn
import torch.nn.functional as F

def unit(x):
    return F.normalize(x.float(),dim=-1)

def neighbors(names,k):
    s=unit(names)@unit(names).T
    s.fill_diagonal_(-float('inf'))
    return s.topk(min(k,len(names)-1),dim=1).indices

class SiblingText(nn.Module):
    def __init__(self,dim,context=True,strength=.2):
        super().__init__()
        self.context=context
        self.strength=strength
        self.net=nn.Sequential(nn.Linear(3*dim if context else dim,256),nn.GELU(),nn.Linear(256,dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,anchor,names,k):
        if self.context and len(anchor)>1:
            idx=neighbors(names,k)
            near=anchor[idx].mean(1)
            x=torch.cat((anchor,near,anchor-near),1)
        elif self.context:
            x=torch.cat((anchor,anchor,torch.zeros_like(anchor)),1)
        else:
            x=anchor
        delta=self.net(x)
        delta=delta-delta.mul(unit(anchor)).sum(1,keepdim=True)*unit(anchor)
        delta=delta/delta.norm(dim=1,keepdim=True).clamp_min(1.)
        return unit(unit(anchor)+self.strength*delta)

def sibling_loss(t,v,idx,temp=.07):
    pos=(t*v).sum(1,keepdim=True)
    neg=torch.einsum('bd,bkd->bk',t,v[idx])
    logits=torch.cat((pos,neg),1)/temp
    return F.cross_entropy(logits,torch.zeros(len(t),dtype=torch.long,device=t.device))

def train_sibling(z,y,anchor,names,args,context,hard,seed):
    device=z.device
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+91)
    model=SiblingText(anchor.shape[1],context,args.strength).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    groups=[torch.where(y==c)[0] for c in range(len(anchor))]
    history=[]
    for epoch in range(args.epochs):
        sums=[0.,0.,0.,0.]
        for _ in range(args.iterations):
            cs=torch.randperm(len(anchor),generator=rng)[:args.way].tolist()
            v=[]; q=[]; labels=[]
            for j,c in enumerate(cs):
                ix=groups[c]
                if len(ix)<args.shot+args.queries:
                    raise ValueError('Insufficient disjoint support/query examples')
                ix=ix[torch.randperm(len(ix),generator=rng).to(device)[:args.shot+args.queries]]
                v.append(unit(z[ix[:args.shot]].mean(0)))
                q.append(z[ix[args.shot:]])
                labels.extend([j]*args.queries)
            v=torch.stack(v); q=torch.cat(q); labels=torch.tensor(labels,device=device)
            a=anchor[cs]; n=names[cs]
            t=model(a,n,args.neighbors)
            ce=F.cross_entropy(100*q@t.T,labels)
            sar=(1-(t*unit(a)).sum(1)).mean()
            cl=sibling_loss(t,v,neighbors(n,args.neighbors))
            loss=ce+args.anchor_weight*sar+(args.sibling_weight*cl if hard else 0.)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            for i,x in enumerate((loss,ce,sar,cl)):
                sums[i]+=float(x.detach())
        row=dict(epoch=epoch+1,loss=sums[0]/args.iterations,ce=sums[1]/args.iterations,
                 anchor=sums[2]/args.iterations,sibling=sums[3]/args.iterations)
        history.append(row); print(row,flush=True)
    return model.eval().requires_grad_(False),history
