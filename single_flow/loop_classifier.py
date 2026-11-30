"""Classifier-space adaptation, independent of BiMC visual calibration and FM."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def unit(x):
    return F.normalize(x,dim=-1)


def initial_weights(visual,text,counts,text_weight=.5):
    return unit((1-text_weight)*visual+text_weight*text)


class UpdateBlock(nn.Module):
    def __init__(self, hidden, heads, attention):
        super().__init__()
        self.attn=nn.MultiheadAttention(hidden,heads,batch_first=True) if attention else None
        self.norm1=nn.LayerNorm(hidden)
        self.norm2=nn.LayerNorm(hidden)
        self.ff=nn.Sequential(nn.Linear(hidden,hidden*2),nn.GELU(),nn.Linear(hidden*2,hidden))

    def forward(self,h):
        if self.attn is not None:
            q=self.norm1(h)
            h=h+self.attn(q,q,q,need_weights=False)[0]
        return h+self.ff(self.norm2(h))


class LoopClassifier(nn.Module):
    def __init__(self,dim,hidden=256,heads=4,mode='shared',depth=4,max_update=.2,max_drift=None):
        super().__init__()
        if mode not in ('mlp','single','shared','independent'):
            raise ValueError(mode)
        if hidden%heads or depth<1 or max_update<=0:
            raise ValueError('Invalid architecture')
        self.mode=mode
        self.depth=depth
        self.max_update=max_update
        if max_drift is not None and not 0<max_drift<2:
            raise ValueError('max_drift must be in (0,2)')
        self.max_drift=max_drift
        # Current classifier, immutable visual/text anchors, sample reliability,
        # historical/new flags. No position embeddings: class order equivariant.
        self.input=nn.Linear(3*dim+4,hidden)
        self.blocks=nn.ModuleList([UpdateBlock(hidden,heads,mode!='mlp')
                                   for _ in range(depth if mode=='independent' else 1)])
        self.output=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,dim))
        nn.init.normal_(self.output[-1].weight,std=.001)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,visual,text,counts,is_base,is_current,dispersion,*,steps=None,
                initial=None,freeze_history=False):
        w=initial_weights(visual,text,counts) if initial is None else initial
        origin=w
        steps=self.depth if steps is None else steps
        if steps<1 or (self.mode=='independent' and steps>self.depth):
            raise ValueError('Invalid number of steps')
        if self.mode in ('mlp','single') and steps!=1:
            raise ValueError('Single-update control requires steps=1')
        meta=torch.stack((torch.log1p(counts.float())/math.log(501),
                          is_base.float(),is_current.float(),dispersion.float()),dim=-1)
        history=[]
        for i in range(steps):
            h=self.input(torch.cat((w,visual,text,meta),dim=-1)).unsqueeze(0)
            h=self.blocks[i if self.mode=='independent' else 0](h).squeeze(0)
            delta=self.output(h)
            # Bound each update and remove its radial component on the sphere.
            delta=delta-(delta*w).sum(-1,keepdim=True)*w
            delta=delta*(self.max_update/delta.norm(dim=-1,keepdim=True).clamp_min(self.max_update))
            if freeze_history:
                delta=delta*is_current[:,None]
            w=unit(w+delta)
            if self.max_drift is not None:
                # Spherical cap: exact maximum chord distance to original anchor.
                cos=(w*origin).sum(-1,keepdim=True).clamp(-1,1)
                tangent=unit(w-cos*origin)
                bound=1-self.max_drift**2/2
                capped=bound*origin+math.sqrt(1-bound**2)*tangent
                w=torch.where(cos<bound,capped,w)
            history.append(w)
        return history


def make_episode(groups,texts,rng,shot=5,old_support=128,queries=8,
                 min_classes=20,device='cpu'):
    n=len(groups)
    if n<3:
        raise ValueError('At least three base classes required')
    low=min(max(3,min_classes),n)
    k=int(torch.randint(low,n+1,(1,),generator=rng))
    ids=torch.randperm(n,generator=rng)[:k]
    # Include all-base episodes; otherwise simulate both historical few-shot
    # classes and newly arriving classes in varying candidate sets.
    fraction=float(torch.rand((),generator=rng))
    novel=0 if fraction<.15 else max(1,min(k-1,round(k*(.1+.55*fraction))))
    current=min(novel,max(1,round(.12*k))) if novel else 0
    visual=[]; counts=[]; dispersion=[]; q=[]; labels=[]
    for local,c in enumerate(ids.tolist()):
        x=groups[c]
        perm=torch.randperm(len(x),generator=rng)
        count=min(old_support,len(x)-queries) if local<k-novel else shot
        if count<1 or len(x)<count+queries:
            raise ValueError('Not enough disjoint episode train/query samples')
        s=x[perm[:count]]
        target=x[perm[count:count+queries]]
        visual.append(unit(s.mean(0)))
        counts.append(count)
        dispersion.append((s-s.mean(0)).square().sum(-1).mean())
        q.append(target)
        labels.extend([local]*len(target))
    base=torch.arange(k)<k-novel
    new=torch.arange(k)>=k-current
    return tuple(x.to(device) for x in (torch.stack(visual),texts[ids],torch.tensor(counts),
                 base,new,torch.stack(dispersion),torch.cat(q),torch.tensor(labels)))


def loss_for(weights,initial,query,labels,is_current,temperature,
             retention,anchor):
    logits=query@weights.T/temperature
    ce=F.cross_entropy(logits,labels)
    old=~is_current
    old_q=old[labels]
    keep=ce.new_zeros(())
    if int(old.sum())>1 and bool(old_q.any()):
        # Preserve relations among historical classes, while full CE still
        # permits new/old decision boundaries to change.
        teacher=(query[old_q]@initial[old].T/temperature).detach()
        student=query[old_q]@weights[old].T/temperature
        keep=F.kl_div(F.log_softmax(student,dim=-1),
                      F.softmax(teacher,dim=-1),reduction='batchmean')
    drift=(weights[old]-initial[old]).square().sum(-1).mean() if bool(old.any()) else ce.new_zeros(())
    return ce+retention*keep+anchor*drift,ce,keep


def train_r1(groups,text,*,epochs,iterations,hidden=256,heads=4,
               shot=5,queries=8,old_support=128,lr=2e-4,seed=1,device='cuda',
               depth=4,max_update=.2,temperature=.05,
               retention=.2,anchor=.5,min_classes=20):
    torch.manual_seed(seed)
    model=LoopClassifier(text.shape[-1],hidden,heads,'shared',depth,max_update,None).to(device)
    rng=torch.Generator().manual_seed(seed+123)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    hist=[]
    for epoch in range(epochs):
        model.train()
        totals=[0.]*4
        for _ in range(iterations):
            v,t,n,b,c,d,q,y=make_episode(groups,text,rng,shot,old_support,queries,min_classes,device)
            init=initial_weights(v,t,n)
            path=model(v,t,n,b,c,d,initial=init)
            ls=[]; cs=[]
            for i,w in enumerate(path):
                l,ce,_=loss_for(w,init,q,y,c,temperature,retention,anchor)
                ls.append(l); cs.append(ce)
            loss=torch.stack(ls).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite R1 loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            with torch.no_grad():
                acc=(q@path[-1].T).argmax(-1).eq(y).float().mean()*100
                drift=(path[-1]-init).norm(dim=-1).mean()
            for j,x in enumerate((loss,torch.stack(cs).mean(),acc,drift)):
                totals[j]+=float(x.detach())
        row=dict(epoch=epoch+1,**{k:v/iterations for k,v in zip(
            ('loss','real_ce','episode_acc','drift'),totals)})
        hist.append(row)
        print(f'R1 epoch={epoch+1} loss={row["loss"]:.5f} acc={row["episode_acc"]:.2f}',flush=True)
    return model.eval().requires_grad_(False),hist
