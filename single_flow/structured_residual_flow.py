"""Controlled few-to-many residual transport experiments."""
import time
import torch
import torch.nn.functional as F
from .distribution_flow import DistributionFlow
from .distribution_diagnostics import covariance, recenter


class PriorBank:
    def __init__(self, groups, texts, ridge=.01, tau=16.):
        self.covs=torch.stack([covariance(g) for g in groups])
        self.text=F.normalize(texts.float(),dim=-1)
        self.dim=self.covs.shape[-1]
        self.scale=float(self.covs.mean(0).trace()/self.dim)
        self.ridge=ridge
        self.tau=tau
        if len(groups)<2 or self.scale<=0:
            raise ValueError('Need at least two nondegenerate base classes')

    def matrix(self, mode, text, exclude=None):
        eye=torch.eye(self.dim)
        if mode=='iso':
            return self.scale*eye
        keep=torch.ones(len(self.covs),dtype=torch.bool)
        if exclude is not None:
            keep[exclude]=False
        covs=self.covs[keep]
        if mode=='shared':
            cov=covs.mean(0)
        elif mode=='related':
            # Fixed semantic weights, not target-class covariance or test data.
            w=torch.softmax(self.tau*(self.text[keep]@F.normalize(text,dim=0)),dim=0)
            cov=torch.einsum('c,cij->ij',w,covs)
        else:
            raise ValueError(mode)
        # Equal total variance across initial priors; isolate directional structure.
        cov=cov*(self.scale*self.dim/cov.trace().clamp_min(1e-12))
        return (1-self.ridge)*cov+self.ridge*self.scale*eye

    def factor(self, mode, text, exclude=None):
        return torch.linalg.cholesky(self.matrix(mode,text,exclude))


def energy_distance(x,y):
    # Distributional regression, not arbitrary paired sample MSE.
    return 2*torch.cdist(x,y).mean()-torch.cdist(x,x).mean()-torch.cdist(y,y).mean()


def train_transport(groups,texts,prior,mode,objective,*,shot,epochs,iterations,
                    batch,hidden,blocks,lr,seed,device):
    if objective not in ('absolute','residual','mlp'):
        raise ValueError(objective)
    if any(len(g)<=shot for g in groups):
        raise ValueError('Base classes need disjoint support and target')
    # Reset initialization and episode RNG for matched arms.
    torch.manual_seed(seed)
    model=DistributionFlow(prior.dim,hidden,blocks).to(device)
    model.adapter.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr)
    factors=[prior.factor(mode,t,exclude=i).to(device) for i,t in enumerate(texts)]
    rng=torch.Generator().manual_seed(seed+17)
    history=[]
    for e in range(epochs):
        start=time.monotonic()
        total=0.
        for _ in range(iterations):
            c=int(torch.randint(len(groups),(1,),generator=rng))
            g=groups[c]
            perm=torch.randperm(len(g),generator=rng)
            mu=g[perm[:shot]].mean(0).to(device)
            rest=g[perm[shot:]]
            target=rest[torch.randint(len(rest),(batch,),generator=rng)].to(device)
            noise=torch.randn(batch,prior.dim,generator=rng).to(device)
            t=torch.rand(batch,1,generator=rng).to(device)
            x0=noise@factors[c].T
            q=mu.expand_as(x0)
            txt=texts[c].to(device).expand_as(x0)
            if objective=='absolute':
                x0=x0+q
            else:
                # Center by the disjoint target population, not the sampled batch.
                target=target-rest.mean(0).to(device)
            if objective=='mlp':
                pred=x0+model(x0,torch.zeros_like(t),q,txt)
                loss=energy_distance(pred,target)
            else:
                xt=(1-t)*x0+t*target
                loss=(model(xt,t,q,txt)-(target-x0)).square().sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())
        history.append(dict(epoch=e+1,loss=total/iterations,seconds=time.monotonic()-start))
        print(f'{mode}/{objective} epoch={e+1}/{epochs} loss={total/iterations:.6f}',flush=True)
    return model.eval().requires_grad_(False),history


@torch.no_grad()
def transport(model,initial,mu,text,objective,steps,return_path=False):
    x=initial+mu if objective=='absolute' else initial.clone()
    q=mu.expand_as(x)
    txt=text.expand_as(x)
    path=[x.clone()] if return_path else None
    if objective=='mlp':
        x=x+model(x,torch.zeros(len(x),1,device=x.device),q,txt)
        if return_path:
            path.append(x.clone())
    else:
        for i in range(steps):
            t=torch.full((len(x),1),i/steps,device=x.device)
            x=x+model(x,t,q,txt)/steps
            if return_path:
                path.append(x.clone())
    return (x,path) if return_path else x


def anchored(raw,center):
    # Exact empirical center and unchanged Euclidean covariance before normalization.
    return recenter(raw,center)
