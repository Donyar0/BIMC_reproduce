"""Feature-space diagnostics. No test statistics used to build classifiers."""
import torch
import torch.nn.functional as F


def covariance(x):
    r = x-x.mean(0)
    return r.T @ r / max(len(x)-1,1)


def regularize(cov, shrink, scale):
    return (1-shrink)*cov + shrink*scale*torch.eye(len(cov),device=cov.device,dtype=cov.dtype)


def gaussian_residual(noise, cov):
    # Symmetric PSD square root; shared noise across experimental arms.
    eig, u = torch.linalg.eigh((cov+cov.T)*.5)
    return (noise @ u * eig.clamp_min(0).sqrt()) @ u.T


def recenter(x, center):
    return x-x.mean(0)+center


def bimc_center(mu, base, weight=.1, tau=16.):
    direction = F.normalize(mu,dim=0)
    base_direction = F.normalize(base,dim=-1)
    weights = torch.softmax(tau*(base_direction@direction),dim=0)
    return (1-weight)*mu+weight*(weights@base)


def related_cov(mu, base, covs, tau=16.):
    weights = torch.softmax(tau*(F.normalize(base,dim=-1)@F.normalize(mu,dim=0)),dim=0)
    return torch.einsum('c,cij->ij',weights,covs)


def maha_scores(z, means, covs, shrink, scale, chunk=512):
    # Negative squared distance, not positive distance with argmax.
    cols=[]
    for mu,cov in zip(means,covs):
        L=torch.linalg.cholesky(regularize(cov,shrink,scale))
        col=[]
        for q in z.split(chunk):
            v=torch.linalg.solve_triangular(L,(q-mu).T,upper=False)
            col.append(-v.square().sum(0))
        cols.append(torch.cat(col))
    return torch.stack(cols,dim=1)


def quality(x, y, directions, bandwidth):
    """Offline comparison only. x generated, y held-out real, both [N,D]."""
    a,b=covariance(x),covariance(y)
    denom=b.norm().clamp_min(1e-12)
    ea,ua=torch.linalg.eigh(a)
    eb,ub=torch.linalg.eigh(b)
    ea,eb=ea.clamp_min(0),eb.clamp_min(0)
    k=min(10,len(ea),len(x)-1,len(y)-1)
    overlap=(ua[:,-k:].T @ ub[:,-k:]).square().sum()/k if k>0 else torch.tensor(0.)
    def effective_rank(e):
        p=e/e.sum().clamp_min(1e-12)
        return torch.exp(-(p*p.clamp_min(1e-12).log()).sum())
    # Equal-size deterministic subsets chosen outside; empirical quantile SWD.
    n=min(len(x),len(y))
    px=(x@directions).sort(dim=0).values
    py=(y@directions).sort(dim=0).values
    ix=torch.linspace(0,len(x)-1,n,device=x.device).round().long()
    iy=torch.linspace(0,len(y)-1,n,device=y.device).round().long()
    swd=(px[ix]-py[iy]).square().mean().sqrt()
    def kernel(p,q):
        return torch.exp(-torch.cdist(p,q).square()/(2*bandwidth**2)).mean()
    mmd=(kernel(x,x)+kernel(y,y)-2*kernel(x,y)).clamp_min(0)
    return dict(center_l2=float((x.mean(0)-y.mean(0)).norm()),
        center_cos=float(F.cosine_similarity(x.mean(0),y.mean(0),dim=0)),
        variance=float(a.trace()),real_variance=float(b.trace()),
        covariance_relative_error=float((a-b).norm()/denom),
        spectrum_relative_error=float((ea-eb).norm()/eb.norm().clamp_min(1e-12)),
        top_subspace_overlap=float(overlap),effective_rank=float(effective_rank(ea)),
        real_effective_rank=float(effective_rank(eb)),swd=float(swd),mmd2=float(mmd))


def post_guidance(x, prototypes, label, strength, steps, temperature):
    """Endpoint-only gradient control; total nominal step budget=strength."""
    for _ in range(steps):
        with torch.enable_grad():
            z=x.detach().requires_grad_(True)
            logits=F.normalize(z,dim=-1)@prototypes.T/temperature
            target=torch.full((len(z),),label,device=z.device,dtype=torch.long)
            grad=torch.autograd.grad(F.cross_entropy(logits,target,reduction='sum'),z)[0]
        x=F.normalize(x-strength*grad/steps,dim=-1).detach()
    return x
