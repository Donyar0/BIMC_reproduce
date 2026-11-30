"""Few-to-many visual feature generation. No query transport or test data training."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .fm import TimestepEmbedder, ResBlock, FinalLayer


class DistributionFlow(nn.Module):
    def __init__(self, dim, hidden=256, blocks=4):
        super().__init__()
        self.input_proj = nn.Linear(dim, hidden)
        self.condition = nn.Linear(2*dim, hidden)
        self.time = TimestepEmbedder(hidden)
        self.blocks = nn.ModuleList(ResBlock(hidden) for _ in range(blocks))
        self.head = FinalLayer(hidden, dim)
        self.adapter = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.adapter.weight)

    def forward(self, x, t, mu, text):
        cond = self.time(t) + self.condition(torch.cat([mu, text], -1))
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)
        return self.head(h, cond) + self.adapter(x-mu)


def source(mu, scale, noise):
    return mu + scale*noise


def base_scale(groups):
    # Per-coordinate RMS of within-class residuals, not full covariance.
    return torch.cat([x-x.mean(0) for x in groups]).square().mean().sqrt().clamp_min(1e-5)


def episode(groups, texts, shot, batch, rng, device, incremental=False):
    """Support/target are disjoint; base episodes use five support examples."""
    i = int(torch.randint(len(groups), (1,), generator=rng))
    x = groups[i]
    k = min(shot, len(x)-1) if incremental else shot
    if k < 1 or len(x) <= k:
        raise ValueError('Each training class needs disjoint support and target samples')
    perm = torch.randperm(len(x), generator=rng)
    mu = x[perm[:k]].mean(0).expand(batch, -1)
    rest = perm[k:]
    target = x[rest[torch.randint(len(rest), (batch,), generator=rng)]]
    text = texts[i].expand(batch, -1)
    return tuple(v.to(device) for v in (mu, text, target))


def train_flow(model, groups, texts, scale, *, shot, epochs, iterations, batch,
               lr, seed, device, incremental=False):
    rng = torch.Generator().manual_seed(seed)
    model.train()
    model.requires_grad_(not incremental)
    if incremental:
        # Reset from base for each session; only train a small diagonal correction.
        # Use a full matrix parameter but constrain its gradient to the diagonal.
        model.adapter.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history = []
    for e in range(epochs):
        total = 0.
        for _ in range(iterations):
            mu, text, x1 = episode(groups, texts, shot, batch, rng, device, incremental)
            x0 = source(mu, scale, torch.randn(mu.shape, generator=rng).to(device))
            t = torch.rand((batch, 1), generator=rng).to(device)
            xt = (1-t)*x0+t*x1
            loss = (model(xt,t,mu,text)-(x1-x0)).square().sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite FM loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if incremental:
                grad = model.adapter.weight.grad
                grad.copy_(torch.diag(torch.diagonal(grad)))
            optimizer.step()
            total += loss.item()
        history.append(total/iterations)
        print(f'FM epoch={e+1} incremental={incremental} loss={history[-1]:.6f}', flush=True)
    model.eval().requires_grad_(False)
    return history


@torch.no_grad()
def generate(model, mu, text, scale, noise, steps, *, prototypes=None,
             label=None, guidance=0., start=.5, temperature=.1):
    if steps < 1:
        raise ValueError('steps must be positive')
    x = source(mu, scale, noise)
    mu, text = mu.expand_as(x), text.expand_as(x)
    for i in range(steps):
        t = torch.full((len(x),1), i/steps, device=x.device)
        v = model(x,t,mu,text)
        if guidance and i/steps >= start:
            # Gradient of current-session prototype CE in feature coordinates.
            # Project through normalization; cap correction relative to velocity.
            with torch.enable_grad():
                z = x.detach().requires_grad_(True)
                logits = F.normalize(z,dim=-1) @ prototypes.T / temperature
                y = torch.full((len(z),), label, device=z.device, dtype=torch.long)
                grad = torch.autograd.grad(F.cross_entropy(logits,y,reduction='sum'),z)[0]
            correction = -guidance*grad
            correction = correction * torch.minimum(torch.ones_like(v[:,:1]),
                v.norm(dim=-1,keepdim=True).clamp_min(1e-6) /
                correction.norm(dim=-1,keepdim=True).clamp_min(1e-6))
            v = v + correction
        x = x+v/steps
    return F.normalize(x,dim=-1)


def prototype(x):
    return F.normalize(x.mean(0),dim=0)


def fit_linear(groups, epochs, seed, device):
    """Class-balanced cosine linear head on equal-size per-class training banks."""
    rng = torch.Generator().manual_seed(seed)
    w = nn.Parameter(torch.stack([prototype(x) for x in groups]).to(device))
    optimizer = torch.optim.AdamW([w],lr=.01)
    for _ in range(epochs):
        x = torch.stack([g[torch.randint(len(g),(16,),generator=rng)] for g in groups]).to(device)
        y = torch.arange(len(groups),device=device).repeat_interleave(16)
        logits = 20*x.flatten(0,1) @ F.normalize(w,dim=-1).T
        loss = F.cross_entropy(logits,y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return F.normalize(w.detach(),dim=-1)
