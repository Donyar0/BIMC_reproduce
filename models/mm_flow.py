"""MM-FM inspired class-local mixture coupling for FSCIL.
Source: https://github.com/GaoxiangLuo/MM-FM (MIT).
Adaptation: pooled CLIP vectors, class-local support modes, continuous conditions.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Velocity(nn.Module):
    def __init__(self, d, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4*d+1, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden,d))

    def forward(self, x, t, text, visual, mode):
        return self.net(torch.cat([x, t, text, visual, mode], -1))


class Prior:
    def __init__(self, x, text, modes, noise, alpha):
        self.visual = x.mean(0)
        self.text = F.normalize(text, dim=0)
        self.anchor = alpha*self.visual + (1-alpha)*self.text
        residual = x-self.visual
        # Deterministic farthest-first initialization, then class-local Lloyd updates.
        k = min(modes, len(x))
        centers = residual[:1]
        for _ in range(k-1):
            idx = torch.cdist(residual, centers).square().min(1).values.argmax()
            centers = torch.cat([centers, residual[idx:idx+1]], 0)
        for _ in range(8):
            ids = torch.cdist(residual, centers).argmin(1)
            centers = torch.stack([residual[ids==j].mean(0) if (ids==j).any()
                                   else centers[j] for j in range(k)])
        ids = torch.cdist(residual, centers).argmin(1)
        counts = torch.bincount(ids, minlength=k).float()
        self.weights = counts/counts.sum()
        self.centers = centers-(centers*self.weights[:,None]).sum(0)
        self.residual = residual
        self.ids = ids
        # Spherical within-mode variance, shrunk toward class-level variance.
        global_var = residual.square().mean().clamp_min(1e-7)
        self.std = torch.stack([
            ((residual[ids==j]-centers[j]).square().mean()*0.5+global_var*0.5).sqrt()
            if (ids==j).any() else global_var.sqrt() for j in range(k)])*noise

    def sample(self, n, coupled=False, target_idx=None):
        if coupled:
            mode = self.ids[target_idx]
        else:
            mode = torch.multinomial(self.weights, n, replacement=True)
        center = self.centers[mode]
        return center + torch.randn_like(center)*self.std[mode,None], center


class MMFlow:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.model = None

    def process(self, state, base):
        cfg = self.cfg
        x = state['images_features'].float()
        y = state['images_targets'].to(x.device)
        labels = [int(c) for c in state['class_index']]
        text = F.normalize((state['text_features'].float()+state['description_proto'].float())/2, dim=-1)
        priors = [Prior(x[y==c], text[i], cfg.MODES, cfg.NOISE, cfg.ALPHA)
                  for i,c in enumerate(labels)]
        if self.model is None:
            self.model = Velocity(x.shape[-1], cfg.HIDDEN).to(x.device)
        if base and cfg.STEPS > 0:
            with torch.enable_grad():
                self.model.train()
                opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.LR)
                for epoch in range(cfg.EPOCHS):
                    total = 0.
                    for _ in range(cfg.UPDATES):
                        p = priors[int(torch.randint(len(priors), (1,)).item())]
                        idx = torch.randint(len(p.residual), (cfg.BATCH,), device=x.device)
                        r1 = p.residual[idx]
                        r0, mode = p.sample(len(idx), cfg.COUPLED, idx)
                        t = torch.rand(len(idx),1,device=x.device)
                        rt = (1-t)*r0+t*r1
                        pred = self.model(rt,t,p.text.expand_as(rt),p.visual.expand_as(rt),mode)
                        loss = F.mse_loss(pred,r1-r0)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        total += loss.item()
                    print(f'MM-FM epoch={epoch+1} loss={total/cfg.UPDATES:.6f}')
        self.model.eval()
        generated = []
        with torch.no_grad():
            for p in priors:
                r, mode = p.sample(cfg.SAMPLES)
                for k in range(cfg.STEPS):
                    t = r.new_full((len(r),1),k/cfg.STEPS)
                    r = r+self.model(r,t,p.text.expand_as(r),p.visual.expand_as(r),mode)/cfg.STEPS
                # Keep class identity anchored; no query feature transformation.
                if cfg.RECENTER:
                    r = r-r.mean(0)
                z = F.normalize(p.anchor+r,dim=-1)
                generated.append(z)
            # Preserve real visual prototype as a control against generation error.
            proto = torch.stack([F.normalize(g.mean(0),dim=0) for g in generated])
            state['generated_features'] = generated
            state['image_proto'] = F.normalize((1-cfg.BLEND)*state['image_proto'].float()
                                              +cfg.BLEND*proto,dim=-1).to(state['image_proto'])
        return state
