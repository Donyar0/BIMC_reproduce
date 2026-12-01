"""Standard class-conditioned text-to-visual FM replacing only BiMC inter-modal fusion."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Velocity(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t, text, visual):
        return self.net(torch.cat((x, t, text, visual), dim=-1))


class IntermodalFM:
    def __init__(self, cfg):
        self.cfg = cfg.TRAINER.INTER_FM
        self.lambda_t = cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        self.beta = cfg.DATASET.BETA
        self.seed = cfg.SEED
        self.model = None
        self.rng = None

    def conditions(self, state):
        t = F.normalize((1-self.lambda_t)*state['text_features'].float()
                        + self.lambda_t*state['description_proto'].float(), dim=-1)
        v = F.normalize(state['image_proto'].float(), dim=-1)
        return t, v

    def source(self, t):
        # Working coordinates scaled by sqrt(d); noise has expected norm NOISE
        # in the original unit-normalized CLIP space.
        return t + self.cfg.NOISE * torch.randn(t.shape, device=t.device,
                                                 dtype=t.dtype, generator=self.rng)

    def fit(self, state):
        cfg = self.cfg
        t, v = self.conditions(state)
        x = F.normalize(state['images_features'].float(), dim=-1)
        y = state['images_targets'].to(x.device).long()
        ids = torch.as_tensor(state['class_index'], device=x.device, dtype=torch.long)
        if not torch.equal(ids, torch.arange(len(ids), device=x.device)):
            raise ValueError('Expected contiguous base class indices in BiMC order')
        if not torch.equal(y.unique(sorted=True), ids):
            raise ValueError('Base labels do not match class_index')
        if min(cfg.EPOCHS, cfg.BATCH, cfg.STEPS, cfg.SAMPLES) < 1 or cfg.NOISE < 0:
            raise ValueError('Invalid INTER_FM training/sampling configuration')
        scale = math.sqrt(x.shape[-1])
        x, t, v = x*scale, t*scale, v*scale
        self.rng = torch.Generator(device=x.device).manual_seed(self.seed + 1009)
        # Isolate model initialization from dataset sampling RNG.
        cuda_devices = [x.device.index] if x.is_cuda else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(self.seed + 1009)
            self.model = Velocity(x.shape[-1], cfg.HIDDEN).to(x.device)
        with torch.enable_grad():
            self.model.train()
            opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.LR)
            for epoch in range(cfg.EPOCHS):
                total = 0.
                order = torch.randperm(len(x), device=x.device, generator=self.rng)
                for idx in order.split(cfg.BATCH):
                    z1 = x[idx]
                    tc, vc = t[y[idx]], v[y[idx]]
                    z0 = self.source(tc)
                    time = torch.rand((len(idx),1),device=x.device,generator=self.rng)
                    zt = (1-time)*z0+time*z1
                    loss = F.mse_loss(self.model(zt,time,tc,vc), z1-z0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += loss.item()*len(idx)
                print(f'INTER_FM epoch={epoch+1}/{cfg.EPOCHS} fm_loss={total/len(x):.6f}')
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def build(self, state, base=False):
        if base:
            self.fit(state)
        if self.model is None:
            raise RuntimeError('Fit INTER_FM on base classes first')
        t, v = self.conditions(state)
        scale = math.sqrt(t.shape[-1])
        if base and self.cfg.KEEP_BASE:
            # Exact original BiMC linear fusion for the optional base-retention control.
            proto = self.beta*((1-self.lambda_t)*state['text_features'].float()
                               +self.lambda_t*state['description_proto'].float())+(1-self.beta)*state['image_proto'].float()
            return F.normalize(proto, dim=-1).to(state['image_proto'])
        output = []
        for tc, vc in zip(t, v):
            tc = (tc*scale).expand(self.cfg.SAMPLES,-1)
            vc = (vc*scale).expand_as(tc)
            z = self.source(tc)
            dt = self.cfg.END_TIME / self.cfg.STEPS
            for k in range(self.cfg.STEPS):
                time = z.new_full((len(z),1),k*dt)
                z = z + dt*self.model(z,time,tc,vc)
            output.append(F.normalize(F.normalize(z,dim=-1).mean(0),dim=0))
        proto = torch.stack(output)
        print('INTER_FM prototype_cos_visual=%.4f prototype_cos_text=%.4f' %
              ((proto*v).sum(-1).mean().item(),(proto*t).sum(-1).mean().item()))
        return proto.to(state['image_proto'])
