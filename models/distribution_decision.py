import torch
from torch.nn import functional as F

def fuse_descriptions(state, cfg):
    result = []
    for i, c in enumerate(state['class_index']):
        d = F.normalize(state['description_features'][state['description_targets'].to(state['description_features'].device)==int(c)].float(), dim=-1)
        v = F.normalize(state['image_proto'][i].float(), dim=0)
        t = F.normalize(state['text_features'][i].float(), dim=0)
        n = len(d)
        if n == 0:
            result.append(t)
            continue
        div = 1-(d@d.T).sum(1).sub(1)/max(n-1,1) if n>1 else d.new_zeros(1)
        def standard(s):
            return (s-s.mean())/s.std(unbiased=False).clamp_min(1e-4)
        q = cfg.DIV_WEIGHT*standard(div)+cfg.VIS_WEIGHT*standard(d@v)+cfg.TEXT_WEIGHT*standard(d@t)
        w = (1-cfg.DESC_ADAPT)/n+cfg.DESC_ADAPT*torch.softmax(q/cfg.DESC_TEMP,dim=0)
        result.append(F.normalize(w@d,dim=0))
        print(f'DCDF class={int(c)} weights_min={w.min().item():.5f} max={w.max().item():.5f} sum={w.sum().item():.5f}')
    state['description_proto'] = torch.stack(result).to(state['description_proto'])
    return state

class BalancedRidge:
    def __init__(self, cfg):
        self.cfg = cfg
        self.G = None
        self.Q = None
        self.W = None

    @torch.no_grad()
    def update(self, state, base):
        x = state['images_features'].float()
        y = state['images_targets'].to(x.device)
        d = x.shape[1]
        if self.G is None:
            self.G = x.new_zeros(d,d)
            self.Q = x.new_zeros(d,0)
        cols = []
        generated = state.get('generated_features')
        for i,c in enumerate(state['class_index']):
            real = F.normalize(x[y==int(c)],dim=-1)
            if not len(real):
                raise ValueError(f'No training samples for class {c}')
            g = None if generated is None else generated[i].float()
            a = 0.0 if base or g is None else self.cfg.GEN_WEIGHT
            self.G += (1-a)*(real.T@real)/len(real)
            q = (1-a)*real.mean(0)
            if a:
                self.G += a*(g.T@g)/len(g)
                q = q+a*g.mean(0)
            cols.append(q)
        self.Q = torch.cat([self.Q,torch.stack(cols,dim=1)],dim=1)
        self.W = torch.linalg.solve(self.G+self.cfg.RIDGE_LAMBDA*torch.eye(d,device=x.device),self.Q)

    def scores(self, z, text):
        z = F.normalize(z.float(),dim=-1)
        # Normalize classifier columns to limit weight norm disparities.
        v = z@F.normalize(self.W,dim=0)
        t = z@F.normalize(text.float(),dim=-1).T
        return (1-self.cfg.TEXT_FUSION)*v+self.cfg.TEXT_FUSION*t
