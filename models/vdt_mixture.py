"""Single-trajectory mixture of recurrent text prototype outputs."""
import torch
from torch import nn
from torch.nn import functional as F


class LoopMixer(nn.Module):
    def __init__(self, loops=4, mode="uniform", hidden=32):
        super().__init__()
        if loops<1 or hidden<1 or mode not in ("uniform","global","router"):
            raise ValueError("Invalid loop mixer settings")
        self.loops,self.mode=int(loops),mode
        if mode=="global":
            self.logits=nn.Parameter(torch.zeros(loops))
        elif mode=="router":
            with torch.random.fork_rng(devices=[]):
                self.router=nn.Sequential(nn.Linear(4,hidden),nn.GELU(),nn.Linear(hidden,loops))
                nn.init.zeros_(self.router[-1].weight)
                nn.init.zeros_(self.router[-1].bias)

    def forward(self, candidates, raw_text, visual_support, valid_mask):
        if candidates.ndim!=3 or candidates.shape[1]!=self.loops:
            raise ValueError("Expected candidates [C,L,D]")
        if self.mode=="uniform":
            weights=candidates.new_full(candidates.shape[:2],1./self.loops)
        elif self.mode=="global":
            weights=self.logits.softmax(0).expand(len(candidates),-1)
        else:
            with torch.no_grad():
                t=F.normalize(raw_text.float(),dim=-1)
                t=t.masked_fill(~valid_mask.unsqueeze(-1),0.)
                mean=t.sum(1)/valid_mask.sum(1,keepdim=True)
                v=F.normalize(visual_support.float(),dim=-1)
                loo=F.normalize(v.sum(1,keepdim=True)-v,dim=-1)
                features=torch.stack((
                    mean.norm(dim=-1).clamp(0.,1.),
                    (v*loo).sum(-1).mean(1).clamp(-1.,1.),
                    F.cosine_similarity(mean,v.mean(1),dim=-1),
                    F.cosine_similarity(candidates[:,0].float(),candidates[:,-1].float(),dim=-1)
                ),dim=-1)
            weights=self.router(features.to(candidates)).softmax(dim=-1)
        return F.normalize((weights.unsqueeze(-1)*candidates).sum(1),dim=-1),weights
