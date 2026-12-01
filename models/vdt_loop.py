"""Shared recurrent text Transformer and incremental residual."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoopTextAdapter(nn.Module):
    def __init__(self, embed_dim=512, hidden=128, heads=4, loops=4,
                 ratio=.2, dropout=.1, rank=16, strategy="full",
                 gamma=1., scheduled=False):
        super().__init__()
        if loops < 1 or hidden < 1 or heads < 1 or hidden % heads or rank < 1:
            raise ValueError("Invalid loop dimensions")
        if not 0 <= ratio <= 1 or gamma < 0 or strategy not in ("full","lowrank"):
            raise ValueError("Invalid loop configuration")
        self.loops, self.ratio = int(loops), float(ratio)
        self.strategy, self.gamma, self.scheduled = strategy, float(gamma), scheduled
        self.scale = math.sqrt(embed_dim)
        self.in_norm = nn.LayerNorm(embed_dim)
        self.down = nn.Linear(embed_dim, hidden)
        self.block = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=2*hidden,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.up = nn.Linear(hidden, embed_dim)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.inc_down = nn.Linear(embed_dim, rank, bias=False)
        self.inc_up = nn.Linear(rank, embed_dim, bias=False)
        nn.init.zeros_(self.inc_up.weight)
        self.configure_trainable(incremental=False)

    def configure_trainable(self, incremental):
        for name, p in self.named_parameters():
            is_delta = name.startswith("inc_")
            p.requires_grad_(is_delta if incremental and self.strategy == "lowrank" else not is_delta)
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, descriptions, valid_mask):
        if descriptions.ndim != 3 or valid_mask.shape != descriptions.shape[:2]:
            raise ValueError("Expected [C,M,D] descriptions and [C,M] mask")
        if not bool(valid_mask.any(dim=1).all()):
            raise ValueError("Every class requires a valid description")
        x = F.normalize(descriptions.to(self.down.weight.dtype), dim=-1)
        h = x
        for l in range(self.loops):
            u = self.in_norm(h)
            z = self.block(self.down(u), src_key_padding_mask=~valid_mask)
            update = self.up(z) / self.scale
            if self.strategy == "lowrank":
                gamma = self.gamma*((l+1)/self.loops if self.scheduled else 1.)
                update = update + gamma*self.inc_up(F.gelu(self.inc_down(u)))/self.scale
            h = F.normalize(self.out_norm((1-self.ratio)*x+self.ratio*update), dim=-1)
            h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.)
        return F.normalize(h.sum(dim=1)/valid_mask.sum(dim=1,keepdim=True),dim=-1)


def prototype_memory_loss(current, previous, old_mask):
    if current.shape != previous.shape or old_mask.shape != current.shape[:1]:
        raise ValueError("Memory shape mismatch")
    if not bool(old_mask.any()):
        return current.sum()*0.
    return (1-F.cosine_similarity(current[old_mask].float(),
                                  previous[old_mask].detach().float(),dim=-1)).mean()
