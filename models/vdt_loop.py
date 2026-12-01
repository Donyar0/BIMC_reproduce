"""M1: shared recurrent text Transformer, trained on base classes only."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoopTextAdapter(nn.Module):
    def __init__(self, embed_dim=512, hidden=128, heads=4, loops=4,
                 ratio=.2, dropout=.1):
        super().__init__()
        if loops < 1 or hidden < 1 or heads < 1 or hidden % heads:
            raise ValueError("Invalid loop dimensions")
        if not 0 <= ratio <= 1:
            raise ValueError("Invalid loop configuration")
        self.loops, self.ratio = int(loops), float(ratio)
        self.scale = math.sqrt(embed_dim)
        self.in_norm = nn.LayerNorm(embed_dim)
        self.down = nn.Linear(embed_dim, hidden)
        self.block = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=2*hidden,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.up = nn.Linear(hidden, embed_dim)
        self.out_norm = nn.LayerNorm(embed_dim)
        # Match the historical B1 RNG sequence: its inactive rank-16 branch
        # initialized two Linear layers, then never updated their weights.
        # Consume the same initialization draws without retaining parameters.
        nn.Linear(embed_dim, 16, bias=False)
        nn.Linear(16, embed_dim, bias=False)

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
            h = F.normalize(self.out_norm((1-self.ratio)*x+self.ratio*update), dim=-1)
            h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.)
        return F.normalize(h.sum(dim=1)/valid_mask.sum(dim=1,keepdim=True),dim=-1)


def pack_description_bank(features, labels):
    """Return padded descriptions [C,M,D], valid mask [C,M], sorted class IDs."""
    if features.ndim != 2 or features.size(0) == 0:
        raise ValueError("Features must be a nonempty [N,D] tensor")
    if labels.ndim != 1 or labels.numel() != features.size(0):
        raise ValueError("Each description must have one class label")
    classes, counts = torch.unique(labels.long(), sorted=True, return_counts=True)
    packed = features.new_zeros((len(classes), int(counts.max()), features.size(-1)))
    mask = torch.zeros(packed.shape[:2], dtype=torch.bool, device=features.device)
    for row, class_id in enumerate(classes):
        items = features[labels == class_id]
        packed[row, :len(items)] = items
        mask[row, :len(items)] = True
    return packed, mask, classes
