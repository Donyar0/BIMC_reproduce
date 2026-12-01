"""Historical visual-centroid boundary protection; no old instances."""
import torch
from torch.nn import functional as F


def old_boundary_losses(text, visual, anchors, old_mask, beta,
                        scale=20., margin=.10):
    if text.shape != visual.shape or anchors.shape != text.shape:
        raise ValueError("Prototype shape mismatch")
    if old_mask.shape != text.shape[:1] or not bool(old_mask.any()) or not bool((~old_mask).any()):
        raise ValueError("Need nonempty old and new classes")
    if not 0 < beta <= 1 or scale <= 0 or margin < 0:
        raise ValueError("Invalid boundary settings")
    weights = F.normalize(beta * F.normalize(text.float(), dim=-1)
                          + (1-beta)*F.normalize(visual.detach().float(), dim=-1), dim=-1)
    queries = F.normalize(anchors[old_mask].detach().float(),dim=-1)
    ids = old_mask.nonzero(as_tuple=True)[0]
    scores = queries @ weights.T
    positive = scores.gather(1, ids[:,None]).squeeze(1)
    gap = positive - scores[:,~old_mask].max(dim=1).values
    return F.cross_entropy(scale*scores, ids), F.relu(margin-gap).mean(), gap.detach()


@torch.no_grad()
def boundary_summary(gap):
    return {"old_new_margin_mean":float(gap.mean()),
            "old_new_margin_min":float(gap.min()),
            "old_new_violation_pct":float((gap<=0).float().mean()*100)}
