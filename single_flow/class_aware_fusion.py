"""Candidate-class fusion. No query labels required at inference."""
import torch

PAIRS=((.5,.5),(.5,.1),(.7,.1),(.7,.3),(.5,0.),(1.,0.),(0.,0.))


def normalize_score(p):
    return p/p.sum(-1,keepdim=True).clamp_min(1e-12)


def fuse(dpcl,loop,nbase,wb,wn,*,preserve_mass=False):
    if dpcl.shape!=loop.shape or not 0<nbase<=dpcl.shape[-1]:
        raise ValueError('Score shape or base count mismatch')
    if not (0<=wb<=1 and 0<=wn<=1):
        raise ValueError('Weights must be in [0,1]')
    if preserve_mass:
        dpcl,loop=normalize_score(dpcl),normalize_score(loop)
    w=torch.full_like(dpcl[0],wn)
    w[:nbase]=wb
    out=dpcl*(1-w)+loop*w
    if preserve_mass:
        # Keep DPCL's base/novel probability mass; adjust within-group ranking.
        # This avoids accidental group preference from asymmetric mixing.
        for sl in (slice(0,nbase),slice(nbase,None)):
            if out[:,sl].shape[1]:
                out[:,sl]=normalize_score(out[:,sl])*dpcl[:,sl].sum(-1,keepdim=True)
    return out


def candidates():
    return [(f'b{int(b*100):03d}_n{int(n*100):03d}'+('_mass' if m else ''),b,n,m)
            for m in (False,True) for b,n in PAIRS]


def select_fusion(episodes):
    """Select by pseudo-incremental mean accuracy on base training data only.
    episodes: iterable of (dpcl_scores, loop_probs, pseudo_nbase, local_targets).
    """
    sums={name:[0.,0.,0.,0] for name,*_ in candidates()}
    for p,q,n,y in episodes:
        for name,b,v,m in candidates():
            hit=fuse(p,q,n,b,v,preserve_mass=m).argmax(-1).eq(y).float()
            base=y<n
            if not bool(base.any()) or not bool((~base).any()):
                raise ValueError('Validation requires both groups')
            values=sums[name]
            values[0]+=float(hit.mean())
            values[1]+=float(hit[base].mean())
            values[2]+=float(hit[~base].mean())
            values[3]+=1
    rows=[]
    for name,b,n,m in candidates():
        acc,ba,na,k=sums[name]
        if not k:
            raise ValueError('No validation episodes')
        rows.append(dict(experiment=name,base_weight=b,novel_weight=n,preserve_mass=m,
                         accuracy=100*acc/k,base_acc=100*ba/k,novel_acc=100*na/k,episodes=k))
    # Prefer original symmetric mixing on exact ties via candidate order.
    best=max(rows,key=lambda r:r['accuracy'])
    return best,rows
