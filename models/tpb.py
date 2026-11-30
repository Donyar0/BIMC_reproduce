"""TPB-inspired greedy prompt construction + SAMME.R, adapted to FSCIL.
Reference: https://github.com/ml-postech/TPB
No network training. All inputs are normalized frozen CLIP features.
"""
import torch
import torch.nn.functional as F

def unit(x):
    return F.normalize(x.float(),dim=-1)

@torch.no_grad()
def fit_tpb(z,y,anchors,pools,old,rounds=5,passes=2,dup=4,balanced=True,boost=True,rate=.5):
    """Old classes are fixed competitors; no old image replay.
    Each round starts from name prompts for current classes.
    Search directly evaluates weighted classification error (bounded GPC).
    """
    z=unit(z); anchors=unit(anchors)
    start=len(old); nc=start+len(anchors)
    counts=torch.bincount(y,minlength=nc).clamp_min(1)
    w=1/counts[y].float() if balanced else torch.ones_like(y,dtype=torch.float)
    w=w/w.sum()
    rounds_out=[]; logs=[]
    for r in range(rounds):
        sums=anchors.clone(); lengths=torch.ones(len(anchors),device=z.device)
        scores=z@torch.cat((old,sums)).T
        chosen=[[] for _ in anchors]
        for step in range(passes):
            changed=False
            for i,pool in enumerate(pools):
                c=start+i
                pool=unit(pool)
                if not len(pool): continue
                other=scores.clone(); other[:,c]=-float('inf')
                rival,ri=other.max(1)
                before=(scores.argmax(1)!=y).float()@w
                best=0.; choice=None
                for d in range(1,dup+1):
                    candidates=(sums[i][None]+d*pool)/(lengths[i]+d)
                    sc=z@candidates.T
                    # Match argmax tie-breaking.
                    pred=torch.where((sc>rival[:,None])|((sc==rival[:,None])&(c<ri[:,None])),c,ri[:,None])
                    errors=((pred!=y[:,None]).float()*w[:,None]).sum(0)
                    gain=(errors-before)/d
                    val,j=gain.min(0)
                    if float(val)<best-1e-8:
                        best=float(val); choice=(int(j),d)
                if choice is not None:
                    j,d=choice
                    sums[i]+=d*pool[j]; lengths[i]+=d
                    scores[:,c]=z@(sums[i]/lengths[i])
                    chosen[i].append([j,d]); changed=True
            if not changed: break
        current=sums/lengths[:,None]
        rounds_out.append(current)
        logits=100*scores
        err=float(((scores.argmax(1)!=y).float()*w).sum())
        if boost:
            logp=logits.log_softmax(1)
            update=-rate*(logp.gather(1,y[:,None]).squeeze(1)-logp.mean(1))
            w=(w.clamp_min(1e-30).log()+update).softmax(0)
        logs.append(dict(round=r+1,weighted_error=err,effective_samples=float(1/w.square().sum()),selected=chosen))
    return torch.stack(rounds_out).mean(0),logs
