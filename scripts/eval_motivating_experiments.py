"""Frozen-CLIP motivating experiments for BiMC (no optimization).

Run from repository root. Test labels are used only for reporting.
"""
import argparse
from collections import defaultdict
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-12)


def components(t, v, g):
    return g, v - t - g


def classifier(t, g, r, a, b):
    return t + a * g + b * r


def rates(pred, y, base, current):
    masks = {
        "all": torch.ones_like(y, dtype=torch.bool),
        "base": y < base,
        "incremental": y >= base,
        "current": y >= current,
        "past_incremental": (y >= base) & (y < current),
    }
    out = {}
    for key, mask in masks.items():
        out[key + "_n"] = int(mask.sum())
        out[key + "_acc"] = (100 * float((pred[mask] == y[mask]).float().mean())
                             if mask.any() else None)
    b, n = out["base_acc"], out["incremental_acc"]
    out["harmonic_acc"] = (2*b*n/(b+n) if b+n else 0.) if b is not None and n is not None else None
    out["novel_to_base_pct"] = 100 * float((pred[y >= base] < base).float().mean()) if (y >= base).any() else None
    out["base_to_novel_pct"] = 100 * float((pred[y < base] >= base).float().mean()) if (y < base).any() else None
    return out


def gap_stats(t, v, g):
    d = v - t
    m = d.mean(dim=0, keepdim=True)
    total = d.square().sum(-1).mean()
    residual = (d - g).square().sum(-1).mean()
    return {
        "mean_squared_gap": float(total),
        "own_mean_energy_ratio": float(m.square().sum()/total.clamp_min(1e-12)),
        "fixed_base_shared_energy": float(g.square().sum()),
        "fixed_base_residual_energy": float(residual),
        "fixed_base_cross_term": float(2*((d-g)*g).sum(-1).mean()),
        "mean_cos_text_visual": float((unit(t)*unit(v)).sum(-1).mean()),
        "own_mean_vs_base_cos": float((unit(m)*unit(g)).sum()),
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def span_basis(x):
    """Uncentered SVD, ordered by singular value."""
    _, s, vh = torch.linalg.svd(x.float(), full_matrices=False)
    rank = int((s > s.max()*1e-6).sum())
    return vh[:rank].T.contiguous()


def base_pca_basis(x):
    """Centered PCA directions fitted only to base training features."""
    x = x.float()
    x = x-x.mean(0,keepdim=True)
    _, e = torch.linalg.eigh(x.T@x)
    return e.flip(1).contiguous()


def projected_scores(z,v,q):
    # Coordinates in an orthonormal basis preserve projected cosine exactly.
    return unit(z@q)@unit(v@q).T


def random_bases(d, repeats, seed, device):
    bases = []
    for i in range(repeats):
        gen = torch.Generator(device="cpu").manual_seed(seed+1009*i)
        a = torch.randn(d,d,generator=gen)
        q,_ = torch.linalg.qr(a)
        bases.append(q.to(device))
    return bases


def spectrum_basis(x):
    _, s, vh = torch.linalg.svd(x.float(), full_matrices=False)
    rank = int((s > s.max()*1e-6).sum())
    return vh[:rank].T.contiguous(), s[:rank]


def soft_projection_scores(z, v, q, residual_weight):
    """Cosine after applying P + lambda*(I-P) to queries and prototypes."""
    zp, vp = z@q, v@q
    zo, vo = z-zp@q.T, v-vp@q.T
    weight = float(residual_weight)
    # Lambda is a feature multiplier, so residual dot products get lambda^2.
    num = zp@vp.T + weight**2*(zo@vo.T)
    zn = (zp.square().sum(1)+weight**2*zo.square().sum(1)).sqrt().clamp_min(1e-12)
    vn = (vp.square().sum(1)+weight**2*vo.square().sum(1)).sqrt().clamp_min(1e-12)
    return num / (zn[:,None]*vn[None,:])


def weighted_projection_scores(z, v, q, weights):
    return unit((z@q)*weights)@unit((v@q)*weights).T


def base_discriminant_stats(features, targets):
    """Class-balanced within scatter and class means, base supports only."""
    x = features.float()
    means, within = [], torch.zeros(x.shape[1],x.shape[1],device=x.device)
    for cls in torch.unique(targets):
        f = x[targets==cls]
        mu = f.mean(0)
        d = f-mu
        within += d.T@d/max(len(f)-1,1)
        means.append(mu)
    return torch.stack(means), within/len(means)


def fisher_weights(q, means, within, power, floor=.1):
    between = (means@q).var(0,unbiased=False)
    variance = (q*(within@q)).sum(0).clamp_min(0)
    ridge = within.diagonal().mean().clamp_min(1e-8)*.1
    ratio = between/(variance+ridge)
    return (ratio/ratio.max().clamp_min(1e-12)).clamp_min(floor).pow(power)


def append_semantic_directions(q, new_text, limit):
    """Append independent directions without rotating or deleting past ones."""
    if limit <= 0 or q.shape[1] >= q.shape[0]:
        return q
    residual = new_text-(new_text@q)@q.T
    residual = residual-(residual@q)@q.T
    _, s, vh = torch.linalg.svd(residual,full_matrices=False)
    threshold = max(float(new_text.norm())*1e-6,1e-8)
    count = min(int((s>threshold).sum()),limit,q.shape[0]-q.shape[1])
    if count == 0:
        return q
    add = vh[:count].T
    add = add-q@(q.T@add)
    add,_ = torch.linalg.qr(add,mode="reduced")
    return torch.cat((q,add),dim=1)


def project(x,q):
    return (x@q)@q.T


def split_offset_proto(t,g,r,q,a,b_in,b_out):
    inside=project(r,q)
    return t+a*g+b_in*inside+b_out*(r-inside)


def hard_graph_basis(t,neighbors,temperature=.1):
    """Weighted local pairwise differences, not all-pair centered PCA."""
    u=unit(t)
    n=len(u)
    if n<2:
        return span_basis(t)
    similarity=u@u.T
    similarity.fill_diagonal_(-torch.inf)
    vals, ids=similarity.topk(min(neighbors,n-1),dim=1)
    weights=torch.softmax(vals/temperature,dim=1)
    # Directed nearest-neighbor graph; repeated undirected edges allowed.
    d=(t[:,None,:]-t[ids])*weights.sqrt().unsqueeze(-1)
    return span_basis(d.flatten(0,1))


def local_bases(t,neighbors):
    """Each candidate class gets a basis from its own nearest text differences."""
    n=len(t)
    if n<2:
        return None
    sim=unit(t)@unit(t).T
    sim.fill_diagonal_(-torch.inf)
    ids=sim.topk(min(neighbors,n-1),dim=1).indices
    dif=t[:,None,:]-t[ids]
    _,s,vh=torch.linalg.svd(dif,full_matrices=False)
    rank=int((s>s[:,:1].clamp_min(1e-12)*1e-6).sum(1).min())
    return vh[:,:rank,:].transpose(1,2).contiguous()


def local_projected_scores(z,p,bases,k,chunk=8):
    """Candidate-specific cosine; every candidate scored in its own space."""
    out=[]
    for start in range(0,len(p),chunk):
        q=bases[start:start+chunk,:,:k]
        zp=unit(torch.einsum("nd,cdk->nck",z,q))
        pp=unit(torch.einsum("cd,cdk->ck",p[start:start+chunk],q))
        out.append(torch.einsum("nck,ck->nc",zp,pp))
    return torch.cat(out,dim=1)


def support_summary(x,y,ids):
    """Keep only count and trace of within-class covariance, no old images."""
    x=unit(x)
    y=y.to(x.device).reshape(-1)
    counts,traces=[],[]
    for cls in ids:
        xc=x[y==int(cls)]
        if not len(xc):
            raise ValueError("Missing support class")
        counts.append(len(xc))
        traces.append((xc-xc.mean(0)).square().sum()/max(len(xc)-1,1))
    return torch.tensor(counts,device=x.device,dtype=x.dtype),torch.stack(traces)


def prototype_risk(count,trace,prior,strength=5.):
    """Shrink noisy sample variance toward the base-class prior."""
    variance=((count-1)*trace+strength*prior)/(count-1+strength)
    return variance/count.clamp_min(1)


def relative_gate(value,anchor):
    """Bounded monotone transform of risk or coverage; no query labels."""
    return 2*value/(value+anchor.clamp_min(1e-8))-1


def coverage_gap(x,q):
    return ((x-project(x,q)).square().sum(-1)/x.square().sum(-1).clamp_min(1e-12)).clamp(0,1)


def mix_scores(s0,s1,alpha):
    return (1-alpha)*s0+alpha*s1


# All rows in a trajectory must come from the same configuration.
# Legacy runs are grouped by literal recorded hyperparameters, never by the
# best score at each session. A changing actual rank without a policy ID
# cannot safely be inferred as a rank cap.
CONFIG_COLUMNS = ("a","b","rank","repeat","prototype","power","budget",
                  "base_anchor_rank","alpha","residual_weight","shared_weight",
                  "in_weight","out_weight","neighbors","gate","delta")

def summarize_rows(rows, expected_sessions):
    groups=defaultdict(list)
    for row in rows:
        name=row["experiment"]
        metric=row.get("metric","cosine")
        cid=row.get("config_id")
        if cid:
            params=(("config_id",str(cid)),)
        else:
            params=tuple((k,str(row[k])) for k in CONFIG_COLUMNS
                         if row.get(k) not in (None,""))
            if name.startswith("m13_"):
                params=tuple((k,v) for k,v in params if k!="rank")
        groups[(name,metric,params)].append(row)
    result=[]
    for (name,metric,params), group in groups.items():
        by_session=defaultdict(list)
        for row in group:
            by_session[int(row["session"])].append(row)
        # Do not average duplicate or ambiguous configurations.
        if any(len(v)!=1 for v in by_session.values()):
            continue
        sessions=sorted(by_session)
        complete=sessions==list(range(expected_sessions))
        if sessions!=list(range(len(sessions))) or not sessions:
            continue
        trajectory=[float(by_session[i][0]["all_acc"]) for i in sessions]
        last=by_session[sessions[-1]][0]
        result.append({"experiment":name,"metric":metric,**dict(params),
                       "A_base":trajectory[0],
                       "A_navg":sum(trajectory[1:])/len(trajectory[1:]) if len(trajectory)>1 else None,
                       "A_avg":sum(trajectory)/len(trajectory),
                       "Final_acc":trajectory[-1] if complete else None,
                       "PD":trajectory[0]-trajectory[-1] if complete else None,
                       "final_base_acc":last.get("base_acc") if complete else None,
                       "final_novel_acc":last.get("incremental_acc") if complete else None,
                       "final_harmonic_acc":last.get("harmonic_acc") if complete else None,
                       "sessions_observed":len(sessions),"expected_sessions":expected_sessions,
                       "complete":complete,"session_acc":json.dumps(trajectory)})
    return sorted(result,key=lambda r:(not r["complete"],-r["A_avg"],r["experiment"]))


def focus_configs(caps):
    # rho scales the orthogonal residual correction relative to original w.
    # Alpha=0 isolates M14; rho=1 isolates M9; alpha=1 isolates projection.
    for cap in caps:
        for rho in (0.,.25,.5,.75,1.):
            for alpha in (0.,.1,.2,.3,.5,1.):
                if alpha==1. and rho!=1.:
                    continue
                yield {"rank_cap":cap,"rho":rho,"alpha":alpha}


def focus_id(config):
    return "cap=%s|rho=%.2f|alpha=%.2f"%(config["rank_cap"],config["rho"],config["alpha"])


def focus_scores(z,t,v,g,w,configs):
    q=span_basis(t)
    r=v-t-g
    full=(1-w)*t+w*v
    base_score=z@unit(full).T
    cache={}
    for config in configs:
        cap,rho,alpha=config["rank_cap"],config["rho"],config["alpha"]
        k=q.shape[1] if cap=="full" else min(int(cap),q.shape[1])
        if k not in cache:
            basis=q[:,:k]
            inside=project(r,basis)
            cache[k]=(inside,r-inside,projected_scores(z,v,basis),{})
        inside,outside,projection,proto_cache=cache[k]
        if rho not in proto_cache:
            if rho==1.:
                proto_cache[rho]=base_score
            else:
                p=t+w*g+w*inside+w*rho*outside
                proto_cache[rho]=z@unit(p).T
        yield config,k,mix_scores(proto_cache[rho],projection,alpha)


def pseudo_validate(x,y,t,w,configs,model,cfg,seed,episodes,way):
    """Select added hyperparameters from base train features only.

    Each episode randomly assigns base classes to pseudo-base/pseudo-novel.
    Hold out <=20 examples per class; pseudo-novel supports use exactly 5.
    No official test images or actual incremental classes are accessed.
    """
    x=unit(x)
    y=y.to(x.device).reshape(-1)
    num=len(t)
    if num<3:
        raise ValueError("Pseudo validation needs at least 3 base classes")
    base_n=max(1,min(num-1,int(.6*num)))
    totals={focus_id(config):[] for config in configs}
    for ep in range(episodes):
        gen=torch.Generator(device="cpu").manual_seed(seed+7919+ep)
        order=torch.randperm(num,generator=gen).tolist()
        train_means, test_x, test_y=[],[],[]
        for new_id,old_id in enumerate(order):
            pool=x[y==old_id]
            if len(pool)<6:
                raise ValueError("Pseudo validation needs >=6 base training images per class")
            perm=torch.randperm(len(pool),generator=gen).to(x.device)
            holdout=min(20,len(pool)-5,max(1,len(pool)//5))
            val=pool[perm[:holdout]]
            train=pool[perm[holdout:]]
            if new_id>=base_n:
                train=train[:5]
            train_means.append(unit(train.mean(0,keepdim=True)))
            test_x.append(val)
            test_y.append(torch.full((len(val),),new_id,device=x.device,dtype=torch.long))
        te=t[order]
        ve=torch.cat(train_means)
        vb=ve[:base_n]
        g=(vb-te[:base_n]).mean(0,keepdim=True)
        if cfg.TRAINER.BiMC.VISION_CALIBRATION:
            ve=torch.cat((vb,model.soft_calibration(vb,ve[base_n:])),dim=0)
        endpoints=[base_n]+list(range(base_n+way,num,way))+[num]
        episode_scores={focus_id(config):[] for config in configs}
        for end in endpoints:
            z=torch.cat(test_x[:end])
            labels=torch.cat(test_y[:end])
            for config,k,score in focus_scores(z,te[:end],ve[:end],g,w,configs):
                episode_scores[focus_id(config)].append(100*float((score.argmax(-1)==labels).float().mean()))
        for cid,acc in episode_scores.items():
            totals[cid].append({"A_base":acc[0],"A_navg":sum(acc[1:])/len(acc[1:]),
                                "A_avg":sum(acc)/len(acc)})
    val_rows=[]
    for config in configs:
        cid=focus_id(config)
        record={"config_id":cid,**config,"episodes":episodes}
        for metric in ("A_base","A_navg","A_avg"):
            values=[row[metric] for row in totals[cid]]
            record[metric]=sum(values)/len(values)
        val_rows.append(record)
    val_rows.sort(key=lambda row:(-row["A_avg"],-row["A_navg"],row["config_id"]))
    selected=next(config for config in configs if focus_id(config)==val_rows[0]["config_id"])
    return selected,val_rows


def energy_diagnostic(x,y,t,seed,repeats):
    """Independent base train reference vs repeated disjoint 5-shot draws."""
    x=unit(x)
    y=y.reshape(-1).to(x.device)
    q=span_basis(t)
    gen=torch.Generator(device="cpu").manual_seed(seed+9271)
    means, pools, refs=[],[],[]
    for cls in range(len(t)):
        pool=x[y==cls]
        if len(pool)<10:
            raise ValueError("M22 requires >=10 base examples per class")
        idx=torch.randperm(len(pool),generator=gen).to(x.device)
        nref=max(5,len(pool)//2)
        ref=pool[idx[:nref]]
        sample=pool[idx[nref:]]
        means.append(unit(ref.mean(0,keepdim=True)))
        pools.append(sample)
        refs.append(ref)
    vref=torch.cat(means)
    gap=(vref-t).mean(0,keepdim=True)
    result=[]
    for name,transform in (("inside",lambda a:project(a,q)),("outside",lambda a:a-project(a,q))):
        vpart=transform(vref)
        residual=transform(vref-t-gap)
        centered=vpart-vpart.mean(0,keepdim=True)
        between=float(centered.square().sum(-1).mean())
        within=float(torch.stack([transform(ref-ref.mean(0)).square().sum(-1).mean() for ref in refs]).mean())
        errors=[]
        for _ in range(repeats):
            means5=torch.cat([unit(pool[torch.randperm(len(pool),generator=gen)[:5].to(x.device)].mean(0,keepdim=True)) for pool in pools])
            errors.append(float(transform(means5-vref).square().sum(-1).mean()))
        result.append({"component":name,"rank":q.shape[1],"repeats":repeats,
                       "reference_between_energy":between,"reference_within_energy":within,
                       "fisher_trace_ratio":between/max(within,1e-12),
                       "reference_residual_energy":float(residual.square().sum(-1).mean()),
                       "five_shot_error":sum(errors)/len(errors),
                       "error_over_between":(sum(errors)/len(errors))/max(between,1e-12)})
    return result


def covariance_scores(z,v,cov):
    # Algebraically equivalent to the official negative Mahalanobis metric,
    # without constructing an N x N matrix per class.
    inv=torch.linalg.pinv(cov.float())
    inv=(inv+inv.T)*.5
    return 2*(z@inv)@v.T-(z@inv*z).sum(-1,keepdim=True)-(v@inv*v).sum(-1)[None,:]


def description_scores(z,features,labels,num_classes):
    labels=labels.to(z.device).reshape(-1)
    features=features.to(z.device).float()
    out=[]
    for cls in range(num_classes):
        f=features[labels==cls]
        if not len(f):
            raise ValueError("Missing class descriptions")
        out.append((z@f.T).max(dim=1).values)
    return torch.stack(out,dim=1)


def masked_ensemble(core,cov,nn,base,alpha):
    p=core.softmax(-1)
    pc=(cov/512.).softmax(-1)
    pn=nn.softmax(-1)
    return torch.cat((alpha*p[:,:base]+(1-alpha)*pc[:,:base],
                      alpha*p[:,base:]+(1-alpha)*pn[:,base:]),dim=1)


def pair_diagnostic(s0,s1,y,base):
    p0,p1=s0.argmax(-1),s1.argmax(-1)
    result=[]
    for name,mask in (("all",torch.ones_like(y,dtype=torch.bool)),("base",y<base),("novel",y>=base)):
        n=int(mask.sum())
        if not n:
            continue
        a,b=p0[mask]==y[mask],p1[mask]==y[mask]
        result.append({"group":name,"n":n,"acc0":100*float(a.float().mean()),
                       "acc1":100*float(b.float().mean()),
                       "both_correct_pct":100*float((a&b).float().mean()),
                       "both_wrong_pct":100*float((~a&~b).float().mean()),
                       "corrected_pct":100*float((~a&b).float().mean()),
                       "broken_pct":100*float((a&~b).float().mean()),
                       "disagree_pct":100*float((p0[mask]!=p1[mask]).float().mean()),
                       "oracle_acc":100*float((a|b).float().mean())})
    return result


def margin_diagnostic(z,p0,p1,y,base):
    s0=z@unit(p0).T
    s1=z@unit(p1).T
    pred0,pred1=s0.argmax(-1),s1.argmax(-1)
    correct0,correct1=pred0==y,pred1==y
    # Fixed competitor: strongest wrong class after calibration, same index
    # for all terms, so the numerator/normalization decomposition is exact.
    wrong=s1.clone()
    wrong.scatter_(1,y[:,None],-torch.inf)
    competitor=wrong.argmax(-1)
    def margin(s):
        return s.gather(1,y[:,None]).flatten()-s.gather(1,competitor[:,None]).flatten()
    raw0=z@p0.T
    raw1=z@p1.T
    fixed=raw1/p0.norm(dim=-1).clamp_min(1e-12)[None,:]
    movement=margin(fixed)-margin(s0)
    normalization=margin(s1)-margin(fixed)
    out=[]
    for group,mask in (("all",torch.ones_like(y,dtype=torch.bool)),("base",y<base),("novel",y>=base)):
        for transition,m in (("broken",correct0&~correct1),("corrected",~correct0&correct1),
                             ("both_correct",correct0&correct1),("both_wrong",~correct0&~correct1)):
            sel=mask&m
            if not sel.any():
                continue
            out.append({"group":group,"transition":transition,"count":int(sel.sum()),
                        "true_score_before":float(s0.gather(1,y[:,None]).flatten()[sel].mean()),
                        "true_score_after":float(s1.gather(1,y[:,None]).flatten()[sel].mean()),
                        "competitor_score_before":float(s0.gather(1,competitor[:,None]).flatten()[sel].mean()),
                        "competitor_score_after":float(s1.gather(1,competitor[:,None]).flatten()[sel].mean()),
                        "margin_before":float(margin(s0)[sel].mean()),
                        "margin_after":float(margin(s1)[sel].mean()),
                        "margin_change_movement":float(movement[sel].mean()),
                        "margin_change_normalization":float(normalization[sel].mean())})
    return out


# M25-M28: single-classifier replacements, not BiMC ensemble extensions.
def distribution_prior(x,y,ids):
    """Base-only pooled within-class covariance and per-class support counts."""
    x=unit(x)
    y=y.to(x.device).reshape(-1)
    counts=[]
    scatter=x.new_zeros((x.shape[1],x.shape[1]))
    dof=0
    for cls in ids:
        xc=x[y==int(cls)]
        if not len(xc):
            raise ValueError("Missing class in support")
        counts.append(len(xc))
        centered=xc-xc.mean(0)
        scatter+=centered.T@centered
        dof+=len(xc)-1
    return scatter/max(dof,1),x.new_tensor(counts)


def distribution_counts(y,ids,device):
    y=y.to(device).reshape(-1)
    counts=torch.stack([(y==int(cls)).sum() for cls in ids]).float()
    if (counts<1).any():
        raise ValueError("Missing class in support")
    return counts


def residual_visual_basis(q,base_v,extra):
    """Add directions of frozen base visual class means outside current text span."""
    if not extra or q.shape[1]==q.shape[0]:
        return q
    a=base_v-base_v.mean(0,keepdim=True)
    r=a-project(a,q)
    _,s,vh=torch.linalg.svd(r,full_matrices=False)
    rank=int((s>a.norm().clamp_min(1e-8)*1e-6).sum())
    k=min(extra,rank,q.shape[0]-q.shape[1])
    if not k:
        return q
    basis=vh[:k].T
    basis=basis-q@(q.T@basis)
    basis,_=torch.linalg.qr(basis,mode="reduced")
    return torch.cat((q,basis),dim=1)


def random_residual_basis(q,extra,seed):
    k=min(extra,q.shape[0]-q.shape[1])
    if k<=0:
        return q
    gen=torch.Generator(device="cpu").manual_seed(seed+25031)
    a=torch.randn(q.shape[0],k,generator=gen).to(q.device)
    a=a-q@(q.T@a)
    basis,_=torch.linalg.qr(a,mode="reduced")
    return torch.cat((q,basis),dim=1)


def reliability_visual_proto(t,v,g,q,cov,counts,base,strength,mode="block"):
    """Empirical residual shrinkage toward text + shared gap, not BiMC beta fusion.
    Base prototypes stay visual and unchanged. Pooled trace/count is an
    approximate estimation-noise proxy after normalization/visual calibration.
    Base residual energy estimates prior signal; no test labels are used.
    """
    r=v-t-g
    rin=project(r,q)
    rout=r-rin
    trace=cov.trace().clamp_min(0)
    trace_in=torch.minimum((q*(cov@q)).sum().clamp_min(0),trace)
    trace_out=(trace-trace_in).clamp_min(0)
    def factor(component,noise):
        signal=component[:base].square().sum(-1).mean()
        signal=(signal-noise*(1/counts[:base]).mean()).clamp_min(1e-10)
        return signal/(signal+strength*noise/counts.clamp_min(1))
    if mode=="isotropic":
        si=so=factor(r,trace)
    else:
        si=factor(rin,trace_in)
        so=factor(rout,trace_out)
    si=si.clone()
    so=so.clone()
    si[:base]=1.
    so[:base]=1.
    p=t+g+si[:,None]*rin+so[:,None]*rout
    p[:base]=v[:base]
    return p,si,so


def covariance_spectrum(cov,q=None):
    """Full covariance or block diagonal covariance in semantic/complement space."""
    cov=(cov+cov.T)*.5
    if q is None:
        eigen,basis=torch.linalg.eigh(cov)
        return basis,eigen.clamp_min(0),cov.shape[0]
    basis=torch.linalg.qr(q,mode="complete")[0]
    k=q.shape[1]
    blocks,vals=[],[]
    for b in (basis[:,:k],basis[:,k:]):
        if b.shape[1]==0:
            continue
        block=b.T@cov@b
        eigen,u=torch.linalg.eigh((block+block.T)*.5)
        blocks.append(b@u)
        vals.append(eigen.clamp_min(0))
    return torch.cat(blocks,dim=1),torch.cat(vals),k


def distribution_metric(z,p,spectrum,ridge,complement=1.):
    """ONE cosine metric after a shared linear transform; no score fusion."""
    basis,values,k=spectrum
    scale=values.mean().clamp_min(1e-10)
    weights=((1-ridge)*values+ridge*scale).clamp_min(1e-10).rsqrt()
    weights=weights.clone()
    weights[k:]*=complement
    return unit((z@basis)*weights)@unit((p@basis)*weights).T


def distribution_candidates():
    result=[]
    for extra in (16,32):
        for retain in (0.,.25,.5):
            result.append(("m25",{"extra":extra,"retain":retain}))
    for strength in (.5,1.,2.,4.):
        result.append(("m26",{"strength":strength}))
    for ridge in (.1,.5,.9):
        result.append(("m27",{"ridge":ridge}))
    for strength in (1.,4.):
        for ridge in (.1,.5):
            for retain in (.25,.5):
                result.append(("m28",{"extra":32,"strength":strength,"ridge":ridge,"retain":retain}))
    return result


def distribution_id(params):
    return "|".join("%s=%s"%(k,params[k]) for k in sorted(params)) or "fixed"


def distribution_scores(z,t,v,g,w,counts,base,cov,cap,candidates,seed,controls=False):
    qfull=span_basis(t)
    q=qfull[:,:min(cap,qfull.shape[1])]
    core=(1-w)*t+w*v
    hybrids,spectra,denoised={}, {}, {}
    def hybrid(extra):
        if extra not in hybrids:
            hybrids[extra]=residual_visual_basis(q,v[:base],extra)
        return hybrids[extra]
    def shrunk(strength,mode="block"):
        key=(strength,mode)
        if key not in denoised:
            denoised[key]=reliability_visual_proto(t,v,g,q,cov,counts,base,strength,mode)
        return denoised[key]
    def spec(extra,global_metric=False):
        key="global" if global_metric else extra
        if key not in spectra:
            spectra[key]=covariance_spectrum(cov,None if global_metric else (q if extra==0 else hybrid(extra)))
        return spectra[key]
    def space_score(p,basis,retain):
        return soft_projection_scores(z,p,basis,retain)
    for family,params in candidates:
        if family=="m25":
            ex,retain=params["extra"],params["retain"]
            h=hybrid(ex)
            yield "m25_hybrid_single",params,space_score(v,h,retain),v,{"rank":h.shape[1]}
            if controls:
                random_q=random_residual_basis(q,h.shape[1]-q.shape[1],seed)
                yield "m25_text_only",params,space_score(v,q,retain),v,{"rank":q.shape[1]}
                yield "m25_random_rank_control",params,space_score(v,random_q,retain),v,{"rank":random_q.shape[1]}
                same_rank=qfull[:,:min(h.shape[1],qfull.shape[1])]
                yield "m25_text_rank_control",params,space_score(v,same_rank,retain),v,{"rank":same_rank.shape[1]}
                yield "m25_original_fusion_control",params,space_score(core,h,retain),core,{"rank":h.shape[1]}
        elif family=="m26":
            strength=params["strength"]
            p,si,so=shrunk(strength)
            meta={"rank":q.shape[1],"mean_shrink_in_base":float(si[:base].mean()),
                  "mean_shrink_out_base":float(so[:base].mean()),
                  "mean_shrink_in_novel":float(si[base:].mean()) if len(t)>base else None,
                  "mean_shrink_out_novel":float(so[base:].mean()) if len(t)>base else None}
            yield "m26_reliability_single",params,z@unit(p).T,p,meta
            if controls:
                pi,_,_=shrunk(strength,"isotropic")
                yield "m26_isotropic_control",params,z@unit(pi).T,pi,{"rank":q.shape[1]}
                r=v-t-g
                fixed=t+g+project(r,q)+.5*(r-project(r,q))
                novel_fixed=fixed.clone()
                novel_fixed[:base]=v[:base]
                yield "m26_uniform_fixed_control",params,z@unit(fixed).T,fixed,{"rank":q.shape[1]}
                yield "m26_novel_only_fixed_control",params,z@unit(novel_fixed).T,novel_fixed,{"rank":q.shape[1]}
                # Same reliability factors with original beta mixing; diagnostic only.
                fused=(1-w)*t+w*p
                yield "m26_original_fusion_control",params,z@unit(fused).T,fused,meta
        elif family=="m27":
            ridge=params["ridge"]
            yield "m27_block_covariance_single",params,distribution_metric(z,v,spec(0),ridge),v,{"rank":q.shape[1]}
            if controls:
                yield "m27_global_covariance_control",params,distribution_metric(z,v,spec(0,True),ridge),v,{"rank":v.shape[1]}
                yield "m27_original_fusion_control",params,distribution_metric(z,core,spec(0),ridge),core,{"rank":q.shape[1]}
        elif family=="m28":
            ex,strength,ridge,retain=params["extra"],params["strength"],params["ridge"],params["retain"]
            p,si,so=shrunk(strength)
            h=hybrid(ex)
            yield "m28_joint_single",params,distribution_metric(z,p,spec(ex),ridge,retain),p,{"rank":h.shape[1]}
            if controls:
                # Matched 2x2x2 ablations: semantic vs hybrid space, visual vs
                # reliability prototype, unweighted vs covariance metric.
                # Same retain/ridge/strength across all eight configurations.
                for use_hybrid in (False,True):
                    for use_denoise in (False,True):
                        for use_metric in (False,True):
                            name="m28_ablation_h%d_d%d_c%d"%(use_hybrid,use_denoise,use_metric)
                            proto=p if use_denoise else v
                            basis=h if use_hybrid else q
                            score=(distribution_metric(z,proto,spec(ex if use_hybrid else 0),ridge,retain)
                                   if use_metric else space_score(proto,basis,retain))
                            yield name,params,score,proto,{"rank":basis.shape[1]}
                yield "m28_original_fusion_control",params,distribution_metric(z,core,spec(ex),ridge,retain),core,{"rank":h.shape[1]}


def distribution_validate(x,y,t,w,model,cfg,seed,episodes,way,cap,candidates):
    """Base TRAIN only pseudo-FSCIL; priors estimated from pseudo-base train."""
    x=unit(x)
    y=y.to(x.device).reshape(-1)
    num=len(t)
    nb=max(1,min(num-1,int(.6*num)))
    totals={(family,distribution_id(params)):[] for family,params in candidates}
    family_by_name={"m25_hybrid_single":"m25","m26_reliability_single":"m26",
                    "m27_block_covariance_single":"m27","m28_joint_single":"m28"}
    for ep in range(episodes):
        gen=torch.Generator(device="cpu").manual_seed(seed+28101+ep)
        order=torch.randperm(num,generator=gen).tolist()
        train_x,train_y,means,counts,test_x,test_y=[],[],[],[],[],[]
        for new,old in enumerate(order):
            pool=x[y==old]
            if len(pool)<6:
                raise ValueError("Validation needs >=6 training samples per class")
            perm=torch.randperm(len(pool),generator=gen).to(x.device)
            holdout=min(20,len(pool)-5,max(1,len(pool)//5))
            val=pool[perm[:holdout]]
            train=pool[perm[holdout:]]
            if new>=nb:
                train=train[:5]
            else:
                train_x.append(train)
                train_y.append(torch.full((len(train),),new,device=x.device,dtype=torch.long))
            counts.append(len(train))
            means.append(unit(train.mean(0,keepdim=True)))
            test_x.append(val)
            test_y.append(torch.full((len(val),),new,device=x.device,dtype=torch.long))
        cov,_=distribution_prior(torch.cat(train_x),torch.cat(train_y),range(nb))
        te=t[order]
        ve=torch.cat(means)
        if cfg.TRAINER.BiMC.VISION_CALIBRATION:
            ve=torch.cat((ve[:nb],model.soft_calibration(ve[:nb],ve[nb:])),0)
        g=(ve[:nb]-te[:nb]).mean(0,keepdim=True)
        ns=x.new_tensor(counts)
        steps=[nb]+list(range(nb+way,num,way))+[num]
        scores={(family,distribution_id(params)):[] for family,params in candidates}
        for end in steps:
            z=torch.cat(test_x[:end])
            labels=torch.cat(test_y[:end])
            for name,params,score,_,_ in distribution_scores(z,te[:end],ve[:end],g,w,ns[:end],nb,cov,cap,candidates,seed):
                scores[(family_by_name[name],distribution_id(params))].append(
                    100*float((score.argmax(-1)==labels).float().mean()))
        for key,acc in scores.items():
            totals[key].append((acc[0],sum(acc[1:])/len(acc[1:]),sum(acc)/len(acc)))
        print("Distribution pseudo-validation episode",ep+1,"/",episodes,flush=True)
    rows,selected=[],[]
    for family,params in candidates:
        arr=totals[(family,distribution_id(params))]
        rows.append({"family":family,"config_id":distribution_id(params),**params,
                     "A_base":sum(a[0] for a in arr)/len(arr),
                     "A_navg":sum(a[1] for a in arr)/len(arr),
                     "A_avg":sum(a[2] for a in arr)/len(arr)})
    rows.sort(key=lambda r:(r["family"],-r["A_avg"],-r["A_navg"],r["config_id"]))
    for family in sorted(set(f for f,p in candidates)):
        best=next(row for row in rows if row["family"]==family)
        selected.append(next((f,p) for f,p in candidates if f==family and distribution_id(p)==best["config_id"]))
    return selected,rows


def self_test():
    torch.manual_seed(7)
    t, v, z = unit(torch.randn(6, 12)), unit(torch.randn(6, 12)), unit(torch.randn(20, 12))
    g = (v[:3]-t[:3]).mean(0, keepdim=True)
    _, r = components(t, v, g)
    torch.testing.assert_close(classifier(t, g, r, 1, 1), v)
    torch.testing.assert_close(classifier(t, g, r, .4, .4), .6*t+.4*v)
    # Identical shared additive term cancels from raw dot-product rankings.
    a, b = z @ t.T, z @ classifier(t, g, r, .7, 0).T
    torch.testing.assert_close(b-a, (z@g.T).expand_as(a)*.7, atol=1e-6, rtol=1e-5)
    stats = gap_stats(t[:3], v[:3], g)
    assert abs(stats["fixed_base_cross_term"]) < 1e-5
    assert 0 <= stats["own_mean_energy_ratio"] <= 1.000001
    q = span_basis(t)
    torch.testing.assert_close(q.T@q,torch.eye(q.shape[1]),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(projected_scores(z,v,q),unit((z@q)@q.T)@unit((v@q)@q.T).T,atol=1e-5,rtol=1e-5)
    pca = base_pca_basis(z)
    torch.testing.assert_close(pca.T@pca,torch.eye(12),atol=1e-5,rtol=1e-5)
    random_q = random_bases(12,2,7,z.device)
    torch.testing.assert_close(random_q[0].T@random_q[0],torch.eye(12),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(projected_scores(z,v,random_q[0]),z@v.T,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(soft_projection_scores(z,v,q,0.),projected_scores(z,v,q),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(soft_projection_scores(z,v,q,1.),z@v.T,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(weighted_projection_scores(z,v,q,torch.ones(q.shape[1])),
                               projected_scores(z,v,q),atol=1e-5,rtol=1e-5)
    means, within = base_discriminant_stats(z,torch.arange(len(z))%4)
    assert torch.isfinite(fisher_weights(q,means,within,.5)).all()
    anchor = span_basis(t[:3])
    expanded = append_semantic_directions(anchor,t[3:],2)
    assert expanded.shape[1] == 5
    torch.testing.assert_close(expanded[:,:3],anchor)
    torch.testing.assert_close(expanded.T@expanded,torch.eye(5),atol=1e-5,rtol=1e-5)
    assert append_semantic_directions(anchor,t[:3],2).shape[1] == 3
    torch.testing.assert_close(split_offset_proto(t,g,r,q,.4,.4,.4),.6*t+.4*v,atol=1e-6,rtol=1e-5)
    qb=hard_graph_basis(t,2)
    torch.testing.assert_close(qb.T@qb,torch.eye(qb.shape[1]),atol=1e-5,rtol=1e-5)
    local=local_bases(t,3)
    local_score=local_projected_scores(z,v,local,2)
    assert local_score.shape==(len(z),len(v))
    for j in range(len(v)):
        torch.testing.assert_close(local_score[:,j],projected_scores(z,v[j:j+1],local[j,:,:2]).flatten(),atol=1e-5,rtol=1e-5)
    counts,traces=support_summary(z,torch.arange(len(z))%4,range(4))
    assert (counts==5).all() and (traces>=0).all()
    risk=prototype_risk(counts,traces,traces.mean())
    assert torch.isfinite(relative_gate(risk,risk.median())).all()
    torch.testing.assert_close(coverage_gap(t,q),torch.zeros(len(t)),atol=1e-6,rtol=0)
    # Regression guard: a conditional local assignment must not shadow project().
    assert "project" not in run.__code__.co_varnames + run.__code__.co_cellvars
    # Fixed config aggregation: different actual ranks can share a rank-cap ID.
    toy=[{"experiment":"m20","metric":"cosine","config_id":"cap=64","rank":k,
          "session":i,"all_acc":a} for i,(k,a) in enumerate([(60,80.),(64,70.),(64,60.)])]
    summary=summarize_rows(toy,3)
    assert len(summary)==1 and summary[0]["complete"]
    assert summary[0]["A_base"]==80. and summary[0]["A_navg"]==65. and summary[0]["A_avg"]==70.
    assert not summarize_rows(toy[:2],3)[0]["complete"]
    assert not summarize_rows(toy+[toy[0]],3)
    configs=[{"rank_cap":4,"rho":1.,"alpha":0.},{"rank_cap":4,"rho":1.,"alpha":1.}]
    test_scores=list(focus_scores(z,t,v,g,.4,configs))
    torch.testing.assert_close(test_scores[0][2],z@unit(.6*t+.4*v).T,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(test_scores[1][2],projected_scores(z,v,span_basis(t)[:,:4]),atol=1e-6,rtol=1e-5)
    cov=torch.eye(z.shape[1])
    torch.testing.assert_close(covariance_scores(z,v,cov),-(z[:,None,:]-v[None,:,:]).square().sum(-1),atol=1e-5,rtol=1e-5)
    labels=torch.arange(len(v),device=v.device)
    torch.testing.assert_close(description_scores(z,v,labels,len(v)),z@v.T,atol=1e-6,rtol=1e-5)
    score=z@v.T
    torch.testing.assert_close(masked_ensemble(score,score,score,3,1.),score.softmax(-1))
    pair=pair_diagnostic(score,score,torch.arange(len(z))%len(v),3)[0]
    assert pair["disagree_pct"]==0 and pair["oracle_acc"]==pair["acc0"]
    diag=margin_diagnostic(z,v,v,torch.arange(len(z))%len(v),3)
    assert all(abs(row["margin_change_movement"]+row["margin_change_normalization"])<1e-6 for row in diag)
    # M25-M28: orthogonal hybrid, exact base preservation, isotropic limit,
    # and finite single-score output; candidate predictions independent of beta.
    cov=torch.eye(z.shape[1])*.05
    counts=torch.tensor([100.,100.,100.,5.,5.,5.])
    qq=span_basis(t)
    h=residual_visual_basis(qq,v[:3],2)
    torch.testing.assert_close(h.T@h,torch.eye(h.shape[1]),atol=1e-5,rtol=1e-5)
    p,si,so=reliability_visual_proto(t,v,g,qq,cov,counts,3,1.)
    torch.testing.assert_close(p[:3],v[:3])
    assert ((si>=0)&(si<=1)&(so>=0)&(so<=1)).all()
    torch.testing.assert_close(distribution_metric(z,v,covariance_spectrum(cov,qq),.5),z@v.T,atol=1e-5,rtol=1e-5)
    selected=[("m25",{"extra":2,"retain":.25}),("m26",{"strength":1.}),
              ("m27",{"ridge":.5}),("m28",{"extra":2,"strength":1.,"ridge":.5,"retain":.25})]
    one=list(distribution_scores(z,t,v,g,.4,counts,3,cov,4,selected,7,controls=False))
    two=list(distribution_scores(z,t,v,g,.8,counts,3,cov,4,selected,7,controls=False))
    for a,b in zip(one,two):
        torch.testing.assert_close(a[2],b[2])
    for _,_,score,_,_ in distribution_scores(z,t,v,g,.4,counts,3,cov,4,selected,7,controls=True):
        assert score.shape==(len(z),len(v)) and torch.isfinite(score).all()
    print("Synthetic decomposition, subspace, M9-M28 and metric checks passed.")


@torch.no_grad()
def run(args):
    import numpy as np
    from main import setup_cfg
    from utils.util import set_gpu, set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC

    cfg = setup_cfg(args.data_cfg, args.train_cfg)
    seed = cfg.SEED if args.seed is None else args.seed
    set_seed(seed)
    set_gpu(cfg.DEVICE.GPU_ID)
    dm = DatasetManager(cfg)
    model = BiMC(cfg, dm.template, cfg.DEVICE.DEVICE_NAME).eval()
    suites = set(args.suite.split(","))
    improvements = {"m9","m10","m11","m12","m13"}
    advanced = {"m14","m15","m16","m17","m18","m19"}
    focused={"m20","m21"}
    diagnostic={"m22","m23","m24"}
    dist_suites={"m25","m26","m27","m28"}
    if "distribution" in suites:
        suites=(suites-{"distribution"})|dist_suites
    if args.dist_rank<1:
        raise ValueError("dist_rank must be positive")
    if "diagnose" in suites:
        suites=(suites-{"diagnose"})|diagnostic
    if args.diag_repeats<1 or args.diag_rank<1 or not 0<=args.diag_rho<=1 or not 0<=args.diag_alpha<=1:
        raise ValueError("Invalid diagnostic parameters")
    if "focus" in suites:
        suites=(suites-{"focus"})|focused
    caps=[]
    for value in args.focus_caps.split(","):
        value=value.strip()
        cap="full" if value=="full" else int(value)
        if cap!="full" and cap<1:
            raise ValueError("Focus rank caps must be positive or full")
        if cap not in caps:
            caps.append(cap)
    configs=list(focus_configs(caps))
    if not configs or args.val_episodes<1:
        raise ValueError("Non-empty focus caps and positive validation episodes required")
    if "advanced" in suites:
        suites=(suites-{"advanced"})|advanced
    if "improve" in suites:
        suites = (suites-{"improve"}) | improvements
    if "all" in suites:
        suites = {"alignment","residual","query","subspace","normalization"} | improvements | advanced | focused | diagnostic | dist_suites
    if not suites <= ({"alignment","residual","query","subspace","normalization"} | improvements | advanced | focused | diagnostic | dist_suites) or not suites:
        raise ValueError("Unknown suite; use alignment,residual,query,subspace,normalization,m9-m28,improve,advanced,focus,diagnose,distribution or all")
    budgets = sorted(set(int(x) for x in args.budgets.split(",")))
    if min(budgets)<1 or not 0<args.anchor_fraction<=1:
        raise ValueError("positive budgets and anchor_fraction in (0,1] required")
    improve_grid = sorted(set(float(x) for x in args.improve_grid.split(",")) | {0.,1.})
    if any(not 0<=x<=1 for x in improve_grid):
        raise ValueError("improve_grid values must be in [0,1]")
    ranks = sorted(set(int(x) for x in args.ranks.split(",")))
    if min(ranks) < 1 or args.random_repeats < 1:
        raise ValueError("ranks and random_repeats must be positive")
    grid = sorted(set(float(x) for x in args.grid.split(",")) | {0., 1.})
    if any(not 0 <= x <= 1 for x in grid):
        raise ValueError("grid values must be in [0,1]")
    beta = float(cfg.DATASET.BETA)
    if not 0 <= beta <= 1:
        raise ValueError("DATASET.BETA must be in [0,1]")
    w = 1-beta
    base = len(dm.class_index_in_task[0])
    out = Path(args.output) / cfg.DATASET.NAME / ("seed_%s_%s" % (seed, datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True, exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)), encoding="utf-8")
    rows, gaps, classes = [], [], []
    ts, vs = [], []
    g = None
    q_base = pca_base = rand = None
    subspace_rows, norm_rows, improve_rows = [], [], []
    base_means = base_within = None
    history = {}
    history_initial = {}
    advanced_rows, support_rows = [], []
    count_bank, trace_bank = [], []
    risk_prior = None
    selected_config=None
    focus_rows=[]
    expected_sessions=len(dm.class_index_in_task)
    energy_rows, margin_rows, pair_rows=[],[],[]
    cov_sum=None
    description_bank,description_label_bank=[],[]
    dist_counts=[]
    dist_cov=None
    dist_selected=[]
    dist_rows=[]

    for session, ids in enumerate(dm.class_index_in_task):
        ids = np.asarray(ids)
        start = sum(len(x) for x in ts)
        if not np.array_equal(ids, np.arange(start, start+len(ids))):
            raise RuntimeError("Expected contiguous class IDs in BiMC class order")
        names = np.asarray(dm.class_names)[ids]
        support = dm.get_dataloader(session, source="train", mode="test", accumulate_past=False)
        st = model.build_task_statistics(names, support, class_index=ids,
                                         calibrate_novel_vision_proto=cfg.TRAINER.BiMC.VISION_CALIBRATION)
        if not torch.equal(torch.unique(st["images_targets"]).cpu(), torch.as_tensor(ids)):
            raise RuntimeError("Support class IDs do not match prototype order")
        lam = cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        # Keep exact BiMC text mixture before final normalization.
        t_new = ((1-lam)*st["text_features"].float()+lam*st["description_proto"].float())
        v_new = st["image_proto"].float()
        ts.append(t_new)
        vs.append(v_new)
        if session == 0:
            if "subspace" in suites or "m13" in suites or suites & advanced:
                q_base = span_basis(t_new)
            if "subspace" in suites:
                pca_base = base_pca_basis(st["images_features"])
                rand = random_bases(t_new.shape[1],args.random_repeats,seed+17381,t_new.device)
            if "m11" in suites:
                base_means, base_within = base_discriminant_stats(st["images_features"],st["images_targets"])
        if suites & {"m17","m19"}:
            count,trace=support_summary(st["images_features"],st["images_targets"],ids)
            count_bank.append(count.to(t_new.device))
            trace_bank.append(trace.to(t_new.device))
            if session==0:
                risk_prior=trace_bank[0].mean().clamp_min(1e-8)
        if session==0 and "m21" in suites:
            way=len(dm.class_index_in_task[1]) if expected_sessions>1 else 5
            selected_config,val_rows=pseudo_validate(st["images_features"],st["images_targets"],
                t_new,w,configs,model,cfg,seed,args.val_episodes,way)
            write_csv(out/"pseudo_validation.csv",val_rows)
            (out/"selected_config.json").write_text(json.dumps(
                {"selection_metric":"pseudo_validation_A_avg","selected":selected_config,
                 "validation":val_rows[0]},indent=2),encoding="utf-8")
            print("M21 selected using BASE TRAIN ONLY:",selected_config,val_rows[0],flush=True)
        if session==0 and "m22" in suites:
            energy_rows=energy_diagnostic(st["images_features"],st["images_targets"],t_new,seed,args.diag_repeats)
            write_csv(out/"m22_energy.csv",energy_rows)
        if "m24" in suites or suites & dist_suites:
            cov_current=st["cov_image"].float()*len(ids)
            cov_sum=cov_current if cov_sum is None else cov_sum+cov_current
            description_bank.append(st["description_features"].float())
            description_label_bank.append(st["description_targets"])
        if suites & dist_suites:
            dist_counts.append(distribution_counts(st["images_targets"],ids,t_new.device))
            if session==0:
                dist_cov,_=distribution_prior(st["images_features"],st["images_targets"],ids)
                candidates=[(family,params) for family,params in distribution_candidates() if family in suites]
                way=len(dm.class_index_in_task[1]) if expected_sessions>1 else 5
                dist_selected,val=distribution_validate(st["images_features"],st["images_targets"],
                    t_new,w,model,cfg,seed,args.val_episodes,way,args.dist_rank,candidates)
                write_csv(out/"distribution_validation.csv",val)
                (out/"distribution_selected.json").write_text(json.dumps(
                    {"selection_metric":"base_train_pseudo_A_avg","rank_cap":args.dist_rank,
                     "selected":dict(dist_selected),"candidate_ensemble":False,
                     "candidate_bimc_beta_fusion":False},indent=2),encoding="utf-8")
                print("M25-M28 selected on base train ONLY:",dist_selected,flush=True)
        del st, support
        t, v = torch.cat(ts), torch.cat(vs)
        if g is None:
            g = (v-t).mean(0, keepdim=True)
        _, r = components(t, v, g)
        # Reuse encoded queries for every configuration in this session.
        zz, yy, flips = [], [], []
        for batch in dm.get_dataloader(session, source="test", mode="test"):
            images, y = model.parse_batch(batch)
            z = unit(model.extract_img_feature(images))
            zz.append(z)
            yy.append(y.long())
            if "query" in suites:
                flips.append(unit(model.extract_img_feature(images.flip(-1))))
        z, y = torch.cat(zz), torch.cat(yy)
        if int(y.min()) < 0 or int(y.max()) >= len(t):
            raise RuntimeError("Test label outside seen class range")
        z_aug = unit(z+torch.cat(flips)) if flips else None
        full = beta*t+w*v
        ref = (z @ unit(full).T).argmax(-1)
        current = int(ids[0])
        groups = {"seen": slice(None), "base": slice(0,base), "current": slice(current,None)}
        if session:
            groups["incremental"] = slice(base,None)
        for group, sl in groups.items():
            gaps.append({"session":session,"group":group,**gap_stats(t[sl],v[sl],g)})
        for c in range(len(t)):
            classes.append({"session":session,"class_id":c,"class_name":str(dm.class_names[c]),
                            "gap_l2":float((v[c]-t[c]).norm()),
                            "residual_l2":float(r[c].norm()),
                            "text_visual_cos":float((unit(t[c])*unit(v[c])).sum())})

        def record(name, p, score, a=None, b=None, metric="cosine", extra=None):
            pred = score.argmax(-1)
            if score.shape[1] > 1:
                target_score = score.gather(1,y[:,None]).squeeze(1)
                top = score.topk(2,dim=1)
                competitor = torch.where(top.indices[:,0]==y,top.values[:,1],top.values[:,0])
                margin = target_score-competitor
                margin_all = float(margin.mean())
                margin_base = float(margin[y<base].mean()) if (y<base).any() else None
                margin_inc = float(margin[y>=base].mean()) if (y>=base).any() else None
            else:
                margin_all = margin_base = margin_inc = None
            row = {"session":session,"experiment":name,"metric":metric,"a":a,"b":b,
                   "mean_cos_to_visual":float((unit(p)*unit(v)).sum(-1).mean()) if p is not None else None,
                   "mean_cos_to_visual_base":float((unit(p[:base])*unit(v[:base])).sum(-1).mean()) if p is not None else None,
                   "mean_cos_to_visual_incremental":float((unit(p[base:])*unit(v[base:])).sum(-1).mean()) if p is not None and session else None,
                   "mean_l2_to_visual":float((p-v).norm(dim=-1).mean()) if p is not None else None,
                   "rms_move_from_text":float((p-t).square().sum(-1).mean().sqrt()) if p is not None else None,
                   "margin_all":margin_all,"margin_base":margin_base,"margin_incremental":margin_inc,
                   "corrected_vs_bimc":int(((pred==y)&(ref!=y)).sum()),
                   "broken_vs_bimc":int(((pred!=y)&(ref==y)).sum()),
                   **rates(pred,y,base,current)}
            if extra is not None:
                row.update(extra)
            rows.append(row)
            return row

        def eval_p(name, p, a=None, b=None):
            record(name,p,z @ unit(p).T,a,b)
            if args.dot_control:
                record(name,p,z @ p.T,a,b,"dot")

        eval_p("text",t,0.,0.)
        eval_p("visual",v,1.,1.)
        eval_p("bimc_core",full,w,w)
        if "alignment" in suites:
            for k in sorted(set(grid)|{w}):
                for name,a,b in [("shared_only",k,0.),("class_only",0.,k),("full_alignment",k,k)]:
                    eval_p(name,classifier(t,g,r,a,b),a,b)
                if args.factorial:
                    for j in grid:
                        eval_p("factorial",classifier(t,g,r,k,j),k,j)
            # Match RMS displacement in the original embedding coordinates.
            # Use only support-derived g,r; never optimize coefficients on query labels.
            ng, nr = float(g.norm()), float(r.square().sum(-1).mean().sqrt())
            if min(ng,nr) > 1e-12:
                for k in grid:
                    a = k*min(ng,nr)/ng
                    b = k*min(ng,nr)/nr
                    eval_p("equal_move_shared",classifier(t,g,r,a,0.),a,0.)
                    eval_p("equal_move_class",classifier(t,g,r,0.,b),0.,b)
            # Exact consistency: full alignment at original coefficient equals BiMC core.
            torch.testing.assert_close(classifier(t,g,r,w,w),full,atol=1e-6,rtol=1e-5)
        if "residual" in suites:
            # Text-prototype span of seen classes; SVD rank recorded, not selected on test.
            _, s, vh = torch.linalg.svd(t, full_matrices=False)
            rank = int((s > s.max()*1e-6).sum())
            q = vh[:rank].T
            # Reuse the module-level projection helper; do not shadow it in run().
            zp, vp = project(z,q), project(v,q)
            zo, vo = z-zp, v-vp
            record("visual_in_text_span",None,unit(zp)@unit(vp).T,metric="cosine")
            ortho_score = unit(zo)@unit(vo).T
            record("visual_outside_text_span",None,ortho_score,metric="cosine")
            for k in grid:
                record("bimc_plus_visual_residual",None,(1-k)*(z@unit(full).T)+k*ortho_score,b=k,metric="score_mix")
            gaps.append({"session":session,"group":"text_span","rank":rank,
                         "feature_dim":t.shape[1],"visual_residual_energy":float(vo.square().sum(-1).mean()),
                         "query_residual_energy":float(zo.square().sum(-1).mean())})
        if "query" in suites:
            record("bimc_query_flip_mean",full,z_aug@unit(full).T,metric="cosine")

        if "subspace" in suites:
            # M4/M5/M6/M7: same queries and prototypes, identical projected rank.
            q_seen = span_basis(t)
            q_vis = span_basis(v)
            seen_rank, base_rank = q_seen.shape[1], q_base.shape[1]
            def sub_eval(name,q,k,rep=None):
                basis=q[:,:k]
                score=projected_scores(z,v,basis)
                row=record(name,None,score,metric="projected_cosine",
                           extra={"rank":k,"repeat":rep,"seen_rank":seen_rank,"base_rank":base_rank})
                subspace_rows.append(row)
            # All controls are matched to the actual dynamic text span rank.
            # Fixed-base text comparisons at equal rank isolate basis from dimensionality.
            sweep=sorted(set([k for k in ranks if k<=seen_rank]+[seen_rank,min(base_rank,seen_rank)]))
            for k in sweep:
                sub_eval("m6_text_seen",q_seen,k)
                sub_eval("m5_pca_base_support",pca_base,k)
                if k<=q_vis.shape[1]:
                    sub_eval("m5_visual_seen_prototypes",q_vis,k)
                if k<=base_rank:
                    sub_eval("m7_text_frozen_base",q_base,k)
                for rep,q in enumerate(rand):
                    sub_eval("m4_random",q,k,rep)
            # Explicit full-rank endpoints for the two temporal policies.
            sub_eval("m7_seen_full",q_seen,seen_rank)
            sub_eval("m7_frozen_full",q_base,base_rank)
            # Optional projected BiMC classifier: same text subspace, fused prototypes.
            for k in sweep:
                row=record("m6_bimc_projected",None,projected_scores(z,full,q_seen[:,:k]),
                           metric="projected_cosine",extra={"rank":k,"seen_rank":seen_rank,"base_rank":base_rank})
                subspace_rows.append(row)

        if "normalization" in suites:
            # M8: vary shared shift while fixing class-specific shift.
            # Raw dot ranks are invariant to a; cosine changes only via classwise norms.
            for b in sorted({0.,w,1.}):
                p0=classifier(t,g,r,0.,b)
                n0=p0.norm(dim=-1).clamp_min(1e-12)
                raw0=z@p0.T
                pred0=raw0.argmax(-1)
                cos0=(z@unit(p0).T).argmax(-1)
                for a in sorted(set(grid)|{w}):
                    p=classifier(t,g,r,a,b)
                    n=p.norm(dim=-1).clamp_min(1e-12)
                    raw=z@p.T
                    cosine=raw/n[None,:]
                    # Same numerator as cosine, but one global denominator for all classes.
                    common=raw/n.mean()
                    torch.testing.assert_close(raw-raw0,(a*(z@g.T)).expand_as(raw),atol=3e-6,rtol=1e-4)
                    for name,score in [("m8_cosine",cosine),("m8_dot",raw),
                                       ("m8_common_norm",common),("m8_fixed_class_norm",raw/n0[None,:])]:
                        row=record(name,p,score,a,b,metric=name.removeprefix("m8_"),
                                   extra={"prototype_norm_mean":float(n.mean()),
                                          "prototype_norm_std":float(n.std(unbiased=False)),
                                          "prototype_norm_cv":float(n.std(unbiased=False)/n.mean()),
                                          "flip_vs_a0_dot_pct":100*float((score.argmax(-1)!=pred0).float().mean()),
                                          "flip_vs_a0_cosine_pct":100*float((score.argmax(-1)!=cos0).float().mean())})
                        norm_rows.append(row)


        if suites & improvements:
            q_seen,s_seen = spectrum_basis(t)
            seen_rank = q_seen.shape[1]
            sweep = sorted(set([k for k in ranks if k<=seen_rank]+[seen_rank,min(base,seen_rank)]))
            bimc_score = z@unit(full).T
            def imp(name,score,**extra):
                row=record(name,None,score,metric=extra.pop("metric","cosine"),extra=extra)
                improve_rows.append(row)
            for k in sweep:
                q=q_seen[:,:k]
                for source,proto in [("visual",v),("fused",full)]:
                    proj=projected_scores(z,proto,q)
                    if "m9" in suites:
                        # Labels used only for reporting disagreement and oracle coverage.
                        # No gate or parameter is selected from the test labels.
                        p_pred=proj.argmax(-1)
                        complement={
                            "branch_disagree_pct":100*float((ref!=p_pred).float().mean()),
                            "branch_oracle_acc":100*float(((ref==y)|(p_pred==y)).float().mean())}
                        for a in improve_grid:
                            imp("m9_bimc_projected_mix",(1-a)*bimc_score+a*proj,
                                rank=k,prototype=source,alpha=a,metric="score_mix",**complement)
                    if "m10" in suites:
                        for lam in improve_grid:
                            imp("m10_soft_projection",soft_projection_scores(z,proto,q,lam),
                                rank=k,prototype=source,residual_weight=lam)
                    if "m11" in suites:
                        for power in (0.,.25,.5,1.):
                            weight=(s_seen[:k]/s_seen[0].clamp_min(1e-12)).clamp_min(.1).pow(power)
                            imp("m11_singular_weight",weighted_projection_scores(z,proto,q,weight),
                                rank=k,prototype=source,power=power)
                            weight=fisher_weights(q,base_means,base_within,power)
                            imp("m11_base_fisher_weight",weighted_projection_scores(z,proto,q,weight),
                                rank=k,prototype=source,power=power)

            if "m12" in suites:
                # Center text prototypes only when estimating the basis.
                # Query/prototype projection is linear and identical to M2.
                qc=span_basis(t-t.mean(0,keepdim=True))
                for k in sorted(set([k for k in sweep if k<=qc.shape[1]]+[qc.shape[1]])):
                    if k==0:
                        continue
                    for source,proto in [("visual",v),("fused",full)]:
                        imp("m12_centered_text",projected_scores(z,proto,qc[:,:k]),rank=k,prototype=source)
                        imp("m12_uncentered_control",projected_scores(z,proto,q_seen[:,:k]),rank=k,prototype=source)

            if "m13" in suites:
                # Fixed budget, preserve every accepted historical direction.
                # Reserve capacity for future sessions, using only known protocol length.
                for budget in budgets:
                    cap=min(budget,t.shape[1])
                    if session==0:
                        initial=min(q_base.shape[1],max(1,int(cap*args.anchor_fraction)))
                        history[budget]=q_base[:,:initial].clone()
                        history_initial[budget]=initial
                    else:
                        old=history[budget]
                        remaining_sessions=max(dm.num_tasks-1,1)
                        target=history_initial[budget]+(cap-history_initial[budget])*session//remaining_sessions
                        history[budget]=append_semantic_directions(old,t_new,max(0,target-old.shape[1]))
                    qh=history[budget]
                    k=qh.shape[1]
                    meta={"rank":k,"budget":budget,"base_anchor_rank":history_initial[budget]}
                    for source,proto in [("visual",v),("fused",full)]:
                        imp("m13_append_only",projected_scores(z,proto,qh),prototype=source,**meta)
                        if k<=seen_rank:
                            imp("m13_dynamic_matched",projected_scores(z,proto,q_seen[:,:k]),prototype=source,**meta)
                        if k<=q_base.shape[1]:
                            imp("m13_frozen_matched",projected_scores(z,proto,q_base[:,:k]),prototype=source,**meta)
                        imp("m13_frozen_anchor",projected_scores(z,proto,q_base[:,:history_initial[budget]]),
                            rank=history_initial[budget],budget=budget,base_anchor_rank=history_initial[budget],prototype=source)
        if suites & advanced:
            q_seen=span_basis(t)
            q_center=span_basis(t-t.mean(0,keepdim=True))
            q_fixed=q_seen[:,:min(64,q_seen.shape[1])]
            bimc_score=z@unit(full).T
            sweep=sorted(set(min(k,q_seen.shape[1]) for k in ranks+[64,q_seen.shape[1]]))
            coefficients=sorted({0.,.25,.5,.75,1.,w})
            def adv(name,score,p=None,**meta):
                row=record(name,p,score,metric=meta.pop("metric","cosine"),extra=meta)
                advanced_rows.append(row)
            # M14: keep shared shift at the original coefficient, vary both residual
            # components independently; additional a=0 and equal-coefficient controls.
            if "m14" in suites:
                for k in sweep:
                    q=q_seen[:,:k]
                    rin=project(r,q)
                    rout=r-rin
                    for a in sorted({0.,w}):
                        for bi in coefficients:
                            for bo in coefficients:
                                p=t+a*g+bi*rin+bo*rout
                                adv("m14_split_residual",z@unit(p).T,p,rank=k,
                                    shared_weight=a,in_weight=bi,out_weight=bo)
                    torch.testing.assert_close(t+w*g+w*rin+w*rout,full,atol=1e-6,rtol=1e-5)
            # M15: near-neighbor graph differences, with centered and uncentered
            # equal-rank controls. All-pair differences would duplicate centered SVD.
            graphs={}
            if suites & {"m15","m19"}:
                for n in (3,5,10):
                    graphs[n]=hard_graph_basis(t,n)
                    if "m15" not in suites:
                        continue
                    qg=graphs[n]
                    for k in sorted(set(min(k,qg.shape[1],q_center.shape[1]) for k in sweep)):
                        if k==0:
                            continue
                        for src,p in [("visual",v),("fused",full)]:
                            for name,q in [("m15_graph",qg),("m15_centered_control",q_center),
                                           ("m15_uncentered_control",q_seen)]:
                                adv(name,projected_scores(z,p,q[:,:k]),rank=k,
                                    neighbors=n,prototype=src)
            # M16: candidate-specific near-neighbor difference bases; rank-matched
            # global controls. No query labels determine the neighborhood or basis.
            if "m16" in suites:
                for n in (5,10,20):
                    local=local_bases(t,n)
                    if local is None or local.shape[-1]==0:
                        continue
                    for k in sorted(set(min(k,local.shape[-1],q_center.shape[1]) for k in (4,8,16))):
                        if k==0:
                            continue
                        for src,p in [("visual",v),("fused",full)]:
                            adv("m16_local",local_projected_scores(z,p,local,k),rank=k,neighbors=n,prototype=src)
                            adv("m16_global_centered_control",projected_scores(z,p,q_center[:,:k]),
                                rank=k,neighbors=n,prototype=src)
                            adv("m16_global_uncentered_control",projected_scores(z,p,q_seen[:,:k]),
                                rank=k,neighbors=n,prototype=src)
            # M17/M18: class-wise weights. Compare both monotonic directions,
            # fixed-weight controls and a count-only gate to isolate variance.
            gates={}
            if suites & {"m17","m19"}:
                counts,traces=torch.cat(count_bank),torch.cat(trace_bank)
                risk=prototype_risk(counts,traces,risk_prior)
                gates["risk"]=relative_gate(risk,risk[:base].median())
                count_risk=1/counts
                gates["count"]=relative_gate(count_risk,count_risk[:base].median())
            if suites & {"m18","m19"}:
                text_gap=coverage_gap(t,q_base)
                visual_gap=coverage_gap(v,q_base)
                # Text residuals for base classes are approximately zero by design.
                # Use bounded energy fractions directly, not unstable base ratios.
                gates["text_coverage"]=2*text_gap-1
                gates["visual_coverage"]=2*visual_gap-1
            if gates:
                for c in range(len(t)):
                    support_rows.append({"session":session,"class_id":c,
                        "class_name":str(dm.class_names[c]),
                        **({"count":float(counts[c]),"within_trace":float(traces[c]),
                            "prototype_risk":float(risk[c])} if "risk" in gates else {}),
                        **({"text_coverage_gap":float(text_gap[c]),"visual_coverage_gap":float(visual_gap[c])}
                           if "text_coverage" in gates else {})})
                for k in sorted(set(min(k,q_seen.shape[1]) for k in (32,64,128))):
                    proj=projected_scores(z,v,q_seen[:,:k])
                    for gate,h in gates.items():
                        suite="m17" if gate in ("risk","count") else "m18"
                        if suite not in suites:
                            continue
                        for a in (.2,.5):
                            for delta in (0.,.1,-.1,.2,-.2):
                                alpha=(a+delta*h).clamp(0,1)
                                adv(suite+"_adaptive_score",mix_scores(bimc_score,proj,alpha),
                                    rank=k,gate=gate,alpha=a,delta=delta,
                                    alpha_base_mean=float(alpha[:base].mean()),
                                    alpha_novel_mean=float(alpha[base:].mean()) if session else None,
                                    metric="score_mix")
                    # Prototype-only experiment, independent of M9.
                    if k==min(64,q_seen.shape[1]):
                        for gate,h in gates.items():
                            suite="m17" if gate in ("risk","count") else "m18"
                            if suite not in suites:
                                continue
                            for delta in (0.,.1,-.1,.2,-.2):
                                wc=(w+delta*h).clamp(0,1)
                                p=t+wc[:,None]*(v-t)
                                adv(suite+"_adaptive_proto",z@unit(p).T,p,gate=gate,
                                    delta=delta,visual_weight_base_mean=float(wc[:base].mean()),
                                    visual_weight_novel_mean=float(wc[base:].mean()) if session else None)
            if "m19" in suites:
                # Predeclared combinations, no per-session or test-driven selection.
                k=q_fixed.shape[1]
                proj=projected_scores(z,v,q_fixed)
                kg=min(k,graphs[5].shape[1])
                graph_score=projected_scores(z,v,graphs[5][:,:kg])
                local=local_bases(t,10)
                kl=min(8,local.shape[-1],q_center.shape[1]) if local is not None else 0
                local_score=local_projected_scores(z,v,local,kl) if kl else None
                local_control=projected_scores(z,v,q_center[:,:kl]) if kl else None
                for a in (.1,.2,.3,.5):
                    if kl:
                        adv("m19_local_mix",mix_scores(bimc_score,local_score,a),
                            rank=kl,alpha=a,metric="score_mix")
                        adv("m19_local_rank_control",mix_scores(bimc_score,local_control,a),
                            rank=kl,alpha=a,metric="score_mix")
                    adv("m19_m9_control",mix_scores(bimc_score,proj,a),rank=k,alpha=a,metric="score_mix")
                    adv("m19_graph_mix",mix_scores(bimc_score,graph_score,a),rank=kg,alpha=a,metric="score_mix")
                    adv("m19_graph_rank_control",mix_scores(bimc_score,projected_scores(z,v,q_seen[:,:kg]),a),
                        rank=kg,alpha=a,metric="score_mix")
                    for bo in (0.,.5*w,1.5*w):
                        p=split_offset_proto(t,g,r,q_fixed,w,w,bo)
                        adv("m19_split_mix",mix_scores(z@unit(p).T,proj,a),rank=k,
                            alpha=a,out_weight=bo,metric="score_mix")
                    for gate in ("risk","text_coverage"):
                        for delta in (-.1,.1):
                            alpha=(a+delta*gates[gate]).clamp(0,1)
                            adv("m19_graph_adaptive",mix_scores(bimc_score,graph_score,alpha),
                                rank=kg,alpha=a,delta=delta,gate=gate,metric="score_mix")
                # Fixed example combining M14, M15, M17/M18 for joint ablation.
                p=split_offset_proto(t,g,r,q_fixed,w,w,.5*w)
                alpha=(.2-.1*gates["risk"]+.1*gates["text_coverage"]).clamp(0,1)
                adv("m19_joint",mix_scores(z@unit(p).T,graph_score,alpha),rank=kg,
                    alpha=.2,out_weight=.5*w,metric="score_mix")
        if suites & focused:
            active=configs if "m20" in suites else [selected_config]
            for config,k,score in focus_scores(z,t,v,g,w,active):
                cid=focus_id(config)
                meta={**config,"config_id":cid,"rank":k}
                rho,alpha=config["rho"],config["alpha"]
                if "m20" in suites:
                    name=("m20_projection" if alpha==1. else "m20_bimc" if rho==1. and alpha==0.
                          else "m20_m9" if rho==1. else "m20_m14" if alpha==0. else "m20_joint")
                    row=record(name,None,score,metric="score_mix",extra=meta)
                    focus_rows.append(row)
                if "m21" in suites and cid==focus_id(selected_config):
                    row=record("m21_base_val_selected",None,score,metric="score_mix",extra=meta)
                    focus_rows.append(row)
        if suites & {"m23","m24"}:
            q=span_basis(t)
            k=min(args.diag_rank,q.shape[1])
            q=q[:,:k]
            p14=split_offset_proto(t,g,r,q,w,w,w*args.diag_rho)
            score0=z@unit(full).T
            score14=z@unit(p14).T
            projection=projected_scores(z,v,q)
            score9=mix_scores(score0,projection,args.diag_alpha)
            joint=mix_scores(score14,projection,args.diag_alpha)
            for name,score in (("diag_m14",score14),("diag_projection",projection),
                               ("diag_m9",score9),("diag_joint",joint)):
                record(name,None,score,extra={"config_id":"fixed_diagnostic","rank":k})
            if "m23" in suites:
                margin_rows.extend({"session":session,"rank":k,"rho":args.diag_rho,**row}
                                   for row in margin_diagnostic(z,full,p14,y,base))
            if "m24" in suites:
                cov=covariance_scores(z,v,cov_sum/len(t))
                nn=description_scores(z,torch.cat(description_bank),torch.cat(description_label_bank),len(t))
                ea=float(cfg.DATASET.ENSEMBLE_ALPHA)
                # Full BiMC dagger reconstructed from repository score definitions.
                dagger=masked_ensemble(score0,cov,nn,base,ea)
                # Individual masked branches isolate the original ensemble contributions.
                pc=score0.softmax(-1)
                cov_only=torch.cat((ea*pc[:,:base]+(1-ea)*(cov/512.).softmax(-1)[:,:base],pc[:,base:]),dim=1)
                nn_only=torch.cat((pc[:,:base],ea*pc[:,base:]+(1-ea)*nn.softmax(-1)[:,base:]),dim=1)
                for name,score in (("diag_bimc_dagger_fp32",dagger),("diag_bimc_cov_mask",cov_only),
                                   ("diag_bimc_nn_mask",nn_only)):
                    record(name,None,score,metric="probability")
                for name,a,b in (("core_vs_projection",score0,projection),("core_vs_m9",score0,score9),
                                 ("core_vs_m14",score0,score14),("core_vs_dagger",score0,dagger),
                                 ("dagger_vs_projection",dagger,projection),("dagger_vs_joint",dagger,joint),
                                 ("core_vs_cov_mask",score0,cov_only),("core_vs_nn_mask",score0,nn_only)):
                    pair_rows.extend({"session":session,"comparison":name,**row} for row in pair_diagnostic(a,b,y,base))
        if suites & dist_suites:
            # Original BiMC dagger is evaluated only as an isolated benchmark.
            # Neither these scores nor BiMC beta fusion enter proposed methods.
            core_score=z@unit(full).T
            cov_score=covariance_scores(z,v,cov_sum/len(t))
            nn_score=description_scores(z,torch.cat(description_bank),torch.cat(description_label_bank),len(t))
            dagger=masked_ensemble(core_score,cov_score,nn_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            for name,p,score in (("dist_baseline_visual",v,z@unit(v).T),
                                 ("dist_baseline_text",t,z@unit(t).T),
                                 ("dist_baseline_bimc",full,core_score),
                                 ("dist_baseline_bimc_dagger",None,dagger)):
                dist_rows.append(record(name,p,score,metric="probability" if name.endswith("dagger") else "cosine",
                    extra={"config_id":"fixed","original_ensemble":name.endswith("dagger"),
                           "original_beta_fusion":name in ("dist_baseline_bimc","dist_baseline_bimc_dagger")}))
            for name,params,score,proto,meta in distribution_scores(
                z,t,v,g,w,torch.cat(dist_counts),base,dist_cov,args.dist_rank,dist_selected,seed,controls=True):
                dist_rows.append(record(name,proto,score,metric="single_cosine",
                    extra={**params,**meta,"config_id":distribution_id(params),
                           "original_ensemble":False,"original_beta_fusion":name.endswith("original_fusion_control")}))
            write_csv(out/"distribution.csv",dist_rows)
            write_csv(out/"distribution_summary.csv",summarize_rows(dist_rows,expected_sessions))
        write_csv(out/"m23_margins.csv",margin_rows)
        write_csv(out/"m24_complementarity.csv",pair_rows)
        write_csv(out/"focus.csv",focus_rows)
        summaries=summarize_rows(rows,expected_sessions)
        write_csv(out/"summary.csv",summaries)
        if session==expected_sessions-1:
            for row in summaries:
                if row["complete"] and row["experiment"] in ("bimc_core","m21_base_val_selected"):
                    print("Final summary:",row["experiment"],{k:row[k] for k in ("A_base","A_navg","A_avg","Final_acc")},flush=True)
        write_csv(out/"advanced.csv",advanced_rows)
        write_csv(out/"class_diagnostics.csv",support_rows)
        write_csv(out/"improvements.csv",improve_rows)
        write_csv(out/"accuracy.csv",rows)
        write_csv(out/"gap_stats.csv",gaps)
        write_csv(out/"subspace.csv",subspace_rows)
        write_csv(out/"normalization.csv",norm_rows)
        write_csv(out/"per_class_gap.csv",classes)
        with (out/"results.json").open("w", encoding="utf-8") as f:
            json.dump({"accuracy":rows,"gaps":gaps,"classes":classes},f,indent=2,ensure_ascii=False,allow_nan=False)
        print("Session",session,"BiMC core",rates(ref,y,base,current),"->",out,flush=True)
    print("Results:",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="alignment",help="alignment,residual,query,subspace,normalization,m9-m28,improve (M9-M13),advanced (M14-M19),focus (M20-M21),diagnose (M22-M24),distribution (M25-M28),all")
    p.add_argument("--dist_rank",type=int,default=64,help="Dynamic text basis rank cap for M25-M28")
    p.add_argument("--diag_rank",type=int,default=64,help="Fixed rank cap for M23/M24")
    p.add_argument("--diag_rho",type=float,default=.5,help="Fixed outside-offset retention fraction")
    p.add_argument("--diag_alpha",type=float,default=.2,help="Fixed projection score weight")
    p.add_argument("--diag_repeats",type=int,default=30,help="M22 repeated five-shot draws")
    p.add_argument("--focus_caps",default="32,64,128,full",help="Fixed rank caps (actual rank clipped to available rank)")
    p.add_argument("--val_episodes",type=int,default=3,help="Base-only pseudo-incremental validation episodes")
    p.add_argument("--summarize_csv",help="Summarize an existing accuracy.csv without running CLIP; legacy literal rank grouping")
    p.add_argument("--expected_sessions",type=int,help="Number of sessions including base, required with --summarize_csv")
    p.add_argument("--improve_grid",default="0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1",help="M9 score mix alpha and M10 residual feature multiplier")
    p.add_argument("--budgets",default="64,128,200",help="M13 total subspace dimension budgets")
    p.add_argument("--anchor_fraction",type=float,default=.75,help="M13 fraction of dimension budget reserved initially for base directions")
    p.add_argument("--ranks",default="16,32,64,128",help="SVD/PCA/random matched rank sweep; full seen/base ranks added automatically")
    p.add_argument("--random_repeats",type=int,default=3,help="number of seeded random orthogonal bases")
    p.add_argument("--grid",default="0,0.25,0.5,0.75,1")
    p.add_argument("--factorial",action="store_true",help="full two-factor a,b grid")
    p.add_argument("--dot_control",action="store_true",help="include unnormalized dot-product control")
    p.add_argument("--output",default="output/motivating_experiments")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.summarize_csv:
        if not args.expected_sessions or args.expected_sessions<1:
            p.error("--expected_sessions is required with --summarize_csv")
        source=Path(args.summarize_csv)
        with source.open(newline="",encoding="utf-8") as f:
            data=list(csv.DictReader(f))
        result=summarize_rows(data,args.expected_sessions)
        dest=source.with_name("summary_from_existing.csv")
        write_csv(dest,result)
        print("Legacy summary:",dest,"complete configurations:",sum(r["complete"] for r in result))
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg are required")
    run(args)


if __name__=="__main__":
    main()
