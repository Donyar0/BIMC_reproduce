"""A18-A26: alternative solution principles, not paper reproductions.
ProKeR-inspired residual KRR, empirical Bayes, robust statistics, attribute
completion, precision fusion, PCGrad, low-rank regression, graph propagation,
proximal ridge discriminant update. A6/A17 and A2/A5 rerun as controls.
A23_joint uses identical model/initialization/episodes and loss weights
to A23_pcgrad. All learned statistics fit on base FIT classes only.
Formal FSCIL uses full base and exactly 5 novel supports, no novel reference,
test adaptation, old raw image replay, or ensemble in proposed methods.
A18 stores synthetic base prototype-level residual summaries (memory logged).
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from scripts.eval_margin_calibration import (
    METRICS,unit,metric_transform,write_csv,support_stats,combine_stats,
    pooled_within,score_row,repeat_summary,rates,support_indices,encode_dataset,
    total_cov,shrink_cov,covariance_scores,description_scores,masked_ensemble,
    group_summary,calibrated_visual,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_solution_a11_a17_b1_b5 import (
    name,tangent,logmap,expmap,split_base,desc_pack,sample_support,context,
    heuristics,Transfer,ImprovedTransfer,eval_row,
)

FAMILIES=("A2_multisource","A5_spherical","A6_mlp","A17_margin",
    "A18_kernel","A19_bayes_diag","A20_robust","A21_attribute",
    "A22_precision","A23_joint","A23_pcgrad","A24_lowrank",
    "A25_graph","A26_prox_ridge")
SCALES=(.25,.5,1.)
CANDIDATES=[("raw",0.)]+[(f,s) for f in FAMILIES for s in SCALES]
LEARNED=("A6_mlp","A17_margin","A23_joint","A23_pcgrad")
# A is first selected without B. Small B5 grid is secondary, matched control.
BGRID=[("B0_none",0.,0.)]+[("B5_affine",s,b) for s,b in
    ((1.,-.01),(1.,-.005),(1.,.005),(1.,.01),(.95,0.),(1.05,0.))]
BFAMILIES=("B0_none","B5_affine")

def feature(c):
    # Direction and uncertainty features, standardized by unit block norms.
    return torch.cat((c["raw"],c["aligned"],c["visual"],c["dmean"]),1)/2

def kernel(x,y):
    # RBF on unit concatenated features; fixed bandwidth, not selected on test.
    return torch.exp(-4*(1-x@y.T).clamp_min(0))

def dual_ridge(X,Y,lam):
    K=X@X.T
    K=K+lam*torch.eye(len(K),device=K.device,dtype=K.dtype)
    return X.T@torch.linalg.solve(K,Y)

class Analytic(nn.Module):
    """Stores only synthetic prototype summaries and fitted statistics."""
    def __init__(self,X,R,et,ev,noise,rank):
        super().__init__()
        k=kernel(X,X)
        alpha=torch.linalg.solve(k+.05*torch.eye(len(X),device=X.device),R)
        self.register_buffer("keys",X)
        self.register_buffer("alpha",alpha)
        # Fit diagonal prior risk around independent references. Shrink toward
        # global mean to avoid overconfident near-zero dimensions.
        def diag(a):
            v=a.square().mean(0)
            return (.75*v+.25*v.mean()).clamp_min(1e-7)
        self.register_buffer("text_risk",diag(et))
        self.register_buffer("visual_risk",diag(ev))
        self.register_buffer("noise",noise.clamp_min(1e-7))
        _,_,vh=torch.linalg.svd(R,full_matrices=False)
        B=vh[:min(rank,len(vh))].T.contiguous()
        self.register_buffer("basis",B)
        self.register_buffer("lowrank",dual_ridge(X,R@B,.2))

    def correction(self,c):
        return kernel(feature(c),self.keys)@self.alpha

    def noise_for(self,c):
        s=c["support"]
        k=s.shape[1]
        # Shrink per-coordinate support variance toward base estimate.
        var=((s-s.mean(1,keepdim=True)).square().sum(1)+10*self.noise)/(k-1+10)/k
        return (var/s.mean(1).square().sum(1,keepdim=True).clamp_min(.1)).clamp_min(1e-7)

def train_sample(pools,ids,g):
    ss,rr,qq=[],[],[]
    for i in ids:
        a=pools[i]
        idx=torch.randperm(len(a),generator=g).to(a.device)
        n=min(8,max(1,(len(a)-5)//3))
        if len(a)<7:
            raise ValueError("Need >=7 fit-pool images for support/reference/query")
        ss.append(a[idx[:5]])
        qq.append(a[idx[5:5+n]])
        rr.append(unit(a[idx[5+n:5+n+64]].mean(0,keepdim=True))[0])
    return torch.stack(ss),torch.stack(rr),qq

def discrimination(p,qq,old):
    """Separate from estimation loss. New independent fit-pool queries
    and old prototype proxies, not official test or replayed images.
    """
    q=torch.cat(qq)
    y=torch.cat([torch.full((len(x),),i,device=q.device,dtype=torch.long) for i,x in enumerate(qq)])
    s=q@p.T
    own=s.gather(1,y[:,None])[:,0]
    r=s.masked_fill(F.one_hot(y,len(p)).bool(),-float("inf")).max(1).values
    r=torch.maximum(r,(q@old.T).max(1).values)
    new=(.04+r-own).clamp_min(0).mean()
    old_max=(old@old.T).max(1).values
    history=(.04+(old@p.T).max(1).values-old_max).clamp_min(0).mean()
    return new+history

def pcgrad_step(net,opt,est,disc,use_surgery):
    """Two-objective symmetric PCGrad, using original gradients for both
    projections. Matched joint uses the exact same weighted losses."""
    params=list(net.parameters())
    g1=torch.autograd.grad(est,params,retain_graph=True)
    g2=torch.autograd.grad(.5*disc,params)
    dot=sum((a*b).sum() for a,b in zip(g1,g2))
    n1=sum(a.square().sum() for a in g1).clamp_min(1e-12)
    n2=sum(b.square().sum() for b in g2).clamp_min(1e-12)
    conflict=float(dot.detach())<0
    for p,a,b in zip(params,g1,g2):
        if use_surgery and conflict:
            p.grad=(a-dot/n2*b+b-dot/n1*a).detach()
        else:
            p.grad=(a+b).detach()
    torch.nn.utils.clip_grad_norm_(params,1.)
    opt.step()
    return float(dot.detach()/(n1*n2).sqrt()),conflict

def train_nets(pools,fit,t,desc,mask,tau,trace,args,seed):
    d=t.shape[1]; device=t.device
    torch.manual_seed(seed)
    nets={"A6_mlp":Transfer(d,args.width,"A6_mlp",args.steps).to(device)}
    torch.manual_seed(seed+101*9)
    nets["A17_margin"]=ImprovedTransfer(d,args.width,"A17_margin",args.steps).to(device)
    torch.manual_seed(seed+177)
    nets["A23_joint"]=Transfer(d,args.width,"A6_mlp",args.steps).to(device)
    nets["A23_pcgrad"]=Transfer(d,args.width,"A6_mlp",args.steps).to(device)
    nets["A23_pcgrad"].load_state_dict(nets["A23_joint"].state_dict())
    opts={f:torch.optim.AdamW(n.parameters(),lr=args.lr,weight_decay=1e-4) for f,n in nets.items()}
    g=torch.Generator().manual_seed(seed+137)
    means={c:unit(pools[c].mean(0,keepdim=True))[0] for c in fit}
    rows=[]
    X,R,ET,EV=[],[],[],[]
    ksteps=min(args.train_steps,120)
    for step in range(args.train_steps):
        order=torch.randperm(len(fit),generator=g).tolist()
        n=min(args.episode_way,len(fit)-2)
        ids=[fit[i] for i in order[:n]]
        old=[fit[i] for i in order[n:]]
        bv=torch.stack([means[c] for c in old])
        support,ref,qq=train_sample(pools,ids,g)
        c=context(support,t[ids],desc[ids],mask[ids],bv,t[old],tau,trace,False)
        if step<ksteps:
            X.append(feature(c)); R.append(ref-c["raw"])
            ET.append(c["aligned"]-ref); EV.append(c["visual"]-ref)
        for f,net in nets.items():
            opt=opts[f]; opt.zero_grad(set_to_none=True)
            if f.startswith("A23"):
                p=net(c)
                est=(p-ref).square().sum(1).mean()
                disc=discrimination(p,qq,bv)
                if not torch.isfinite(est+disc):
                    raise RuntimeError("Nonfinite loss: "+f)
                cos,conf=pcgrad_step(net,opt,est,disc,f=="A23_pcgrad")
                log={"loss":float((est+.5*disc).detach()),"est":float(est.detach()),
                     "disc":float(disc.detach()),"gradient_cos":cos,"conflict":int(conf)}
            else:
                loss=net.loss(c,ref)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss: "+f)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                log={"loss":float(loss.detach())}
            if step%50==0 or step+1==args.train_steps:
                rows.append({"step":step+1,"method":f,**log})
        if (step+1)%100==0:
            print("A18-A26 training",step+1,"/",args.train_steps,flush=True)
    noise=torch.stack([(pools[c]-pools[c].mean(0)).square().mean(0) for c in fit]).mean(0)
    nets["analytic"]=Analytic(torch.cat(X),torch.cat(R),torch.cat(ET),torch.cat(EV),noise,32)
    for n in nets.values():
        n.eval()
    return nets,rows

def robust_center(c):
    # Huber IRLS on unit support, fixed 4 iterations and robust scale.
    p=c["raw"]
    s=c["support"]
    for _ in range(4):
        dist=(s-p[:,None]).norm(dim=-1).clamp_min(1e-6)
        scale=dist.median(1,keepdim=True).values
        w=(1.0*scale/dist).clamp_max(1.)
        p=unit((s*w[...,None]).sum(1))
    return p

def attribute_prior(c):
    # Per-description visual correction via base modality residuals.
    bv=c["base_v"]; bt=c["base_t"]
    gap=(bv-bt).mean(0,keepdim=True)
    aligned=unit(bt+gap)
    desc=c["desc"]
    a=(12*(desc@aligned.T)).softmax(-1)
    pred=unit(desc+a@(bv-aligned))
    sim=(pred*c["raw"][:,None]).sum(-1).masked_fill(~c["mask"],-float("inf"))
    w=(12*sim).softmax(1)
    prior=unit((w[...,None]*pred).sum(1))
    return unit(c["raw"]+c["rho"][:,None]*(prior-c["raw"]))

def graph_prior(c):
    # Current and base nodes: diffuse modality residuals on semantic/visual
    # neighbors. Base nodes clamped, only current outputs updated.
    bv=c["base_v"]; bt=c["base_t"]; raw=c["raw"]; text=c["aligned"]
    ba=unit(bt+(bv-bt).mean(0,keepdim=True))
    v=torch.cat((bv,raw)); t=torch.cat((ba,text))
    n=len(bv); m=len(raw)
    sim=.5*(v@v.T+t@t.T)
    sim.fill_diagonal_(-float("inf"))
    vals,idx=sim[n:].topk(min(8,n+m-1),dim=1)
    a=(12*vals).softmax(1)
    residual=v-t; fixed=residual[:n]; cur=residual[n:]
    initial=cur
    for _ in range(3):
        cur=.5*initial+.5*(torch.cat((fixed,cur))[idx]*a[...,None]).sum(1)
    target=unit(text+cur)
    return unit(raw+c["rho"][:,None]*(target-raw))

def proximal_ridge(c):
    """Support/old-prototype proxy score margin correction via dual ridge.
    Prior is raw visual prototype; after solve normalize, so not exact
    affine ridge classifier. No stored old examples or extra novel images.
    """
    p=c["raw"]; old=c["base_v"]
    n,k,d=c["support"].shape
    q=c["support"].reshape(n*k,d)
    y=torch.arange(n,device=q.device).repeat_interleave(k)
    score=q@p.T
    own=score.gather(1,y[:,None])[:,0]
    other=score.masked_fill(F.one_hot(y,n).bool(),-float("inf")).max(1).values
    rival=torch.maximum(other,(q@old.T).max(1).values)
    # Positive only correct insufficient margins. Negative corrections
    # only on confusing other current classes.
    residual=(own[:,None]-.04-score).clamp_max(0)
    residual.scatter_(1,y[:,None],(.04+rival-own).clamp_min(0)[:,None])
    old_s=old@p.T
    old_max=(old@old.T).max(1).values
    old_r=(old_max[:,None]-.04-old_s).clamp_max(0)
    X=torch.cat((q/math.sqrt(k),old/math.sqrt(len(old))))
    Y=torch.cat((residual/math.sqrt(k),old_r/math.sqrt(len(old))))
    return unit(p+dual_ridge(X,Y,.2).T)

@torch.no_grad()
def all_candidates(c,nets,active=None):
    p=c["raw"]
    bank=nets["analytic"]
    noise=bank.noise_for(c)
    # Bayesian diagonal text shrinkage vs two-source precision fusion.
    a19=unit(p+noise/(noise+bank.text_risk)*(c["aligned"]-p))
    # Conservative fusion: text/vision precision halved for correlated priors.
    pv=1/noise; pt=.5/bank.text_risk; ph=.5/bank.visual_risk
    a22=unit((pv*p+pt*c["aligned"]+ph*c["visual"])/(pv+pt+ph))
    h=heuristics(c)
    h.update({f:nets[f](c) for f in LEARNED})
    h.update({"A18_kernel":unit(p+bank.correction(c)),
        "A19_bayes_diag":a19,"A20_robust":robust_center(c),
        "A21_attribute":attribute_prior(c),"A22_precision":a22,
        "A24_lowrank":unit(p+(feature(c)@bank.lowrank)@bank.basis.T),
        "A25_graph":graph_prior(c),"A26_prox_ridge":proximal_ridge(c)})
    out={("raw",0.):p}
    for f,s in CANDIDATES[1:]:
        if active is None or (f,s) in active:
            out[(f,s)]=expmap(p,s*logmap(p,h[f]))
    return out

def bname(b):
    return "%s_g%g_b%g"%b

def aff(p,p0,old,ob,c,qbar,b):
    mode,g,k=b
    zero=p.new_zeros(len(p))
    delta=(p-p0).mean(0,keepdim=True)
    if mode=="B0_none":
        return p,zero
    if mode=="B1_vector":
        return p-g*delta,zero
    if mode=="B2_scalar":
        return p,(-g*(delta@qbar)).expand_as(zero)
    if mode=="B3_reliability_scale":
        # Scale variation around base mean query score (not global offset).
        s=1+g*c["rho"]
        return p*s[:,None],(1-s)*(p@qbar)
    if mode=="B4_history_margin":
        # Use normalized old classifier weights as surrogate queries.
        # Only penalize increases in strongest current score vs raw anchor.
        probe=unit(old)
        oldmax=(probe@old.T+ob).max(1).values
        before=(probe@p0.T).max(1).values-oldmax
        after=(probe@p.T).max(1).values-oldmax
        # Protect near-boundary proxy probes more than easy old classes.
        weight=(before/.05).softmax(0)
        excess=((after-before).clamp_min(0)*weight).sum()
        return p,(-g*excess).expand_as(zero)
    if mode=="B5_affine":
        return p*g,((1-g)*(p@qbar)+k)
    raise ValueError(b)

def bkey(row):
    return row["b_family"],row["b_gamma"],row["b_bias"]

def akey(row):
    return row["family"],row["strength"]

def choose(rows):
    return max(rows,key=lambda r:(r["A_avg"],r["A_navg"],-abs(r["b_gamma"]),-abs(r["b_bias"]),-r["strength"]))

def aggregate2(rows):
    groups={}
    for r in rows:
        tag=(r["metric"],r["anchor"],akey(r),bkey(r))
        groups.setdefault(tag,[]).append(r)
    result=[]
    for (m,anchor,a,b),rr in groups.items():
        result.append({"metric":m,"anchor":anchor,"family":a[0],"strength":a[1],
            "b_family":b[0],"b_gamma":b[1],"b_bias":b[2],"episodes":len(rr),
            **{k:float(np.mean([r[k] for r in rr])) for k in ("A_base","A_navg","A_avg","Final_acc","H_avg","old_avg","current_avg")}})
    return result

@torch.no_grad()
def scan(pools,queries,fit,novel,t,desc,mask,nets,transforms,tau,tr,args,seed,configured,
         anchors=None,keys=None,details=False):
    """keys[m] is list of (A tuple,B tuple). No test queries enter selection."""
    g=torch.Generator().manual_seed(seed)
    nb=len(fit)
    bv=torch.stack([unit(pools[c].mean(0,keepdim=True))[0] for c in fit])
    bx=torch.cat([pools[c] for c in fit])
    qbars={m:unit(bx@W).mean(0) for m,W in transforms.items()}
    bq=torch.cat([queries[c] for c in fit])
    by=torch.cat([torch.full((len(queries[c]),),i,device=t.device,dtype=torch.long) for i,c in enumerate(fit)])
    rows,geo=[],[]
    grid=sorted(set((0.,.25,.5,.75,1.,configured)))
    for ep in range(args.val_episodes):
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        groups=[order[i:i+args.episode_way] for i in range(0,len(order),args.episode_way)]
        qs,ys=bq,by
        banks,traj,extras={},{},{}
        for m,W in transforms.items():
            bs=grid if anchors is None else (anchors[m],)
            ab=[(("raw",0.),BGRID[0])] if anchors is None else keys[m]
            for beta in bs:
                for a,b in ab:
                    p=weights(fusion(t[fit],bv,beta),W)
                    tag=(m,beta,a,b)
                    banks[tag]=(p,p.new_zeros(len(p)))
                    traj[tag]=[100*float(((unit(qs@W)@p.T).argmax(1)==ys).float().mean())]
                    extras[tag]=[]
        start=nb
        for session,ids in enumerate(groups,1):
            support,ref=sample_support(pools,ids,g)
            c=context(support,t[ids],desc[ids],mask[ids],bv,t[fit],tau,tr,anchors is not None)
            pp={("raw",0.):c["raw"]} if anchors is None else all_candidates(c,nets)
            qs=torch.cat((qs,*[queries[i] for i in ids]))
            ys=torch.cat((ys,*[torch.full((len(queries[i]),),start+j,device=t.device,dtype=torch.long) for j,i in enumerate(ids)]))
            cur=ys>=start
            for m,W in transforms.items():
                q=unit(qs@W)
                for tag,(old,ob) in list(banks.items()):
                    mm,beta,a,b=tag
                    if mm!=m:
                        continue
                    p=weights(fusion(t[ids],pp[a],beta),W)
                    p0=weights(fusion(t[ids],c["raw"],beta),W)
                    pc,bc=aff(p,p0,old,ob,c,qbars[m],b)
                    bank=torch.cat((old,pc)); bias=torch.cat((ob,bc))
                    banks[tag]=(bank,bias)
                    s=q@bank.T+bias
                    pred=s.argmax(1)
                    acc=100*float((pred==ys).float().mean())
                    traj[tag].append(acc)
                    if anchors is None:
                        continue
                    rr=rates(pred,ys,nb,start)
                    hist=100*float((pred[~cur]==ys[~cur]).float().mean())
                    within=100*float((s[cur,start:].argmax(1)+start==ys[cur]).float().mean())
                    extras[tag].append((rr["harmonic_acc"],hist,rr["current_acc"]))
                    if details:
                        move=pp[a]-c["raw"]; h=ref-c["raw"]
                        geo.append({"episode":ep,"session":session,"metric":m,"method":name(a),
                            "b_method":bname(b),"anchor":beta,"all_acc":acc,"within_current_acc":within,
                            "history_acc":hist,"error_before":float(h.square().sum(1).mean()),
                            "error_after":float((pp[a]-ref).square().sum(1).mean()),
                            "direction_cos":float((unit(move)*unit(h)).sum(1).mean()),
                            "bias_mean":float(bc.mean()),**rr})
            start+=len(ids)
        for (m,beta,a,b),acc in traj.items():
            e=extras[(m,beta,a,b)]
            h,o,curr=np.mean(e,axis=0).tolist() if e else (0.,0.,0.)
            rows.append({"episode":ep,"metric":m,"anchor":beta,"family":a[0],"strength":a[1],
                "b_family":b[0],"b_gamma":b[1],"b_bias":b[2],"A_base":acc[0],
                "A_navg":float(np.mean(acc[1:])),"A_avg":float(np.mean(acc)),"Final_acc":acc[-1],
                "H_avg":h,"old_avg":o,"current_avg":curr})
    return rows,geo

def fit_round(x,y,t,desc,mask,args,seed,tau,beta,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[c] for c in fit])
    by=torch.cat([torch.full((len(pools[c]),),i,device=x.device,dtype=torch.long) for i,c in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
    nets,train_rows=train_nets(pools,fit,t,desc,mask,tau,tr,args,seed)
    write_csv(out/"train_loss.csv",train_rows)
    def evaluate(ids,offset,anchors=None,keys=None,details=False):
        return scan(pools,queries,fit,ids,t,desc,mask,nets,W,tau,tr,args,seed+offset,beta,anchors,keys,details)
    u,_=evaluate(sel,1001)
    ua=aggregate2(u)
    anchors={m:choose([r for r in ua if r["metric"]==m])["anchor"] for m in METRICS}
    ak={m:[(a,BGRID[0]) for a in CANDIDATES] for m in METRICS}
    ar,ag=evaluate(sel,2003,anchors,ak,True)
    av=aggregate2(ar)
    ach={m:{f:choose([r for r in av if r["metric"]==m and r["family"]==f])
        for f in ("raw",)+FAMILIES} for m in METRICS}
    # B strengths fitted on independent support draws, same selection classes;
    # A strengths remain fixed. Includes raw+B for direct calibration control.
    bk={m:[(akey(a),b) for a in ach[m].values() for b in BGRID] for m in METRICS}
    br,_=evaluate(sel,4009,anchors,bk)
    bv=aggregate2(br)
    choices={}
    official={}
    for m in METRICS:
        rr=[r for r in bv if r["metric"]==m]
        choices[m]={}
        # report each A alone, each A+B selected, and each B family globally
        for f in ("raw",)+FAMILIES:
            ff=[r for r in rr if r["family"]==f]
            choices[m]["A_"+f]=next(r for r in ff if r["b_family"]=="B0_none")
            choices[m]["AB_"+f]=choose(ff)
        for bf in BFAMILIES:
            choices[m]["B_"+bf]=choose([r for r in rr if r["b_family"]==bf])
        choices[m]["best_A"]=choose([r for r in rr if r["b_family"]=="B0_none"])
        choices[m]["best_AB"]=choose(rr)
        official[m]=list(dict.fromkeys((akey(r),bkey(r)) for r in choices[m].values()))
        # Also evaluate exact no-B counterpart for every selected AB/B arm.
        official[m]=list(dict.fromkeys(official[m]+[(a,BGRID[0]) for a,b in official[m]]))
    final=choose([choices[m]["best_AB"] for m in METRICS])
    final_a=choose([choices[m]["best_A"] for m in METRICS])
    audit_rows,audit_geo=evaluate(audit,3007,anchors,official,True)
    for fname,r in (("anchor_selection",ua),("a_selection_episodes",ar),("a_selection_summary",av),
                   ("a_selection_geometry",ag),("b_selection_episodes",br),("b_selection_summary",bv),
                   ("audit_episodes",audit_rows),("audit_summary",aggregate2(audit_rows)),("audit_geometry",audit_geo)):
        write_csv(out/(fname+".csv"),r)
    meta={"fit_classes":fit,"selection_classes":sel,"audit_classes":audit,"anchors":anchors,
          "choices":choices,"final":final,"final_a":final_a,"parameters":{f:sum(p.numel() for p in n.parameters()) for f,n in nets.items()},
          "selection":"base class-disjoint; A first then optional B5; audit not used",
          "analytical_memory_bytes":sum(b.numel()*b.element_size() for b in nets["analytic"].buffers()),
          "A26":"proximal ridge prototype update; normalized after solve",
          "base_retrain":False,"novel_shot":5,"historical_affine_weights_frozen":True,
          "official_candidates":official,"ensemble":False}
    (out/"selected.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    torch.save({"models":{f:n.state_dict() for f,n in nets.items()},"metadata":meta,
        "width":args.width,"steps":args.steps},out/"transfer_base.pt")
    return nets,anchors,choices,official,final,final_a

def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg)
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)),encoding="utf-8")
    dm.num_base_shot=-1; dm.num_inc_shot=-1
    beta=float(cfg.DATASET.BETA); tau=float(cfg.TRAINER.BiMC.TAU)
    ts,ds,dys=[],[],[]
    histories={r:[] for r in range(args.repeats)}
    cov_banks,banks={},{}
    rows,moves=[],[]
    clock=time.time()
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids); start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class IDs")
        names=np.asarray(dm.class_names)[ids]
        with torch.no_grad():
            tf,_=model.inference_text_feature(names,dm.template,start)
            desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
            lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
            ts.append((1-lam)*tf.float()+lam*dp.float()); ds.append(desc.float()); dys.append(labels)
            t=torch.cat(ts)
            td,tm=desc_pack(torch.cat(ds),torch.cat(dys),range(len(t)),args.desc_limit)
            dataset=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
            if not session:
                x,y=encode_dataset(model,dataset,None,dm.train_batchsize_base,dm.num_workers,start)
                x=unit(x); y=y.to(x.device)
                base_stats=support_stats(x,ids,y)
                cov=pooled_within(base_stats)
                transforms={m:metric_transform(cov,m,args.ridge) for m in METRICS}
                qbars={m:unit(x@W).mean(0) for m,W in transforms.items()}
                bv=unit(base_stats["sum"]/base_stats["count"][:,None])
        if not session:
            nets,anchors,choices,official,final,final_a=fit_round(x,y,t,td,tm,args,seed,tau,beta,out)
            del x,y
        with torch.no_grad():
            zz,yy=[],[]
            for batch in dm.get_dataloader(session,source="test",mode="test"):
                image,target=model.parse_batch(batch)
                zz.append(unit(model.extract_img_feature(image).float()))
                yy.append(target.long().reshape(-1))
            z,targets=torch.cat(zz),torch.cat(yy)
            desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
            for rep in range(args.repeats):
                if not session:
                    st=base_stats
                else:
                    idx=support_indices(dataset,ids,5,seed,rep)
                    x,y=encode_dataset(model,dataset,idx,dm.train_batchsize_inc,dm.num_workers,start)
                    x=unit(x); y=y.to(x.device)
                    st=support_stats(x,ids,y)
                    if not bool((st["count"]==5).all()):
                        raise RuntimeError("Unexpected novel support count")
                    support=torch.stack([x[y==int(c)] for c in ids])
                    c=context(support,t[start:],td[start:],tm[start:],bv,t[:base],tau,cov.trace())
                    pp=all_candidates(c,nets)
                    del x,y,support
                histories[rep].append(st)
                stat=combine_stats(histories[rep]); raw=unit(stat["sum"]/stat["count"][:,None])
                v=calibrated_visual(raw,base,cfg,model)
                gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
                weighted=shrink_cov(total_cov(st),gamma)*len(ids)
                cov_banks[rep]=weighted if not session else cov_banks[rep]+weighted
                core=z@fusion(t,v,beta).T
                mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
                dagger=masked_ensemble(core,mgc,desc_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
                def record(n,s,m,**extra):
                    rows.append(eval_row(n,s,targets,base,start,session,rep,m,**extra))
                record("baseline_bimc",core,"cosine")
                record("baseline_bimc_dagger",dagger,"ensemble")
                record("baseline_visual_raw",z@raw.T,"cosine")
                record("baseline_text",z@unit(t).T,"cosine")
                for m,W in transforms.items():
                    anchor=anchors[m]; q=unit(z@W)
                    record("uniform_bimc_"+m,q@weights(fusion(t,v,anchor),W).T,m)
                    for a,b in official[m]:
                        key=(rep,m,a,b)
                        if not session:
                            p=weights(fusion(t,bv,anchor),W)
                            banks[key]=(p,p.new_zeros(len(p)))
                        else:
                            p=weights(fusion(t[start:],pp[a],anchor),W)
                            p0=weights(fusion(t[start:],c["raw"],anchor),W)
                            old,ob=banks[key]
                            pc,bc=aff(p,p0,old,ob,c,qbars[m],b)
                            banks[key]=(torch.cat((old,pc)),torch.cat((ob,bc)))
                            torch.testing.assert_close(banks[key][0][:start],old,atol=0,rtol=0)
                            torch.testing.assert_close(banks[key][1][:start],ob,atol=0,rtol=0)
                            d=p-p0; g=d.mean(0,keepdim=True)
                            moves.append({"session":session,"repeat":rep,"metric":m,"a_method":name(a),
                                "b_method":bname(b),"anchor":anchor,"raw_move_norm":float((pp[a]-c["raw"]).norm(dim=1).mean()),
                                "shared_fraction":float(g.square().sum()/d.square().sum(1).mean().clamp_min(1e-12)),
                                "bias_mean":float(bc.mean()),"weight_norm":float(pc.norm(dim=1).mean())})
                        w,bias=banks[key]
                        record(m+"_"+name(a)+"__"+bname(b),q@w.T+bias,m,anchor=anchor)
                    for label,r in choices[m].items():
                        w,bias=banks[(rep,m,akey(r),bkey(r))]
                        record("selected_"+m+"_"+label,q@w.T+bias,m,anchor=anchor)
                    for label,r in (("selected_final",final),("selected_final_a_only",final_a)):
                        if r["metric"]==m:
                            w,bias=banks[(rep,m,akey(r),bkey(r))]
                            record(label,q@w.T+bias,m,anchor=anchor)
                    if final["metric"]==m:
                        w,bias=banks[(rep,m,akey(final),BGRID[0])]
                        record("selected_final_matched_a_only",q@w.T+bias,m,anchor=anchor)
                if session:
                    del c,pp
                print("A18-A26 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
            del z,targets,zz,yy,desc_score,dataset
        write_csv(out/"accuracy.csv",rows)
        summary,agg=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary); write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"group_summary.csv",group_summary(rows))
        write_csv(out/"movement.csv",moves)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(9)
    d=16
    x=unit(torch.randn(20*25,d)); y=torch.arange(20).repeat_interleave(25)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    assert not set(fit)&set(sel) and not set(fit)&set(audit) and not set(sel)&set(audit)
    tx=unit(torch.randn(20,d)); dx=unit(torch.randn(20,4,d)); mx=torch.ones(20,4,dtype=torch.bool)
    args=argparse.Namespace(val_episodes=1,episode_way=3,train_steps=3,width=32,steps=2,lr=.0003)
    nets,logs=train_nets(pools,fit,tx,dx,mx,16.,torch.tensor(.5),args,9)
    support,ref=sample_support(pools,sel,torch.Generator().manual_seed(1))
    bv=torch.stack([unit(pools[c].mean(0,keepdim=True))[0] for c in fit])
    c=context(support,tx[sel],dx[sel],mx[sel],bv,tx[fit],16.,torch.tensor(.5))
    pp=all_candidates(c,nets)
    assert len(pp)==len(CANDIDATES)
    for k,p in pp.items():
        assert torch.isfinite(p).all(),k
        torch.testing.assert_close(p.norm(dim=1),torch.ones(len(p)),atol=1e-5,rtol=1e-5)
    W={m:torch.eye(d) for m in METRICS}
    r,_=scan(pools,queries,fit,sel,tx,dx,mx,nets,W,16.,torch.tensor(.5),args,9,.65)
    assert len(r)==12
    keys={m:[(("raw",0.),BGRID[0]),(("A18_kernel",.5),BGRID[1]),(("A23_pcgrad",1.),BGRID[0])] for m in METRICS}
    r,g=scan(pools,queries,fit,sel,tx,dx,mx,nets,W,16.,torch.tensor(.5),args,9,.65,
        {m:.25 for m in METRICS},keys,True)
    assert len(r)==6 and len(g)>0
    print("A18-A26 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--output",default="output/solution_a18_a26")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.episode_way,args.val_episodes,args.steps,args.desc_limit,args.width)<1 or args.width%4 or not 0<args.ridge<=1:
        p.error("Invalid settings (width divisible by 4)")
    run(args)

if __name__=="__main__":
    main()
