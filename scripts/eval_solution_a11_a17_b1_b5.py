"""Second solution round: A11-A17 and B1-B5, frozen CLIP, 5-shot.
Preserve A2/A5/A6/A7/A8 controls, separate A strength selection from B
calibration selection, class-disjoint base fit/selection/audit.
No novel references, no test-based selection, no historical images.
B calibration is appended once, stored as affine score weights and bias.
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

FAMILIES=("A1_shrinkage","A2_multisource","A3_discriminant",
          "A4_rival_aware","A5_spherical","A6_mlp","A7_attention",
          "A8_loop","A9_fm","A10_loop_fm")
LEARNED=FAMILIES[5:]
OLD_LEARNED=LEARNED[:3]
NEW_LEARNED=("A11_gate","A12_select_attention","A13_deep_loop","A14_fm_endpoint","A15_loop_fm_endpoint","A16_prior_residual","A17_margin")
LEARNED=OLD_LEARNED+NEW_LEARNED
FAMILIES=("A2_multisource","A5_spherical","A6_mlp","A7_attention","A8_loop")+NEW_LEARNED
SCALES=(.25,.5,1.)
CANDIDATES=[("raw",0.)]+[(f,s) for f in FAMILIES for s in SCALES]

def name(key):
    return "%s_s%g"%key

def tangent(p,v):
    return v-(p*v).sum(-1,keepdim=True)*p

def logmap(p,v):
    u=tangent(p,v)
    return unit(u)*torch.atan2(u.norm(dim=-1,keepdim=True),(p*v).sum(-1,keepdim=True).clamp(-1,1))

def expmap(p,v):
    a=v.norm(dim=-1,keepdim=True)
    return unit(a.cos()*p+a.sin()*unit(v))

def split_base(x,y,seed):
    """Fit/selection/audit class-disjoint; per-class query split fixed.
    Fit classes alone train neural nets and supply pseudo history.
    Official base bank subsequently uses all available base TRAIN images.
    """
    n=int(y.max())+1
    if n<15:
        raise ValueError("Need >=15 base classes for class-disjoint split")
    g=torch.Generator().manual_seed(seed+53019)
    order=torch.randperm(n,generator=g).tolist()
    nv=max(3,int(.2*n))
    fit,sel,audit=order[:-2*nv],order[-2*nv:-nv],order[-nv:]
    pools,queries={},{}
    for c in range(n):
        a=x[y==c]
        if len(a)<7:
            raise ValueError("Need >=7 TRAIN images per base class")
        idx=torch.randperm(len(a),generator=g).to(x.device)
        nq=min(30,max(1,len(a)//5),len(a)-6)
        pools[c]=a[idx[nq:]]
        queries[c]=a[idx[:nq]]
    return fit,sel,audit,pools,queries

def desc_pack(desc,labels,ids,limit):
    """Deterministically pad description tokens; padding is masked."""
    out,mask=[],[]
    for c in ids:
        a=unit(desc[labels.to(desc.device)==int(c)])[:limit]
        if not len(a):
            raise ValueError("Missing descriptions for class %s"%c)
        out.append(F.pad(a,(0,0,0,limit-len(a))))
        mask.append(torch.arange(limit,device=desc.device)<len(a))
    return torch.stack(out),torch.stack(mask)

def sample_support(pools,ids,g,shot=5):
    ss,rr=[],[]
    for c in ids:
        a=pools[c]
        idx=torch.randperm(len(a),generator=g).to(a.device)
        ss.append(a[idx[:shot]])
        # Fixed-size independent reference subsample; never used for real novel.
        rr.append(unit(a[idx[shot:shot+64]].mean(0,keepdim=True))[0])
    return torch.stack(ss),torch.stack(rr)

def context(support,t,desc,mask,base_v,base_t,tau,trace,geometry=True):
    """Only support features, frozen text and prior summaries enter model."""
    mean=support.mean(1)
    raw=unit(mean)
    bt=unit(base_t)
    text=unit(t)
    gap=(base_v-bt).mean(0,keepdim=True)
    aligned=unit(text+gap)
    visual=unit((tau*(raw@base_v.T)).softmax(1)@base_v)
    k=support.shape[1]
    scatter=(support-mean[:,None]).square().sum((1,2))
    var=(scatter+10*trace)/(k-1+10)/k
    # Approximate normalized-space uncertainty, clipped to finite range.
    var=(var/mean.square().sum(1).clamp_min(.1)).clamp(1e-6,1.)
    err_t=((raw-aligned).square().sum(1)-var).clamp_min(.005)
    err_v=((raw-visual).square().sum(1)-var).clamp_min(.005)
    wt=1/err_t
    wv=1/err_v
    joint=unit(wt[:,None]*aligned+wv[:,None]*visual)
    err_j=((raw-joint).square().sum(1)-var).clamp_min(.005)
    rho=(var/(var+err_j)).clamp(0,1)
    dt=unit(desc+gap[:,None,:])
    dt=torch.where(mask[...,None],dt,torch.zeros_like(dt))
    dmean=unit(dt.sum(1)/mask.sum(1,keepdim=True).clamp_min(1))
    c={"raw":raw,"support":support,"text":text,"aligned":aligned,"visual":visual,
       "joint":joint,"desc":dt,"mask":mask,"dmean":dmean,"var":var,
       "err_t":err_t,"err_v":err_v,"rho":rho,"base_v":base_v,"base_t":bt}
    if geometry:
        mat=torch.cat((base_v-base_v.mean(0),bt-bt.mean(0)),0)
        _,sv,vh=torch.linalg.svd(mat,full_matrices=False)
        rank=int((sv>sv.max().clamp_min(1e-12)*1e-5).sum())
        c["basis"]=vh[:min(rank,64)].T.contiguous()
    return c

def heuristics(c):
    p=c["raw"]
    rho=c["rho"][:,None]
    j=c["joint"]
    # A1 uses aligned text alone; A2 uses reliability weighted multi-source.
    rt=(c["var"]/(c["var"]+c["err_t"]))[:,None]
    a1=unit(p+rt*(c["aligned"]-p))
    a2=unit(p+rho*(j-p))
    d=logmap(p,j)*rho
    B=c["basis"]
    proj=tangent(p,(d@B)@B.T)
    a3=expmap(p,proj)
    # A4: remove positive tangent movement toward nearest competitor;
    # includes other current classes; own support centre masked.
    rival=torch.cat((c["base_v"],p),0)
    sim=p@rival.T
    ix=torch.arange(len(p),device=p.device)
    sim[ix,len(c["base_v"])+ix]=-float("inf")
    near=rival[sim.argmax(1)]
    toward=unit(tangent(p,near))
    d4=d-(d*toward).sum(1,keepdim=True).clamp_min(0)*toward
    a4=expmap(p,d4)
    a5=expmap(p,d)
    return dict(zip(("A1_shrinkage","A2_multisource","A3_discriminant","A4_rival_aware","A5_spherical"),(a1,a2,a3,a4,a5)))

class Transfer(nn.Module):
    """Matched hidden width. A6/A9 MLP; A7/A8/A10 shared attention block.
    A8 repeated endpoint-regression updates vs A10 same block FM training.
    Attention sees same input description set, not a new knowledge source.
    """
    def __init__(self,d,width,kind,steps):
        super().__init__()
        self.kind=kind
        self.steps=steps
        self.is_fm=kind in ("A9_fm","A10_loop_fm")
        self.attn=kind in ("A7_attention","A8_loop","A10_loop_fm")
        self.input=nn.Linear(5*d+4,width)
        self.memory=nn.Linear(d,width) if self.attn else None
        self.cross=nn.MultiheadAttention(width,4,batch_first=True) if self.attn else None
        self.norm=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
        self.out=nn.Linear(width,d)
        nn.init.normal_(self.out.weight,std=.001)
        nn.init.zeros_(self.out.bias)

    def velocity(self,p,t,c):
        if not torch.is_tensor(t):
            t=p.new_full((len(p),1),float(t))
        stats=torch.stack((c["var"],c["err_t"],c["err_v"]),1)
        h=self.input(torch.cat((p,c["raw"],c["aligned"],c["visual"],c["dmean"],stats,t),1))
        if self.attn:
            mem=self.memory(torch.cat((c["support"],c["desc"],
                c["aligned"][:,None],c["visual"][:,None]),1))
            valid=torch.cat((torch.ones(c["support"].shape[:2],device=p.device,dtype=torch.bool),
                c["mask"],torch.ones((len(p),2),device=p.device,dtype=torch.bool)),1)
            a,_=self.cross(h[:,None],mem,mem,key_padding_mask=~valid,need_weights=False)
            h=h+a[:,0]
        h=self.norm(h)
        return self.out(h+self.ff(h))

    def forward(self,c):
        p=c["raw"]
        n=self.steps if self.kind in ("A8_loop","A9_fm","A10_loop_fm") else 1
        for i in range(n):
            p=p+self.velocity(p,i/n,c)/n
        return unit(p)

    def loss(self,c,ref):
        if self.is_fm:
            t=torch.rand((len(ref),1),device=ref.device)
            p=c["raw"]
            pt=p*(1-t)+ref*t
            return (self.velocity(pt,t,c)-(ref-p)).square().sum(1).mean()
        return (self(c)-ref).square().sum(1).mean()

def train_nets(pools,fit,t,desc,mask,tau,trace,args,seed):
    device=t.device
    d=t.shape[1]
    nets={}
    for i,f in enumerate(LEARNED):
        torch.manual_seed(seed+101*i)
        nets[f]=(Transfer(d,args.width,f,args.steps) if f in OLD_LEARNED else ImprovedTransfer(d,args.width,f,args.steps)).to(device)
    opts={f:torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4) for f,net in nets.items()}
    g=torch.Generator().manual_seed(seed+137)
    base_means={c:unit(pools[c].mean(0,keepdim=True))[0] for c in fit}
    rows=[]
    for step in range(args.train_steps):
        order=torch.randperm(len(fit),generator=g).tolist()
        n=min(args.episode_way,len(fit)-2)
        novel=[fit[i] for i in order[:n]]
        old=[fit[i] for i in order[n:]]
        support,ref=sample_support(pools,novel,g)
        bv=torch.stack([base_means[c] for c in old])
        c=context(support,t[novel],desc[novel],mask[novel],bv,t[old],tau,trace,False)
        for f,net in nets.items():
            opt=opts[f]
            opt.zero_grad(set_to_none=True)
            loss=net.loss(c,ref)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss: "+f)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%50==0 or step+1==args.train_steps:
                rows.append({"step":step+1,"method":f,"loss":float(loss.detach())})
        if (step+1)%100==0:
            print("A6-A10 training",step+1,"/",args.train_steps,flush=True)
    for net in nets.values():
        net.eval()
    return nets,rows

@torch.no_grad()
def all_candidates(c,nets,active=None):
    p=c["raw"]
    h=heuristics(c)
    h.update({f:net(c) for f,net in nets.items() if f in FAMILIES})
    out={("raw",0.):p}
    for f,s in CANDIDATES[1:]:
        if active is not None and (f,s) not in active:
            continue
        out[(f,s)]=expmap(p,s*logmap(p,h[f]))
    return out

def eval_row(method,scores,y,base,start,session,rep,metric,**extra):
    row=score_row(method,scores,y,base,start,session,rep,"novel_5",variant="fixed",**extra)
    row["classifier_metric"]=metric
    if session:
        cur=y>=start
        pred=scores[cur,start:].argmax(1)+start
        row["within_current_acc"]=100*float((pred==y[cur]).float().mean())
        row["current_to_history_pct"]=100*float((scores[cur].argmax(1)<start).float().mean())
        hist=~cur
        row["history_acc"]=100*float((scores[hist].argmax(1)==y[hist]).float().mean())
        row["history_to_current_pct"]=100*float((scores[hist].argmax(1)>=start).float().mean())
    return row


class ImprovedTransfer(Transfer):
    """Same hidden width; A14/A15 add endpoint loss to FM.
    A17 uses a symmetric reference/old-prototype hinge, not CE.
    """
    def __init__(self,d,width,kind,steps):
        parent={"A11_gate":"A6_mlp","A12_select_attention":"A7_attention",
                "A13_deep_loop":"A8_loop","A14_fm_endpoint":"A9_fm",
                "A15_loop_fm_endpoint":"A10_loop_fm","A16_prior_residual":"A6_mlp",
                "A17_margin":"A6_mlp"}[kind]
        super().__init__(d,width,parent,steps)
        self.variant=kind
        if kind=="A11_gate":
            self.gate=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def prepared(self,c):
        if self.variant!="A12_select_attention":
            return c
        c=dict(c)
        # Keep most support-aligned descriptions; never add text sources.
        sim=(c["desc"]*c["raw"][:,None]).sum(-1).masked_fill(~c["mask"],-float("inf"))
        keep=sim.topk(min(4,sim.shape[1]),dim=1).indices
        selected=torch.zeros_like(c["mask"]).scatter_(1,keep,True)&c["mask"]
        c["mask"]=selected
        c["dmean"]=unit((c["desc"]*selected[...,None]).sum(1))
        return c

    def rollout(self,c):
        c=self.prepared(c)
        p=c["raw"]
        if self.variant=="A16_prior_residual":
            p=unit(p+c["rho"][:,None]*(c["joint"]-p))
        n=self.steps if self.kind in ("A8_loop","A9_fm","A10_loop_fm") else 1
        outputs=[]
        for i in range(n):
            dv=self.velocity(p,i/n,c)
            if self.variant=="A11_gate":
                stat=torch.stack((c["var"],c["err_t"],c["err_v"]),1)
                dv=dv*self.gate(stat).sigmoid()
            p=p+dv/n
            outputs.append(unit(p))
        return outputs

    def forward(self,c):
        return self.rollout(c)[-1]

    def loss(self,c,ref):
        pp=self.rollout(c)
        end=(pp[-1]-ref).square().sum(1).mean()
        if self.variant=="A13_deep_loop":
            # Intermediate targets are progressively closer to reference.
            loss=0.
            for i,p in enumerate(pp):
                frac=(i+1)/len(pp)
                target=expmap(c["raw"],frac*logmap(c["raw"],ref))
                loss=loss+(p-target).square().sum(1).mean()
            return end+0.5*loss/len(pp)
        if self.variant in ("A14_fm_endpoint","A15_loop_fm_endpoint"):
            return super().loss(c,ref)+end
        if self.variant=="A17_margin":
            p=pp[-1]
            old=c["base_v"]
            logits=ref@p.T
            n=len(p)
            diag=logits.diag()
            rival=logits.masked_fill(torch.eye(n,device=p.device,dtype=torch.bool),-float("inf")).max(1).values
            rival=torch.maximum(rival,(ref@old.T).max(1).values)
            new_hinge=(.05+rival-diag).clamp_min(0).mean()
            # Old prototypes are only proxy queries; no old images replayed.
            old_before=(old@c["raw"].T).max(1).values
            old_after=(old@p.T).max(1).values
            old_hinge=(old_after-old_before-.01).clamp_min(0).mean()
            return end+.5*(new_hinge+old_hinge)
        return end

# B1 signed partial stage vector, B2 matched scalar, B3 reliability scaling,
# B4 protect old prototype-proxy margins, B5 base-val fitted affine bias.
# B0 is a no-op. B5 is grid fitting, not a neural calibrator.
BGRID=[("B0_none",0.,0.)]
BGRID += [(f,g,0.) for f in ("B1_vector","B2_scalar") for g in (-.5,.25,.5,1.)]
BGRID += [("B3_reliability_scale",g,0.) for g in (-.2,.2)]
BGRID += [("B4_history_margin",g,0.) for g in (.5,1.)]
BGRID += [("B5_affine",s,b) for s,b in ((1.,-.01),(1.,-.005),(1.,.005),(1.,.01),(.95,0.),(1.05,0.),(.95,.005),(1.05,-.005))]
BFAMILIES=tuple(dict.fromkeys(b[0] for b in BGRID))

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
          "selection":"base class-disjoint; A first then B; audit not used",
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
                print("A11-A17 B1-B5 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
    d=16; p=unit(torch.randn(5,5,d)); t=unit(torch.randn(5,d))
    desc=unit(torch.randn(5,4,d)); mask=torch.ones(5,4,dtype=torch.bool); mask[:,-1]=False
    bv=unit(torch.randn(12,d)); bt=unit(torch.randn(12,d))
    ref=unit(p.mean(1)+.1*torch.randn(5,d))
    c=context(p,t,desc,mask,bv,bt,16.,torch.tensor(.5))
    nets={f:(Transfer(d,32,f,3) if f in OLD_LEARNED else ImprovedTransfer(d,32,f,3)) for f in LEARNED}
    for f,n in nets.items():
        loss=n.loss(c,ref); assert torch.isfinite(loss),f
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in n.parameters()),f
    pp=all_candidates(c,nets); assert len(pp)==len(CANDIDATES)
    for a,pc in pp.items():
        assert torch.isfinite(pc).all()
        torch.testing.assert_close(pc.norm(dim=1),torch.ones(5),atol=1e-5,rtol=1e-5)
        for b in BGRID:
            w,bias=aff(pc,c["raw"],bv,bv.new_zeros(len(bv)),c,bv.mean(0),b)
            assert w.shape==(5,d) and bias.shape==(5,) and torch.isfinite(w).all() and torch.isfinite(bias).all()
    x=unit(torch.randn(20*20,d)); y=torch.arange(20).repeat_interleave(20)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    assert not set(fit)&set(sel) and not set(fit)&set(audit) and not set(sel)&set(audit)
    tx=unit(torch.randn(20,d)); dx=unit(torch.randn(20,4,d)); mx=torch.ones(20,4,dtype=torch.bool)
    args=argparse.Namespace(val_episodes=1,episode_way=3)
    W={m:torch.eye(d) for m in METRICS}
    r,_=scan(pools,queries,fit,sel,tx,dx,mx,nets,W,16.,torch.tensor(.5),args,9,.65)
    assert len(r)==12
    keys={m:[(("raw",0.),BGRID[0]),(("A14_fm_endpoint",.5),BGRID[1])] for m in METRICS}
    r,g=scan(pools,queries,fit,sel,tx,dx,mx,nets,W,16.,torch.tensor(.5),args,9,.65,
        {m:.25 for m in METRICS},keys,True)
    assert len(r)==4 and len(g)>0
    print("A11-A17 B1-B5 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--output",default="output/solution_a11_a17_b1_b5")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.episode_way,args.val_episodes,args.steps,args.desc_limit,args.width)<1 or args.width%4 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
