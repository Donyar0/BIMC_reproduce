"""J1-J8: frozen CLIP, competition-aware transfer and analytic classifiers.
J1 contrast existing descriptions (not generated pair-specific sentences).
J2 class-adaptive quadratic prior shrinkage. J3 actual 4-shot LOO margin.
J4 rival subspace projection. J5 random-feature analytic ridge.
J6 class-balanced prior ridge. J7 bounded proxy halfspace projection.
J8 spectral ridge and combined transfer/decision arm.
No backbone/adapter training, no novel images beyond matched five supports,
no historical image replay, no test fitting. C1 is the existing light
base-only learned control. Historical classifier statistics are sufficient
moments, not individual image embeddings. Test cache is eval-only.
"""
import argparse
import ast
import shutil
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,write_csv,support_stats,combine_stats,pooled_within,
    support_indices,encode_dataset,total_cov,shrink_cov,covariance_scores,
    description_scores,masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_solution_a11_a17_b1_b5 import split_base,desc_pack,sample_support,context,eval_row
from scripts.eval_solution_d1_d8 import base_support,metric_bank,mix
from scripts import eval_solution_c1_c4 as cprev
from scripts import eval_solution_h1_h8 as hprev
from scripts import eval_solution_g1_g8 as gprev
from scripts import eval_solution_f1_f8 as fprev

SOURCES=("raw","C1","J1_desc","J2_prior","J3_loo","J4_subspace","J4_shared","J1234")
D4=.5
RIDGES=(1.,10.,100.)
BLENDS=(.5,1.)

def tangent(p,d):
    return d-(p*d).sum(-1,keepdim=True)*p

def cap_delta(d,cap):
    return d*torch.clamp(cap/d.norm(dim=-1,keepdim=True).clamp_min(1e-8),max=1.)

def class_margin(q,p,rival):
    # q: C,K,D; p: C,D; rival: C,R,D
    return (q*p[:,None]).sum(-1)-torch.einsum("ckd,crd->ckr",q,rival).amax(-1)

@torch.no_grad()
def transfer(ss,raw,t,desc,mask,bv,bt,tr,tau,nets,oldv,oldt,is_base,args):
    if is_base:
        return {s:raw for s in SOURCES},[]
    c=context(ss,t,desc,mask,bv,bt,tau,tr,False)
    p=hprev.c1_targets(ss,raw,t,desc,mask,bv,bt,tr,tau,nets,False)
    dc=tangent(raw,p-raw)
    gap=(bv-unit(bt)).mean(0,keepdim=True)
    allv=torch.cat((oldv,raw)); allt=torch.cat((unit(oldt),unit(t)))
    nb=len(oldv); nc=len(raw)
    sim=.5*(raw@allv.T+unit(t)@allt.T)
    sim[torch.arange(nc,device=raw.device),nb+torch.arange(nc,device=raw.device)]=-float("inf")
    # Separate old and same-stage competitors so neither group disappears.
    ri=[]
    if nb: ri.append(sim[:,:nb].topk(min(args.rivals,nb),1).indices)
    if nc>1: ri.append(sim[:,nb:].topk(min(args.rivals,nc-1),1).indices+nb)
    ix=torch.cat(ri,1)
    rivals=allv[ix]; rt=allt[ix]
    # J1: prefer existing descriptions which support own class over its rivals.
    ds=unit(desc)
    own=(ds*unit(t)[:,None]).sum(-1)
    other=torch.einsum("cjd,crd->cjr",ds,rt).amax(-1)
    visual=(unit(ds+gap[:,None])*raw[:,None]).sum(-1)
    logits=8*(own-other)+4*visual
    a=logits.masked_fill(~mask,-float("inf")).softmax(1)
    target=unit((a[...,None]*unit(ds+gap[:,None])).sum(1))
    descdelta=tangent(raw,target-raw)
    # Matched total scale, no uncontrolled increase in correction magnitude.
    descdelta=cap_delta(descdelta,dc.norm(dim=1,keepdim=True))
    d1=.5*dc+.5*descdelta
    j1=unit(raw+d1)
    # J2: exact minimizer of ||u-dc||^2+lambda_c||u||^2.
    # High visual reliability / low prior agreement means stronger shrinkage.
    reliability=c["var"]/(c["var"]+c["err_t"]+1e-8)
    alpha=(2*reliability).clamp(.05,1.)
    j2=unit(raw+alpha[:,None]*dc)
    # J3: held-out support cannot enter its own 4-shot prototype or C1.
    # Same-stage competitor means contain other classes only.
    gain=[]
    for i in range(ss.shape[1]):
        train=torch.cat((ss[:,:i],ss[:,i+1:]),1)
        mu=unit(train.mean(1))
        pl=hprev.c1_targets(train,mu,t,desc,mask,bv,bt,tr,tau,nets,False)
        q=ss[:,i:i+1]
        sim_l=.5*(mu@allv.T+unit(t)@allt.T)
        sim_l[torch.arange(nc,device=raw.device),nb+torch.arange(nc,device=raw.device)]=-float("inf")
        ir=[]
        if nb: ir.append(sim_l[:,:nb].topk(min(args.rivals,nb),1).indices)
        if nc>1: ir.append(sim_l[:,nb:].topk(min(args.rivals,nc-1),1).indices+nb)
        rv=allv[torch.cat(ir,1)]
        gain.append((class_margin(q,pl,rv)-class_margin(q,mu,rv)).squeeze(1))
    gain=torch.stack(gain,1)
    lower=gain.mean(1)-gain.std(1,unbiased=False)/math.sqrt(gain.shape[1])
    a3=torch.sigmoid(lower/args.loo_temp)
    j3=unit(raw+a3[:,None]*dc)
    # J4: class-specific contrast subspace built from visual and text rivals.
    vd=unit(raw[:,None]-rivals); td=unit(unit(t)[:,None]-rt)
    mat=torch.cat((vd,td),1)
    _,sv,vh=torch.linalg.svd(mat,full_matrices=False)
    valid=(sv>sv[:,:1].clamp_min(1e-8)*1e-4).to(raw.dtype)
    U=vh[:,:min(args.rivals*2,vh.shape[1])]
    valid=valid[:,:U.shape[1]]
    inside=torch.einsum("cr,crd->cd",torch.einsum("cd,crd->cr",dc,U)*valid,U)
    # Keep half of the orthogonal component; don't assume it is useless.
    d4=.5*dc+.5*inside
    j4=unit(raw+d4)
    shared=dc.mean(0,keepdim=True)
    # Additional shared-shift intervention: attenuate only the component
    # aligned with historical competitors, not every shared component.
    risk=unit((rivals[:,:min(args.rivals,nb)].mean((0,1),keepdim=False)-raw.mean(0))[None])
    harmful=(shared*risk).sum(-1,keepdim=True).clamp_min(0)*risk
    jshared=unit(raw+dc-harmful)
    joint=unit(raw+(alpha*a3)[:,None]*(.5*d1+.5*d4)-.5*harmful)
    geo=[]
    for i in range(nc):
        geo.append({"local_class":i,"visual_uncertainty":float(c["var"][i]),
                    "text_risk":float(c["err_t"][i]),"alpha_J2":float(alpha[i]),
                    "alpha_J3":float(a3[i]),"loo_margin_gain":float(gain[i].mean()),
                    "loo_lower":float(lower[i]),"nearest_rival_sim":float(sim[i,ix[i]].max()),
                    "c1_delta_norm":float(dc[i].norm()),"contrast_fraction":float(inside[i].norm()/dc[i].norm().clamp_min(1e-8))})
    return {"raw":raw,"C1":p,"J1_desc":j1,"J2_prior":j2,"J3_loo":j3,"J4_subspace":j4,"J4_shared":jshared,"J1234":joint},geo

class Moments:
    """Balanced and sample-weighted uncentered moments plus class means.
    Only aggregate state persists. Centering/intercept are analytic.
    """
    def __init__(self):
        self.G=None; self.Gn=None; self.means=None; self.counts=None
    @torch.no_grad()
    def add(self,classes):
        # classes: list of [n_i,d] tensors, current session only.
        mu=torch.stack([x.mean(0) for x in classes])
        n=mu.new_tensor([len(x) for x in classes])
        x=torch.cat(classes,0)
        w=torch.cat([x.new_full((len(a),),1./len(a)) for a in classes])
        g=x.T@(x*w[:,None])
        gn=x.T@x
        self.G=g if self.G is None else self.G+g
        self.Gn=gn if self.Gn is None else self.Gn+gn
        self.means=mu if self.means is None else torch.cat((self.means,mu))
        self.counts=n if self.counts is None else torch.cat((self.counts,n))
    @torch.no_grad()
    def system(self,balanced=True):
        n=len(self.means)
        pi=torch.full_like(self.counts,1./n) if balanced else self.counts/self.counts.sum()
        m=pi@self.means
        g=self.G/n if balanced else self.Gn/self.counts.sum()
        g=g-m[:,None]*m[None]
        b=(self.means-m).T*pi[None]
        e,U=torch.linalg.eigh((g+g.T)*.5)
        return e.clamp_min(0),U,b,m,pi

def standardized(s):
    # Per-query, across seen classes, no batch/test-distribution fitting.
    return (s-s.mean(-1,keepdim=True))/s.std(-1,keepdim=True,unbiased=False).clamp_min(1e-6)

@torch.no_grad()
def ridge_scores(q,stats,prior,balanced,with_prior,spectral,ridges,system=None):
    e,U,b,m,pi=stats.system(balanced) if system is None else system
    n=len(pi)
    # Match one-hot centered regression scale: 1/C prior amplitude.
    p=(prior-prior.mean(0,keepdim=True)).T/n if with_prior else torch.zeros_like(b)
    bp=U.T@b; pp=U.T@p
    mean_e=e.mean().clamp_min(1e-8)
    if spectral:
        between=((stats.means-m)@U).square().mean(0)
        # Penalize weakly discriminative directions more, cap anisotropy.
        fisher=between/(e+.1*mean_e)
        scale=((fisher.mean()+.05)/(fisher+.05)).clamp(.25,4.)
    else: scale=torch.ones_like(e)
    proj=(q-m)@U
    out={}
    for r in ridges:
        lam=r*mean_e*scale
        w=(bp+lam[:,None]*pp)/(e+lam).clamp_min(1e-8)[:,None]
        out[r]=proj@w+pi
    return out

def random_map(x,R):
    return unit(F.relu(x@R))

@torch.no_grad()
def protect(bank,old_head,sv,nb,args):
    """J7: alternating most-violated proxy halfspaces, no gradient.
    Constraints on historical proxies, not guaranteed on real old samples.
    Old weights immutable, trust radius on new weights.
    """
    initial=bank["p_C1"]
    if not nb: return initial.clone(),{"proxy_before":0.,"proxy_after":0.}
    if old_head is None or len(old_head)!=nb: raise ValueError("Historical head mismatch")
    old=old_head; p=initial[nb:]; new=p.clone()
    ro=hprev.replay_points(bank,nb).flatten(0,1)
    yo=torch.arange(nb,device=p.device).repeat_interleave(ro.shape[0]//nb)
    own=(ro*old[yo]).sum(1)
    old_rival=(ro@old.T).masked_fill(F.one_hot(yo,nb).bool(),-float("inf")).amax(1)
    # Preserve old internal margin when possible, never force infeasible hard margin.
    upper=own-torch.minimum((own-old_rival).clamp_min(0),own.new_full(own.shape,args.margin))
    q=sv.flatten(0,1)
    yn=torch.arange(len(p),device=p.device).repeat_interleave(sv.shape[1])
    def bounds(v):
        ns=q@v.T
        mask=F.one_hot(yn,len(p)).bool()
        within=ns.masked_fill(mask,-float("inf")).amax(1)
        lo=torch.maximum((q@old.T).amax(1),within)+args.margin
        return lo
    def violation(v):
        lo=bounds(v)
        h=(ro@v.T-upper[:,None]).clamp_min(0)
        n=(lo-(q*v[yn]).sum(1)).clamp_min(0)
        return .5*(h.mean()+n.mean())
    before=float(violation(new))
    for _ in range(args.protect_steps):
        h=ro@new.T-upper[:,None]
        val,idx=h.max(0)
        d_old=val.clamp_min(0)[:,None]*ro[idx]
        lo=bounds(new)
        err=(lo-(q*new[yn]).sum(1)).clamp_min(0).reshape(len(p),-1)
        v,ix=err.max(1)
        d_new=v[:,None]*sv[torch.arange(len(p),device=p.device),ix]
        new=unit(p+cap_delta(tangent(p,new-p+.5*(d_new-d_old)),args.protect_cap))
    return torch.cat((old,new)),{"proxy_before":before,"proxy_after":float(violation(new))}

class State:
    def __init__(self,mb,anchor,args,seed,metric):
        self.mb=mb; self.anchor=anchor; self.args=args; self.metric=metric
        self.bank=None; self.oldv=None; self.oldt=None; self.head=None
        self.linear=Moments(); self.random={}
        if metric=="cosine":
            g=torch.Generator().manual_seed(seed+7703)
            for dim in args.random_dims:
                R=torch.randn(mb["W"].shape[0],dim,generator=g).to(mb["W"].device)
                self.random[dim]=(R,Moments())
    @torch.no_grad()
    def update(self,ss,raw,t,proto,classes,base):
        args=self.args; W=self.mb["W"]
        nb=0 if self.bank is None else len(self.bank["raw"])
        rep={"raw":raw,"support":ss,"text":t,"p":proto}
        chunk=hprev.chunk(rep,self.mb,self.anchor)
        self.bank=hprev.append_bank(self.bank,chunk)
        self.oldv=raw if self.oldv is None else torch.cat((self.oldv,raw))
        self.oldt=t if self.oldt is None else torch.cat((self.oldt,t))
        # Original base full features used at session 0; thereafter only five supports.
        mapped=[unit(x@W) for x in classes]
        self.linear.add(mapped)
        for R,st in self.random.values(): st.add([random_map(x,R) for x in mapped])
        self.head,proxy=protect(self.bank,self.head,unit(ss@W),nb,args)
        return proxy
    @torch.no_grad()
    def scores(self,z):
        b=self.bank; args=self.args; mb=self.mb
        q=unit(z@mb["W"]); rec=hprev.reconstruction(q,b,args)
        p=b["p_C1"]; base=q@p.T; ctrl=base+D4*rec
        out={}
        for s in SOURCES:
            sc=q@b["p_"+s].T
            out[s+"_cos"]=sc
            out[s+"_D4"]=sc+D4*rec
        qch=unit(q*mb["channel"])
        out["C1_D2D4"]=.5*(base+qch@unit(p*mb["channel"]).T)+D4*rec
        out["C1_G8D4"]=.5*(base+gprev.gap_remove(q,mb["gap"])@gprev.gap_remove(p,mb["gap"]).T)+D4*rec
        out["C1_F6"]=base+.5*(.5+2*b["loo"]).clamp(.5,1.5)[None]*rec
        out["J7_protect"]=q@self.head.T+D4*rec
        s0=standardized(ctrl)
        sys_bal=self.linear.system(True)
        sys_unbal=self.linear.system(False)
        for prior_on,balanced,name,prior,system in (
                (False,True,"J6_no_prior",p,sys_bal),
                (True,False,"J6_unbalanced",p,sys_unbal),
                (True,True,"J6_balanced",p,sys_bal),
                (True,True,"J8_joint",b["p_J1234"],sys_bal)):
            rr=ridge_scores(q,self.linear,prior,balanced,prior_on,False,RIDGES,system)
            for r,sc in rr.items():
                for a in BLENDS:
                    out["%s_r%g_a%g"%(name,r,a)]=(1-a)*s0+a*standardized(sc)
        rr=ridge_scores(q,self.linear,p,True,True,True,RIDGES,sys_bal)
        for r,sc in rr.items():
            for a in BLENDS: out["J8_spectral_r%g_a%g"%(r,a)]=(1-a)*s0+a*standardized(sc)
        for dim,(R,st) in self.random.items():
            qr=random_map(q,R); pr=random_map(p,R)
            rr=ridge_scores(qr,st,pr,True,False,False,RIDGES)
            for r,sc in rr.items():
                for a in BLENDS: out["J5_rp%d_r%g_a%g"%(dim,r,a)]=(1-a)*s0+a*standardized(sc)
        return out

def metrics(x,y,ids,t,args,seed):
    cv=pooled_within(support_stats(x,ids,y))
    mb=metric_bank(x,y,ids,cv,args,seed)
    bv=torch.stack([unit(x[y==i].mean(0,keepdim=True))[0] for i in ids])
    for b in mb.values():
        b["gap"]=unit((unit(bv@b["W"])-unit(t[ids]@b["W"])).mean(0,keepdim=True))[0]
    return mb,cv.trace(),bv

def transitions(sc,ref,y,base,start):
    pred=sc.argmax(1); prev=ref.argmax(1)
    a=prev==y; b=pred==y
    result={}
    groups={"all":torch.ones_like(a),"base":y<base,"novel":y>=base}
    if start: groups["current"]=y>=start; groups["history"]=y<start
    for name,m in groups.items():
        result[name+"_n"]=int(m.sum())
        result[name+"_fixed"]=int((m&~a&b).sum())
        result[name+"_broken"]=int((m&a&~b).sum())
    # Cross-stage true-vs-rival margin; normalized within each score row.
    if start:
        s=standardized(sc); r=standardized(ref)
        for name,m,lo,hi in (("history",y<start,start,len(sc[0])),("current",y>=start,0,start)):
            target=y[m][:,None]
            mm=s[m].gather(1,target).squeeze(1)-s[m,lo:hi].amax(1)
            rr=r[m].gather(1,target).squeeze(1)-r[m,lo:hi].amax(1)
            result[name+"_margin_delta"]=float((mm-rr).mean())
    return result

@torch.no_grad()
def validate(pools,queries,fit,novel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed):
    rows=[]
    for ep in range(max(3,args.val_episodes)):
        g=torch.Generator().manual_seed(seed+ep*1009)
        old=list(fit); scenario=("random","hard","reduced_history")[ep%3]
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        way=args.episode_way
        if scenario=="reduced_history":
            old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
            way=max(2,way//2)
        groups=fprev.semantic_groups(order,t,way) if scenario=="hard" else [order[i:i+way] for i in range(0,len(order),way)]
        bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in old])
        states={m:State(b,anchors[m],args,seed,m) for m,b in mb.items()}
        qs=[]; ys=[]; trajectory={}; harm={}; offset=0; oldv=None; oldt=None
        for session,ids in enumerate([old]+groups):
            if not session: ss=base_support(pools,ids,seed+ep*1009+555); raw=bv; classes=[pools[i] for i in ids]
            else: ss,_=sample_support(pools,ids,g); raw=unit(ss.mean(1)); classes=list(ss)
            proto,_=transfer(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets,oldv,oldt,not session,args)
            qs.extend(queries[i] for i in ids)
            ys.extend(torch.full((len(queries[i]),),offset+j,device=t.device,dtype=torch.long) for j,i in enumerate(ids))
            q=torch.cat(qs); y=torch.cat(ys)
            for m,state in states.items():
                state.update(ss,raw,t[ids],proto,classes,len(old))
                for name,sc in state.scores(q).items():
                    pred=sc.argmax(1); k=m,name
                    trajectory.setdefault(k,[]).append(100*float((pred==y).float().mean()))
                    if session: harm.setdefault(k,[]).append(rates(pred,y,len(old),offset)["harmonic_acc"])
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        for (m,name),v in trajectory.items():
            rows.append({"metric":m,"method":name,"episode":ep,"scenario":scenario,
                         "A_avg":float(np.mean(v)),"A_base":v[0],"Final_acc":v[-1],
                         "H_avg":float(np.mean(harm[m,name]))})
        print("J pseudo episode",ep+1,"/",max(3,args.val_episodes),flush=True)
    return rows

def aggregate(rows):
    groups={}; ref={}
    for r in rows:
        groups.setdefault((r["metric"],r["method"]),[]).append(r)
        if r["method"]=="C1_D4": ref[r["metric"],r["episode"]]=r["A_avg"]
    out=[]
    for (m,n),rr in groups.items():
        gains=[r["A_avg"]-ref[m,r["episode"]] for r in rr]
        avg=float(np.mean([r["A_avg"] for r in rr]))
        out.append({"metric":m,"method":n,"A_avg":avg,"gain_std":float(np.std(gains)),
                    "selection_score":avg-.5*float(np.std(gains)),
                    "A_base":float(np.mean([r["A_base"] for r in rr])),
                    "Final_acc":float(np.mean([r["Final_acc"] for r in rr])),
                    "H_avg":float(np.mean([r["H_avg"] for r in rr]))})
    return out

def fit_round(x,y,t,desc,mask,args,seed,tau,beta,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=x.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    anchors,ar=hprev.choose_anchors(pools,queries,fit,sel,t,mb,beta,args,seed)
    # Fit only original C1 and its analytic transfer statistics, as before.
    nets,loss=cprev.train_nets(pools,fit,t,desc,mask,tau,tr,args,seed)
    write_csv(out/"c1_train_loss.csv",loss); write_csv(out/"anchor_selection.csv",ar)
    val=validate(pools,queries,fit,sel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+2003)
    va=aggregate(val)
    chosen=max(va,key=lambda r:(r["selection_score"],r["H_avg"]))
    au=validate(pools,queries,fit,audit,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+3007)
    for n,rr in (("selection_episodes",val),("selection_summary",va),("audit_episodes",au),("audit_summary",aggregate(au))):
        write_csv(out/(n+".csv"),rr)
    meta={"fit":fit,"selection":sel,"audit":audit,"anchors":anchors,"selected":chosen,
          "selection_rule":"base-only mean Avg - .5 paired gain std; audit not used",
          "random_dims":args.random_dims,"ridge_multiples":RIDGES,"blend_strengths":BLENDS,
          "J1":"existing description contrast, not new generated comparisons",
          "J7":"bounded alternating proxy halfspaces, no true history guarantee",
          "C1":"existing base-only control; all new J modules gradient-free",
          "test_cache":"evaluation only"}
    (out/"selected.json").write_text(json.dumps(meta,indent=2))
    torch.save({"models":{k:v.state_dict() for k,v in nets.items()},"meta":meta},out/"transfer_base.pt")
    return nets,anchors,(chosen["metric"],chosen["method"])

@torch.no_grad()
def restore_base(checkpoint,x,y,t,args,seed,cfg,out):
    """Resume only the completed base fit; official evaluation starts at S0.
    Require the original J configuration and verify saved class split.
    Do not read any official test results when restoring.
    """
    path=Path(checkpoint).expanduser().resolve()
    prev=path.parent
    saved_cfg, saved_args_text=(prev/"config.txt").read_text().rsplit("\n",1)
    if saved_cfg!=str(cfg):
        raise ValueError("Resume config mismatch: use the same dataset/trainer configuration")
    saved_args=ast.literal_eval(saved_args_text)
    skip={"output","self_test","resume_base","encode_batch","query_chunk"}
    for k,v in vars(args).items():
        if k not in skip and (k not in saved_args or saved_args[k]!=v):
            raise ValueError("Resume argument mismatch for %s: saved=%r current=%r"%(k,saved_args.get(k),v))
    # This is a local checkpoint from a previous trusted J run.
    obj=torch.load(path,map_location=t.device)
    meta=obj["meta"]; states=obj["models"]
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    if (fit,sel,audit)!=(meta["fit"],meta["selection"],meta["audit"]):
        raise ValueError("Resume class split mismatch")
    del pools,queries
    # C1 is the only learned module used by J. Load the original analytic
    # buffers directly instead of refitting the kernel or other A/C nets.
    bank=cprev.prev.Analytic.__new__(cprev.prev.Analytic)
    torch.nn.Module.__init__(bank)
    expected={"keys","alpha","text_risk","visual_risk","noise","basis","lowrank"}
    if set(states["analytic"])!=expected:
        raise ValueError("Unexpected analytic checkpoint schema")
    for name,value in states["analytic"].items():
        bank.register_buffer(name,value)
    net=cprev.Residual(t.shape[1],args.width,args.steps,True,False).to(t.device)
    net.load_state_dict(states["C1_precision_reg"],strict=True)
    nets={"analytic":bank.eval(),"C1_precision_reg":net.eval()}
    chosen=meta["selected"]
    for filename in ("anchor_selection.csv","c1_train_loss.csv","selection_episodes.csv",
                     "selection_summary.csv","audit_episodes.csv","audit_summary.csv","selected.json"):
        shutil.copy2(prev/filename,out/filename)
    shutil.copy2(path,out/"transfer_base.pt")
    (out/"resumed_from.txt").write_text(str(path)+"\n")
    print("Restored J base fit and locked selection:",path,flush=True)
    return nets,meta["anchors"],(chosen["metric"],chosen["method"])

@torch.no_grad()
def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg); seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1; dm.num_inc_shot=-1
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time(); beta=float(cfg.DATASET.BETA); tau=float(cfg.TRAINER.BiMC.TAU)
    ts=[]; ds=[]; dys=[]; test_cache=[]; label_cache=[]
    rows=[]; trans=[]; geo=[]; proxies=[]
    states={}; histories={r:[] for r in range(args.repeats)}; cov_banks={}
    oldvs={}; oldts={}
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Noncontiguous class IDs")
        names=np.asarray(dm.class_names)[ids]
        tf,_=model.inference_text_feature(names,dm.template,start)
        desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*tf.float()+lam*dp.float()); ds.append(desc.float()); dys.append(labels)
        t=torch.cat(ts); td,tm=desc_pack(torch.cat(ds),torch.cat(dys),range(len(t)),args.desc_limit)
        train_ds=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        if not session:
            x,y=encode_dataset(model,train_ds,None,args.encode_batch,dm.num_workers,start)
            x=unit(x.float()); y=y.to(x.device)
            bst=support_stats(x,ids,y); mbs,tr,bv=metrics(x,y,ids,t,args,seed)
            # Enable gradients ONLY for the existing lightweight C1 fit.
            if args.resume_base:
                nets,anchors,chosen=restore_base(args.resume_base,x,y,t,args,seed,cfg,out)
            else:
                with torch.enable_grad():
                    nets,anchors,chosen=fit_round(x,y,t,td,tm,args,seed,tau,beta,out)
            pool={int(i):x[y==int(i)] for i in ids}
            basepacks={r:base_support(pool,ids,seed+555+r*1009) for r in range(args.repeats)}
            base_classes=[pool[int(i)] for i in ids]
            del pool
        else:
            # Encode union of the matched support indices once, not all novel train data.
            selections={r:support_indices(train_ds,ids,5,seed,r) for r in range(args.repeats)}
            union=sorted(set(i for v in selections.values() for i in v)); lookup={i:j for j,i in enumerate(union)}
            ux,uy=encode_dataset(model,train_ds,union,args.encode_batch,dm.num_workers,start)
            ux=unit(ux.float()); uy=uy.to(ux.device)
        # Only encode the new test classes; old test features are eval-only cache.
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        zx,zy=encode_dataset(model,test_ds,testix,args.encode_batch,dm.num_workers,start)
        test_cache.append(unit(zx.float())); label_cache.append(zy.to(zx.device))
        z=torch.cat(test_cache); targets=torch.cat(label_cache)
        dscore=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            if not session: ss=basepacks.pop(rep); st=bst; classes=base_classes
            else:
                ix=torch.as_tensor([lookup[i] for i in selections[rep]],device=ux.device)
                xx,yy=ux[ix],uy[ix]; st=support_stats(xx,ids,yy)
                if not bool((st["count"]==5).all()): raise RuntimeError("Invalid novel shot")
                ss=torch.stack([xx[yy==int(i)] for i in ids]); classes=list(ss)
            raw=unit(st["sum"]/st["count"][:,None])
            proto,gg=transfer(ss,raw,t[start:],td[start:],tm[start:],bv,t[:base],tr,tau,nets,
                              oldvs.get(rep),oldts.get(rep),not session,args)
            for g in gg: geo.append({"session":session,"repeat":rep,"class_id":int(ids[g["local_class"]]),**g})
            oldvs[rep]=raw if not session else torch.cat((oldvs[rep],raw))
            oldts[rep]=t[start:] if not session else torch.cat((oldts[rep],t[start:]))
            histories[rep].append(st); stat=combine_stats(histories[rep])
            allraw=unit(stat["sum"]/stat["count"][:,None])
            v=calibrated_visual(allraw,base,cfg,model)
            core=z@fusion(t,v,beta).T
            gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
            weighted=shrink_cov(total_cov(st),gamma)*len(ids)
            cov_banks[rep]=weighted if not session else cov_banks[rep]+weighted
            mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
            dagger=masked_ensemble(core,mgc,dscore,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            rows.append(eval_row("baseline_bimc",core,targets,base,start,session,rep,"cosine"))
            rows.append(eval_row("baseline_bimc_dagger",dagger,targets,base,start,session,rep,"ensemble"))
            for m,mb in mbs.items():
                k=rep,m
                if not session: states[k]=State(mb,anchors[m],args,seed,m)
                state=states[k]
                proxy=state.update(ss,raw,t[start:],proto,classes,base)
                proxies.append({"session":session,"repeat":rep,"metric":m,**proxy})
                scores=state.scores(z); ref=scores["C1_D4"]
                for name,sc in scores.items():
                    label=m+"_"+name
                    rows.append(eval_row(label,sc,targets,base,start,session,rep,m,j_method=name))
                    trans.append({"experiment":label,"session":session,"repeat":rep,"metric":m,
                                  **transitions(sc,ref,targets,base,start)})
                    if (m,name)==chosen:
                        rows.append(eval_row("selected_final",sc,targets,base,start,session,rep,m,j_method=name))
                del scores,ref
            del ss,classes,proto
            print("J session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        if not session: del x,y,base_classes,basepacks
        else: del ux,uy,xx,yy
        del z,targets,dscore,train_ds,test_ds,zx,zy
        write_csv(out/"accuracy.csv",rows); write_csv(out/"error_transitions.csv",trans)
        if geo: write_csv(out/"class_geometry.csv",geo)
        write_csv(out/"proxy_constraints.csv",proxies)
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(9)
    d=16; nc=3
    args=argparse.Namespace(random_dims=[16,32],rivals=2,loo_temp=.02,margin=.02,
                            protect_steps=4,protect_cap=.08,query_chunk=16)
    mb={"W":torch.eye(d),"channel":torch.ones(d),"gap":unit(torch.randn(1,d))[0]}
    state=State(mb,.25,args,9,"cosine")
    # Compare moments to an explicit weighted design, then exercise 3 sessions.
    for step in range(3):
        ss=unit(torch.randn(nc,5,d)); raw=unit(ss.mean(1))
        proto={s:raw for s in SOURCES}
        old=state.head
        state.update(ss,raw,raw,proto,list(ss),nc)
        if old is not None:
            torch.testing.assert_close(state.head[:len(old)],old,atol=0,rtol=0)
            assert float((state.head[len(old):]-state.bank["p_C1"][len(old):]).norm(dim=1).max())<=args.protect_cap+1e-5
        q=unit(torch.randn(7,d)); scores=state.scores(q)
        one=state.scores(q[:1])
        for k,v in scores.items():
            assert v.shape==(7,nc*(step+1)) and torch.isfinite(v).all(),k
            torch.testing.assert_close(v[:1],one[k],atol=2e-4,rtol=2e-4)
        y=torch.arange(7)%(nc*(step+1))
        # Exercise the same record call as the official evaluation, with metadata.
        row=eval_row("self_test",scores["C1_D4"],y,nc,nc*step,step,0,"cosine",j_method="C1_D4")
        assert row["j_method"]=="C1_D4"
        tr=transitions(scores["C1_D4"],scores["C1_D4"],y,nc,nc*step)
        assert tr["all_fixed"]==0 and tr["all_broken"]==0
    ms=Moments(); aa=[unit(torch.randn(8,d)),unit(torch.randn(5,d)),unit(torch.randn(11,d))]
    ms.add(aa[:2]); ms.add(aa[2:])
    e,U,b,m,pi=ms.system(True)
    x=torch.cat(aa); w=torch.cat([x.new_full((len(a),),1./(3*len(a))) for a in aa])
    Y=F.one_hot(torch.arange(3).repeat_interleave(torch.tensor([8,5,11])),3).float()
    xc=x-m; yc=Y-pi
    G=xc.T@(xc*w[:,None]); B=xc.T@(yc*w[:,None])
    torch.testing.assert_close((U*e)@U.T,G,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(b,B,atol=1e-6,rtol=1e-5)
    class MockC1(torch.nn.Module):
        def forward(self,c,bank):
            return unit(.8*c["raw"]+.2*c["aligned"])
    ss=unit(torch.randn(3,5,d)); raw=unit(ss.mean(1))
    bv=unit(torch.randn(6,d)); bt=unit(torch.randn(6,d))
    tt=unit(torch.randn(3,d)); ds=unit(torch.randn(3,4,d)); mask=torch.ones(3,4,dtype=torch.bool)
    nets={"C1_precision_reg":MockC1(),"analytic":None}
    pp,gg=transfer(ss,raw,tt,ds,mask,bv,bt,.1,16.,nets,bv,bt,False,args)
    assert set(pp)==set(SOURCES) and len(gg)==3
    assert all(torch.isfinite(v).all() and v.shape==raw.shape for v in pp.values())
    print("J1-J8 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=.0003); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--random_dim",type=int,default=1024)
    p.add_argument("--random_dims",default="512,1024"); p.add_argument("--rivals",type=int,default=4)
    p.add_argument("--loo_temp",type=float,default=.02); p.add_argument("--margin",type=float,default=.02)
    p.add_argument("--protect_steps",type=int,default=8); p.add_argument("--protect_cap",type=float,default=.08)
    p.add_argument("--encode_batch",type=int,default=64); p.add_argument("--query_chunk",type=int,default=512)
    p.add_argument("--resume_base",default=None,help="Reuse completed J transfer_base.pt and locked base selection")
    p.add_argument("--output",default="output/solution_j1_j8"); p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.data_cfg or not args.train_cfg: p.error("--data_cfg and --train_cfg required")
    args.random_dims=sorted(set(int(a) for a in args.random_dims.split(",")))
    if min(args.repeats,args.train_steps,args.episode_way,args.val_episodes,args.width,args.steps,args.desc_limit,args.random_dim,args.rivals,args.protect_steps,args.encode_batch,args.query_chunk,*args.random_dims)<1 or args.width%4 or not 0<args.ridge<=1 or not 0<args.protect_cap<=.2 or args.loo_temp<=0:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
