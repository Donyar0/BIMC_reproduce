"""S1-S8: serial prototype enhancement, matched C1+D4 controls,
and fit-class-only pair risk selection. Frozen CLIP and existing C1.
S1 visual input; S2 text input; S3 joint; S4 text/prior ridge;
S5 base/novel matching and D4 reconstruction ablation;
S6 risk gate; S7 group-balanced risk gate; S8 serial joint+gate.
Two fixed support views; no extra unique samples or test augmentation.
Historical class prototypes committed at arrival. No test fitting.
Selection and audit reuse R pseudo protocols; both base and novel
accuracy constrained relative to fixed exploratory Q2.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_o1_o8 as oprev
from scripts import eval_solution_n1_n8 as nprev
from scripts import eval_solution_l_global as lprev
from scripts.eval_solution_o1_o8 import (
    j,unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    encode_dataset,total_cov,shrink_cov,covariance_scores,description_scores,
    masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
    fusion,weights,split_base,desc_pack,sample_support,eval_row,base_support,
    metric_bank,metrics,transfer,restore_base,transitions,standardized,
    ridge_scores,hprev,gprev,fprev,PRIMARY,choose_candidates,collect_scores,
    gate_features,apply_policy,error_counts,diagnostics,summarize_oracles,KState,
    loo_margin,features,score_diagnostics,margin,capname,cstandard,gather,k3_logits,
)
import argparse
import ast
import json
import math
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F


from scripts import eval_solution_p1_p8 as pprev


from scripts import eval_solution_q1_q8 as qprev
from scripts.eval_solution_q1_q8 import modal_reliability


from scripts import eval_solution_r1_r8 as rprev
from scripts.eval_solution_r1_r8 import encode_aug,controls,FIXED_Q

FAMILIES=tuple("S%d"%i for i in range(1,9))
SAVE_SCORES=False
BASE_TOL=.10
NOVEL_TOL=.10

# (visual strength, text strength, base policy, reconstruct augmented)
# zero strengths exactly reproduce frozen original C1+D4.
SPECS={
    "S1_v025":(.25,0.,False,False),
    "S1_v05":(.5,0.,False,False),
    "S1_v1":(1.,0.,False,False),
    "S2_t025":(0.,.25,False,False),
    "S2_t05":(0.,.5,False,False),
    "S2_t1":(0.,1.,False,False),
    "S3_joint025":(.25,.25,False,False),
    "S3_joint05":(.5,.5,False,False),
    "S3_joint1":(1.,1.,False,False),
    "S5_visual_matched":(.5,0.,True,False),
    "S5_text_matched":(0.,.5,True,False),
    "S5_joint_matched":(.5,.5,True,False),
    "S5_joint_reconstruct":(.5,.5,True,True),
    "S5_base_only":(.5,.5,"base",False),
}
JOINT="S3_joint05"
RISK_HEADS=("S1_v05","S2_t05","S3_joint05","S4_prior_a0.2_l1","S4_prior_a0.5_l1",
            "S5_joint_matched","S5_joint_reconstruct","S5_base_only")

class SBank:
    def __init__(self,mb,beta,args,nets,tr,tau):
        self.mb=mb; self.W=mb["W"]; self.beta=beta; self.args=args
        self.nets=nets; self.tr=tr; self.tau=tau
        self.raw=None; self.gap=None; self.banks={}; self.visual={}; self.text={}
        self.base_v={}; self.base_t={}; self.delta={}

    @torch.no_grad()
    def add(self,views,packed,t,desc,mask,state,start,base):
        # Original five supports: packed [C,K,3,D]. All base training
        # features only enter base means; support geometry remains five.
        original=packed[:,:,0]
        raw=unit(torch.stack([a[:,0].mean(0) for a in views]))
        if start==0: self.gap=(raw-unit(t)).mean(0,keepdim=True)
        allraw=rprev.cat(self.raw,raw); C=len(allraw)
        tc=t[start:]
        d=unit(desc[start:]); mm=mask[start:]
        ta=unit(t)
        ri=(.5*(raw@allraw.T)+.5*(unit(tc)@ta.T))
        ri=ri.masked_fill(F.one_hot(torch.arange(start,C,device=t.device),C).bool(),-float("inf"))
        nbr=ri.topk(min(5,C-1),1).indices
        da=unit(d+self.gap[:,None])
        vdiff=(da*raw[:,None]).sum(-1)-torch.einsum("cmd,ckd->cmk",da,allraw[nbr]).amax(-1)
        tdiff=(d*unit(tc)[:,None]).sum(-1)-torch.einsum("cmd,ckd->cmk",d,ta[nbr]).amax(-1)
        w=(8*tdiff+8*vdiff).masked_fill(~mm,-float("inf")).softmax(1)
        newtext=unit((d*w[:,:,None]).sum(1))
        def augment(a):
            # Each original image has total weight one; no 15-shot fiction.
            sim=(a*a[...,0:1,:]).sum(-1)
            return unit((a*(8*sim).softmax(-1)[...,None]).sum(-2))
        asup=augment(packed)
        av=[augment(a) for a in views]
        for name,(vstrength,tstrength,matched,recon) in SPECS.items():
            enable=(matched is True) or (matched=="base" and start==0) or (matched is False and start>0)
            vs=vstrength if enable else 0.; ts=tstrength if enable else 0.
            sv=unit((1-vs)*original+vs*asup) if vs else original
            mu=unit(torch.stack([unit((1-vs)*a[:,0]+vs*b).mean(0) for a,b in zip(views,av)])) if vs else raw
            text=unit((1-ts)*tc+ts*newtext) if ts else tc
            if start==0:
                self.base_v[name]=mu; self.base_t[name]=text
            # C1 is applied to enhanced inputs; its weights are unchanged.
            if not vs and not ts and matched is not True and matched!="base":
                p=None
            else:
                p=hprev.c1_targets(sv,mu,text,desc[start:],mm,self.base_v[name],self.base_t[name],self.tr,self.tau,self.nets,start==0)
            if p is None:
                # Exact original fused prototype for unchanged arrivals.
                pc=state.bank["p_C1"][start:]
            else:
                pc=weights(fusion(text,p,self.beta),self.W)
            # Store only fused prototype plus optional alternate D4 subspace.
            self.visual[name]=rprev.cat(self.visual.get(name),mu)
            self.text[name]=rprev.cat(self.text.get(name),text)
            self.banks[name]=rprev.cat(self.banks.get(name),pc)
            if recon:
                ch=hprev.chunk({"raw":mu,"support":sv,"text":text,"p":{"C1":mu}},self.mb,self.beta)
                ch={k:ch[k] for k in ("U","center")}
                self.delta[name]=hprev.append_bank(self.delta.get(name),ch)
        self.raw=allraw

    def nbytes(self):
        vals=[self.raw,self.gap]+list(self.banks.values())+list(self.visual.values())+list(self.text.values())+list(self.base_v.values())+list(self.base_t.values())
        vals.extend(v for a in self.delta.values() for v in a.values())
        # deduplicate aliased tensors; report tensor payload, not allocator.
        return sum(v.numel()*v.element_size() for v in {id(x):x for x in vals if torch.is_tensor(x)}.values())

    @torch.no_grad()
    def scores(self,z,state):
        q=unit(z@self.W); rec=hprev.reconstruction(q,state.bank,self.args)
        out={}
        for name,p in self.banks.items():
            rr=hprev.reconstruction(q,self.delta[name],self.args) if name in self.delta else rec
            out[name]=standardized(q@p.T+j.D4*rr)
        # S4 uses the enhanced fused prototype as a prior in balanced
        # re-centered ridge. Original support moments isolate prior effect.
        e,U,b,m,pi=state.linear.system(True)
        C=len(pi); p=self.banks[JOINT]; proj=(q-m)@U
        prior=(p-p.mean(0,keepdim=True)).T/C
        bp=U.T@b; pp=U.T@prior
        for alpha in (0.,.2,.5):
            for scale in (1.,10.):
                lam=scale*e.mean().clamp_min(1e-8)
                w=(bp+lam*alpha*pp)/(e+lam)[:,None]
                rr=standardized(proj@w+pi)
                out["S4_prior_a%g_l%g"%(alpha,scale)]=.5*out[JOINT]+.5*rr
        return out

def pair_features(f):
    """Observable per-query, per-proposed-class risk. Reference Q2.
    No query batch normalization or true-label input. Fixed head order."""
    ref=f["controls"]["Q2_locked"]; s=f["s"]; B=f["base"]
    heads=torch.stack([f["heads"][k] for k in RISK_HEADS],1)
    pred=heads.argmax(2); N,H,C=heads.shape
    def diff(sc):
        return sc.gather(1,pred)-sc.gather(1,ref[:,None])
    dh=heads.gather(2,pred[:,:,None]).squeeze(2)-heads.gather(2,ref[:,None,None].expand(N,H,1)).squeeze(2)
    vote=(pred[:,:,None]==pred[:,None,:]).float().mean(2)
    support=f["loo"]; mr=f["modal"]
    rp=support[pred]; rr=support[ref][:,None].expand_as(rp)
    identity=torch.eye(H,device=s.device)[None].expand(N,H,H)
    x=torch.stack((diff(s),diff(f["raw"]),diff(f["text"]),diff(f["core"]),
                   diff(f["km"]),dh,vote,margin(s)[:,None].expand_as(dh),
                   rp,rr,rp-rr,mr[pred,0]-mr[ref,0][:,None],
                   mr[pred,1]-mr[ref,1][:,None],
                   (pred<B).float(),(ref<B).float()[:,None].expand_as(dh)),2)
    return torch.cat((x,identity),2),pred,ref

@torch.no_grad()
def fit_risk(records):
    X=[]; Y=[]; G=[]
    for rec in records:
        f=rec["f"]; y=rec["y"]; x,p,ref=pair_features(f)
        valid=p!=ref[:,None]
        target=(p==y[:,None]).float()-(ref==y).float()[:,None]
        X.append(x[valid]); Y.append(target[valid]); G.append((y<rec["base"])[:,None].expand_as(valid)[valid])
    x=torch.cat(X); y=torch.cat(Y); group=torch.cat(G)
    D=x.shape[1]
    if not len(x):
        return {k:{"mean":torch.zeros(D),"std":torch.ones(D),"w":torch.zeros(D+1),"n":0} for k in ("plain","balanced")}
    mean=x.mean(0); std=x.std(0,unbiased=False).clamp_min(1e-4)
    x=((x-mean)/std).clamp(-8,8)
    x=torch.cat((x,torch.ones(len(x),1)),1)
    out={}
    for kind in ("plain","balanced"):
        w=torch.ones_like(y)
        if kind=="balanced" and group.any() and (~group).any():
            w=torch.where(group,.5/group.float().mean(),.5/(~group).float().mean())
        # Relative net correctness regression, not probability calibration.
        Gm=x.T@(x*w[:,None])/w.sum()
        rhs=x.T@(y*w)/w.sum()
        reg=torch.eye(len(rhs))*.1; reg[-1,-1]=1e-5
        out[kind]={"mean":mean,"std":std,"w":torch.linalg.solve(Gm+reg,rhs),"n":len(x)}
    return out

@torch.no_grad()
def s_predictions(f,locked=None,risk=None):
    if locked is not None and risk is None and any(key.startswith(("S6_","S7_","S8_")) for key in locked.values()):
        raise ValueError("Locked S6/S7/S8 requires the fitted risk model; pass risk explicitly.")
    pc=f["controls"]; ref=pc["Q2_locked"]; s=f["s"]
    result={n:pc[n] for n in ("O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    result.update({"Q2_control":ref,"K3_anchor":f["k3"],"primary":s.argmax(1)})
    want=None if locked is None else set(locked.values())
    def put(n,p):
        if want is None or n in want: result[n]=p
    for name,sc in f["heads"].items():
        p=sc.argmax(1)
        put(name+"_direct",p)
        # No logit lift for primary-only test: actual serial classifier.
        # Protected variant uses Q2 as anchor, changes low-margin cases.
        a=k3_logits(s,ref)
        for w in (.25,.5):
            for cap in (.2,.5):
                pp=torch.where(margin(s)<=cap,(a+w*sc).argmax(1),ref)
                put(name+"_guard_a%g_m%g"%(w,cap),pp)
    if risk is not None:
        x,p,ref=pair_features(f)
        for fam,kind in (("S6","plain"),("S7","balanced"),("S8","balanced")):
            r=risk[kind]; mu=r["mean"].to(s.device); sd=r["std"].to(s.device); w=r["w"].to(s.device)
            xx=((x-mu)/sd).clamp(-8,8)
            gain=xx@w[:-1]+w[-1]
            valid=p!=ref[:,None]
            if fam=="S8":
                # True serial joint enhancement -> C1+D4/ridge -> risk.
                allowed=torch.tensor([n.startswith(("S3_","S4_","S5_joint")) for n in RISK_HEADS],device=s.device)
                valid=valid&allowed[None]
            gain=gain.masked_fill(~valid,-float("inf"))
            g,ix=gain.max(1); challenger=p.gather(1,ix[:,None]).flatten()
            B=f["base"]; cross=(ref<B)!=(challenger<B)
            for th in (0.,.05,.1,.2):
                for penalty in (0.,.05,.15):
                    # S7/S8 add explicit cross-group protection;
                    # same-group switches keep original threshold.
                    limit=th+penalty*cross.float()
                    put("%s_h%g_p%g"%(fam,th,penalty),torch.where(g>limit,challenger,ref))
    if locked is None: return result
    out={n:result[n] for n in ("Q2_control","O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    for name,key in locked.items(): out[name if name=="S_selected" else name+"_locked"]=result[key]
    # All direct heads are predeclared ablations, not test-selected.
    for name,sc in f["heads"].items(): out[name+"_direct"]=sc.argmax(1)
    return out

@torch.no_grad()
def pseudo_s(pools,queries,viewpools,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
    rr=[]
    # Revised protocol spans 2:1, 1.5:1, 1:1 history-to-increment ratios
    # and more sessions. Actual official ratios cannot be exactly matched
    # with disjoint base-only selection/audit class sets.
    episodes=6 if revised else 3
    for ep in range(episodes):
        g=torch.Generator().manual_seed(seed+ep*1009)
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        if revised:
            ratio=(2.,1.5,1.)[ep%3]
            nb=min(len(fit),max(4,round(len(novel)*ratio)))
            old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:nb]]
            way=max(1,round(len(novel)/(8 if ep<3 else 6)))
            scenario="ratio%g_%s"%(ratio,"hard" if ep>=3 else "random")
        else:
            old=list(fit); way=args.episode_way; scenario=("random","hard","reduced_history")[ep]
            if ep==2:
                old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
                way=max(2,way//2)
        groups=fprev.semantic_groups(order,t,way) if "hard" in scenario and way>1 else [order[i:i+way] for i in range(0,len(order),way)]
        bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in old])
        states={m:KState(b,anchors[m],args,seed,m) for m,b in mb.items()}
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None; hist=[]; cov=None; loo=None; modal=None; rb=None
        for session,ids in enumerate([old]+groups):
            if not session:
                packed=base_support(viewpools,ids,seed+ep*1009+555); ss=packed[:, :, 0]; raw=bv
                classes=[pools[i] for i in ids]; views=[viewpools[i] for i in ids]
            else:
                packed,_=sample_support(viewpools,ids,g); ss=packed[:,:,0]; raw=unit(ss.mean(1)); classes=list(ss); views=list(packed)
            proto,_=transfer(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets,oldv,oldt,not session,args)
            qs.extend(queries[i][1::2] for i in ids)
            ys.extend(torch.full((len(queries[i][1::2]),),offset+h,device=t.device,dtype=torch.long) for h,i in enumerate(ids))
            seen.extend(ids)
            for st in states.values(): st.update(ss,raw,t[ids],proto,classes,len(old))
            state=states["whitened"]
            lv=loo_margin(ss,state,t[ids],offset)
            loo=lv if loo is None else torch.cat((loo,lv))
            mv=modal_reliability(ss,state,t[seen],offset)
            modal=mv if modal is None else torch.cat((modal,mv))
            # Match baseline construction in real K/J: pooled session covariance,
            # visual calibration and the full original description bank.
            xx=torch.cat(classes)
            yy=torch.cat([torch.full((len(a),),offset+h,device=t.device,dtype=torch.long) for h,a in enumerate(classes)])
            st=support_stats(xx,range(offset,offset+len(ids)),yy)
            hist.append(st)
            gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
            cw=shrink_cov(total_cov(st),gamma)*len(ids)
            cov=cw if cov is None else cov+cw
            stat=combine_stats(hist)
            vv=calibrated_visual(unit(stat["sum"]/stat["count"][:,None]),len(old),cfg,model)
            q=torch.cat(qs); y=torch.cat(ys)
            core=q@fusion(t[seen],vv,float(cfg.DATASET.BETA)).T
            ds=torch.stack([(q@full_desc[i].T).max(1).values for i in seen],1)
            dag=masked_ensemble(core,covariance_scores(q,vv,cov/len(seen)),ds,len(old),float(cfg.DATASET.ENSEMBLE_ALPHA))
            scores,extra=collect_scores(states,q,t[seen],len(old),offset,candidates)
            X,pred,valid=gate_features(scores,extra,len(old),offset)
            kp=apply_policy(scores,X,pred,valid,kpolicy)
            f=features(state,q,scores,extra,core,dag,loo,len(old),offset,kp)
            f["modal"]=modal
            if rb is None: rb=SBank(state.mb,state.anchor,args,nets,tr,tau)
            rb.add(views,packed,t[seen],desc[seen],mask[seen],state,offset,len(old))
            f["heads"]=rb.scores(q,state)
            f["controls"]=controls(f)
            rr.append({"f":rprev.cpu_record_r(f),"y":y.cpu(),"episode":ep,"session":session,"scenario":scenario,"base":len(old)})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("S pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr




@torch.no_grad()
def assess(records,locked=None,risk=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=s_predictions(f,locked,risk)
        p.update({"K3_anchor":f["k3"],"primary":f["s"].argmax(1)})
        ref=p["Q2_control"]; names=list(p)
        pred=torch.stack(list(p.values()),1); ok=pred==y[:,None]
        b=y<r["base"]; n=~b
        acc=100*ok.float().mean(0); ba=100*ok[b].float().mean(0)
        na=100*ok[n].float().mean(0) if n.any() else torch.full_like(ba,float("nan"))
        H=2*ba*na/(ba+na).clamp_min(1e-8)
        refok=ref==y
        fixed=(~refok[:,None])&ok; broken=refok[:,None]&~ok
        sw=pred!=ref[:,None]
        # Direction is predicted-group transition, distinct from true group.
        bn=(ref[:,None]<r["base"])&(pred>=r["base"])&sw
        nn=(ref[:,None]>=r["base"])&(pred>=r["base"])&sw
        vals=torch.stack((acc,ba,na,H,sw.sum(0),
                         fixed[b].sum(0),broken[b].sum(0),fixed[n].sum(0),broken[n].sum(0),
                         (bn&fixed).sum(0),(bn&broken).sum(0),
                         (nn&fixed).sum(0),(nn&broken).sum(0)),1).tolist()
        keys=("acc","base_acc","novel_acc","H","switch_n","base_fixed","base_broken",
              "novel_fixed","novel_broken","bn_fixed","bn_broken","nn_fixed","nn_broken")
        for name,v in zip(names,vals):
            rows.append({"method":name,"episode":r["episode"],"session":r["session"],
                         "scenario":r["scenario"],**dict(zip(keys,v))})
    return rows

def summarize(rows):
    # Compute paired episode-level differences against Q2, not the
    # difference of standard deviations against a different reference.
    grouped={}
    for r in rows: grouped.setdefault((r["method"],r["episode"]),[]).append(r)
    names=sorted(set(r["method"] for r in rows)); eps=sorted(set(r["episode"] for r in rows))
    result=[]
    for name in names:
        ds=[]; db=[]; dn=[]; dh=[]; dk=[]
        for ep in eps:
            v=grouped[(name,ep)]; o=grouped[("Q2_control",ep)]; k=grouped[("K3_anchor",ep)]
            ds.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in o]))
            dk.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in k]))
            for dest,key in ((db,"base_acc"),(dn,"novel_acc"),(dh,"H")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in o if x["session"]]))
        rr=[r for r in rows if r["method"]==name]
        result.append({"method":name,"gain_Q2":float(np.mean(ds)),"gain_K3":float(np.mean(dk)),
                       "paired_std":float(np.std(ds)),"base_gain":float(np.mean(db)),
                       "novel_gain":float(np.mean(dn)),"H_gain":float(np.mean(dh)),
                       **{key:int(sum(r[key] for r in rr)) for key in ("switch_n","base_fixed","base_broken","novel_fixed","novel_broken","bn_fixed","bn_broken","nn_fixed","nn_broken")}})
    return result

def choose(old,new):
    a={r["method"]:r for r in old}; b={r["method"]:r for r in new}
    rows=[]
    for name,x in a.items():
        y=b[name]
        score=min(x["gain_Q2"],y["gain_Q2"])-.5*float(np.mean([x["paired_std"],y["paired_std"]]))
        rows.append({"method":name,"legacy_gain":x["gain_Q2"],"revised_gain":y["gain_Q2"],
                     "legacy_base_gain":x["base_gain"],"revised_base_gain":y["base_gain"],
                     "legacy_novel_gain":x["novel_gain"],"revised_novel_gain":y["novel_gain"],
                     "novel_gain":float(np.mean([x["novel_gain"],y["novel_gain"]])),
                     "H_gain":float(np.mean([x["H_gain"],y["H_gain"]])),
                     "score":score,
                     "eligible":min(x["base_gain"],y["base_gain"])>=-BASE_TOL and
                                min(x["novel_gain"],y["novel_gain"])>=-NOVEL_TOL and
                                min(x["gain_Q2"],y["gain_Q2"],x["gain_K3"],y["gain_K3"])>=-BASE_TOL})
    chosen={}
    ref=next(r for r in rows if r["method"]=="Q2_control")
    for fam in FAMILIES:
        pool=[r for r in rows if r["method"].startswith(fam+"_")]
        chosen[fam+"_explore"]=max(pool,key=lambda r:(r["score"],r["novel_gain"]))["method"]
        ok=[r for r in pool if r["eligible"] and r["score"]>0]
        chosen[fam]=max(ok,key=lambda r:(r["score"],r["novel_gain"]))["method"] if ok else "Q2_control"
    ok=[r for r in rows if r["eligible"] and r["method"].startswith(tuple(f+"_" for f in FAMILIES))]
    chosen["S_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["S_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows




@torch.no_grad()
def fit_s(x,y,packed,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
    fit,sel,audit,viewpools,viewqueries=split_base(packed,y,seed)
    pools={i:a[:,0] for i,a in viewpools.items()}; queries={i:a[:,0] for i,a in viewqueries.items()}
    del viewqueries
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    labels=all_labels.to(t.device)
    fd={i:all_desc[labels==i].to(t.device).float() for i in range(len(t))}
    common=(pools,queries,viewpools,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    # Gate coefficients use fit-class pseudo episodes only, never selection/audit labels.
    old=fit[:max(4,len(fit)*2//3)]; held=fit[len(old):]
    risk_records=pseudo_s(pools,queries,viewpools,old,held,*tail,seed+9103,*extra,False)
    risk=fit_risk(risk_records)
    del risk_records
    torch.save(risk,out/"S_risk.pt")
    sums=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=pseudo_s(*common,sel,*tail,seed+2003,*extra,revised)
        detail=assess(rr,risk=risk); sm=summarize(detail); sums.append(sm)
        write_csv(out/("S_selection_%s.csv"%name),sm)
        del rr,detail
    locked,combined=choose(*sums)
    write_csv(out/"S_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=pseudo_s(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked,risk=risk)
        write_csv(out/("S_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("S_audit_detail_%s.csv"%name),detail)
        del au,detail
    (out/"S_selected.json").write_text(json.dumps({"locked":locked,"fixed_Q_control":FIXED_Q,
        "base_tol_pp":BASE_TOL,"novel_tol_pp":NOVEL_TOL,"risk_fit":"fit-class pseudo episodes only; metrics and C1 already fitted on fit classes","selection":"min of paired mean Avg gains vs Q2 minus half mean paired episode std",
        "constraints":"base, novel and overall loss <=0.1pp vs Q2 in both protocols; overall also vs K3",
        "explore":"best family candidate on base selection even if strict constraints fail",
        "audit":"disjoint pseudo novel classes, shared history; no audit or official fit"},indent=2))
    print("S locked",locked,flush=True)
    return locked,risk




def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control","P4_control","Q2_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("S") or name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control","Q2_control")): continue
            changed=ref!=pp
            for group,g in (("base",y<base),("novel",y>=base)):
                for direction,d in (("base_to_novel",(ref<base)&(pp>=base)),
                                    ("novel_to_base",(ref>=base)&(pp<base)),
                                    ("novel_to_novel",(ref>=base)&(pp>=base)),
                                    ("base_to_base",(ref<base)&(pp<base))):
                    m=changed&g&d
                    fix=m&(ref!=y)&(pp==y); broken=m&(ref==y)&(pp!=y)
                    rows.append({"session":session,"repeat":rep,"reference":refname,"experiment":name,
                                 "true_group":group,"prediction_direction":direction,"switch_n":int(m.sum()),
                                 "fixed":int(fix.sum()),"broken":int(broken.sum()),"net":int(fix.sum())-int(broken.sum())})
    return rows

def joint_diagnostics(predicted,y,base,start,session,rep):
    k=predicted["K3_risk_ridge"]==y; o=predicted["O3_control"]==y; n=predicted["N1_core_control"]==y
    p=predicted["P4_control"]==y; q=predicted["Q2_control"]==y; r=torch.stack([v==y for key,v in predicted.items() if key.startswith("S")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("P4",p),("Q2",q),("Q2_plus_S",q|r),("K3_O3_N1_P4_Q2_S_union",k|o|n|p|q|r)):
            rows.append({"session":session,"repeat":rep,"group":group,"experiment":name,
                         "n":int(m.sum()),"correct":int((ok&m).sum()),"acc":100*float(ok[m].float().mean())})
    return rows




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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}; joint_rows=[]; direction_rows=[]; modal_banks={}; rel_rows=[]; rbanks={}; memory_rows=[]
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
            av,ay=encode_aug(model,train_ds,None,args.encode_batch,dm.num_workers)
            if not torch.equal(y,ay): raise RuntimeError("Base view labels mismatch")
            packed_base=torch.cat((x[:,None],av),1); del av,ay
            bst=support_stats(x,ids,y); mbs,tr,bv=metrics(x,y,ids,t,args,seed)
            # Enable gradients ONLY for the existing lightweight C1 fit.
            if args.resume_base:
                nets,anchors,jchosen=restore_base(args.resume_base,x,y,t,args,seed,cfg,out)
            else:
                raise ValueError("K requires completed J base checkpoint")
            candidates=choose_candidates(out)
            policy=lprev.fit_policy(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
            locked,risk=fit_s(x,y,packed_base,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
            pool={int(i):x[y==int(i)] for i in ids}
            viewpool={int(i):packed_base[y==int(i)] for i in ids}
            basepacks={r:base_support(viewpool,ids,seed+555+r*1009) for r in range(args.repeats)}
            baseviews=[viewpool[int(i)] for i in ids]; del viewpool,packed_base
            base_classes=[pool[int(i)] for i in ids]
            del pool
        else:
            # Encode union of the matched support indices once, not all novel train data.
            selections={r:support_indices(train_ds,ids,5,seed,r) for r in range(args.repeats)}
            union=sorted(set(i for v in selections.values() for i in v)); lookup={i:j for j,i in enumerate(union)}
            ux,uy=encode_dataset(model,train_ds,union,args.encode_batch,dm.num_workers,start)
            ux=unit(ux.float()); uy=uy.to(ux.device)
            av,ay=encode_aug(model,train_ds,union,args.encode_batch,dm.num_workers)
            if not torch.equal(uy,ay): raise RuntimeError("Novel view labels mismatch")
            packed_u=torch.cat((ux[:,None],av),1); del av,ay
        # Only encode the new test classes; old test features are eval-only cache.
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        zx,zy=encode_dataset(model,test_ds,testix,args.encode_batch,dm.num_workers,start)
        test_cache.append(unit(zx.float())); label_cache.append(zy.to(zx.device))
        z=torch.cat(test_cache); targets=torch.cat(label_cache)
        dscore=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            if not session: packed=basepacks.pop(rep); ss=packed[:,:,0]; st=bst; classes=base_classes; views=baseviews
            else:
                ix=torch.as_tensor([lookup[i] for i in selections[rep]],device=ux.device)
                xx,yy=ux[ix],uy[ix]; st=support_stats(xx,ids,yy)
                if not bool((st["count"]==5).all()): raise RuntimeError("Invalid novel shot")
                packed=torch.stack([packed_u[ix][yy==int(i)] for i in ids]); ss=packed[:,:,0]; classes=list(ss); views=list(packed)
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
            active={}
            for m,mb in mbs.items():
                k=rep,m
                if not session: states[k]=KState(mb,anchors[m],args,seed,m)
                state=states[k]
                proxy=state.update(ss,raw,t[start:],proto,classes,base)
                proxies.append({"session":session,"repeat":rep,"metric":m,**proxy})
                active[m]=state
            scores,extra=collect_scores(active,z,t,base,start,candidates)
            xxfeat,pred,valid=gate_features(scores,extra,base,start)
            predicted=apply_policy(scores,xxfeat,pred,valid,policy)
            state=active["whitened"]
            loo=loo_margin(ss,state,t[start:],start)
            loo_banks[rep]=loo if not session else torch.cat((loo_banks[rep],loo))
            f=features(state,z,scores,extra,core,dagger,loo_banks[rep],base,start,predicted)
            mv=modal_reliability(ss,state,t,start)
            modal_banks[rep]=mv if not session else torch.cat((modal_banks[rep],mv))
            f["modal"]=modal_banks[rep]
            if not session: rbanks[rep]=SBank(state.mb,state.anchor,args,nets,tr,tau)
            rb=rbanks[rep]; rb.add(views,packed,t,td,tm,state,start,base)
            f["heads"]=rb.scores(z,state); f["controls"]=controls(f)
            predicted.update(s_predictions(f,locked,risk))
            memory_rows.append({"session":session,"repeat":rep,"classes":len(t),"persistent_S_bytes":rb.nbytes()})
            for cls in range(start,len(t)):
                rel_rows.append({"session":session,"repeat":rep,"class_id":cls,"vision_loo":float(f["modal"][cls,0]),"text_margin":float(f["modal"][cls,1]),"fused_loo":float(f["loo"][cls])})
            for name,pp in predicted.items():
                for ref_name,ref in (("Q2",predicted["Q2_control"]),("P4",predicted["P4_control"]),("O3",predicted["O3_control"]),("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
                    count,_=error_counts(pp,ref,targets,base,start)
                    cross.append({"experiment":name,"reference":ref_name,"session":session,"repeat":rep,**count})
            bias_rows.extend(score_diagnostics(f,targets,session,rep))
            joint_rows.extend(joint_diagnostics(predicted,targets,base,start,session,rep))
            direction_rows.extend(direction_diagnostics(predicted,targets,base,start,session,rep))
            if SAVE_SCORES:
                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                    y=targets.cpu().numpy(),base=np.int64(base),start=np.int64(start),
                    **{n:f[n].cpu().numpy() for n in ("s","core","dagger","km","raw","text","effect","rel","loo","modal","k3","k4","k_selected")},
                    **{"head_"+n:v.cpu().numpy() for n,v in f["heads"].items()})
            for name,sc in scores.items():
                rows.append(eval_row(name,sc,targets,base,start,session,rep,"candidate",k_method=name))
                trans.append({"experiment":name,"session":session,"repeat":rep,
                              **transitions(sc,scores[PRIMARY],targets,base,start)})
            for name,pp in predicted.items():
                sc=F.one_hot(pp,len(t)).float()
                rows.append(eval_row(name,sc,targets,base,start,session,rep,"selection",k_method=name))
                # Only error transitions here: one-hot scores are not calibrated margins.
                fixed,broken=error_counts(pp,pred[:,0],targets,base,start)
                trans.append({"experiment":name,"session":session,"repeat":rep,**fixed})
                gates.append({"experiment":name,"session":session,"repeat":rep,
                              "switch_n":int((pp!=pred[:,0]).sum()),
                              "fixed":fixed["all_fixed"],"broken":fixed["all_broken"],
                              "net_gain":fixed["all_fixed"]-fixed["all_broken"]})
            oo,pa=diagnostics(scores,pred,targets,base,start)
            oracle.extend({"session":session,"repeat":rep,**r} for r in oo)
            pairs.extend({"session":session,"repeat":rep,**r} for r in pa)
            # Save per-sample predictions only for offline diagnosis, never fit on these.
            np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,rep)),
                                y=targets.cpu().numpy(),names=np.array(list(scores)),
                                pred=pred.cpu().numpy().astype(np.int16),
                                policy_names=np.array(list(predicted)),
                                policy_pred=torch.stack(list(predicted.values()),1).cpu().numpy().astype(np.int16))
            del scores,extra,xxfeat,pred,valid,predicted,f
            del ss,classes,proto,packed,views
            print("S session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        if not session: del x,y,base_classes,basepacks,baseviews
        else: del ux,uy,xx,yy,packed_u
        del z,targets,dscore,train_ds,test_ds,zx,zy
        write_csv(out/"accuracy.csv",rows); write_csv(out/"error_transitions.csv",trans)
        if geo: write_csv(out/"class_geometry.csv",geo)
        write_csv(out/"proxy_constraints.csv",proxies)
        write_csv(out/"oracle_topk.csv",oracle); write_csv(out/"pairwise_oracle.csv",pairs)
        write_csv(out/"gate_switches.csv",gates)
        write_csv(out/"matched_transitions.csv",cross)
        write_csv(out/"score_group_diagnostics.csv",bias_rows)
        write_csv(out/"S_joint_oracle.csv",joint_rows)
        write_csv(out/"S_direction_transitions.csv",direction_rows)
        write_csv(out/"S_memory.csv",memory_rows)
        write_csv(out/"S_modal_reliability.csv",rel_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)












def self_test():
    torch.manual_seed(59)
    N,C,D=24,8,16
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":6,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C),"modal":torch.randn(C,2)}
    for name in ("core","dagger","km","raw","text","effect"): f[name]=standardized(torch.randn(N,C))
    f["controls"]=controls(f)
    f["heads"]={n:standardized(torch.randn(N,C)) for n in tuple(SPECS)+("S4_prior_a0.2_l1","S4_prior_a0.5_l1")}
    records=[{"f":f,"y":torch.randint(C,(N,)),"episode":0,"session":1,"scenario":"test","base":4}]
    risk=fit_risk(records)
    p=s_predictions(f,risk=risk)
    assert all(v.shape==(N,) for v in p.values())
    locked={fam:next(n for n in p if n.startswith(fam+"_")) for fam in FAMILIES}
    locked["S_selected"]="Q2_control"
    pp=s_predictions(f,locked,risk)
    assert torch.equal(pp["S_selected"],f["controls"]["Q2_locked"])
    sm=summarize(assess(records,risk=risk)); sel,_=choose(sm,sm)
    assert "S_selected" in sel
    # Regression: actual locked audit path must use the same fitted risk.
    audit=assess(records,sel,risk=risk)
    assert any(row["method"]=="S_selected" for row in audit)
    forced={"S6_explore":"S6_h0.2_p0.15","S7_explore":"S7_h0.2_p0.15","S8_explore":"S8_h0.2_p0.15","S_selected":"S6_h0.2_p0.15"}
    assert len(assess(records,forced,risk=risk))>0
    try:
        assess(records,forced)
    except ValueError as exc:
        assert "fitted risk model" in str(exc)
    else:
        raise AssertionError("Missing fitted risk was not detected")
    # Validate shape/finite and historical freezing using mock C1 only
    # for this test. Real checkpoint is exercised by the full run.
    from types import SimpleNamespace
    t=unit(torch.randn(C,D)); d=unit(torch.randn(C,3,D)); mask=torch.ones(C,3,dtype=torch.bool)
    v=unit(torch.randn(C,5,3,D))
    mb={"W":torch.eye(D)}
    state=SimpleNamespace(bank={"p_C1":t},linear=j.Moments())
    rb=SBank(mb,.5,SimpleNamespace(query_chunk=64),{},.1,1.)
    original=hprev.c1_targets
    try:
        hprev.c1_targets=lambda ss,raw,*a,**kw: raw
        state.bank=hprev.chunk({"raw":unit(v[:4,:,0].mean(1)),"support":v[:4,:,0],"text":t[:4],"p":{"C1":unit(v[:4,:,0].mean(1))}},mb,.5)
        state.linear.add(list(v[:4,:,0]))
        rb.add(list(v[:4]),v[:4],t[:4],d[:4],mask[:4],state,0,4)
        before={k:v.clone() for k,v in rb.banks.items()}
        ch=hprev.chunk({"raw":unit(v[4:,:,0].mean(1)),"support":v[4:,:,0],"text":t[4:],"p":{"C1":unit(v[4:,:,0].mean(1))}},mb,.5)
        state.bank=hprev.append_bank(state.bank,ch); state.linear.add(list(v[4:,:,0]))
        rb.add(list(v[4:]),v[4:],t,d,mask,state,4,4)
        assert all(torch.equal(v,rb.banks[k][:4]) for k,v in before.items())
        assert all(v.shape==(N,C) and torch.isfinite(v).all() for v in rb.scores(unit(torch.randn(N,D)),state).values())
    finally: hprev.c1_targets=original
    print("S1-S8 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_s1_s8")
    p.add_argument("--save_scores",action="store_true",help="Optional large raw scores; default off")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.resume_base: p.error("--resume_base required")
    path=Path(args.resume_base).expanduser().resolve()
    if not path.is_file(): p.error("Checkpoint not found: "+str(path))
    lprev.K_RUN=Path(args.k_run).expanduser().resolve() if args.k_run else None
    SAVE_SCORES=args.save_scores
    saved=ast.literal_eval((path.parent/"config.txt").read_text().rsplit("\n",1)[1])
    saved.update({"resume_base":str(path),"output":args.output,"self_test":False})
    run(argparse.Namespace(**saved))

if __name__=="__main__":
    main()
