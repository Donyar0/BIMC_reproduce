"""V1-V8: matched U controls, group/pair dual-space decisions, explicit
session residual decomposition, fold-recomputed C1/D4, hard history
proxy protection and original-space margin distillation.
Only five current supports; no historical image replay or test fitting.
Fixed prior exploratory U8 reference; strict selection vs Q2 retained.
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


from torch import nn
from scripts import eval_solution_q1_q8 as qprev
from scripts import eval_solution_r1_r8 as rprev
from scripts.eval_solution_q1_q8 import modal_reliability
from scripts.eval_solution_r1_r8 import controls,FIXED_Q


from scripts import eval_solution_t1_t8 as tprev
import hashlib


from scripts import eval_solution_u1_u8 as uprev

FAMILIES=tuple("V%d"%i for i in range(1,9))
SAVE_SCORES=False
BASE_TOL=.10
NOVEL_TOL=.10
T_RUN=None
STEPS=20
LR=.01
MODES=("T2_distill","T4_dual")
# Fold objective, difficult-neighbor protection, original margin KD.
V_SPECS={"V5_full":(False,False,False),"V5_loo":(True,False,False),
         "V6_hard":(True,True,False),"V7_kd":(True,False,True),
         "V8_joint":(True,True,True)}
SHIFTS=((0.,1.),(.5,1.),(1.,0.),(1.,1.),(1.,.5))
def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def load_fronts(stage,t,meta):
    path=T_RUN/("T_front_%s.pt"%stage)
    # Trusted local checkpoint from the user's completed T run.
    sd=torch.load(path,map_location=t.device)
    tprev.CAP=float(meta["residual_cap"])
    out={}
    for mode in MODES:
        net=tprev.Front(t.shape[-1],mode,int(meta["width"])).to(t.device)
        net.load_state_dict(sd[mode],strict=True); net.eval()
        for p in net.parameters(): p.requires_grad_(False)
        out[mode]=net
    print("U restored",path,flush=True)
    return out



def split_shift(initial,updated,g,r):
    delta=updated-initial; shared=delta.mean(0,keepdim=True); residual=delta-shared
    return unit(initial+g*shared+r*residual),shared,residual

@torch.no_grad()
def make_chunk(ss,mu,t,pcal,mb,beta):
    return hprev.chunk({"raw":mu,"support":ss,"text":t,"p":{"C1":pcal,"raw":mu}},mb,beta)

@torch.no_grad()
def prepare_folds(ss,at,net,desc,mask,t,bv,bt,nets,tr,tau,orig,mb,beta,oldorig,old,args,raw,pcal,full_ch):
    """Return folds excluding one image from EACH current class at once.
    Recompute original C1, adapted mean and D4 from the four remaining
    images. Fixed original history and T adapters. No held-out image in
    its fold prototypes or subspace. Shared learnable residuals see all
    folds as supervision; this is a training objective, not validation."""
    C,K,D=ss.shape; n=len(old["raw"])
    folds=[]
    for i in range(K):
        ix=[j0 for j0 in range(K) if j0!=i]
        sub=ss[:,ix]; mu=unit(sub.mean(1))
        p=hprev.c1_targets(sub,mu,t,desc,mask,bv,bt,tr,tau,nets,False)
        sv=net.v(sub); av=unit(sv.mean(1)); cv=unit(av+net.v(p)-net.v(mu))
        ch=make_chunk(sv,av,at,cv,mb,beta)
        oc=make_chunk(sub,mu,t,p,orig,beta)
        q=unit(net.v(ss[:,i])@mb["W"])
        qo=unit(ss[:,i]@orig["W"])
        geom=hprev.append_bank({k:old[k] for k in ("U","center")},{k:ch[k] for k in ("U","center")})
        og=hprev.append_bank({k:oldorig[k] for k in ("U","center")},{k:oc[k] for k in ("U","center")})
        rec=j.D4*hprev.reconstruction(q,geom,args)
        teacher=qo@torch.cat((oldorig["p_C1"],oc["p_C1"])).T+j.D4*hprev.reconstruction(qo,og,args)
        folds.append((q,cv,rec,teacher))
    sv=net.v(ss); av=unit(sv.mean(1)); cv=unit(av+net.v(pcal)-net.v(raw))
    q=unit(sv.reshape(-1,D)@mb["W"])
    geom=hprev.append_bank({k:old[k] for k in ("U","center")},{k:full_ch[k] for k in ("U","center")})
    rec=j.D4*hprev.reconstruction(q,geom,args)
    return folds,(q,cv,rec,geom)

@torch.enable_grad()
def optimize_fold(folds,full,at,teacher,mb,beta,old,use_loo,hard,kd,args):
    q,cv,rec,geom=full; C,D=at.shape; n=len(old["raw"]); K=len(folds)
    W=mb["W"]; oldp=old["p_C1"].detach()
    initial=weights(fusion(at,cv,beta),W).detach()
    dt=torch.zeros_like(at,requires_grad=True); dv=torch.zeros_like(cv,requires_grad=True)
    opt=torch.optim.AdamW([dt,dv],lr=LR,weight_decay=0.)
    # Fixed radius makes full-support and LOO comparison matched.
    tc=q.new_full((C,1),.35); vc=q.new_full((C,1),.18)
    proxy=hprev.replay_points(old,n)
    pp=proxy.flatten(0,1); P=proxy.shape[1]
    pr=j.D4*hprev.reconstruction(pp,geom,args)
    old_sc=pp@oldp.T+pr[:,:n]
    oldmax=old_sc.amax(1)
    # Hard class identities selected from initial prototype geometry,
    # not the query labels or test predictions.
    ix=(initial@old["raw"].T).topk(min(5,n),1).indices
    mask=F.one_hot(ix,n).any(1).T.repeat_interleave(P,0)
    def get(v):
        nt=uprev.bounded(at,dt,tc); nv=uprev.bounded(v,dv,vc)
        return weights(fusion(nt,nv,beta),W),nt
    y=torch.arange(n,n+C,device=q.device)
    def parts():
        p,nt=get(cv); ce=0.; cross=0.; dist=0.
        if use_loo:
            for fq,fv,fr,ft in folds:
                fp,_=get(fv); sc=fq@torch.cat((oldp,fp)).T+fr
                ce=ce+F.cross_entropy(30*sc,y)/K
                own=sc.gather(1,y[:,None]).flatten()
                cross=cross+F.relu(.05+sc[:,:n].amax(1)-own).mean()/K
                if kd:
                    # Distill relative margins, not absolute scores.
                    # Use only the original fold's predictions and
                    # match differences between true class and all rivals.
                    m=sc-sc.gather(1,y[:,None])
                    mt=ft-ft.gather(1,y[:,None])
                    dist=dist+F.smooth_l1_loss(m,mt)/K
        else:
            sc=q@torch.cat((oldp,p)).T+rec; yf=y.repeat_interleave(K)
            ce=F.cross_entropy(30*sc,yf)
            own=sc.gather(1,yf[:,None]).flatten()
            cross=F.relu(.05+sc[:,:n].amax(1)-own).mean()
        novel=pp@p.T+pr[:,n:]
        vio=F.relu(novel-oldmax[:,None]+.02)
        protect=vio[mask].mean() if hard else vio.amax(1).mean()
        sem=(1-(nt*teacher).sum(1)).mean()
        trust=(p-initial).square().sum(1).mean()
        loss=ce+2*trust+2*sem+2*protect+cross+(10*dist if kd else 0)
        return loss,ce,protect,cross,dist,p
    first=None
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss,ce,protect,cross,dist,p=parts()
        if first is None: first=float(ce.detach())
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite V residual")
        loss.backward(); torch.nn.utils.clip_grad_norm_([dt,dv],1.); opt.step()
    with torch.no_grad():
        loss,ce,protect,cross,dist,p=parts()
        return p.detach(),{"ce_before":first,"ce_after":float(ce),"proxy_loss":float(protect),
            "cross_loss":float(cross),"margin_kd":float(dist),"head_shift":float((p-initial).norm(dim=1).mean()),
            "loo_objective":int(use_loo),"hard_history":int(hard),"margin_distill":int(kd)}

class VBank(uprev.UBank):
    def __init__(self,fronts,front_metrics,orig_metric,anchor,args,nets,tr,tau):
        super().__init__(fronts,front_metrics,orig_metric,anchor,args)
        self.nets=nets; self.tr=tr; self.tau=tau
        self.vbanks={}; self.obank=None; self.bv=None; self.bt=None; self.shift=[]
    @torch.no_grad()
    def add(self,ss,raw,t,desc,mask,pcal,classes,start):
        oldorig=self.obank
        if not start: self.bv=raw; self.bt=t
        oc=make_chunk(ss,raw,t,pcal,self.orig,self.anchor)
        self.obank=hprev.append_bank(self.obank,oc)
        # Preserve the actual U implementation and its historical weights.
        super().add(ss,raw,t,desc,mask,pcal,classes,start)
        self.shift=[]; self.last=[]
        for mode,net in self.fronts.items():
            tag="T2" if mode=="T2_distill" else "T4"
            mb=self.metrics[mode]; ch={k:v[start:] for k,v in self.controls[mode].items()}
            initial=ch["p_C1"]; updated=self.banks["U8_"+tag+"_joint"]["p_C1"][start:]
            for g,r in SHIFTS:
                name="V4_%s_g%g_r%g"%(tag,g,r)
                new=dict(ch); p,shared,res=split_shift(initial,updated,g,r)
                new["p_C1"]=p
                self.vbanks[name]=hprev.append_bank(self.vbanks.get(name),new)
                if start:
                    actual=p-initial; am=actual.mean(0,keepdim=True)
                    self.shift.append({"method":name,"shared_energy_before":float(shared.square().sum()),
                        "residual_energy_before":float(res.square().sum(1).mean()),
                        "shared_energy_after":float(am.square().sum()),
                        "residual_energy_after":float((actual-am).square().sum(1).mean()),
                        "total_energy_after":float(actual.square().sum(1).mean())})
            at=net.t(t); dd=net.t(desc)
            teacher=unit((dd*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))
            for family,(loo,hard,kd) in V_SPECS.items():
                name=family+"_"+tag; new=dict(ch)
                if start:
                    old=self.vbanks[name]
                    # Fold geometry is independent of residual learning,
                    # old weights differ across arms but old geometry is fixed.
                    folds,full=prepare_folds(ss,at,net,desc,mask,t,self.bv,self.bt,self.nets,self.tr,self.tau,self.orig,mb,self.anchor,oldorig,old,self.args,raw,pcal,ch)
                    p,diag=optimize_fold(folds,full,at,teacher,mb,self.anchor,old,loo,hard,kd,self.args)
                    if family=="V8_joint": p,_,_=split_shift(initial,p,.5,1.)
                    new["p_C1"]=p
                    self.last.append({"method":name,**diag})
                self.vbanks[name]=hprev.append_bank(self.vbanks.get(name),new)
    @torch.no_grad()
    def scores(self,z):
        out=super().scores(z)
        for mode,net in self.fronts.items():
            tag="T2" if mode=="T2_distill" else "T4"
            q=unit(torch.cat([net.v(a) for a in z.split(2048)])@self.metrics[mode]["W"])
            rec=j.D4*hprev.reconstruction(q,self.controls[mode],self.args)
            for name,b in self.vbanks.items():
                if name.endswith("_"+tag) or name.startswith("V4_"+tag+"_"):
                    out[name]=standardized(q@b["p_C1"].T+rec)
        return out
    def nbytes(self):
        return super().nbytes()+sum(v.numel()*v.element_size() for b in self.vbanks.values() for v in b.values())

def grouped(s,a,B,ab,an,ax):
    # Choose winner in each group, then compare cross-group margins.
    # Uses candidate identities, never true query group.
    C=s.shape[1]
    if B>=C: return ((1-ab)*s+ab*a).argmax(1)
    b=((1-ab)*s[:,:B]+ab*a[:,:B]).argmax(1)
    n=((1-an)*s[:,B:]+an*a[:,B:]).argmax(1)+B
    cross=(1-ax)*s+ax*a
    return torch.where(gather(cross,b).flatten()>=gather(cross,n).flatten(),b,n)

def global_pair(s,a,B,ab,an,ax):
    # Borda projection: average antisymmetric margins against every
    # other candidate; O(N*C), equivalent to dense pairwise mean.
    C=s.shape[1]
    if B>=C: return ((1-ab)*s+ab*a).argmax(1)
    b=(1-ab)*s[:,:B]+ab*a[:,:B]; n=(1-an)*s[:,B:]+an*a[:,B:]
    x=(1-ax)*s+ax*a; xb=x[:,:B]; xn=x[:,B:]
    bs=B*(b-b.mean(1,keepdim=True))+(C-B)*(xb-xn.mean(1,keepdim=True))
    ns=(C-B)*(n-n.mean(1,keepdim=True))+B*(xn-xb.mean(1,keepdim=True))
    return torch.cat((bs,ns),1).argmax(1)

def local_pair(s,a,B,ab,an,ax):
    # Union of top-3 in both spaces, deduplicated by a boolean class mask.
    # A tournament may cycle; mean signed margins is deterministic.
    C=s.shape[1]; k=min(3,C)
    ix=torch.cat((s.topk(k,1).indices,a.topk(k,1).indices),1)
    keep=torch.zeros_like(s,dtype=torch.bool).scatter_(1,ix,True)
    # Duplicate entries zero-weighted after first occurrence.
    dup=(ix[:,:,None]==ix[:,None,:])&torch.tril(torch.ones(2*k,2*k,device=s.device,dtype=torch.bool),diagonal=-1)
    valid=~dup.any(2)
    so=s.gather(1,ix); sa=a.gather(1,ix)
    bb=ix<B
    alpha=torch.where(bb[:,:,None]&bb[:,None,:],ab,torch.where(~bb[:,:,None]&~bb[:,None,:],an,ax))
    mat=(1-alpha)*(so[:,:,None]-so[:,None,:])+alpha*(sa[:,:,None]-sa[:,None,:])
    vals=(mat*valid[:,None,:]).sum(2).masked_fill(~valid,-float("inf"))
    return ix.gather(1,vals.argmax(1,keepdim=True)).flatten()

@torch.no_grad()
def v_predictions(f,locked=None):
    s=f["s"]; B=f["base"]; h=f["heads"]; pc=f["controls"]; ref=pc["Q2_locked"]
    anchor=k3_logits(s,ref); m=margin(s)
    u8=torch.where(m<=1.,(anchor+h["U8_T2_joint"]).argmax(1),ref)
    result={n:pc[n] for n in ("O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    result.update({"Q2_control":ref,"U8_control":u8,"U6_control":(.5*s+.5*h["U8_T2_joint"]).argmax(1),
                   "K3_anchor":f["k3"],"primary":s.argmax(1)})
    want=None if locked is None else set(locked.values())
    def put(name,p):
        if want is None or name in want: result[name]=p
    # Always persist matched frozen-vs-optimized controls in official run.
    fixed={}
    for name in ("control_T2_distill_adapt","control_T4_dual_adapt","U8_T2_joint","U8_T4_joint"):
        a=h[name]
        for w in (.25,.5,.75):
            n="V1_"+name+"_mix%g"%w; p=((1-w)*s+w*a).argmax(1); put(n,p); fixed[n]=p
        n="V1_"+name+"_guard"; p=torch.where(m<=1.,(anchor+a).argmax(1),ref); put(n,p); fixed[n]=p
    for name in ("U8_T2_joint","U8_T4_joint","control_T2_distill_adapt"):
        a=h[name]
        for ab in (.75,1.):
            for an in (0.,.25,.5):
                for ax in (.25,.5,.75):
                    label="%s_b%g_n%g_x%g"%(name,ab,an,ax)
                    put("V2_"+label,grouped(s,a,B,ab,an,ax))
                    put("V3_global_"+label,global_pair(s,a,B,ab,an,ax))
                    put("V3_local_"+label,local_pair(s,a,B,ab,an,ax))
    for name,a in h.items():
        if not name.startswith("V"): continue
        put(name+"_direct",a.argmax(1))
        put(name+"_mix",(.5*s+.5*a).argmax(1))
        put(name+"_guard",torch.where(m<=1.,(anchor+a).argmax(1),ref))
        if name.startswith("V8_"):
            for an in (0.,.25,.5):
                for ax in (.25,.5):
                    put(name+"_group_n%g_x%g"%(an,ax),grouped(s,a,B,.75,an,ax))
                    put(name+"_pair_n%g_x%g"%(an,ax),local_pair(s,a,B,.75,an,ax))
    if locked is None: return result
    out={n:result[n] for n in ("Q2_control","U8_control","U6_control","O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    for name,key in locked.items(): out[name if name=="V_selected" else name+"_locked"]=result[key]
    out.update(fixed)
    for name,a in h.items():
        if name.startswith("V"): out[name+"_direct"]=a.argmax(1)
    return out

@torch.no_grad()
def pseudo_v(pools,queries,fronts,front_metrics,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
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
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None; hist=[]; cov=None; loo=None; modal=None; tb=VBank(fronts,front_metrics,mb["whitened"],anchors["whitened"],args,nets,tr,tau)
        for session,ids in enumerate([old]+groups):
            if not session:
                ss=base_support(pools,ids,seed+ep*1009+555); raw=bv
                classes=[pools[i] for i in ids]
            else:
                ss,_=sample_support(pools,ids,g); raw=unit(ss.mean(1)); classes=list(ss)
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
            tb.add(ss,raw,t[ids],desc[ids],mask[ids],proto["C1"],classes,offset)
            f["heads"]=tb.scores(q)
            f["controls"]=controls(f)
            rr.append({"f":rprev.cpu_record_r(f),"y":y.cpu(),"episode":ep,"session":session,"scenario":scenario,"base":len(old)})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("V pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr





@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=v_predictions(f,locked)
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
        ds=[]; db=[]; dn=[]; dh=[]; dk=[]; du=[]; dub=[]; dun=[]
        for ep in eps:
            v=grouped[(name,ep)]; o=grouped[("Q2_control",ep)]; k=grouped[("K3_anchor",ep)]; uu=grouped[("U8_control",ep)]
            du.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in uu]))
            for dest,key in ((dub,"base_acc"),(dun,"novel_acc")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in uu if x["session"]]))
            ds.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in o]))
            dk.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in k]))
            for dest,key in ((db,"base_acc"),(dn,"novel_acc"),(dh,"H")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in o if x["session"]]))
        rr=[r for r in rows if r["method"]==name]
        result.append({"method":name,"gain_Q2":float(np.mean(ds)),"gain_K3":float(np.mean(dk)),
                       "gain_U8":float(np.mean(du)),"base_gain_U8":float(np.mean(dub)),"novel_gain_U8":float(np.mean(dun)),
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
                     "score":score,"legacy_gain_U8":x["gain_U8"],"revised_gain_U8":y["gain_U8"],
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
    chosen["V_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["V_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows







@torch.no_grad()
def fit_v(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    meta=json.loads((T_RUN/"T_selected.json").read_text())
    oldcfg,oldargs=(T_RUN/"config.txt").read_text().rsplit("\n",1)
    if oldcfg!=str(cfg): raise ValueError("T checkpoint config mismatch")
    if meta["fit"]!=fit or meta["audit"]!=audit: raise ValueError("T checkpoint class split mismatch")
    if sha256(T_RUN/"transfer_base.pt")!=sha256(out/"transfer_base.pt"): raise ValueError("T used a different original C1 checkpoint")
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=x.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    labels=all_labels.to(t.device)
    fd={i:all_desc[labels==i].to(t.device).float() for i in range(len(t))}
    fronts=load_fronts("fit",t,meta)
    fm=tprev.adapted_metrics(fronts,bx,by,t,fit,args,seed)
    common=(pools,queries,fronts,fm,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    sums=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=pseudo_v(*common,sel,*tail,seed+2003,*extra,revised)
        sm=summarize(assess(rr)); sums.append(sm)
        write_csv(out/("V_selection_%s.csv"%name),sm); del rr
    locked,combined=choose(*sums)
    write_csv(out/"V_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=pseudo_v(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked)
        write_csv(out/("V_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("V_audit_detail_%s.csv"%name),detail); del au,detail
    (out/"V_selected.json").write_text(json.dumps({"locked":locked,"T_run":str(T_RUN),
        "fixed_Q_control":FIXED_Q,"steps":STEPS,"lr":LR,"base_tol_pp":BASE_TOL,
        "novel_tol_pp":NOVEL_TOL,"specs":V_SPECS,"fixed_U8":"U8_guard_U8_T2_joint_a1_m1","shared_shift":"optimized minus unoptimized fused head in adapted whitened space; not full modality gap",
        "selection":"min paired mean Avg gain minus half paired std; base/novel/overall constraints",
        "fit":"reuse T fit checkpoint for pseudo; full for official only",
        "history":"class summary proxies only; not real replay",
        "training":"current support embeddings only; original and T encoders frozen"},indent=2))
    print("V locked",locked,flush=True)
    del common,fronts,fm,pools,queries,bx,by,tail
    fronts=load_fronts("full",t,meta)
    fm=tprev.adapted_metrics(fronts,x,y,t,list(range(len(t))),args,seed)
    return locked,fronts,fm


def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control","P4_control","Q2_control","U8_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("V") or name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control","Q2_control")): continue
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
    p=predicted["P4_control"]==y; q=predicted["Q2_control"]==y; r=torch.stack([v==y for key,v in predicted.items() if key.startswith("V")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("P4",p),("Q2",q),("Q2_plus_V",q|r),("K3_O3_N1_P4_Q2_V_union",k|o|n|p|q|r)):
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}; joint_rows=[]; direction_rows=[]; modal_banks={}; rel_rows=[]; tbanks={}; mem=[]; opt_rows=[]; shift_rows=[]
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
                nets,anchors,jchosen=restore_base(args.resume_base,x,y,t,args,seed,cfg,out)
            else:
                raise ValueError("K requires completed J base checkpoint")
            candidates=choose_candidates(out)
            policy=lprev.fit_policy(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
            locked,fronts,front_metrics=fit_v(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            if not session: tbanks[rep]=VBank(fronts,front_metrics,state.mb,state.anchor,args,nets,tr,tau)
            tb=tbanks[rep]; tb.add(ss,raw,t[start:],td[start:],tm[start:],proto["C1"],classes,start)
            f["heads"]=tb.scores(z); f["controls"]=controls(f)
            predicted.update(v_predictions(f,locked))
            mem.append({"session":session,"repeat":rep,"classes":len(t),"V_bank_bytes":tb.nbytes()})
            for row in tb.last: opt_rows.append({"session":session,"repeat":rep,**row})
            for row in tb.shift: shift_rows.append({"session":session,"repeat":rep,**row})
            for cls in range(start,len(t)):
                rel_rows.append({"session":session,"repeat":rep,"class_id":cls,"vision_loo":float(f["modal"][cls,0]),"text_margin":float(f["modal"][cls,1]),"fused_loo":float(f["loo"][cls])})
            for name,pp in predicted.items():
                for ref_name,ref in (("U8",predicted["U8_control"]),("Q2",predicted["Q2_control"]),("P4",predicted["P4_control"]),("O3",predicted["O3_control"]),("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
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
            del ss,classes,proto
            print("V session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        if not session: del x,y,base_classes,basepacks
        else: del ux,uy,xx,yy
        del z,targets,dscore,train_ds,test_ds,zx,zy
        write_csv(out/"accuracy.csv",rows); write_csv(out/"error_transitions.csv",trans)
        if geo: write_csv(out/"class_geometry.csv",geo)
        write_csv(out/"proxy_constraints.csv",proxies)
        write_csv(out/"oracle_topk.csv",oracle); write_csv(out/"pairwise_oracle.csv",pairs)
        write_csv(out/"gate_switches.csv",gates)
        write_csv(out/"matched_transitions.csv",cross)
        write_csv(out/"score_group_diagnostics.csv",bias_rows)
        write_csv(out/"V_joint_oracle.csv",joint_rows)
        write_csv(out/"V_direction_transitions.csv",direction_rows)
        write_csv(out/"V_modal_reliability.csv",rel_rows)
        write_csv(out/"V_memory.csv",mem)
        if opt_rows: write_csv(out/"V_incremental_optimization.csv",opt_rows)
        if shift_rows: write_csv(out/"V_shared_shift.csv",shift_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)














def self_test():
    torch.manual_seed(97)
    from types import SimpleNamespace
    N,C,D=24,8,16
    a=standardized(torch.randn(N,C)); s=standardized(torch.randn(N,C))
    for fn in (grouped,global_pair):
        assert torch.equal(fn(s,a,4,.5,.5,.5),(.5*s+.5*a).argmax(1))
    lc=local_pair(s,a,4,.5,.5,.5)
    ix=torch.cat((s.topk(3,1).indices,a.topk(3,1).indices),1)
    assert (ix==lc[:,None]).any(1).all()
    t=unit(torch.randn(C,D)); v=unit(torch.randn(C,5,D)); desc=unit(torch.randn(C,3,D))
    mask=torch.ones(C,3,dtype=torch.bool)
    f={"s":s,"base":4,"start":4,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C),"modal":torch.randn(C,2)}
    for name in ("core","dagger","km","raw","text","effect"): f[name]=standardized(torch.randn(N,C))
    f["controls"]=controls(f)
    fronts={n:tprev.Front(D,n,8).eval() for n in MODES}
    for net in fronts.values():
        for p in net.parameters(): p.requires_grad_(False)
    mb={"W":torch.eye(D)}; fm={n:mb for n in MODES}
    tb=VBank(fronts,fm,mb,.5,SimpleNamespace(query_chunk=64),{},.1,1.)
    orig=hprev.c1_targets
    try:
        hprev.c1_targets=lambda ss,raw,*args,**kwargs: raw
        for st,en in ((0,4),(4,8)):
            x=v[st:en]; mu=unit(x.mean(1))
            tb.add(x,mu,t[st:en],desc[st:en],mask[st:en],mu,list(x),st)
            if st==0: old={k:b["p_C1"].clone() for k,b in tb.vbanks.items()}
        assert all(torch.equal(p,tb.vbanks[k]["p_C1"][:4]) for k,p in old.items())
        f["heads"]=tb.scores(unit(torch.randn(N,D)))
    finally: hprev.c1_targets=orig
    assert all(a.shape==(N,C) and torch.isfinite(a).all() for a in f["heads"].values())
    p=v_predictions(f)
    assert all(a.shape==(N,) for a in p.values())
    locked={fam:next(n for n in p if n.startswith(fam+"_")) for fam in FAMILIES}
    locked["V_selected"]="Q2_control"
    assert torch.equal(v_predictions(f,locked)["V_selected"],f["controls"]["Q2_locked"])
    records=[{"f":f,"y":torch.arange(N)%C,"episode":0,"session":1,"scenario":"test","base":4}]
    sm=summarize(assess(records)); sel,_=choose(sm,sm); assert len(assess(records,sel))>0
    print("V1-V8 synthetic checks passed")

def main():
    global SAVE_SCORES,T_RUN,STEPS,LR
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--t_run")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_v1_v8")
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--save_scores",action="store_true")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args(); STEPS=args.steps; LR=args.lr
    if STEPS<1 or LR<=0: p.error("Invalid optimization settings")
    uprev.STEPS=STEPS; uprev.LR=LR
    if args.self_test: self_test(); return
    if not args.resume_base or not args.t_run: p.error("--resume_base and --t_run required")
    path=Path(args.resume_base).expanduser().resolve()
    T_RUN=Path(args.t_run).expanduser().resolve()
    for file in (path,T_RUN/"T_front_fit.pt",T_RUN/"T_front_full.pt",T_RUN/"T_selected.json",T_RUN/"config.txt",T_RUN/"transfer_base.pt"):
        if not file.is_file(): p.error("Missing: "+str(file))
    lprev.K_RUN=Path(args.k_run).expanduser().resolve() if args.k_run else None
    SAVE_SCORES=args.save_scores
    saved=ast.literal_eval((path.parent/"config.txt").read_text().rsplit("\n",1)[1])
    saved.update({"resume_base":str(path),"output":args.output,"self_test":False})
    run(argparse.Namespace(**saved))

if __name__=="__main__":
    main()

