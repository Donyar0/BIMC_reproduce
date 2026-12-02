"""T1-T8: SGLC-inspired front-end adaptation, not SGLC reproduction.
Frozen CLIP encoders; train only on cached global embeddings. Unlike H,
use full supervised base batches and an optional episodic objective.
Fit-only models for selection/audit; refit same fixed arms on all base
TRAIN after locking choices. Original C1, D4 and Q2 remain intact.
No incremental gradient training, no test fitting, no history replay.
T1 visual CE; T2 visual CE+distillation; T3 + hard pair margin;
T4 dual visual/text adaptation + semantic preservation;
T5 dual supervised + episodic five-shot objective;
T6 adapted base whitening; T7 C1/D4 ablations; T8 Q2-protected decisions.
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

FAMILIES=tuple("T%d"%i for i in range(1,9))
SAVE_SCORES=False
BASE_TOL=.10
NOVEL_TOL=.10
EPOCHS=30
WIDTH=256
BATCH=512
LR=.001
CAP=.75
MODES=("T1_ce","T2_distill","T3_pair","T4_dual","T5_episode")

class Residual(nn.Module):
    def __init__(self,d,width):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,width),nn.GELU(),nn.Linear(width,d))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        x=unit(x)
        r=self.net(x)
        # Bounded but less restrictive than H's 0.25 residual.
        return unit(x+CAP*r/(1+r.norm(dim=-1,keepdim=True)))

class Front(nn.Module):
    def __init__(self,d,mode,width=WIDTH):
        super().__init__()
        self.mode=mode
        self.visual=Residual(d,width)
        self.text=Residual(d,width) if mode in ("T4_dual","T5_episode") else None
    def v(self,x): return self.visual(x)
    def t(self,t): return unit(t) if self.text is None else self.text(t)

def balanced_loss(loss,y,nb):
    return .5*(loss[y<nb].mean()+loss[y>=nb].mean())

def pair_loss(scores,y):
    own=scores.gather(1,y[:,None]).flatten()
    rival=scores.masked_fill(F.one_hot(y,scores.shape[1]).bool(),-float("inf")).amax(1)
    return F.relu(.08+rival-own).mean()

@torch.enable_grad()
def train_fronts(x,y,t,desc,mask,ids,anchor,seed,stage,out):
    """Each class's full allowed TRAIN pool is used in ordinary CE.
    No official test data. Shared text transform is not token prompting.
    Trainable classifier head exists only during base supervised fit;
    deployment uses prototype heads, not trained fixed-class FC weights."""
    ids=list(map(int,ids)); device=x.device
    classes=[x[y==i] for i in ids]
    x=torch.cat(classes)
    yy=torch.cat([torch.full((len(a),),i,device=device,dtype=torch.long) for i,a in enumerate(classes)])
    T=unit(t[ids]); D=unit(desc[ids]); M=mask[ids]
    teacher=unit((D*M[:,:,None]).sum(1)/M.sum(1,keepdim=True).clamp_min(1))
    raw=unit(torch.stack([a.mean(0) for a in classes]))
    logs=[]; fronts={}
    for mode in MODES:
        torch.manual_seed(seed+3191)
        net=Front(x.shape[-1],mode,WIDTH).to(device)
        # Auxiliary trainable class head anchored to original fused mean.
        # Its weights are discarded after training.
        head=nn.Parameter(fusion(T,raw,anchor).detach().clone())
        opt=torch.optim.AdamW([*net.parameters(),head],lr=LR,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=LR*.05)
        g=torch.Generator().manual_seed(seed+5101)
        for epoch in range(EPOCHS):
            order=torch.randperm(len(x),generator=g)
            sums=np.zeros(6); count=0
            for ix in order.split(BATCH):
                ix=ix.to(device); a=x[ix]; b=yy[ix]
                opt.zero_grad(set_to_none=True)
                z=net.v(a); tt=net.t(T); vv=net.v(raw)
                p=fusion(tt,vv,anchor)
                logits=z@p.T
                # Prototype CE is central: matches deployment better than
                # optimizing only the disposable classifier.
                ce=.5*F.cross_entropy(30*logits,b)+.25*F.cross_entropy(30*z@unit(head).T,b)+.25*F.cross_entropy(30*z@tt.T,b)
                kd=(1-(z*a).sum(-1)).mean()
                # Logit KD preserves original cross-modal class relations.
                kl=F.kl_div(F.log_softmax(20*z@tt.T,dim=1),F.softmax(20*a@T.T,dim=1),reduction="batchmean")
                pair=pair_loss(logits,b)
                sem=(1-(tt*teacher).sum(-1)).mean()
                loss=ce
                if mode!="T1_ce": loss=loss+4*kd+.2*kl
                if mode in ("T3_pair","T4_dual","T5_episode"): loss=loss+2*pair
                if net.text is not None: loss=loss+2*sem
                epi=z.new_zeros(())
                if mode=="T5_episode":
                    # Full-supervised objective + disjoint 5-shot pseudo
                    # novel/old query classification, not a second shot.
                    perm=torch.randperm(len(classes),generator=g).tolist()
                    nnv=min(5,max(2,len(classes)//4)); nov=perm[:nnv]; old=perm[nnv:]
                    ps=[]; qs=[]; yl=[]
                    for j0,c in enumerate(old+nov):
                        ac=classes[c]; idx=torch.randperm(len(ac),generator=g).to(device)
                        ns=min(32,len(ac)-1) if j0<len(old) else 5
                        ns=min(ns,len(ac)-1)
                        nq=min(8,len(ac)-ns)
                        ps.append(unit(net.v(ac[idx[:ns]]).mean(0,keepdim=True))[0])
                        qs.append(ac[idx[ns:ns+nq]])
                        yl.append(torch.full((nq,),j0,device=device,dtype=torch.long))
                    q=net.v(torch.cat(qs)); ty=torch.cat(yl)
                    pr=fusion(tt[old+nov],torch.stack(ps),anchor)
                    scores=q@pr.T
                    ce_e=balanced_loss(F.cross_entropy(30*scores,ty,reduction="none"),ty,len(old))
                    own=scores.gather(1,ty[:,None]).flatten()
                    across=(ty[:,None]<len(old))!=(torch.arange(len(pr),device=device)[None]<len(old))
                    rival=scores.masked_fill(~across,-float("inf")).amax(1)
                    epi=ce_e+2*balanced_loss(F.relu(.08+rival-own),ty,len(old))
                    loss=loss+.5*epi
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite "+mode)
                loss.backward(); torch.nn.utils.clip_grad_norm_([*net.parameters(),head],1.); opt.step()
                sums+=np.array([float(a.detach()) for a in (loss,ce,kd,kl,pair,epi)])*len(ix); count+=len(ix)
            sched.step()
            logs.append({"stage":stage,"method":mode,"epoch":epoch+1,
                         **dict(zip(("loss","ce","feature_distill","logit_distill","pair","episode"),(sums/count).tolist()))})
            if (epoch+1)%5==0 or epoch+1==EPOCHS:
                print("T front",stage,mode,"epoch",epoch+1,"/",EPOCHS,"loss",round(sums[0]/count,5),flush=True)
        net.eval()
        for p in net.parameters(): p.requires_grad_(False)
        fronts[mode]=net
    write_csv(out/("T_train_%s.csv"%stage),logs)
    torch.save({k:v.state_dict() for k,v in fronts.items()},out/("T_front_%s.pt"%stage))
    return fronts

@torch.no_grad()
def adapted_metrics(fronts,x,y,t,ids,args,seed):
    out={}
    for mode,net in fronts.items():
        xx=torch.cat([net.v(a) for a in x.split(2048)])
        mb,_,_=metrics(xx,y,ids,net.t(t),args,seed)
        out[mode]=mb["whitened"]
    return out

class TBank:
    """Original C1 is applied only in its original embedding space.
    Transport its residual to the adapted feature space; no unverified
    use of original C1 network on out-of-distribution adapted inputs.
    Rebuild prototype banks from adapted supports and frozen metrics."""
    def __init__(self,fronts,front_metrics,orig_metric,anchor,args):
        self.fronts=fronts; self.metrics=front_metrics; self.orig=orig_metric
        self.anchor=anchor; self.args=args; self.banks={}
    @torch.no_grad()
    def add(self,ss,raw,t,pcal,classes,start):
        for mode,net in self.fronts.items():
            sv=net.v(ss)
            av=torch.stack([unit(torch.cat([net.v(a) for a in x.split(2048)]).mean(0,keepdim=True))[0] for x in classes])
            at=net.t(t)
            # Retain C1 calibration, matching original H residual transport.
            cv=av if start==0 else unit(av+net.v(pcal)-net.v(raw))
            for metric,mb in (("fixed",self.orig),("adapt",self.metrics[mode])):
                k=(mode,metric)
                rep={"raw":av,"support":sv,"text":at,"p":{"C1":cv,"raw":av}}
                ch=hprev.chunk(rep,mb,self.anchor)
                self.banks[k]=hprev.append_bank(self.banks.get(k),ch)
    @torch.no_grad()
    def scores(self,z):
        out={}
        for mode,net in self.fronts.items():
            az=torch.cat([net.v(a) for a in z.split(2048)])
            for metric,mb in (("fixed",self.orig),("adapt",self.metrics[mode])):
                q=unit(az@mb["W"]); b=self.banks[(mode,metric)]
                rec=hprev.reconstruction(q,b,self.args)
                c=q@b["p_C1"].T; raw=q@b["p_raw"].T
                if metric=="fixed":
                    out[mode]=standardized(c+j.D4*rec)
                else:
                    out["T6_"+mode]=standardized(c+j.D4*rec)
                    # Fully matched controls for C1 and D4 effects.
                    out["T7_"+mode+"_raw_cos"]=standardized(raw)
                    out["T7_"+mode+"_raw_D4"]=standardized(raw+j.D4*rec)
                    out["T7_"+mode+"_C1_cos"]=standardized(c)
        return out
    def nbytes(self):
        return sum(v.numel()*v.element_size() for bank in self.banks.values() for v in bank.values())

@torch.no_grad()
def t_predictions(f,locked=None):
    pc=f["controls"]; ref=pc["Q2_locked"]; s=f["s"]
    result={n:pc[n] for n in ("O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    result.update({"Q2_control":ref,"K3_anchor":f["k3"],"primary":s.argmax(1)})
    want=None if locked is None else set(locked.values())
    def put(name,p):
        if want is None or name in want: result[name]=p
    for name,sc in f["heads"].items():
        put(name+"_direct",sc.argmax(1))
        if name.startswith("T7_"): continue
        # T8 is a separate guard experiment; direct front heads above
        # are not silently replaced by the Q2 control.
        a=k3_logits(s,ref)
        for w in (.25,.5,1.):
            for cap in (.2,.5,1.):
                put("T8_"+name+"_a%g_m%g"%(w,cap),torch.where(margin(s)<=cap,(a+w*sc).argmax(1),ref))
    if locked is None: return result
    out={n:result[n] for n in ("Q2_control","O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    for name,key in locked.items(): out[name if name=="T_selected" else name+"_locked"]=result[key]
    for name,sc in f["heads"].items(): out[name+"_direct"]=sc.argmax(1)
    return out

@torch.no_grad()
def pseudo_t(pools,queries,fronts,front_metrics,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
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
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None; hist=[]; cov=None; loo=None; modal=None; tb=TBank(fronts,front_metrics,mb["whitened"],anchors["whitened"],args)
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
            tb.add(ss,raw,t[ids],proto["C1"],classes,offset)
            f["heads"]=tb.scores(q)
            f["controls"]=controls(f)
            rr.append({"f":rprev.cpu_record_r(f),"y":y.cpu(),"episode":ep,"session":session,"scenario":scenario,"base":len(old)})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("T pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr



@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=t_predictions(f,locked)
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
    chosen["T_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["T_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows





@torch.no_grad()
def fit_t(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=x.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    labels=all_labels.to(t.device)
    fd={i:all_desc[labels==i].to(t.device).float() for i in range(len(t))}
    anchor=anchors["whitened"]
    # All candidate adapters share identical fit-only data and schedule.
    fronts=train_fronts(bx,by,t,desc,mask,fit,anchor,seed,"fit",out)
    fm=adapted_metrics(fronts,bx,by,t,fit,args,seed)
    common=(pools,queries,fronts,fm,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    sums=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=pseudo_t(*common,sel,*tail,seed+2003,*extra,revised)
        sm=summarize(assess(rr)); sums.append(sm)
        write_csv(out/("T_selection_%s.csv"%name),sm)
        del rr
    locked,combined=choose(*sums)
    write_csv(out/"T_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=pseudo_t(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked)
        write_csv(out/("T_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("T_audit_detail_%s.csv"%name),detail)
        del au,detail
    meta={"locked":locked,"fixed_Q_control":FIXED_Q,"fit":fit,"selection":sel,"audit":audit,
          "epochs":EPOCHS,"width":WIDTH,"batch":BATCH,"lr":LR,"residual_cap":CAP,
          "base_tol_pp":BASE_TOL,"novel_tol_pp":NOVEL_TOL,
          "selection":"minimum paired Avg gain vs Q2 minus half mean paired std; base/novel/overall constraints in both protocols",
          "refit":"after locking all fixed candidate arms are retrained on all base TRAIN; no official labels used",
          "C1":"original checkpoint frozen, residual transported; adapted geometry rebuilt",
          "trainable_params":{n:sum(p.numel() for p in v.parameters()) for n,v in fronts.items()}}
    (out/"T_selected.json").write_text(json.dumps(meta,indent=2))
    print("T locked",locked,flush=True)
    del common,fronts,fm,pools,queries,bx,by,tail
    # Refit fixed architectures to exploit the full base session.
    # This is not used to change selected configurations or audit scores.
    full=list(range(len(t)))
    fronts=train_fronts(x,y,t,desc,mask,full,anchor,seed,"full",out)
    fm=adapted_metrics(fronts,x,y,t,full,args,seed)
    return locked,fronts,fm

def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control","P4_control","Q2_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("T") or name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control","Q2_control")): continue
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
    p=predicted["P4_control"]==y; q=predicted["Q2_control"]==y; r=torch.stack([v==y for key,v in predicted.items() if key.startswith("T")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("P4",p),("Q2",q),("Q2_plus_T",q|r),("K3_O3_N1_P4_Q2_T_union",k|o|n|p|q|r)):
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}; joint_rows=[]; direction_rows=[]; modal_banks={}; rel_rows=[]; tbanks={}; mem=[]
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
            locked,fronts,front_metrics=fit_t(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            if not session: tbanks[rep]=TBank(fronts,front_metrics,state.mb,state.anchor,args)
            tb=tbanks[rep]; tb.add(ss,raw,t[start:],proto["C1"],classes,start)
            f["heads"]=tb.scores(z); f["controls"]=controls(f)
            predicted.update(t_predictions(f,locked))
            mem.append({"session":session,"repeat":rep,"classes":len(t),"T_bank_bytes":tb.nbytes()})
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
            del ss,classes,proto
            print("T session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"T_joint_oracle.csv",joint_rows)
        write_csv(out/"T_direction_transitions.csv",direction_rows)
        write_csv(out/"T_modal_reliability.csv",rel_rows)
        write_csv(out/"T_memory.csv",mem)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)











def self_test():
    torch.manual_seed(71)
    N,C,D=24,8,16
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":6,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C),"modal":torch.randn(C,2)}
    for name in ("core","dagger","km","raw","text","effect"): f[name]=standardized(torch.randn(N,C))
    f["controls"]=controls(f)
    from types import SimpleNamespace
    t=unit(torch.randn(C,D)); v=unit(torch.randn(C,5,D))
    fronts={n:Front(D,n,8).eval() for n in MODES}
    mb={"W":torch.eye(D)}; fm={n:mb for n in MODES}
    tb=TBank(fronts,fm,mb,.5,SimpleNamespace(query_chunk=64))
    tb.add(v[:4],unit(v[:4].mean(1)),t[:4],unit(v[:4].mean(1)),list(v[:4]),0)
    old={k:b["p_C1"].clone() for k,b in tb.banks.items()}
    tb.add(v[4:],unit(v[4:].mean(1)),t[4:],unit(v[4:].mean(1)),list(v[4:]),4)
    assert all(torch.equal(a,tb.banks[k]["p_C1"][:4]) for k,a in old.items())
    f["heads"]=tb.scores(unit(torch.randn(N,D)))
    assert all(a.shape==(N,C) and torch.isfinite(a).all() for a in f["heads"].values())
    p=t_predictions(f)
    locked={fam:next(n for n in p if n.startswith(fam+"_")) for fam in FAMILIES}
    locked["T_selected"]="Q2_control"
    assert torch.equal(t_predictions(f,locked)["T_selected"],f["controls"]["Q2_locked"])
    records=[{"f":f,"y":torch.randint(C,(N,)),"episode":0,"session":1,"scenario":"test","base":4}]
    sm=summarize(assess(records)); sel,_=choose(sm,sm); assert len(assess(records,sel))>0
    # Gradient check (real cached-feature training logic exercised in run).
    a=Front(D,"T4_dual",8); x=unit(torch.randn(N,D))
    loss=F.cross_entropy(30*a.v(x)@a.t(t).T,torch.arange(N)%C)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in a.parameters())
    print("T1-T8 synthetic checks passed")

def main():
    global SAVE_SCORES,EPOCHS,WIDTH,BATCH,LR
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_t1_t8")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--save_scores",action="store_true")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    EPOCHS,WIDTH,BATCH,LR=args.epochs,args.width,args.batch,args.lr
    if min(EPOCHS,WIDTH,BATCH)<1 or LR<=0: p.error("Invalid adapter settings")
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
