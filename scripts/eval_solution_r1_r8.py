"""R1-R8: independent representation and classifier evidence plus
predefined factorial combinations. Frozen CLIP. Training SUPPORT views
only (flip and 75% center crop); no test-view augmentation or adaptation.
R1/R2 competition-aware descriptions; R3 augmented prototypes;
R4 two compressed centroids per class; R5 frozen feature selection;
R6 text-assisted re-centered balanced ridge (TARP-inspired, not exact);
R7 local diagonal Fisher; R8 local multimodal ranking.
All feature banks commit at class arrival; historical image features
discarded, except aggregate centroids/moments. No extra unique supports.
Base TRAIN-only pseudo selection, disjoint pseudo-novel audit.
The previously explored Q2 rule is a fixed comparator, not a fresh result.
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

FAMILIES=tuple("R%d"%i for i in range(1,9))+("Rcombo",)
SAVE_SCORES=False
BASE_TOL=.10
FIXED_Q={"Q2":"Q2_absolute_t1_h0.15"}

def controls(f):
    return qprev.q_predictions(f,FIXED_Q)

def cpu_record_r(f):
    return {k:({n:v.detach().cpu() for n,v in val.items()} if isinstance(val,dict) else
               val.detach().cpu() if torch.is_tensor(val) else val) for k,val in f.items()}

@torch.no_grad()
def encode_aug(model,dataset,indices,batch_size,workers):
    """Same deterministic input order as encode_dataset; two extra CLIP
    forwards on TRAIN only. Same original images, no extra shot.
    Crop is made on the already preprocessed 224x224 tensor."""
    from torch.utils.data import DataLoader,Subset
    subset=dataset if indices is None else Subset(dataset,indices)
    loader=DataLoader(subset,batch_size=min(64,batch_size),shuffle=False,
                      num_workers=workers,drop_last=False,pin_memory=True)
    xx=[]; yy=[]
    for batch in loader:
        im,y=model.parse_batch(batch)
        H,W=im.shape[-2:]; h,w=round(.75*H),round(.75*W)
        crop=im[:,:,(H-h)//2:(H-h)//2+h,(W-w)//2:(W-w)//2+w]
        crop=F.interpolate(crop.float(),size=(H,W),mode="bilinear",align_corners=False).to(im.dtype)
        def encode(a):
            return unit(F.normalize(model.clip_model.encode_image(a),dim=-1).float())
        xx.append(torch.stack((encode(im.flip(-1)),encode(crop)),1))
        yy.append(y.long().reshape(-1))
    return torch.cat(xx),torch.cat(yy)

def cat(old,new):
    return new if old is None else torch.cat((old,new),0)

class RBank:
    """Only fixed-size class summaries and balanced second moments persist.
    R4 stores two centroids, not individual support features (a singleton
    cluster can coincide with one feature, reported as extra memory)."""
    def __init__(self,W,within,channel,beta):
        self.W=W; self.within=within.clamp_min(1e-7); self.channel=channel; self.beta=beta
        self.raw=None; self.aug=None; self.aug_filtered=None; self.tv=None; self.tt=None
        self.sub=None; self.var=None; self.mu=None; self.G=None; self.talign=None
        self.fisher=None; self.base_mean=None; self.base_gap=None
    @torch.no_grad()
    def add(self,views,packed,t,desc,mask,pcal,start):
        # views: one [n,3,d] tensor per arriving class. All views of
        # one image are collapsed before computing sample moments.
        original=[v[:,0] for v in views]
        raw=unit(torch.stack([v.mean(0) for v in original]))
        if start==0:
            self.base_gap=(raw-unit(t)).mean(0,keepdim=True)
            self.base_mean=raw.mean(0,keepdim=True)
        allraw=cat(self.raw,raw)
        c=len(raw); C=len(allraw)
        t=unit(t)
        # Only currently seen classes and current support are accessible.
        # Old text choices are frozen, not rewritten when classes arrive.
        rt=unit(t[start:])@t.T
        rv=raw@allraw.T
        own=torch.arange(start,C,device=t.device)
        excl=F.one_hot(own,C).bool()
        nbr=(.5*rt+.5*rv).masked_fill(excl,-float("inf")).topk(min(5,C-1),1).indices
        dd=unit(desc[start:]); mm=mask[start:]
        # R1 semantic contrast: descriptor vs own text and nearest rivals.
        own_t=(dd*t[start:,None]).sum(-1)
        rival_t=torch.einsum("cmd,ckd->cmk",dd,t[nbr]).amax(-1)
        wt=(12*(own_t-rival_t)).masked_fill(~mm,-float("inf")).softmax(1)
        tt=unit(.5*t[start:]+.5*(dd*wt[:,:,None]).sum(1))
        # R2 visual-guided descriptor contrast in gap-aligned raw CLIP space.
        da=unit(dd+self.base_gap[:,None])
        own_v=(da*raw[:,None]).sum(-1)
        rival_v=torch.einsum("cmd,ckd->cmk",da,allraw[nbr]).amax(-1)
        wv=(12*(own_v-rival_v)).masked_fill(~mm,-float("inf")).softmax(1)
        tv=unit(.5*t[start:]+.5*(dd*wv[:,:,None]).sum(1))
        aug=[]; filt=[]; sub=[]; mu=[]; var=[]; G=[]
        for v in views:
            orig=v[:,0]; u=unit(v.mean(1))
            # Keep original view and softly weight other views by
            # agreement with their source image; not independent shots.
            a=(v*orig[:,None]).sum(-1)
            w=(8*a).softmax(1)
            uf=unit((v*w[:,:,None]).sum(1))
            aug.append(unit(u.mean(0,keepdim=True))[0])
            filt.append(unit(uf.mean(0,keepdim=True))[0])
            x=unit(uf@self.W)
            m=x.mean(0); mu.append(m); var.append((x-m).square().mean(0)); G.append(x.T@x/len(x))
            # Deterministic two-cluster centroids, fixed equal class memory.
            center=unit(x.mean(0,keepdim=True))[0]
            i=(x@center).argmin(); a0=x[i]; a1=x[(x@a0).argmin()]
            centers=torch.stack((a0,a1))
            for _ in range(3):
                ids=(x@centers.T).argmax(1)
                centers=torch.stack([unit(x[ids==k].mean(0,keepdim=True))[0] if (ids==k).any() else centers[k] for k in range(2)])
            sub.append(centers)
        self.raw=allraw; self.aug=cat(self.aug,torch.stack(aug)); self.aug_filtered=cat(self.aug_filtered,torch.stack(filt))
        self.tt=cat(self.tt,tt); self.tv=cat(self.tv,tv)
        self.sub=cat(self.sub,torch.stack(sub)); self.mu=cat(self.mu,torch.stack(mu)); self.var=cat(self.var,torch.stack(var))
        self.talign=cat(self.talign,unit(unit(t[start:]+self.base_gap)@self.W))
        newG=torch.stack(G).sum(0); self.G=newG if self.G is None else self.G+newG
        if start==0:
            between=(self.mu-self.mu.mean(0)).square().mean(0)
            self.fisher=between/(self.var.mean(0)+.1*self.var.mean().clamp_min(1e-8))
        # Store fused calibrated control and original text separately.
        self.pcal=pcal; self.t=t
    def nbytes(self):
        # R-owned tensors only; shared W, pcal, original t, metric and beta
        # excluded. Transient support views/score matrices are not persistent.
        return sum(v.numel()*v.element_size() for k,v in vars(self).items()
                   if torch.is_tensor(v) and k not in ("W","within","channel","pcal","t"))
    @torch.no_grad()
    def scores(self,z,f):
        q=unit(z@self.W); C=len(self.raw); out={}
        def put(name,x): out[name]=standardized(x)
        # Independent prototype heads in whitened space. The existing C1
        # calibrated control remains unchanged; new heads are alternatives.
        def fused(t,v): return q@weights(fusion(t,v,self.beta),self.W).T
        put("R1_sem",fused(self.tt,self.raw))
        put("R2_visualdesc",fused(self.tv,self.raw))
        put("R3_views",fused(self.t,self.aug))
        put("R3_filtered",fused(self.t,self.aug_filtered))
        put("R3_textviews",fused(self.tv,self.aug_filtered))
        # Log-mean-exp of two equally weighted subprototype affinities.
        # Equal memory for base/novel classes; no cache frequency prior.
        cs=(q@self.sub.flatten(0,1).T).reshape(len(q),C,2)
        for tau in (.05,.15):
            put("R4_sub%g"%tau,(torch.logsumexp(cs/tau,2)-math.log(2))*tau)
        # R5 feature selection uses only base-arrival Fisher channel scores.
        for frac in (.25,.5,.75):
            keep=self.fisher.topk(max(1,round(len(self.fisher)*frac))).indices
            w=torch.zeros_like(self.fisher); w[keep]=1.
            put("R5_f%g"%frac,unit(q*w)@unit(self.pcal*w).T)
        # R6: balanced, re-centered analytic ridge with aligned text as
        # weighted pseudo-observation. Equal total class weights, not
        # pretending views/text are independent new visual observations.
        for alpha in (0.,.2,.5):
            mu=(1-alpha)*self.mu+alpha*self.talign
            center=mu.mean(0)
            G=(1-alpha)*self.G/C+alpha*(self.talign.T@self.talign)/C
            cov=G-center[:,None]*center[None,:]
            e,U=torch.linalg.eigh((cov+cov.T)*.5); e=e.clamp_min(0)
            rhs=(mu-center).T/C
            proj=(q-center)@U
            for lam in (.3,3.):
                sc=proj@((U.T@rhs)/(e+lam*e.mean().clamp_min(1e-8))[:,None])
                put("R6_a%g_l%g"%(alpha,lam),sc)
        # R7/8 local discrimination: shortlist includes Q2 anchor even
        # if not in primary top-3. No test-label use. Per-pair diagonal
        # within-class variance shrinkage toward frozen base statistics.
        anchor=controls(f)["Q2_locked"]
        for top in (2,3):
            ids=f["s"].topk(top,1).indices.clone()
            absent=~(ids==anchor[:,None]).any(1)
            ids[:,-1]=torch.where(absent,anchor,ids[:,-1])
            localscores=[]
            for shrink in (.5,.9):
                vals=[]
                for begin in range(0,len(q),256):
                    ix=ids[begin:begin+256]; query=q[begin:begin+256,None,None,:]
                    mu=self.mu[ix]; va=self.var[ix]
                    dif=mu[:,:,None]-mu[:,None,:]
                    mid=.5*(mu[:,:,None]+mu[:,None,:])
                    vv=(1-shrink)*.5*(va[:,:,None]+va[:,None,:])+shrink*self.within
                    w=dif/vv.clamp_min(1e-7)
                    # Pair margin divided by direction norm: stable scale,
                    # antisymmetric; averaging gives local tournament score.
                    ma=((query-mid)*w).sum(-1)/w.norm(dim=-1).clamp_min(1e-8)
                    vals.append(ma.sum(2)/(top-1))
                loc=torch.cat(vals)
                # Only shortlist positions are scored; noncandidates are
                # masked out when evaluating R7/R8. Store scores and ids.
                out["R7_k%d_s%g"%(top,shrink)]=torch.full_like(f["s"],-1e4).scatter(1,ids,loc)
            # Local multimodal variant combines discriminative geometry
            # and independent augmented visual/text/ridge evidence.
            loc=out["R7_k%d_s0.5"%top].gather(1,ids)
            v=torch.stack([out[n].gather(1,ids) for n in ("R2_visualdesc","R3_filtered","R6_a0.2_l0.3")]).mean(0)
            val=.5*standardized(loc)+.5*standardized(v)
            out["R8_k%d_joint"%top]=torch.full_like(f["s"],-1e4).scatter(1,ids,val)
        # Predeclared factorial: no post-test selection of constituent
        # heads. These fixed heads are chosen for diversity, not test acc.
        A=out["R2_visualdesc"]; B=out["R3_filtered"]; Cc=out["R6_a0.2_l0.3"]
        out.update({"Rcombo_AB":(A+B)/2,"Rcombo_AC":(A+Cc)/2,
                    "Rcombo_BC":(B+Cc)/2,"Rcombo_ABC":(A+B+Cc)/3})
        return out

@torch.no_grad()
def r_predictions(f,locked=None):
    pc=f["controls"]; ref=pc["Q2_locked"]; s=f["s"]; a=k3_logits(s,ref); m=margin(s)
    result={n:pc[n] for n in ("O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    result.update({"Q2_control":ref,"K3_anchor":f["k3"],"primary":s.argmax(1)})
    want=None if locked is None else set(locked.values())
    def put(name,p):
        if want is None or name in want: result[name]=p
    for name,head in f["heads"].items():
        # New evidence alone is an explicit matched arm. Local heads
        # always include Q2 in their shortlist.
        put(name+"_alone",head.argmax(1))
        local=name.startswith(("R7_","R8_"))
        if local:
            mask=head>-1e3; k=mask.sum(1,keepdim=True)
            mean=(head.masked_fill(~mask,0)).sum(1,keepdim=True)/k
            centered=(head-mean).masked_fill(~mask,0)
            v=centered/(centered.square().sum(1,keepdim=True)/k).sqrt().clamp_min(1e-6)
        else:
            mask=torch.ones_like(s,dtype=torch.bool); v=standardized(head)
        for w in (.25,.5,1.):
            for cap in (.2,.5,1.):
                # Blend only within local shortlist if applicable.
                sc=(a+w*v).masked_fill(~mask,-float("inf"))
                pp=torch.where(m<=cap,sc.argmax(1),ref)
                put(name+"_q_a%g_m%g"%(w,cap),pp)
        if not local:
            # Global independent scores plus primary, not Q2, for clean
            # assessment of representation gain and classifier interaction.
            put(name+"_primarymix",(.5*s+.5*v).argmax(1))
    if locked is None: return result
    out={n:result[n] for n in ("Q2_control","O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    for name,key in locked.items(): out[name if name=="R_selected" else name+"_locked"]=result[key]
    # Include all fixed stand-alone heads and factorial controls as
    # exploratory diagnostics; not eligible for post-test selection.
    for name in f["heads"]:
        out[name+"_alone"]=f["heads"][name].argmax(1)
    return out

@torch.no_grad()
def pseudo_r(pools,queries,viewpools,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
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
            if rb is None: rb=RBank(state.mb["W"],state.mb["within"],state.mb["channel"],state.anchor)
            rb.add(views,packed,t[seen],desc[seen],mask[seen],state.bank["p_C1"],offset)
            f["heads"]=rb.scores(q,f)
            f["controls"]=controls(f)
            rr.append({"f":cpu_record_r(f),"y":y.cpu(),"episode":ep,"session":session,"scenario":scenario,"base":len(old)})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("R pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr



@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=r_predictions(f,locked)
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
                                min(x["gain_Q2"],y["gain_Q2"],x["gain_K3"],y["gain_K3"])>=-BASE_TOL})
    chosen={}
    ref=next(r for r in rows if r["method"]=="Q2_control")
    for fam in FAMILIES:
        pool=[r for r in rows if r["method"].startswith(fam+"_")]
        chosen[fam+"_explore"]=max(pool,key=lambda r:(r["score"],r["novel_gain"]))["method"]
        ok=[r for r in pool if r["eligible"] and r["score"]>0]
        chosen[fam]=max(ok,key=lambda r:(r["score"],r["novel_gain"]))["method"] if ok else "Q2_control"
    ok=[r for r in rows if r["eligible"] and r["method"].startswith(tuple(f+"_" for f in FAMILIES))]
    chosen["R_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["R_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows



@torch.no_grad()
def fit_r(x,y,packed,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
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
    sums=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=pseudo_r(*common,sel,*tail,seed+2003,*extra,revised)
        detail=assess(rr); sm=summarize(detail); sums.append(sm)
        write_csv(out/("R_selection_%s.csv"%name),sm)
        del rr,detail
    locked,combined=choose(*sums)
    write_csv(out/"R_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=pseudo_r(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked)
        write_csv(out/("R_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("R_audit_detail_%s.csv"%name),detail)
        del au,detail
    (out/"R_selected.json").write_text(json.dumps({"locked":locked,"fixed_Q_control":FIXED_Q,
        "base_tol_pp":BASE_TOL,"selection":"min of paired mean Avg gains vs Q2 minus half mean paired episode std",
        "constraints":"base and overall loss <=0.1pp vs Q2 in both protocols; overall also vs K3",
        "explore":"best family candidate on base selection even if strict constraints fail",
        "audit":"disjoint pseudo novel classes, shared history; no audit or official fit"},indent=2))
    print("R locked",locked,flush=True)
    return locked



def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control","P4_control","Q2_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("R") or name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control","Q2_control")): continue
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
    p=predicted["P4_control"]==y; q=predicted["Q2_control"]==y; r=torch.stack([v==y for key,v in predicted.items() if key.startswith("R")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("P4",p),("Q2",q),("Q2_plus_R",q|r),("K3_O3_N1_P4_Q2_R_union",k|o|n|p|q|r)):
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
            locked=fit_r(x,y,packed_base,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            if not session: rbanks[rep]=RBank(state.mb["W"],state.mb["within"],state.mb["channel"],state.anchor)
            rb=rbanks[rep]; rb.add(views,packed,t,td,tm,state.bank["p_C1"],start)
            f["heads"]=rb.scores(z,f); f["controls"]=controls(f)
            predicted.update(r_predictions(f,locked))
            memory_rows.append({"session":session,"repeat":rep,"classes":len(t),"persistent_R_bytes":rb.nbytes(),"subprototype_bytes":rb.sub.numel()*rb.sub.element_size()})
            for cls in range(start,len(t)):
                rel_rows.append({"session":session,"repeat":rep,"class_id":cls,"vision_loo":float(f["modal"][cls,0]),"text_margin":float(f["modal"][cls,1]),"fused_loo":float(f["loo"][cls])})
            for name,pp in predicted.items():
                for ref_name,ref in (("Q2",predicted["Q2_control"]),("P4",predicted["P4_control"]),("O3",predicted["O3_control"]),("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
                    count,_=error_counts(pp,ref,targets,base,start)
                    cross.append({"experiment":name,"reference":ref_name,"session":session,"repeat":rep,**count})
            bias_rows.extend(score_diagnostics(f,targets,session,rep))
            joint_rows.extend(joint_diagnostics(predicted,targets,base,start,session,rep))
            direction_rows.extend(direction_diagnostics(predicted,targets,base,start,session,rep))
            if SAVE_SCORES or session==expected-1:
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
                                pred=pred.cpu().numpy(),
                                policy_names=np.array(list(predicted)),
                                policy_pred=torch.stack(list(predicted.values()),1).cpu().numpy())
            del scores,extra,xxfeat,pred,valid,predicted,f
            del ss,classes,proto,packed,views
            print("R session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"R_joint_oracle.csv",joint_rows)
        write_csv(out/"R_direction_transitions.csv",direction_rows)
        write_csv(out/"R_memory.csv",memory_rows)
        write_csv(out/"R_modal_reliability.csv",rel_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)











def self_test():
    torch.manual_seed(47)
    N,C,D=24,8,16
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":6,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C),"modal":torch.randn(C,2)}
    for name in ("core","dagger","km","raw","text","effect"): f[name]=standardized(torch.randn(N,C))
    rb=RBank(torch.eye(D),torch.ones(D)*.1,torch.ones(D),.5)
    t=unit(torch.randn(C,D)); desc=unit(torch.randn(C,3,D)); mask=torch.ones(C,3,dtype=torch.bool)
    v=unit(torch.randn(C,5,3,D))
    rb.add(list(v[:4]),v[:4],t[:4],desc[:4],mask[:4],t[:4],0)
    before=rb.tt.clone()
    rb.add(list(v[4:]),v[4:],t,desc,mask,t,4)
    assert torch.equal(before,rb.tt[:4])
    z=unit(torch.randn(N,D))
    f["heads"]=rb.scores(z,f); f["controls"]=controls(f)
    assert all(a.shape==(N,C) and torch.isfinite(a).all() for a in f["heads"].values())
    p=r_predictions(f)
    assert all(a.shape==(N,) for a in p.values())
    locked={fam:next(n for n in p if n.startswith(fam+"_")) for fam in FAMILIES}
    locked["R_selected"]="Q2_control"
    assert torch.equal(r_predictions(f,locked)["R_selected"],f["controls"]["Q2_locked"])
    assert rb.nbytes()>0
    print("R1-R8 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_r1_r8")
    p.add_argument("--save_scores",action="store_true")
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
