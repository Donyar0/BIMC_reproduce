"""W1-W8: frozen base residual dictionaries for constrained incremental
classifier adaptation. QR-Prompt-inspired product quantization is a
lightweight embedding-level alternative, NOT a DSQ/HPE/PC reproduction.
Matched random/free controls, equal-chord shift controls, fixed V2/U8.
All base dictionaries fitted separately on fit-only and full TRAIN pools.
Official test labels used only for reporting. No real history replay.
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


from scripts import eval_solution_v1_v8 as vprev

FAMILIES=tuple("W%d"%i for i in range(1,9))
SAVE_SCORES=False
BASE_TOL=.10
NOVEL_TOL=.10
T_RUN=None
STEPS=20
LR=.01
MODES=("T2_distill","T4_dual")
RANKS=(8,16,32,64)
# type, rank, use LOO, use semantic supervision, separate shared shift.
SPECS={**{"W1_pca%d"%k:("pca",k,False,False,False) for k in RANKS},
       **{"W2_fisher%d"%k:("fisher",k,False,False,False) for k in RANKS},
       "W3_pq":("pq",8,False,False,False),
       "W4_atoms16":("atoms",16,False,False,False),
       "W4_atoms32":("atoms",32,False,False,False),
       "W5_risk16":("risk",16,False,False,False),
       "W5_risk32":("risk",32,False,False,False),
       "W6_shared_fisher32":("fisher",32,False,False,True),
       "W7_fisher32_loo":("fisher",32,True,True,False),
       "W7_risk32_loo":("risk",32,True,True,False),
       "W8_joint":("risk",32,True,True,True),
       "control_random32":("random",32,False,False,False),
       "control_free":("free",0,False,False,False),
       "control_free_loo":("free",0,True,True,False)}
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





def orth(a):
    return torch.linalg.qr(a,mode="reduced")[0]

@torch.enable_grad()
def learn_risk_basis(q,tx,labels,ids,init,beta,seed):
    """Learn shared directions from disjoint base-only 5-shot/query
    episodes. Projection of the support visual-text residual supplies
    coefficients; CE on held-out queries supervises the basis itself."""
    device=q.device; k=min(32,init.shape[1]); D=q.shape[-1]
    basis=nn.Parameter(init[:,:k].clone())
    opt=torch.optim.AdamW([basis],lr=.002,weight_decay=1e-4)
    pools=[q[labels==i] for i in ids]
    g=torch.Generator().manual_seed(seed+701)
    t=tx[ids]
    for ep in range(100):
        order=torch.randperm(len(ids),generator=g)[:min(16,len(ids))].tolist()
        su=[]; qu=[]; yy=[]
        for c,j0 in enumerate(order):
            a=pools[j0]; ix=torch.randperm(len(a),generator=g).to(device)
            ns=min(5,len(a)-1); nq=min(8,len(a)-ns)
            su.append(unit(a[ix[:ns]].mean(0,keepdim=True))[0])
            qu.append(a[ix[ns:ns+nq]])
            yy.append(torch.full((nq,),c,device=device,dtype=torch.long))
        mu=torch.stack(su); text=t[order]; z=torch.cat(qu); y=torch.cat(yy)
        # Use bounded projected visual-text difference to correct an
        # initial fused direction; no gradient through the frozen CLIP.
        p0=unit(beta*text+(1-beta)*mu)
        B=F.normalize(basis,dim=0)
        delta=(mu-text)@B@B.T
        delta=delta*(.20/delta.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        p=unit(p0+delta)
        gram=B.T@B
        loss=F.cross_entropy(30*z@p.T,y)+.5*(gram-torch.eye(k,device=device)).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return orth(basis.detach())

@torch.no_grad()
def product_codebook(r,rotation,seed):
    # 8 independent subspaces, 32 codewords, fixed base residuals.
    # This is ordinary PCA-rotated PQ, not the paper's full DSQ.
    D=r.shape[-1]; M=8 if D%8==0 else 1
    g=torch.Generator().manual_seed(seed+105)
    ix=torch.randperm(len(r),generator=g)[:min(8192,len(r))].to(r.device)
    a=(r[ix]@rotation).reshape(len(ix),M,D//M).transpose(0,1).contiguous()
    K=min(32,a.shape[1]); init=torch.randperm(a.shape[1],generator=g)[:K].to(r.device)
    c=a[:,init].clone()
    for _ in range(12):
        dist=a.square().sum(-1,keepdim=True)+c.square().sum(-1)[:,None]-2*a@c.transpose(1,2)
        z=F.one_hot(dist.argmin(2),K).to(a.dtype)
        cnt=z.sum(1)
        nxt=z.transpose(1,2)@a/cnt[:,:,None].clamp_min(1)
        c=torch.where(cnt[:,:,None]>0,nxt,c)
    return c

@torch.no_grad()
def fit_library(fronts,fm,x,y,t,ids,anchor,seed,stage,out):
    library={}; rows=[]
    for mode,net in fronts.items():
        W=fm[mode]["W"]; D=W.shape[0]
        # All samples of the allowed base TRAIN partition contribute.
        q=torch.cat([unit(net.v(a)@W) for a in x.split(2048)])
        tx=unit(net.t(t)@W)
        r=q-tx[y]; gap=r.mean(0,keepdim=True)
        rc=r-gap
        cm=torch.stack([rc[y==i].mean(0) for i in ids])
        centered=cm-cm.mean(0)
        within=torch.cat([rc[y==i]-cm[j0] for j0,i in enumerate(ids)])
        Sw=within.T@within/max(1,len(within))
        Sb=centered.T@centered/max(1,len(ids))
        e,U=torch.linalg.eigh(rc.T@rc/max(1,len(rc)))
        rot=U.flip(1).contiguous()
        # Generalized Fisher via regularized within whitening; QR yields
        # an orthonormal span for matched coefficient optimization.
        e0,U0=torch.linalg.eigh(Sw)
        eps=.1*e0.clamp_min(0).mean().clamp_min(1e-8)
        A=(U0*(e0.clamp_min(0)+eps).rsqrt())@U0.T
        _,Fv=torch.linalg.eigh(A@Sb@A)
        fish=orth(A@Fv.flip(1))
        # The centered between-class matrix has rank <= C-1. Above
        # that rank complete the span with residual PCA directions.
        rank=min(len(ids)-1,D)
        first=fish[:,:rank]
        complement=rot-first@(first.T@rot)
        ev,uv=torch.linalg.eigh(complement@torch.diag(e.flip(0).clamp_min(0))@complement.T)
        fish=orth(torch.cat((first,uv.flip(1)[:,:D-rank]),1))
        gen=torch.Generator().manual_seed(seed+99)
        random=orth(torch.randn(D,D,generator=gen).to(q.device))
        atoms=unit(centered)
        risk=learn_risk_basis(q,tx,y,ids,fish,anchor,seed)
        code=product_codebook(rc,rot,seed)
        lib={"gap":gap,"pca":rot,"fisher":fish,"random":random,"atoms":atoms,"risk":risk,"pq":code}
        library[mode]=lib
        for name,a in lib.items():
            rows.append({"stage":stage,"mode":mode,"dictionary":name,"shape":str(tuple(a.shape)),
                         "bytes":a.numel()*a.element_size(),"fit_classes":len(ids),"fit_samples":len(q)})
        print("W dictionary",stage,mode,"classes",len(ids),"samples",len(q),flush=True)
    write_csv(out/("W_dictionary_%s.csv"%stage),rows)
    torch.save(library,out/("W_dictionary_%s.pt"%stage))
    return library

@torch.no_grad()
def select_atoms(lib,kind,k,residual):
    """Return [C,D,K], or None for matched full-dimensional residual.
    Atoms are selected using only current class support and frozen text."""
    C,D=residual.shape
    if kind=="free": return None
    if kind=="pq":
        rotation=lib["pca"]; code=lib["pq"]; M,K,H=code.shape
        x=((residual-lib["gap"])@rotation).reshape(C,M,H)
        ix=(x[:,:,None,:]-code[None]).square().sum(-1).argmin(2)
        cent=code[torch.arange(M,device=x.device)[None],ix]
        blocks=x.new_zeros(C,M,M,H)
        for m in range(M): blocks[:,m,m]=cent[:,m]
        a=(blocks.reshape(C,M,D)@rotation.T).transpose(1,2)
        return F.normalize(a,dim=1)
    if kind=="atoms":
        atoms=lib["atoms"]; k=min(k,len(atoms))
        ix=(unit(residual-lib["gap"])@atoms.T).abs().topk(k,1).indices
        return atoms[ix].transpose(1,2).contiguous()
    return lib[kind][:,:min(k,lib[kind].shape[1])][None].expand(C,-1,-1)

def equal_chord(p0,updated,direction):
    """Equal per-class spherical chord length, different tangent direction.
    Zero tangent directions fall back to zero and are flagged."""
    d=(updated-p0).norm(dim=1,keepdim=True).clamp(max=2.)
    a=direction-(direction*p0).sum(1,keepdim=True)*p0
    ok=a.norm(dim=1,keepdim=True)>1e-7
    co=1-.5*d.square(); si=(1-co.square()).clamp_min(0).sqrt()
    p=unit(co*p0+si*unit(a))
    return torch.where(ok,p,p0),ok

@torch.enable_grad()
def optimize_dictionary(initial,at,teacher,sv,folds,full,old,mb,beta,basis,loo,semantic,shared,args):
    C,D=initial.shape; n=len(old["raw"]); K=sv.shape[1]
    q,cv,rec,geom=full; oldp=old["p_C1"].detach()
    width=D if basis is None else basis.shape[-1]
    coeff=torch.zeros(C,width,device=q.device,requires_grad=True)
    common=torch.zeros(1,D,device=q.device,requires_grad=True)
    params=[coeff,common] if shared else [coeff]
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    proxy=hprev.replay_points(old,n).flatten(0,1).detach()
    pr=j.D4*hprev.reconstruction(proxy,geom,args).detach()
    oldmax=(proxy@oldp.T+pr[:,:n]).amax(1).detach()
    yt=torch.arange(n,n+C,device=q.device)
    # Fixed cap and objective across random, free, PCA/Fisher and PQ arms.
    cap=.25
    def residual():
        d=coeff if basis is None else torch.einsum("cdk,ck->cd",basis,coeff)
        if shared: d=d-d.mean(0,keepdim=True)+common
        return d*(cap/d.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
    def parts():
        delta=residual(); p=unit(initial+delta)
        ce=0.; cross=0.
        if loo:
            for fq,fv,fr,_ in folds:
                ip=weights(fusion(at,fv,beta),mb["W"])
                sc=fq@torch.cat((oldp,unit(ip+delta))).T+fr
                ce=ce+F.cross_entropy(30*sc,yt)/len(folds)
                own=sc.gather(1,yt[:,None]).flatten()
                cross=cross+F.relu(.05+sc[:,:n].amax(1)-own).mean()/len(folds)
        else:
            sc=q@torch.cat((oldp,p)).T+rec
            yf=yt.repeat_interleave(K); ce=F.cross_entropy(30*sc,yf)
            own=sc.gather(1,yf[:,None]).flatten()
            cross=F.relu(.05+sc[:,:n].amax(1)-own).mean()
        protect=F.relu((proxy@p.T+pr[:,n:]).amax(1)-oldmax+.02).mean()
        trust=(p-initial).square().sum(1).mean()
        # Preserve fused head's semantic alignment to existing descriptions;
        # this is embedding-space regularization, not text token training.
        sem=F.relu((initial*teacher).sum(1)-(p*teacher).sum(1)).mean()
        loss=ce+2*trust+2*protect+cross+(2*sem if semantic else 0.)
        return loss,ce,protect,cross,p
    first=None
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss,ce,protect,cross,p=parts()
        if first is None: first=float(ce.detach())
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite W dictionary optimization")
        loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step()
    with torch.no_grad():
        loss,ce,protect,cross,p=parts()
        return p.detach(),{"ce_before":first,"ce_after":float(ce),"proxy_loss":float(protect),
            "cross_loss":float(cross),"head_shift":float((p-initial).norm(dim=1).mean()),
            "trainable":sum(a.numel() for a in params),"loo":int(loo),"semantic":int(semantic),"shared":int(shared)}

class WBank(uprev.UBank):
    def __init__(self,fronts,front_metrics,library,orig_metric,anchor,args,nets,tr,tau):
        super().__init__(fronts,front_metrics,orig_metric,anchor,args)
        self.library=library; self.nets=nets; self.tr=tr; self.tau=tau
        self.wbanks={}; self.obank=None; self.bv=None; self.bt=None; self.shift=[]
    @torch.no_grad()
    def add(self,ss,raw,t,desc,mask,pcal,classes,start):
        oldorig=self.obank
        if not start: self.bv=raw; self.bt=t
        oc=vprev.make_chunk(ss,raw,t,pcal,self.orig,self.anchor)
        self.obank=hprev.append_bank(self.obank,oc)
        super().add(ss,raw,t,desc,mask,pcal,classes,start)
        self.last=[]; self.shift=[]
        for mode,net in self.fronts.items():
            tag="T2" if mode=="T2_distill" else "T4"
            mb=self.metrics[mode]; lib=self.library[mode]; oldctrl=None
            ch={k:v[start:] for k,v in self.controls[mode].items()}
            initial=ch["p_C1"]
            at=net.t(t); dd=net.t(desc)
            teacher=unit(unit((dd*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))@mb["W"])
            sv=net.v(ss)
            residual=unit(sv@mb["W"]).mean(1)-unit(at@mb["W"])
            if start:
                oldctrl={k:v[:start] for k,v in self.controls[mode].items()}
                folds,full=vprev.prepare_folds(ss,at,net,desc,mask,t,self.bv,self.bt,self.nets,self.tr,self.tau,self.orig,mb,self.anchor,oldorig,oldctrl,self.args,raw,pcal,ch)
            for family,(kind,k,loo,semantic,shared) in SPECS.items():
                name=family+"_"+tag; new=dict(ch)
                if start:
                    # For LOO arms rebuild the code/atom selection using
                    # fixed shared linear bases only (no support-dependent
                    # PQ or atom choices using held-out images).
                    basis=select_atoms(lib,kind,k,residual)
                    p,diag=optimize_dictionary(initial,at,teacher,sv,folds,full,self.wbanks[name],mb,self.anchor,basis,loo,semantic,shared,self.args)
                    new["p_C1"]=p; self.last.append({"method":name,**diag})
                self.wbanks[name]=hprev.append_bank(self.wbanks.get(name),new)
            # Equal norm intervention on EXACT U8 weight updates.
            updated=self.banks["U8_"+tag+"_joint"]["p_C1"][start:]
            delta=updated-initial; g=delta.mean(0,keepdim=True); r=delta-g
            for suffix,direction in (("shared_eq",g.expand_as(delta)),("specific_eq",r)):
                name="W6_"+suffix+"_"+tag; new=dict(ch)
                p,ok=equal_chord(initial,updated,direction) if start else (initial,torch.ones_like(initial[:,:1],dtype=torch.bool))
                new["p_C1"]=p
                self.wbanks[name]=hprev.append_bank(self.wbanks.get(name),new)
                if start:
                    self.shift.append({"method":name,"valid_classes":int(ok.sum()),
                        "target_chord":float((updated-initial).norm(dim=1).mean()),
                        "actual_chord":float((p-initial).norm(dim=1).mean()),
                        "mean_chord_error_valid":float(((p-initial).norm(dim=1)-(updated-initial).norm(dim=1)).abs()[ok.flatten()].mean()) if ok.any() else 0.})
    @torch.no_grad()
    def scores(self,z):
        out=super().scores(z)
        for mode,net in self.fronts.items():
            tag="T2" if mode=="T2_distill" else "T4"
            q=unit(torch.cat([net.v(a) for a in z.split(2048)])@self.metrics[mode]["W"])
            rec=j.D4*hprev.reconstruction(q,self.controls[mode],self.args)
            for name,b in self.wbanks.items():
                if name.endswith("_"+tag): out[name]=standardized(q@b["p_C1"].T+rec)
        return out
    def nbytes(self):
        return super().nbytes()+sum(v.numel()*v.element_size() for b in self.wbanks.values() for v in b.values())

@torch.no_grad()
def w_predictions(f,locked=None):
    s=f["s"]; B=f["base"]; h=f["heads"]; pc=f["controls"]; ref=pc["Q2_locked"]
    anchor=k3_logits(s,ref); m=margin(s)
    u8=torch.where(m<=1.,(anchor+h["U8_T2_joint"]).argmax(1),ref)
    v2=vprev.grouped(s,h["U8_T2_joint"],B,.75,.25,.25)
    result={n:pc[n] for n in ("O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    result.update({"Q2_control":ref,"U8_control":u8,"V2_control":v2,
                   "K3_anchor":f["k3"],"primary":s.argmax(1)})
    want=None if locked is None else set(locked.values())
    fixed={}
    def put(name,p,save=False):
        if want is None or name in want: result[name]=p
        if save: fixed[name]=p
    for name in ("control_T2_distill_adapt","control_T4_dual_adapt","U8_T2_joint","U8_T4_joint"):
        a=h[name]
        put(name+"_guard",torch.where(m<=1.,(anchor+a).argmax(1),ref),True)
        put(name+"_group",vprev.grouped(s,a,B,.75,.25,.25),True)
    for name,a in h.items():
        if not name.startswith(("W","control_random","control_free")): continue
        control=name.startswith("control")
        # fixed direct + identical V2 group rule for every arm.
        put(name+"_direct",a.argmax(1),True)
        put(name+"_group",vprev.grouped(s,a,B,.75,.25,.25),True)
        put(name+"_guard",torch.where(m<=1.,(anchor+a).argmax(1),ref),control)
        if name.startswith(("W2_fisher32","W5_risk32","W7_","W8_")):
            for ax in (0.,.5):
                put("W8_"+name+"_x%g"%ax,vprev.grouped(s,a,B,.75,.25,ax))
    if locked is None: return result
    out={n:result[n] for n in ("Q2_control","U8_control","V2_control","O3_control","P4_control","P2_control","P6_control","N1_core_control")}
    for name,key in locked.items(): out[name if name=="W_selected" else name+"_locked"]=result[key]
    out.update(fixed)
    return out

@torch.no_grad()
def pseudo_w(pools,queries,fronts,front_metrics,library,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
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
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None; hist=[]; cov=None; loo=None; modal=None; tb=WBank(fronts,front_metrics,library,mb["whitened"],anchors["whitened"],args,nets,tr,tau)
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
        print("W pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr






@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=w_predictions(f,locked)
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
            v=grouped[(name,ep)]; o=grouped[("Q2_control",ep)]; k=grouped[("K3_anchor",ep)]; uu=grouped[("V2_control",ep)]
            du.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in uu]))
            for dest,key in ((dub,"base_acc"),(dun,"novel_acc")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in uu if x["session"]]))
            ds.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in o]))
            dk.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in k]))
            for dest,key in ((db,"base_acc"),(dn,"novel_acc"),(dh,"H")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in o if x["session"]]))
        rr=[r for r in rows if r["method"]==name]
        result.append({"method":name,"gain_Q2":float(np.mean(ds)),"gain_K3":float(np.mean(dk)),
                       "gain_V2":float(np.mean(du)),"base_gain_V2":float(np.mean(dub)),"novel_gain_V2":float(np.mean(dun)),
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
                     "score":score,"legacy_gain_V2":x["gain_V2"],"revised_gain_V2":y["gain_V2"],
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
    chosen["W_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["W_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows








@torch.no_grad()
def fit_w(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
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
    library=fit_library(fronts,fm,bx,by,t,fit,anchor=anchors['whitened'],seed=seed,stage='fit',out=out)
    common=(pools,queries,fronts,fm,library,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    sums=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=pseudo_w(*common,sel,*tail,seed+2003,*extra,revised)
        sm=summarize(assess(rr)); sums.append(sm)
        write_csv(out/("W_selection_%s.csv"%name),sm); del rr
    locked,combined=choose(*sums)
    write_csv(out/"W_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=pseudo_w(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked)
        write_csv(out/("W_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("W_audit_detail_%s.csv"%name),detail); del au,detail
    (out/"W_selected.json").write_text(json.dumps({"locked":locked,"T_run":str(T_RUN),
        "fixed_Q_control":FIXED_Q,"steps":STEPS,"lr":LR,"base_tol_pp":BASE_TOL,
        "novel_tol_pp":NOVEL_TOL,"specs":SPECS,"ranks":RANKS,"dictionary":"PCA/Fisher/PQ/class atoms/episodic risk basis; separate fit-only and full-base libraries","fixed_U8":"U8_guard_U8_T2_joint_a1_m1","fixed_V2":"V2_U8_T2_joint_b0.75_n0.25_x0.25","shared_shift":"U8 weight delta in adapted whitened classifier space; equal per-class chord norm control",
        "selection":"min paired mean Avg gain minus half paired std; base/novel/overall constraints",
        "fit":"reuse T fit checkpoint for pseudo; full for official only",
        "history":"class summary proxies only; not real replay",
        "training":"current support embeddings only; original and T encoders frozen"},indent=2))
    print("W locked",locked,flush=True)
    del common,fronts,fm,library,pools,queries,bx,by,tail
    fronts=load_fronts("full",t,meta)
    fm=tprev.adapted_metrics(fronts,x,y,t,list(range(len(t))),args,seed)
    library=fit_library(fronts,fm,x,y,t,list(range(len(t))),anchor=anchors["whitened"],seed=seed,stage="full",out=out)
    return locked,fronts,fm,library



def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control","P4_control","Q2_control","U8_control","V2_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("W") or name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control","Q2_control")): continue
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
    p=predicted["P4_control"]==y; q=predicted["Q2_control"]==y; r=torch.stack([v==y for key,v in predicted.items() if key.startswith("W")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("P4",p),("Q2",q),("V2",predicted["V2_control"]==y),("V2_plus_W",(predicted["V2_control"]==y)|r),("Q2_plus_W",q|r),("K3_O3_N1_P4_Q2_W_union",k|o|n|p|q|r)):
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
            locked,fronts,front_metrics,library=fit_w(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            if not session: tbanks[rep]=WBank(fronts,front_metrics,library,state.mb,state.anchor,args,nets,tr,tau)
            tb=tbanks[rep]; tb.add(ss,raw,t[start:],td[start:],tm[start:],proto["C1"],classes,start)
            f["heads"]=tb.scores(z); f["controls"]=controls(f)
            predicted.update(w_predictions(f,locked))
            mem.append({"session":session,"repeat":rep,"classes":len(t),"W_bank_bytes":tb.nbytes()})
            for row in tb.last: opt_rows.append({"session":session,"repeat":rep,**row})
            for row in tb.shift: shift_rows.append({"session":session,"repeat":rep,**row})
            for cls in range(start,len(t)):
                rel_rows.append({"session":session,"repeat":rep,"class_id":cls,"vision_loo":float(f["modal"][cls,0]),"text_margin":float(f["modal"][cls,1]),"fused_loo":float(f["loo"][cls])})
            for name,pp in predicted.items():
                for ref_name,ref in (("V2",predicted["V2_control"]),("U8",predicted["U8_control"]),("Q2",predicted["Q2_control"]),("P4",predicted["P4_control"]),("O3",predicted["O3_control"]),("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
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
            print("W session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"W_joint_oracle.csv",joint_rows)
        write_csv(out/"W_direction_transitions.csv",direction_rows)
        write_csv(out/"W_modal_reliability.csv",rel_rows)
        write_csv(out/"W_memory.csv",mem)
        if opt_rows: write_csv(out/"W_incremental_optimization.csv",opt_rows)
        if shift_rows: write_csv(out/"W_shared_shift.csv",shift_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)
















def self_test():
    torch.manual_seed(111)
    from types import SimpleNamespace
    N,C,D=24,8,16
    t=unit(torch.randn(C,D)); v=unit(torch.randn(C,5,D)); desc=unit(torch.randn(C,3,D))
    mask=torch.ones(C,3,dtype=torch.bool)
    fronts={n:tprev.Front(D,n,8).eval() for n in MODES}
    for net in fronts.values():
        for p in net.parameters(): p.requires_grad_(False)
    mb={"W":torch.eye(D)}; fm={n:mb for n in MODES}
    # Nontrivial synthetic library. Real fit_library called by main run.
    lib={n:{"gap":torch.zeros(1,D),"pca":torch.eye(D),"fisher":torch.eye(D),
            "random":orth(torch.randn(D,D)),"risk":torch.eye(D),"atoms":unit(torch.randn(C,D)),
            "pq":torch.randn(8,4,D//8)} for n in MODES}
    tb=WBank(fronts,fm,lib,mb,.5,SimpleNamespace(query_chunk=64),{},.1,1.)
    orig=hprev.c1_targets
    try:
        hprev.c1_targets=lambda ss,raw,*args,**kwargs: raw
        for st,en in ((0,4),(4,8)):
            x=v[st:en]; mu=unit(x.mean(1))
            tb.add(x,mu,t[st:en],desc[st:en],mask[st:en],mu,list(x),st)
            if st==0: old={k:b["p_C1"].clone() for k,b in tb.wbanks.items()}
        assert all(torch.equal(p,tb.wbanks[k]["p_C1"][:4]) for k,p in old.items())
        heads=tb.scores(unit(torch.randn(N,D)))
    finally: hprev.c1_targets=orig
    assert all(a.shape==(N,C) and torch.isfinite(a).all() for a in heads.values())
    p0=unit(torch.randn(C,D)); p1=unit(p0+.1*torch.randn_like(p0))
    p,ok=equal_chord(p0,p1,torch.randn_like(p0))
    assert torch.allclose((p-p0).norm(dim=1)[ok.flatten()],(p1-p0).norm(dim=1)[ok.flatten()],atol=1e-5)
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":4,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C),"modal":torch.randn(C,2),"heads":heads}
    for name in ("core","dagger","km","raw","text","effect"): f[name]=standardized(torch.randn(N,C))
    f["controls"]=controls(f)
    p=w_predictions(f); assert all(a.shape==(N,) for a in p.values())
    records=[{"f":f,"y":torch.arange(N)%C,"episode":0,"session":1,"scenario":"test","base":4}]
    sm=summarize(assess(records)); sel,_=choose(sm,sm)
    assert len(assess(records,sel))>0
    assert torch.equal(w_predictions(f,sel)["V2_control"],p["V2_control"])
    print("W1-W8 synthetic checks passed")

def main():
    global SAVE_SCORES,T_RUN,STEPS,LR
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--t_run")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_w1_w8")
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


