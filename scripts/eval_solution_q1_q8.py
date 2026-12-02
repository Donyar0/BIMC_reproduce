"""Q1-Q8: targeted reliability refinement after P4.
Fixed controls from prior exploratory P run: P4_loo_t1_h0.3,
P2_noveto_hi0.6, P6_signed_a1_m0.4_l0.15.
New modality-specific support-only margins stored at class arrival.
No new backbone, no gradient training, no official test adaptation.
All parameters locked using base TRAIN pseudo-FSCIL; audit and official
labels evaluation only. Both legacy and revised protocols, paired vs P4.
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

FAMILIES=tuple("Q%d"%i for i in range(1,9))
SAVE_SCORES=False
BASE_TOL=.10
FIXED_P={"P4":"P4_loo_t1_h0.3","P2":"P2_noveto_hi0.6","P6":"P6_signed_a1_m0.4_l0.15"}

@torch.no_grad()
def modal_reliability(ss,state,t,start):
    """Separate text and visual class-arrival discriminative margins.
    Five support images per class even for base. Visual own prototype
    excludes the held-out image, rivals are raw observed means. Text
    prototypes fixed, no held-out image enters their construction.
    Use row-standardized margins to compare the two score spaces.
    Historical classes keep their original scalar proxies (no replay).
    These are not unbiased estimates of official risk."""
    C,K,D=ss.shape
    if K<2: raise ValueError("LOO requires at least two supports")
    W=state.mb["W"]
    q=unit(ss.reshape(-1,D)@W).reshape(C,K,-1)
    loo=unit(((ss.sum(1,keepdim=True)-ss)/(K-1)).reshape(-1,D)@W).reshape(C,K,-1)
    vs=q@state.bank["raw"].T
    ts=unit(ss.reshape(-1,D)).reshape(C,K,D)@unit(t).T
    ids=torch.arange(start,start+C,device=ss.device)[:,None,None].expand(C,K,1)
    vs.scatter_(2,ids,(q*loo).sum(-1,keepdim=True))
    mask=F.one_hot(ids.squeeze(-1),len(t)).bool()
    def stat(a):
        a=(a-a.mean(-1,keepdim=True))/a.std(-1,keepdim=True,unbiased=False).clamp_min(1e-6)
        own=a.gather(2,ids).squeeze(-1)
        rival=a.masked_fill(mask,-float("inf")).amax(-1)
        return (own-rival).mean(1)
    return torch.stack((stat(vs),stat(ts)),1)

@torch.no_grad()
def q_predictions(f,locked=None):
    s=f["s"]; N,C=s.shape; B=f["base"]; k=f["k3"]; m=margin(s)
    pc=pprev.p_predictions(f,FIXED_P)
    p4=pc["P4_locked"]; p2=pc["P2_locked"]; p6=pc["P6_locked"]
    result={name:pc[name] for name in ("O3_control","O7_control","O2_control","N1_core_control")}
    result.update({"K3_anchor":k,"primary":s.argmax(1),"P4_control":p4,"P2_control":p2,"P6_control":p6})
    want=None if locked is None else set(locked.values())
    a=k3_logits(s,k); n=f["nov"][None].bool(); d=f["core"]-s
    dt=f["text"]-gather(f["text"],k); dv=f["raw"]-gather(f["raw"],k)
    strict=(dt>0)&(dv>0)
    r=cstandard(f["loo"]).clamp(-3,3)
    rc=r[None]; rk=r[k][:,None]
    # P4 reference weights. Pair-aware rules use both candidate and
    # competitor reliability, not the label of the query.
    wp=rc.sigmoid()
    ep=wp*dv+(1-wp)*dt
    g4=strict|((ep>.3)&(torch.minimum(dt,dv)>-.5))
    vm,tm=f["modal"].unbind(1)
    zv=cstandard(vm).clamp(-3,3); zt=cstandard(tm).clamp(-3,3)
    # Raw standardized margins have a common per-query scale. Subtract
    # separately standardized class reliability to control class ranking.
    pref=(vm-tm).clamp(-3,3)
    isbase=k<B
    b=min(B,C-1)
    gap=s[:,:b].max(1).values-s[:,b:].max(1).values
    def put(name,delta,cap=.4,allow=None,preserve=True,positive=False):
        if want is not None and name not in want: return
        ok=m<=cap
        if allow is not None: ok=ok&allow
        if B>=C: ok=torch.zeros_like(ok)
        if positive: delta=delta.clamp_min(0)
        pred=torch.where(ok,(a+n*delta).argmax(1),k)
        if preserve: pred=torch.where(p4!=k,p4,pred)
        result[name]=pred
    # Q1: pair reliability. Use average, minimum or relative reliability,
    # compare full replacement against P4-first extension.
    for kind,rr in (("mean",(rc+rk)/2),("min",torch.minimum(rc,rk)),("relative",rc-rk)):
        for temp in (.5,1.,2.):
            w=(rr/temp).sigmoid()
            e=w*dv+(1-w)*dt
            for th in (.15,.3,.45):
                g=strict|((e>th)&(torch.minimum(dt,dv)>-.5))
                put("Q1_%s_t%g_h%g"%(kind,temp,th),d*g)
                put("Q1_replace_%s_t%g_h%g"%(kind,temp,th),d*g,preserve=False)
    # Q2: independent text/vision reliability. Candidate and rival
    # modality preference, or class-standardized relative reliability.
    for kind,rr in (("absolute",pref[None]),("centered",(zv-zt)[None]),
                    ("pair",(pref[None]+pref[k][:,None])/2)):
        for temp in (.5,1.,2.):
            w=(rr/temp).sigmoid()
            e=w*dv+(1-w)*dt
            for th in (.15,.3):
                g=strict|((e>th)&(torch.minimum(dt,dv)>-.5))
                put("Q2_%s_t%g_h%g"%(kind,temp,th),d*g)
                put("Q2_replace_%s_t%g_h%g"%(kind,temp,th),d*g,preserve=False)
    # Q3: threshold rises with more reliable incumbent; relax if
    # challenger is relatively more reliable. Bound to avoid runaway.
    for scale in (.05,.1,.2):
        for center in (.15,.3):
            th=(center+scale*(rk-rc)).clamp(.05,.7)
            for veto in (-.25,-.5):
                g=strict|((ep>th)&(torch.minimum(dt,dv)>veto))
                put("Q3_a%g_h%g_v%g"%(scale,center,veto),d*g)
    # Q4: specifically expand base->novel repairs beyond P4. Allow
    # stronger original score gaps only with positive corroboration.
    for cap in (.4,.8,1.2):
        for gc in (.15,.4,.8):
            for th in (.15,.3):
                g=(ep>th)&(torch.minimum(dt,dv)>-.3)
                put("Q4_m%g_g%g_h%g"%(cap,gc,th),d*g,cap,isbase&(gap<=gc),positive=True)
    # Q5: reliability/uncertainty-adjusted magnitude, not just threshold.
    for kind,fac in (("reliability",.5+rc.sigmoid()),("relative",.5+(rc-rk).sigmoid()),
                     ("evidence",.5+ep.clamp(0,1))):
        for scale in (.5,1.,1.5):
            for lim in (.15,.4,.8):
                delta=(scale*fac*d*g4).clamp(-lim,lim)
                put("Q5_%s_a%g_l%g"%(kind,scale,lim),delta)
                put("Q5_replace_%s_a%g_l%g"%(kind,scale,lim),delta,preserve=False)
    # Q6/Q7: use already locked P6/P2 as a second opinion only where
    # P4 abstains. Candidate must be novel; pair evidence gates acceptance.
    for fam,challenger in (("Q6",p6),("Q7",p2)):
        ev=gather(ep,challenger).flatten()
        te=gather(dt,challenger).flatten(); vi=gather(dv,challenger).flatten()
        for th in (.05,.15,.3):
            for veto in (-.1,-.3,-.5):
                for gc in (.2,.5):
                    name="%s_h%g_v%g_g%g"%(fam,th,veto,gc)
                    if want is not None and name not in want: continue
                    ok=(p4==k)&(challenger>=B)&(ev>th)&(torch.minimum(te,vi)>veto)&(~isbase|(gap<=gc))
                    result[name]=torch.where(ok,challenger,p4)
    # Q8: combine separate modality reliability and pair-adaptive
    # threshold; more conservative guard for base->novel proposals.
    w=((pref[None]+pref[k][:,None])/2).sigmoid()
    e=w*dv+(1-w)*dt
    for scale in (.05,.15):
        for th in (.15,.3):
            threshold=(th+scale*(rk-rc)).clamp(.05,.6)
            for gc in (.25,.6):
                for lim in (.25,.6):
                    g=strict|((e>threshold)&(torch.minimum(dt,dv)>-.4))
                    delta=(d*g*(.5+e.clamp(0,1))).clamp(-lim,lim)
                    put("Q8_a%g_h%g_g%g_l%g"%(scale,th,gc,lim),delta,.8,~isbase|(gap<=gc),positive=True)
    if locked is None: return result
    out={name:result[name] for name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control")}
    for name,key in locked.items():
        out[name if name=="Q_selected" else name+"_locked"]=result[key]
    return out

@torch.no_grad()
def pseudo_q(pools,queries,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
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
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None; hist=[]; cov=None; loo=None; modal=None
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
            rr.append({"f":nprev.cpu_record(f),"y":y.cpu(),"episode":ep,"session":session,"scenario":scenario,"base":len(old)})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("Q pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr


@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=q_predictions(f,locked)
        p.update({"K3_anchor":f["k3"],"primary":f["s"].argmax(1)})
        ref=p["P4_control"]; names=list(p)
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
    # Compute paired episode-level differences against P4, not the
    # difference of standard deviations against a different reference.
    grouped={}
    for r in rows: grouped.setdefault((r["method"],r["episode"]),[]).append(r)
    names=sorted(set(r["method"] for r in rows)); eps=sorted(set(r["episode"] for r in rows))
    result=[]
    for name in names:
        ds=[]; db=[]; dn=[]; dh=[]; dk=[]
        for ep in eps:
            v=grouped[(name,ep)]; o=grouped[("P4_control",ep)]; k=grouped[("K3_anchor",ep)]
            ds.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in o]))
            dk.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in k]))
            for dest,key in ((db,"base_acc"),(dn,"novel_acc"),(dh,"H")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in o if x["session"]]))
        rr=[r for r in rows if r["method"]==name]
        result.append({"method":name,"gain_P4":float(np.mean(ds)),"gain_K3":float(np.mean(dk)),
                       "paired_std":float(np.std(ds)),"base_gain":float(np.mean(db)),
                       "novel_gain":float(np.mean(dn)),"H_gain":float(np.mean(dh)),
                       **{key:int(sum(r[key] for r in rr)) for key in ("switch_n","base_fixed","base_broken","novel_fixed","novel_broken","bn_fixed","bn_broken","nn_fixed","nn_broken")}})
    return result

def choose(old,new):
    a={r["method"]:r for r in old}; b={r["method"]:r for r in new}
    rows=[]
    for name,x in a.items():
        y=b[name]
        score=min(x["gain_P4"],y["gain_P4"])-.5*float(np.mean([x["paired_std"],y["paired_std"]]))
        rows.append({"method":name,"legacy_gain":x["gain_P4"],"revised_gain":y["gain_P4"],
                     "legacy_base_gain":x["base_gain"],"revised_base_gain":y["base_gain"],
                     "legacy_novel_gain":x["novel_gain"],"revised_novel_gain":y["novel_gain"],
                     "novel_gain":float(np.mean([x["novel_gain"],y["novel_gain"]])),
                     "H_gain":float(np.mean([x["H_gain"],y["H_gain"]])),
                     "score":score,
                     "eligible":min(x["base_gain"],y["base_gain"])>=-BASE_TOL and
                                min(x["gain_P4"],y["gain_P4"],x["gain_K3"],y["gain_K3"])>=-BASE_TOL})
    chosen={}
    ref=next(r for r in rows if r["method"]=="P4_control")
    for fam in FAMILIES:
        pool=[r for r in rows if r["method"].startswith(fam+"_")]
        chosen[fam+"_explore"]=max(pool,key=lambda r:(r["score"],r["novel_gain"]))["method"]
        ok=[r for r in pool if r["eligible"] and r["score"]>0]
        chosen[fam]=max(ok,key=lambda r:(r["score"],r["novel_gain"]))["method"] if ok else "P4_control"
    ok=[r for r in rows if r["eligible"] and r["method"].startswith(tuple(f+"_" for f in FAMILIES))]
    chosen["Q_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["Q_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows


@torch.no_grad()
def fit_q(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    labels=all_labels.to(t.device)
    fd={i:all_desc[labels==i].to(t.device).float() for i in range(len(t))}
    common=(pools,queries,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    sums=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=pseudo_q(*common,sel,*tail,seed+2003,*extra,revised)
        detail=assess(rr); sm=summarize(detail); sums.append(sm)
        write_csv(out/("Q_selection_%s.csv"%name),sm)
        del rr,detail
    locked,combined=choose(*sums)
    write_csv(out/"Q_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=pseudo_q(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked)
        write_csv(out/("Q_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("Q_audit_detail_%s.csv"%name),detail)
        del au,detail
    (out/"Q_selected.json").write_text(json.dumps({"locked":locked,"fixed_P_controls":FIXED_P,
        "base_tol_pp":BASE_TOL,"selection":"min of paired mean Avg gains vs P4 minus half mean paired episode std",
        "constraints":"base and overall loss <=0.1pp vs P4 in both protocols; overall also vs K3",
        "explore":"best family candidate on base selection even if strict constraints fail",
        "audit":"disjoint pseudo novel classes, shared history; no audit or official fit"},indent=2))
    print("Q locked",locked,flush=True)
    return locked


def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control","P4_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("Q") or name in ("O3_control","O7_control","O2_control","N1_core_control","P4_control","P2_control","P6_control")): continue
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
    p=predicted["P4_control"]==y; q=torch.stack([v==y for key,v in predicted.items() if key.startswith("Q")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("P4",p),("P4_plus_Q",p|q),("K3_O3_N1_P4_Q_union",k|o|n|p|q)):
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}; joint_rows=[]; direction_rows=[]; modal_banks={}; rel_rows=[]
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
            locked=fit_q(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            predicted.update(q_predictions(f,locked))
            for cls in range(start,len(t)):
                rel_rows.append({"session":session,"repeat":rep,"class_id":cls,"vision_loo":float(f["modal"][cls,0]),"text_margin":float(f["modal"][cls,1]),"fused_loo":float(f["loo"][cls])})
            for name,pp in predicted.items():
                for ref_name,ref in (("P4",predicted["P4_control"]),("O3",predicted["O3_control"]),("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
                    count,_=error_counts(pp,ref,targets,base,start)
                    cross.append({"experiment":name,"reference":ref_name,"session":session,"repeat":rep,**count})
            bias_rows.extend(score_diagnostics(f,targets,session,rep))
            joint_rows.extend(joint_diagnostics(predicted,targets,base,start,session,rep))
            direction_rows.extend(direction_diagnostics(predicted,targets,base,start,session,rep))
            if SAVE_SCORES or session==expected-1:
                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                    y=targets.cpu().numpy(),base=np.int64(base),start=np.int64(start),
                    **{n:f[n].cpu().numpy() for n in ("s","core","dagger","km","raw","text","effect","rel","loo","modal","k3","k4","k_selected")})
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
            del ss,classes,proto
            print("Q session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"Q_joint_oracle.csv",joint_rows)
        write_csv(out/"Q_direction_transitions.csv",direction_rows)
        write_csv(out/"Q_modal_reliability.csv",rel_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)










def self_test():
    torch.manual_seed(31)
    N,C,D=25,8,16
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":6,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C),"modal":torch.randn(C,2)}
    for name in ("core","dagger","km","raw","text","effect"): f[name]=standardized(torch.randn(N,C))
    p=q_predictions(f)
    assert all(v.shape==(N,) for v in p.values())
    ref=pprev.p_predictions(f,FIXED_P)["P4_locked"]
    assert torch.equal(p["P4_control"],ref)
    locked={a:next(n for n in p if n.startswith(a+"_")) for a in FAMILIES}
    locked["Q_selected"]="P4_control"
    pp=q_predictions(f,locked)
    assert torch.equal(pp["Q_selected"],ref)
    single={k:(v[:1] if torch.is_tensor(v) and k not in ("nov","rel","loo","modal") else v) for k,v in f.items()}
    for name,v in q_predictions(single,locked).items(): assert torch.equal(v,pp[name][:1]),name
    fb=dict(f,base=C,start=0,nov=torch.zeros(C))
    assert all(torch.equal(v,f["k3"]) for name,v in q_predictions(fb).items() if name.startswith("Q"))
    from types import SimpleNamespace
    st=SimpleNamespace(mb={"W":torch.eye(D)},bank={"raw":unit(torch.randn(C,D))})
    mr=modal_reliability(unit(torch.randn(2,5,D)),st,unit(torch.randn(C,D)),6)
    assert mr.shape==(2,2) and torch.isfinite(mr).all()
    y=torch.randint(C,(N,))
    rr=[{"f":fb,"y":y,"episode":0,"session":0,"scenario":"test","base":C},
        {"f":f,"y":y,"episode":0,"session":1,"scenario":"test","base":4}]
    sm=summarize(assess(rr))
    selected,_=choose(sm,sm)
    assert "Q_selected" in selected
    print("Q1-Q8 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_q1_q8")
    p.add_argument("--save_scores",action="store_true",help="Save all scores; final session only by default")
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
