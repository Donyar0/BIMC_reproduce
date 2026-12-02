"""P1-P8: expand O3 dual-evidence corrections conservatively.
Fixed prior controls O3_dual_a1, O7_density_a0.05_t0.1 and N1_core.
P1 relaxed hard thresholds; P2 strong single modality;
P3 separate base-to-novel and novel-to-novel competition;
P4 reliability-weighted evidence; P5 multiple rival checks;
P6 adaptive bounded residual; P7 O3-first complementary O7;
P8 joint evidence and group protection.
No new backbone, neural fitting, visual views or test adaptation.
Selection uses only base TRAIN pseudo episodes; O3 and K3 are fixed
exploratory anchors from prior rounds. Both legacy/revised protocols
and independent pseudo-novel audit; no official-label selection.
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

FAMILIES=tuple("P%d"%i for i in range(1,9))
SAVE_SCORES=False
BASE_TOL=.10
FIXED_O={"O3":"O3_dual_a1","O7":"O7_density_a0.05_t0.1","O2":"O2_m0.8_b0.3"}

@torch.no_grad()
def p_predictions(f,locked=None):
    s=f["s"]; N,C=s.shape; base=f["base"]
    k3=f["k3"]; p=s.argmax(1); m=margin(s)
    a=k3_logits(s,k3)
    n=f["nov"][None].bool()
    d=f["core"]-s
    controls=oprev.o_predictions(f,FIXED_O)
    o3=controls["O3_locked"]; o7=controls["O7_locked"]
    result={"K3_anchor":k3,"K4_anchor":f["k4"],"primary":p,
            "K_selected_control":f["k_selected"],"O3_control":o3,
            "O7_control":o7,"O2_control":controls["O2_locked"],
            "N1_core_control":controls["N1_core_control"]}
    want=None if locked is None else set(locked.values())
    dt=f["text"]-gather(f["text"],k3)
    dv=f["raw"]-gather(f["raw"],k3)
    # In this score scale, evidence differences are standardized per query;
    # their magnitude is not a calibrated probability.
    strict=(dt>0)&(dv>0)
    isbase=(k3<base)
    no_novel=base>=C
    B=min(base,C-1)
    bestbase=s[:,:B].max(1).values
    bestnov=s[:,B:].max(1).values
    groupgap=bestbase-bestnov
    def put(name,delta,cap=.4,allow=None,keep_o3=False):
        if want is not None and name not in want: return
        ok=m<=cap
        if allow is not None: ok=ok&allow
        if no_novel: ok=torch.zeros_like(ok)
        sc=a+delta*n
        pp=torch.where(ok,sc.argmax(1),k3)
        if keep_o3: pp=torch.where(o3!=k3,o3,pp)
        result[name]=pp
    # P1: relax one or both sign thresholds; preserve the strict O3
    # branch in a separate variant. Negative thresholds are deliberate.
    for th in (-.05,-.10,-.20,-.35):
        for kind,g in (("both",(dt>th)&(dv>th)),
                       ("text",(dt>th)&(dv>0)),("vision",(dt>0)&(dv>th))):
            for cap in (.4,.8):
                put("P1_%s_h%g_m%g"%(kind,th,cap),d*g,cap)
                put("P1_keep_%s_h%g_m%g"%(kind,th,cap),d*g,cap,keep_o3=True)
    # P2: strong support by one modality, provided the other does not
    # strongly contradict. Also compare no-veto arms explicitly.
    for hi in (.15,.35,.60):
        for lo in (-.10,-.30,-.60):
            for src,g in (("text",(dt>hi)&(dv>lo)),
                          ("vision",(dv>hi)&(dt>lo)),
                          ("either",((dt>hi)&(dv>lo))|((dv>hi)&(dt>lo)))):
                put("P2_%s_hi%g_lo%g"%(src,hi,lo),d*(strict|g),.4,keep_o3=True)
        put("P2_noveto_hi%g"%hi,d*(strict|(dt>hi)|(dv>hi)),.4,keep_o3=True)
    # P3: distinguish predicted base -> novel and novel -> novel.
    # The group decision is based on K3 prediction, never true labels.
    for th in (-.10,-.25,-.50):
        for cap in (.10,.25,.50):
            relaxed=((dt>.15)&(dv>th))|((dv>.15)&(dt>th))
            cross=isbase&(groupgap<=cap)
            within=~isbase
            # Each arm changes one competition type only beyond O3.
            put("P3_cross_h%g_g%g"%(th,cap),d*(strict|relaxed),.8,cross,True)
            put("P3_within_h%g_g%g"%(th,cap),d*(strict|((dt>th)&(dv>th))),cap,within,True)
            gate=torch.where(isbase[:,None],strict|relaxed,strict|((dt>th)&(dv>th)))
            put("P3_split_h%g_g%g"%(th,cap),d*gate,.8,within|cross,True)
    # P4: reliability-adaptive evidence weights. LOO and existing K
    # reliability are class-arrival proxies; neither is treated as truth.
    for kind,r in (("loo",f["loo"]),("rel",f["rel"])):
        r=cstandard(r).clamp(-3,3)
        for temperature in (.5,1.,2.):
            w=(r/temperature).sigmoid()[None]
            v=w*dv+(1-w)*dt
            for threshold in (.05,.15,.30):
                # Strong combined evidence plus bounded negative veto.
                g=(v>threshold)&(torch.minimum(dt,dv)>-.50)
                put("P4_%s_t%g_h%g"%(kind,temperature,threshold),d*(strict|g),.4,keep_o3=True)
    # P5: require evidence against several high-scoring competitors.
    # Rivals exclude the candidate itself; candidate can be any novel class.
    ids=s.topk(min(3,C),1).indices
    ct=f["text"].gather(1,ids)
    cv=f["raw"].gather(1,ids)
    cls=torch.arange(C,device=s.device)[None,:,None]
    valid=cls!=ids[:,None,:]
    dts=f["text"][:,:,None]-ct[:,None,:]
    dvs=f["raw"][:,:,None]-cv[:,None,:]
    for k in (2,3):
        good=((dts[:,:,:k]>-.10)&(dvs[:,:,:k]>-.10))|~valid[:,:,:k]
        allgood=good.all(2)
        for th in (-.10,0.,.10):
            g=allgood&((dt>th)&(dv>th))
            put("P5_k%d_h%g"%(k,th),d*g,.4,keep_o3=True)
            # Majority corroboration instead of unanimous rival agreement.
            g2=(good.sum(2)>=max(1,k-1))&((dt>th)&(dv>th))
            put("P5_major_k%d_h%g"%(k,th),d*g2,.4,keep_o3=True)
    # P6: soft strength controlled by evidence and original uncertainty,
    # bounded signed residual versus nonnegative bonus.
    avg=.5*(dt.tanh()+dv.tanh())
    for cap in (.4,.8):
        for scale in (.5,1.,1.5):
            for lim in (.15,.40,.80):
                g=((avg+.15)/.50).clamp(0,1)*torch.exp(-m/.8)[:,None]
                delta=scale*d*g
                put("P6_signed_a%g_m%g_l%g"%(scale,cap,lim),delta.clamp(-lim,lim),cap,keep_o3=True)
                put("P6_pos_a%g_m%g_l%g"%(scale,cap,lim),delta.clamp(0,lim),cap,keep_o3=True)
    # P7: O3 first, then consider O7 only where O3 abstained.
    # Allow O7's proposed label only if its observed pair evidence passes.
    o7t=gather(dt,o7).flatten(); o7v=gather(dv,o7).flatten()
    for th in (-.05,-.15,-.30):
        for hi in (.10,.30):
            valid=(o3==k3)&(o7>=base)&((o7t>hi)&(o7v>th)|(o7v>hi)&(o7t>th))
            for gc in (.15,.40):
                ok=valid&(~isbase|(groupgap<=gc))&(m<=.4)
                name="P7_h%g_lo%g_g%g"%(hi,th,gc)
                if want is None or name in want:
                    result[name]=torch.where(ok,o7,o3) if not no_novel else k3
    # P8: joint reliability, asymmetric group guard and bounded score
    # correction. No grid on official test; all configurations locked.
    rel=cstandard(f["loo"]).clamp(-3,3).sigmoid()[None]
    ev=rel*dv+(1-rel)*dt
    for th in (.05,.20):
        for crosscap in (.15,.35):
            for lim in (.20,.50):
                for cap in (.4,.8):
                    crossg=(ev>th)&(torch.minimum(dt,dv)>-.25)
                    withing=(ev>th/2)&(torch.minimum(dt,dv)>-.50)
                    g=torch.where(isbase[:,None],crossg,withing)
                    delta=(d*(strict|g)).clamp(-lim,lim)
                    allow=~isbase|(groupgap<=crosscap)
                    put("P8_h%g_g%g_l%g_m%g"%(th,crosscap,lim,cap),delta,cap,allow,True)
    if locked is None: return result
    out={k:result[k] for k in ("N1_core_control","O3_control","O7_control","O2_control")}
    for name,key in locked.items():
        out[name if name=="P_selected" else name+"_locked"]=result[key]
    return out

@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]; p=p_predictions(f,locked)
        p.update({"K3_anchor":f["k3"],"primary":f["s"].argmax(1)})
        ref=p["O3_control"]; names=list(p)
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
    # Compute paired episode-level differences against O3, not the
    # difference of standard deviations against a different reference.
    grouped={}
    for r in rows: grouped.setdefault((r["method"],r["episode"]),[]).append(r)
    names=sorted(set(r["method"] for r in rows)); eps=sorted(set(r["episode"] for r in rows))
    result=[]
    for name in names:
        ds=[]; db=[]; dn=[]; dh=[]; dk=[]
        for ep in eps:
            v=grouped[(name,ep)]; o=grouped[("O3_control",ep)]; k=grouped[("K3_anchor",ep)]
            ds.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in o]))
            dk.append(np.mean([x["acc"] for x in v])-np.mean([x["acc"] for x in k]))
            for dest,key in ((db,"base_acc"),(dn,"novel_acc"),(dh,"H")):
                dest.append(np.mean([x[key] for x in v if x["session"]])-np.mean([x[key] for x in o if x["session"]]))
        rr=[r for r in rows if r["method"]==name]
        result.append({"method":name,"gain_O3":float(np.mean(ds)),"gain_K3":float(np.mean(dk)),
                       "paired_std":float(np.std(ds)),"base_gain":float(np.mean(db)),
                       "novel_gain":float(np.mean(dn)),"H_gain":float(np.mean(dh)),
                       **{key:int(sum(r[key] for r in rr)) for key in ("switch_n","base_fixed","base_broken","novel_fixed","novel_broken","bn_fixed","bn_broken","nn_fixed","nn_broken")}})
    return result

def choose(old,new):
    a={r["method"]:r for r in old}; b={r["method"]:r for r in new}
    rows=[]
    for name,x in a.items():
        y=b[name]
        score=min(x["gain_O3"],y["gain_O3"])-.5*float(np.mean([x["paired_std"],y["paired_std"]]))
        rows.append({"method":name,"legacy_gain":x["gain_O3"],"revised_gain":y["gain_O3"],
                     "legacy_base_gain":x["base_gain"],"revised_base_gain":y["base_gain"],
                     "legacy_novel_gain":x["novel_gain"],"revised_novel_gain":y["novel_gain"],
                     "novel_gain":float(np.mean([x["novel_gain"],y["novel_gain"]])),
                     "H_gain":float(np.mean([x["H_gain"],y["H_gain"]])),
                     "score":score,
                     "eligible":min(x["base_gain"],y["base_gain"])>=-BASE_TOL and
                                min(x["gain_O3"],y["gain_O3"],x["gain_K3"],y["gain_K3"])>=-BASE_TOL})
    chosen={}
    ref=next(r for r in rows if r["method"]=="O3_control")
    for fam in FAMILIES:
        pool=[r for r in rows if r["method"].startswith(fam+"_")]
        chosen[fam+"_explore"]=max(pool,key=lambda r:(r["score"],r["novel_gain"]))["method"]
        ok=[r for r in pool if r["eligible"] and r["score"]>0]
        chosen[fam]=max(ok,key=lambda r:(r["score"],r["novel_gain"]))["method"] if ok else "O3_control"
    ok=[r for r in rows if r["eligible"] and r["method"].startswith(tuple(f+"_" for f in FAMILIES))]
    chosen["P_selected"]=max([ref]+ok,key=lambda r:(r["score"],r["novel_gain"]))["method"]
    chosen["P_novel_priority"]=max([ref]+ok,key=lambda r:(r["novel_gain"],r["H_gain"],r["score"]))["method"]
    return chosen,rows

@torch.no_grad()
def fit_p(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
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
        rr=nprev.pseudo(*common,sel,*tail,seed+2003,*extra,revised)
        detail=assess(rr); sm=summarize(detail); sums.append(sm)
        write_csv(out/("P_selection_%s.csv"%name),sm)
        del rr,detail
    locked,combined=choose(*sums)
    write_csv(out/"P_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=nprev.pseudo(*common,audit,*tail,seed+3007,*extra,revised)
        detail=assess(au,locked)
        write_csv(out/("P_audit_%s.csv"%name),summarize(detail))
        write_csv(out/("P_audit_detail_%s.csv"%name),detail)
        del au,detail
    (out/"P_selected.json").write_text(json.dumps({"locked":locked,"fixed_O_controls":FIXED_O,
        "base_tol_pp":BASE_TOL,"selection":"min of paired mean Avg gains vs O3 minus half mean paired episode std",
        "constraints":"base and overall loss <=0.1pp vs O3 in both protocols; overall also vs K3",
        "explore":"best family candidate on base selection even if strict constraints fail",
        "audit":"disjoint pseudo novel classes, shared history; no audit or official fit"},indent=2))
    print("P locked",locked,flush=True)
    return locked

def direction_diagnostics(predicted,y,base,start,session,rep):
    rows=[]
    for refname in ("K3_risk_ridge","O3_control"):
        ref=predicted[refname]
        for name,pp in predicted.items():
            if not(name.startswith("P") or name in ("O3_control","O7_control","O2_control","N1_core_control")): continue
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
    p=torch.stack([v==y for key,v in predicted.items() if key.startswith("P")],1).any(1)
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for group,m in groups.items():
        if not m.any(): continue
        for name,ok in (("K3",k),("O3",o),("O3_plus_N1",o|n),("O3_plus_P",o|p),("K3_O3_N1_P_union",k|o|n|p)):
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}; joint_rows=[]; direction_rows=[]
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
            locked=fit_p(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            predicted.update(p_predictions(f,locked))
            for name,pp in predicted.items():
                for ref_name,ref in (("O3",predicted["O3_control"]),("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
                    count,_=error_counts(pp,ref,targets,base,start)
                    cross.append({"experiment":name,"reference":ref_name,"session":session,"repeat":rep,**count})
            bias_rows.extend(score_diagnostics(f,targets,session,rep))
            joint_rows.extend(joint_diagnostics(predicted,targets,base,start,session,rep))
            direction_rows.extend(direction_diagnostics(predicted,targets,base,start,session,rep))
            if SAVE_SCORES or session==expected-1:
                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                    y=targets.cpu().numpy(),base=np.int64(base),start=np.int64(start),
                    **{n:f[n].cpu().numpy() for n in ("s","core","dagger","km","raw","text","effect","rel","loo","k3","k4","k_selected")})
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
            print("P session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"P_joint_oracle.csv",joint_rows)
        write_csv(out/"P_direction_transitions.csv",direction_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)









def self_test():
    torch.manual_seed(23)
    N,C=25,8
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":6,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C)}
    for n in ("core","dagger","km","raw","text","effect"): f[n]=standardized(torch.randn(N,C))
    p=p_predictions(f)
    assert all(v.shape==(N,) for v in p.values())
    ref=oprev.o_predictions(f,{"O3":"O3_dual_a1"})["O3_locked"]
    assert torch.equal(p["O3_control"],ref)
    locked={a:next(n for n in p if n.startswith(a+"_")) for a in FAMILIES}
    locked["P_selected"]="O3_control"
    pp=p_predictions(f,locked)
    assert torch.equal(pp["P_selected"],ref)
    single={k:(v[:1] if torch.is_tensor(v) and k not in ("nov","rel","loo") else v) for k,v in f.items()}
    for n,v in p_predictions(single,locked).items(): assert torch.equal(v,pp[n][:1]),n
    fb=dict(f,base=C,start=0,nov=torch.zeros(C))
    basep=p_predictions(fb)
    assert all(torch.equal(v,f["k3"]) for n,v in basep.items() if n.startswith("P"))
    # Check selection/diagnostic schema in a tiny synthetic pseudo episode.
    y=torch.randint(C,(N,))
    rr=[{"f":fb,"y":y,"episode":0,"session":0,"scenario":"test","base":C},
        {"f":f,"y":y,"episode":0,"session":1,"scenario":"test","base":4}]
    sm=summarize(assess(rr))
    selected,_=choose(sm,sm)
    assert "P_selected" in selected
    print("P1-P8 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_p1_p8")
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
