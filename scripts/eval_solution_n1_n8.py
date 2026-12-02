"""N1-N8: lightweight score correction, no new CLIP pass or neural fitting.
N1 BiMC core/optional dagger evidence; N2 group affine calibration;
N3 leave-one-support-out margin offset; N4 bidirectional group competition;
N5 K3 plus low-confidence score blend; N6 reliability and query confidence;
N7 revised pseudo-FSCIL selection protocol; N8 constrained selection.
All corrections are selected from base TRAIN pseudo episodes; official
labels are diagnostic only. Dagger arms explicitly include BiMC covariance
and description ensemble, separate core-only controls. No claims of strict
single-classifier method for K-based arms. Audit classes disjoint from
selection novel classes but history classes shared. No test adaptation.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_k0_k4 as kprev
from scripts import eval_solution_l_global as lprev
from scripts.eval_solution_k0_k4 import (
    j,unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    encode_dataset,total_cov,shrink_cov,covariance_scores,description_scores,
    masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
    fusion,weights,split_base,desc_pack,sample_support,eval_row,base_support,
    metric_bank,metrics,transfer,restore_base,transitions,standardized,
    ridge_scores,hprev,gprev,fprev,PRIMARY,choose_candidates,collect_scores,
    gate_features,apply_policy,error_counts,diagnostics,summarize_oracles,KState,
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

FAMILIES=("N1","N2","N3","N4","N5","N6")
SAVE_SCORES=False
BLENDS=(.1,.25,.5,.75,1.)
OFFSETS=(-.3,-.15,-.075,-.025,.025,.075,.15,.3)
CAPS=(.15,.4,.8,float("inf"))
BASE_TOL=.10 # percentage points, a pseudo-validation constraint only
# N8 is constrained on the core-only family pool, not dagger variants.

def cstandard(a):
    return (a-a.mean())/a.std(unbiased=False).clamp_min(1e-6)

def margin(s):
    v=s.topk(2,1).values
    return v[:,0]-v[:,1]

def capname(a):
    return "inf" if math.isinf(a) else "%g"%a

@torch.no_grad()
def loo_margin(ss,state,t,start):
    """Class-arrival statistic: held-out image excluded from its own
    visual mean. Use raw fused prototypes of other seen classes.
    Base also uses five support draws (not full base mean) for comparable
    shot count. Rival classes and metric fixed, not a true test-risk estimate."""
    W=state.mb["W"]; bank=state.bank["p_raw"]
    C,K,D=ss.shape
    q=unit(ss@W)
    m=unit((ss.sum(1,keepdim=True)-ss)/(K-1))
    p=weights(fusion(t[:,None,:].expand_as(m).reshape(-1,D),
                     m.reshape(-1,D),state.anchor),W).reshape(C,K,-1)
    own=(q*p).sum(-1)
    rival=q@bank.T
    ids=torch.arange(start,start+C,device=ss.device)
    rival=rival.masked_fill(F.one_hot(ids,len(bank)).bool()[:,None,:],-float("inf")).amax(-1)
    return (own-rival).mean(1)

@torch.no_grad()
def features(state,z,scores,extra,core,dagger,loo,base,start,predicted):
    q=unit(z@state.mb["W"]); b=state.bank
    raw=q@b["p_raw"].T; cal=q@b["p_C1"].T
    s=standardized(scores[PRIMARY]); C=s.shape[1]
    ids=torch.arange(C,device=s.device)
    return {"s":s,"core":standardized(core),"dagger":standardized(dagger),
            "km":torch.stack([standardized(a) for a in scores.values()]).mean(0),
            "raw":standardized(raw),"text":extra["text"],
            "effect":(cal-raw)/cal.std(1,keepdim=True,unbiased=False).clamp_min(1e-6),
            "rel":extra["reliability"],"loo":loo,
            "base":base,"start":start,"nov":(ids>=base).float(),
            "k3":predicted["K3_risk_ridge"],"k4":predicted["K4_balanced_risk"],
            "k_selected":predicted["K_selected"]}

def anchor(s,p):
    """Represent an existing decision as scores without changing its top-1.
    For a switched decision only, raise the chosen class just above original max.
    These are ranking logits, not calibrated probabilities."""
    a=s.clone()
    old=s.gather(1,p[:,None])
    a.scatter_(1,p[:,None],torch.maximum(old,s.max(1,keepdim=True).values+1e-4))
    return a

@torch.no_grad()
def n_predictions(f,locked=None):
    s=f["s"]; C=s.shape[1]; n=f["nov"][None]; k3=f["k3"]
    original=s.argmax(1); m=margin(s)
    out={"primary":original,"K3_anchor":k3,"K4_anchor":f["k4"],
         "K_selected_control":f["k_selected"],
         "bimc_core":f["core"].argmax(1),"bimc_dagger":f["dagger"].argmax(1)}
    wanted=None if locked is None else set(locked.values())
    def put(name,sc,cap=float("inf"),ref=original,condition=None):
        if wanted is not None and name not in wanted: return
        p=sc.argmax(1)
        use=m<=cap
        if condition is not None: use=use&condition
        out[name]=torch.where(use,p,ref)
    # N1: use independent BiMC score evidence, global or novel-only.
    # Dagger arms are explicitly labeled and never enter core-only N8.
    for name in ("core","dagger"):
        v=f[name]
        for a in BLENDS:
            for group,mask in (("all",1.),("novel",n)):
                for cap in (.4,float("inf")):
                    put("N1_%s_%s_a%g_m%s"%(name,group,a,capname(cap)),s+a*mask*(v-s),cap)
    # N2: novel-only slope and signed bias, including new-class boosting
    # and reduction symmetrically. Session zero is exactly unchanged.
    for a in (.9,1.,1.1):
        for b in OFFSETS:
            put("N2_t%g_b%g"%(a,b),s+n*((a-1)*s+b))
    # N3: LOO margin reliability, not a claim of unbiased class calibration.
    # Compare global centered offset vs within-novel centered offset.
    loo=cstandard(f["loo"]).clamp(-3,3)[None]
    rel=cstandard(f["rel"]).clamp(-3,3)[None]
    for b in OFFSETS:
        put("N3_loo%g"%b,s+b*loo)
        put("N3_novel_loo%g"%b,s+b*loo*n)
        put("N3_rel_control%g"%b,s+b*rel*n)
    # N4: use base-vs-novel group margin AND separate directional gates.
    # An alternative group must be supported by text/raw evidence.
    if f["base"]<C:
        B=f["base"]
        bestb=s[:,:B].argmax(1); bestn=s[:,B:].argmax(1)+B
        bg=s.gather(1,bestb[:,None]); ng=s.gather(1,bestn[:,None])
        gap=(ng-bg).abs().flatten()
        text=f["text"]; raw=f["raw"]
        dt=(text.gather(1,bestn[:,None])-text.gather(1,bestb[:,None])).flatten()
        dv=(raw.gather(1,bestn[:,None])-raw.gather(1,bestb[:,None])).flatten()
        support=.5*(dt.tanh()+dv.tanh())
        for b in (.05,.15,.3,.6):
            for tau in (.25,.75):
                corr=(b*torch.exp(-gap/tau)*support)[:,None]
                put("N4_bidirectional_b%g_t%g"%(b,tau),s+corr*n)
                put("N4_novel_only_b%g_t%g"%(b,tau),s+corr.clamp_min(0)*n)
    else:
        for b in (.05,.15,.3,.6):
            for tau in (.25,.75):
                put("N4_bidirectional_b%g_t%g"%(b,tau),s)
                put("N4_novel_only_b%g_t%g"%(b,tau),s)
    # N5: preserve K3's changed decisions in a conservative arm; in a
    # second arm permit small additional score change using K3 anchor.
    ka=anchor(s,k3)
    for a in (.25,.5,1.):
        for tau in (.15,.4,1.):
            gate=torch.exp(-m/tau)[:,None]
            delta=a*gate*(f["km"]-s)
            put("N5_preserve_a%g_t%g"%(a,tau),s+delta,ref=k3,condition=k3==original)
            put("N5_joint_a%g_t%g"%(a,tau),ka+delta,ref=k3)
    # N6: class reliability and confidence, pairwise corroboration.
    # All coefficients fixed by base selection; both signs allowed.
    for b in (-.25,-.1,.1,.25):
        for tau in (.15,.4):
            gate=torch.exp(-m/tau)[:,None]
            d=.5*(f["text"]+f["raw"])-s
            for maskname,mask in (("all",1.),("novel",n)):
                put("N6_%s_b%g_t%g"%(maskname,b,tau),s+gate*mask*(b*loo+.25*d.tanh()))
    if locked is None: return out
    return {(name if name=="N_selected" else name+"_locked"):out[key] for name,key in locked.items()}

def cpu_record(f):
    return {k:(v.cpu() if torch.is_tensor(v) else v) for k,v in f.items()}

@torch.no_grad()
def pseudo(pools,queries,fit,novel,t,desc,mask,full_desc,nets,anchors,mb,tr,tau,args,seed,candidates,kpolicy,cfg,model,revised):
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
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None; hist=[]; cov=None; loo=None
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
            rr.append({"f":cpu_record(f),"y":y.cpu(),"episode":ep,"session":session,"scenario":scenario,"base":len(old)})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("N pseudo",("revised" if revised else "legacy"),ep+1,"/",episodes,flush=True)
    return rr

@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        p=n_predictions(r["f"],locked)
        # Always include reference rows in the audit.
        if locked is not None:
            for n in ("primary","K3_anchor","K4_anchor","K_selected_control","bimc_core","bimc_dagger"):
                f=r["f"]
                p[n]={"primary":f["s"].argmax(1),"K3_anchor":f["k3"],"K4_anchor":f["k4"],
                      "K_selected_control":f["k_selected"],"bimc_core":f["core"].argmax(1),
                      "bimc_dagger":f["dagger"].argmax(1)}[n]
        y=r["y"]; names=list(p)
        ok=torch.stack(list(p.values()),1)==y[:,None]
        b=y<r["base"]; n=~b
        acc=100*ok.float().mean(0)
        ba=100*ok[b].float().mean(0)
        na=100*ok[n].float().mean(0) if n.any() else torch.full_like(ba,float("nan"))
        H=2*ba*na/(ba+na).clamp_min(1e-8)
        for key,v in zip(names,torch.stack((acc,ba,na,H),1).tolist()):
            rows.append({"method":key,"episode":r["episode"],"session":r["session"],"scenario":r["scenario"],
                         "acc":v[0],"base_acc":v[1],"novel_acc":v[2],"H":v[3]})
    return rows

def aggregate(rows):
    out=lprev.aggregate_l(rows)
    per={}
    for r in rows:
        if r["session"]: per.setdefault((r["method"],r["episode"]),[]).append(r)
    for a in out:
        v=[rr for (n,ep),rr in per.items() if n==a["method"]]
        for k in ("base_acc","novel_acc"):
            a[k]=float(np.mean([np.mean([r[k] for r in rr]) for rr in v]))
    return out

def select(sr):
    by={r["method"]:r for r in sr}
    ref=by["primary"]
    chosen={}
    for fam in FAMILIES:
        # N1 dagger and core are both explicitly compared; core-only
        # selection below excludes any dagger-dependent arm.
        win=max((r for r in sr if r["method"].startswith(fam+"_")),key=lambda r:(r["selection_score"],r["H_avg"]))
        a=by["K3_anchor"] if fam=="N5" else ref
        chosen[fam]=win["method"] if win["selection_score"]>a["selection_score"] else a["method"]
    for family in ("core","dagger"):
        ww=max((r for r in sr if r["method"].startswith("N1_"+family+"_")),key=lambda r:r["selection_score"])
        chosen["N1_"+family]=ww["method"] if ww["selection_score"]>ref["selection_score"] else "primary"
    core=[r for r in sr if r["method"].startswith(tuple(f+"_" for f in FAMILIES)) and "dagger" not in r["method"]]
    core.extend([ref,by["K3_anchor"]])
    best=max(core,key=lambda r:(r["selection_score"],r["H_avg"]))
    chosen["N7"]=best["method"]
    # Base accuracy protection relative to K3, target novel acc subject
    # to overall accuracy not worse by more than 0.10 pp in pseudo validation.
    k=by["K3_anchor"]
    eligible=[r for r in core if r["base_acc"]>=k["base_acc"]-BASE_TOL and
              r["A_avg"]>=k["A_avg"]-BASE_TOL]
    best=max(eligible,key=lambda r:(r["novel_acc"],r["H_avg"],r["A_avg"]))
    chosen["N8"]=best["method"]
    return chosen

@torch.no_grad()
def fit_n(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    labels=all_labels.to(t.device)
    fd={i:all_desc[labels==i].to(t.device).float() for i in range(len(t))}
    common=(pools,queries,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    old=aggregate(assess(pseudo(*common,sel,*tail,seed+2003,*extra,False)))
    new=aggregate(assess(pseudo(*common,sel,*tail,seed+2003,*extra,True)))
    locked=select(new)
    locked["N7_legacy"]=select(old)["N7"]
    # N7 is the selected core-only score rule under revised validation.
    # N8 is a selection constraint, not an additional correction module.
    locked["N_selected"]=locked["N7"]
    write_csv(out/"N_selection_legacy.csv",old)
    write_csv(out/"N_selection_revised.csv",new)
    for revised in (False,True):
        au=aggregate(assess(pseudo(*common,audit,*tail,seed+3007,*extra,revised),locked))
        write_csv(out/("N_audit_%s.csv"%("revised" if revised else "legacy")),au)
    (out/"N_selected.json").write_text(json.dumps({"locked":locked,
        "base_tol_pp":BASE_TOL,"N7":"core-only best revised validation",
        "N8":"maximize novel accuracy subject to base and overall tolerances versus K3",
        "dagger":"explicit ensemble control, excluded from N7/N8",
        "revised":"history:novel class ratio 2/1.5/1, 6-8 target sessions; actual class counts smaller",
        "audit":"disjoint novel classes, same historical fit classes"},indent=2))
    print("N locked",locked,flush=True)
    return locked

def score_diagnostics(f,y,session,rep):
    rows=[]
    for name in ("s","core","dagger","km","raw","text"):
        a=f[name]
        for group,m in (("base",y<f["base"]),("novel",y>=f["base"]),("current",y>=f["start"])):
            if group=="current" and not f["start"]: continue
            if not m.any(): continue
            q=a[m]; yy=y[m]
            own=q.gather(1,yy[:,None]).flatten()
            rival=q.masked_fill(F.one_hot(yy,q.shape[1]).bool(),-float("inf")).max(1).values
            rows.append({"session":session,"repeat":rep,"source":name,"true_group":group,
                         "n":len(q),"own_mean":float(own.mean()),"rival_mean":float(rival.mean()),
                         "margin_mean":float((own-rival).mean()),"top1":100*float((q.argmax(1)==yy).float().mean())})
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}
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
            locked=fit_n(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            predicted.update(n_predictions(f,locked))
            for name,pp in predicted.items():
                for ref_name,ref in (("K3",predicted["K3_risk_ridge"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
                    count,_=error_counts(pp,ref,targets,base,start)
                    cross.append({"experiment":name,"reference":ref_name,"session":session,"repeat":rep,**count})
            bias_rows.extend(score_diagnostics(f,targets,session,rep))
            if SAVE_SCORES or session==expected-1:
                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                    y=targets.cpu().numpy(),base=np.int64(base),start=np.int64(start),
                    **{n:f[n].cpu().numpy() for n in ("s","core","dagger","km","raw","text","effect","rel","loo","k3","k4")})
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
            print("N session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)





def self_test():
    torch.manual_seed(9)
    N,C=17,6
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":3,"start":4,"nov":(torch.arange(C)>=3).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C)}
    for n in ("core","dagger","km","raw","text","effect"): f[n]=standardized(torch.randn(N,C))
    p=n_predictions(f)
    assert all(v.shape==(N,) for v in p.values())
    locked={a:next(n for n in p if n.startswith(a+"_")) for a in FAMILIES}
    locked["N7"]=locked["N1"]; locked["N8"]="K3_anchor"
    pp=n_predictions(f,locked)
    assert torch.equal(pp["N8_locked"],f["k3"])
    single={k:(v[:1] if torch.is_tensor(v) and k not in ("nov","rel","loo") else v) for k,v in f.items()}
    for n,v in n_predictions(single,locked).items(): assert torch.equal(v,pp[n][:1])
    fb=dict(f,base=C,start=0,nov=torch.zeros(C))
    basep=n_predictions(fb)
    assert all(torch.equal(v,s.argmax(1)) for n,v in basep.items() if n.startswith(("N2_","N4_")))
    print("N1-N8 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base",required=False)
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_n1_n8")
    p.add_argument("--save_scores",action="store_true",help="Save all session logits; default final session only")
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
