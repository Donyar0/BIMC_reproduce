"""O1-O8: conservative K3 / BiMC-core score corrections.
No additional backbone forward, no new neural training, no test fitting.
N1_core fixed matched control (0.75 blend, 0.4 primary margin cap).
All O arms use core-only evidence (no BiMC dagger covariance/description
ensemble scores). K3 itself is a multi-classifier decision rule.
Candidate parameters selected on base TRAIN pseudo episodes, using both
legacy and revised scenarios, with independent novel-class audit.
Official test evaluates only locked arms, plus fixed controls. Scores
are standardized per query; no cross-query statistics are used.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_n1_n8 as nprev
from scripts import eval_solution_l_global as lprev
from scripts.eval_solution_n1_n8 import (
    j,unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    encode_dataset,total_cov,shrink_cov,covariance_scores,description_scores,
    masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
    fusion,weights,split_base,desc_pack,sample_support,eval_row,base_support,
    metric_bank,metrics,transfer,restore_base,transitions,standardized,
    ridge_scores,hprev,gprev,fprev,PRIMARY,choose_candidates,collect_scores,
    gate_features,apply_policy,error_counts,diagnostics,summarize_oracles,KState,
    loo_margin,features,score_diagnostics,margin,capname,cstandard,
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

FAMILIES=tuple("O%d"%i for i in range(1,9))
SAVE_SCORES=False
STRENGTH=(.25,.5,.75,1.)
CAPS=(.10,.20,.40,.80)
BASE_TOL=.10
# Fixed N1 parameters from prior base-validation-selected run, not retuned.
N1_BLEND=.75
N1_CAP=.4

def gather(s,p):
    return s.gather(1,p[:,None])

def k3_logits(s,p):
    """Keep original scores except when K3 selects a different class.
    Lift that class slightly above the primary top-1. These are ranking
    logits; the lifted margin is not a confidence estimate."""
    a=s.clone()
    switched=p!=s.argmax(1)
    v=torch.where(switched[:,None],s.max(1,keepdim=True).values+1e-4,gather(s,p))
    a.scatter_(1,p[:,None],v)
    return a

@torch.no_grad()
def o_predictions(f,locked=None,return_scores=False):
    s=f["s"]; C=s.shape[1]; B=f["base"]; k3=f["k3"]
    p=s.argmax(1); m=margin(s)
    a=k3_logits(s,k3)
    n=f["nov"][None]; d=f["core"]-s
    n1score=s+N1_BLEND*n*d*(m<=N1_CAP)[:,None]
    n1=n1score.argmax(1)
    result={"K3_anchor":k3,"K4_anchor":f["k4"],"primary":p,
            "K_selected_control":f["k_selected"],"N1_core_control":n1}
    scmap={"K3_anchor":a,"primary":s,"N1_core_control":n1score}
    wanted=None if locked is None else set(locked.values())
    if B>=C:
        # No novel group at session 0. All O methods abstain; for the
        # grid, generate names using a dummy group but force K3 outputs.
        B=C-1
        no_novel=True
    else:
        no_novel=False
    bestb=s[:,:B].argmax(1)
    bestn=s[:,B:].argmax(1)+B
    ncore=f["core"][:,B:].argmax(1)+B
    ggap=(gather(s,bestb)-gather(s,bestn)).flatten()
    kbase=k3<B
    changed=k3!=p
    # Use ORIGINAL primary scores for confidence, not artificial lifted
    # K3 margins. A high base-vs-novel margin is a protection signal.
    agreement=(f["core"].argmax(1)==k3)&(f["text"].argmax(1)==k3)
    dt=f["text"]-gather(f["text"],k3)
    dv=f["raw"]-gather(f["raw"],k3)
    corroboration=.5*(dt.tanh()+dv.tanh())
    dual=(dt>0)&(dv>0)
    ec=f["effect"]-gather(f["effect"],k3)
    # Candidate-specific evidence that the original calibration reduced
    # this class's relative score in spite of text/raw support.
    rollback=(-ec).clamp_min(0)*corroboration.clamp_min(0)
    def put(name,sc,allow=None):
        if wanted is not None and name not in wanted: return
        if allow is None: allow=torch.ones_like(k3,dtype=torch.bool)
        if no_novel: allow=torch.zeros_like(allow)
        final=torch.where(allow[:,None],sc,a)
        result[name]=final.argmax(1)
        if return_scores: scmap[name]=final
    # O1: conservative continuous transfer from core, K3 as anchor.
    for w in STRENGTH:
        for cap in CAPS:
            put("O1_a%g_m%g"%(w,cap),a+w*n*d,m<=cap)
            # Preserve any existing K3 switch; only repair its unchanged queries.
            put("O1_keep_a%g_m%g"%(w,cap),a+w*n*d,(m<=cap)&~changed)
    # O2: explicitly protect confident base decisions. Retain novel
    # corrections when K3 already predicts novel.
    for cap in CAPS:
        for bcap in (.05,.15,.30,.50):
            allow=(m<=cap)&(~kbase|((ggap<=bcap)&~agreement))
            put("O2_m%g_b%g"%(cap,bcap),a+N1_BLEND*n*d,allow)
            put("O2_keep_m%g_b%g"%(cap,bcap),a+N1_BLEND*n*d,allow&~changed)
    # O3: require raw and text pair evidence, or soft agreement.
    for w in (.5,.75,1.):
        for threshold in (-.10,0.,.10):
            soft=(corroboration-threshold).clamp(0,1)
            put("O3_soft_a%g_h%g"%(w,threshold),a+w*n*d*soft,m<=.4)
        put("O3_dual_a%g"%w,a+w*n*d*dual,m<=.4)
    # O4: bounded positive novel bonus, or bounded signed residual.
    for w in (.5,.75,1.):
        for limit in (.05,.10,.20,.40):
            put("O4_pos_a%g_l%g"%(w,limit),a+n*(w*d).clamp(0,limit),m<=.4)
            put("O4_signed_a%g_l%g"%(w,limit),a+n*(w*d).clamp(-limit,limit),m<=.4)
    # O5: directly compare the best old and new class. Consider the
    # core novel winner as well; do not restrict to primary top-2.
    for w in (.25,.5,.75):
        for tau in (.10,.25,.50):
            ids=torch.stack((bestn,ncore),1)
            signal=w*d.gather(1,ids)*torch.exp(-ggap.abs()/tau)[:,None]
            bonus=torch.zeros_like(s).scatter(1,ids[:,:1],signal[:,:1])
            bonus=bonus.scatter(1,ids[:,1:],signal[:,1:])
            put("O5_group_a%g_t%g"%(w,tau),a+bonus*n,m<=.8)
            # Bidirectional group correction, rather than always boost novel.
            evidence=(gather(f["core"],bestn)-gather(f["core"],bestb))-(gather(s,bestn)-gather(s,bestb))
            put("O5_bidir_a%g_t%g"%(w,tau),a+w*n*evidence.tanh()*torch.exp(-ggap.abs()/tau)[:,None],m<=.8)
    # O6: correct adverse relative prototype calibration changes with
    # independent text/raw corroboration. Compare rollback alone vs mix.
    for w in (.10,.25,.50,1.):
        put("O6_rollback_a%g"%w,a+w*n*rollback,m<=.4)
        put("O6_mix_a%g"%w,a+.5*n*d+w*n*rollback,m<=.4)
    # O7: query-local competition density, not a population/test-batch
    # density estimate. Larger local crowding reduces a group's bonus.
    for tau in (.10,.25,.50):
        sb=s[:,:B]; sn=s[:,B:]
        db=torch.exp((sb-sb.max(1,keepdim=True).values)/tau).sum(1)
        dn=torch.exp((sn-sn.max(1,keepdim=True).values)/tau).sum(1)
        density=(db.log()-dn.log()).tanh()
        for w in (.05,.10,.20,.40):
            put("O7_density_a%g_t%g"%(w,tau),a+.5*n*d+w*n*density[:,None],m<=.4)
            put("O7_only_a%g_t%g"%(w,tau),a+w*n*density[:,None],m<=.4)
    # O8: bounded continuous residual, confidence, agreement, and
    # explicit protection. Small factorial only, not arbitrary grid search.
    for w in (.5,.75,1.):
        for cap in (.2,.4):
            for limit in (.10,.25,.50):
                for agree in ("soft","dual"):
                    risk=corroboration.clamp(0,1) if agree=="soft" else dual.float()
                    gate=torch.exp(-m/.4)[:,None]
                    delta=(w*n*d*gate*risk).clamp(-limit,limit)
                    allow=(m<=cap)&(~kbase|((ggap<=.25)&~agreement))
                    put("O8_%s_a%g_m%g_l%g"%(agree,w,cap,limit),a+delta,allow)
    if locked is None: return result
    out={"N1_core_control":n1}
    for name,key in locked.items():
        out[name if name=="O_selected" else name+"_locked"]=result[key]
    if return_scores:
        return out,{name:scmap[key] for name,key in locked.items() if key in scmap}
    return out

@torch.no_grad()
def assess(records,locked=None):
    rows=[]
    for r in records:
        f=r["f"]; y=r["y"]
        p=o_predictions(f,locked)
        if locked is not None:
            p.update({"K3_anchor":f["k3"],"K4_anchor":f["k4"],
                      "primary":f["s"].argmax(1),"K_selected_control":f["k_selected"]})
        names=list(p); pred=torch.stack(list(p.values()),1)
        ok=pred==y[:,None]
        b=y<r["base"]; n=~b
        acc=100*ok.float().mean(0); ba=100*ok[b].float().mean(0)
        na=100*ok[n].float().mean(0) if n.any() else torch.full_like(ba,float("nan"))
        H=2*ba*na/(ba+na).clamp_min(1e-8)
        ref=f["k3"]==y
        fixed=(~ref[:,None])&ok; broken=ref[:,None]&~ok
        vals=torch.stack((acc,ba,na,H, fixed[b].sum(0),broken[b].sum(0),
                         fixed[n].sum(0),broken[n].sum(0)),1).tolist()
        for name,v in zip(names,vals):
            rows.append({"method":name,"episode":r["episode"],"session":r["session"],
                         "scenario":r["scenario"],"acc":v[0],"base_acc":v[1],"novel_acc":v[2],"H":v[3],
                         "base_fixed":int(v[4]),"base_broken":int(v[5]),
                         "novel_fixed":int(v[6]),"novel_broken":int(v[7])})
    return rows

def combine_selection(old,new):
    """Use both pre-declared pseudo protocols. Score and constraints
    relative to K3; base tolerance applies separately in both protocols.
    Prefer methods with consistent positive novel gain, not test results."""
    a={r["method"]:r for r in old}; b={r["method"]:r for r in new}
    r0=a["K3_anchor"]; r1=b["K3_anchor"]
    rows=[]
    for name,x in a.items():
        y=b[name]
        dg=[x["A_avg"]-r0["A_avg"],y["A_avg"]-r1["A_avg"]]
        db=[x["base_acc"]-r0["base_acc"],y["base_acc"]-r1["base_acc"]]
        dn=[x["novel_acc"]-r0["novel_acc"],y["novel_acc"]-r1["novel_acc"]]
        dh=[x["H_avg"]-r0["H_avg"],y["H_avg"]-r1["H_avg"]]
        score=float(np.mean(dg)-.5*abs(dg[0]-dg[1])-.25*np.mean([x["gain_std"]-r0["gain_std"],y["gain_std"]-r1["gain_std"]]))
        rows.append({"method":name,"legacy_gain":dg[0],"revised_gain":dg[1],
                     "legacy_base_gain":db[0],"revised_base_gain":db[1],
                     "legacy_novel_gain":dn[0],"revised_novel_gain":dn[1],
                     "mean_novel_gain":float(np.mean(dn)),"mean_H_gain":float(np.mean(dh)),
                     "robust_score":score,"eligible":min(db)>=-BASE_TOL and min(dg)>=-BASE_TOL})
    return rows

def select(rows):
    by={r["method"]:r for r in rows}; ref=by["K3_anchor"]
    locked={}
    for f in FAMILIES:
        # Family-specific matched candidate even if not better than K3,
        # plus the conservative eligible family choice with fallback.
        pool=[r for r in rows if r["method"].startswith(f+"_")]
        best=max(pool,key=lambda r:(r["robust_score"],r["mean_H_gain"]))
        locked[f+"_explore"]=best["method"]
        eligible=[r for r in pool if r["eligible"] and r["robust_score"]>ref["robust_score"]]
        locked[f]=max(eligible,key=lambda r:(r["robust_score"],r["mean_novel_gain"]))["method"] if eligible else "K3_anchor"
    core=[r for r in rows if r["method"].startswith(tuple(f+"_" for f in FAMILIES)) and r["eligible"]]
    core.append(ref)
    locked["O_selected"]=max(core,key=lambda r:(r["robust_score"],r["mean_H_gain"]))["method"]
    locked["O_novel_priority"]=max(core,key=lambda r:(r["mean_novel_gain"],r["mean_H_gain"],r["robust_score"]))["method"]
    return locked

@torch.no_grad()
def fit_o(x,y,t,desc,mask,all_desc,all_labels,nets,anchors,args,seed,tau,candidates,kpolicy,cfg,model,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    labels=all_labels.to(t.device)
    fd={i:all_desc[labels==i].to(t.device).float() for i in range(len(t))}
    common=(pools,queries,fit)
    tail=(t,desc,mask,fd,nets,anchors,mb,tr,tau,args)
    extra=(candidates,kpolicy,cfg,model)
    summaries=[]
    for revised in (False,True):
        name="revised" if revised else "legacy"
        rr=nprev.pseudo(*common,sel,*tail,seed+2003,*extra,revised)
        sr=nprev.aggregate(assess(rr))
        write_csv(out/("O_selection_%s.csv"%name),sr)
        summaries.append(sr)
        del rr
    combined=combine_selection(*summaries)
    locked=select(combined)
    write_csv(out/"O_selection_robust.csv",combined)
    for revised in (False,True):
        name="revised" if revised else "legacy"
        au=nprev.pseudo(*common,audit,*tail,seed+3007,*extra,revised)
        auditrows=assess(au,locked)
        write_csv(out/("O_audit_%s.csv"%name),nprev.aggregate(auditrows))
        write_csv(out/("O_audit_detail_%s.csv"%name),auditrows)
        del au
    (out/"O_selected.json").write_text(json.dumps({"locked":locked,"base_tol_pp":BASE_TOL,
        "N1_control":{"blend":N1_BLEND,"cap":N1_CAP},"selection":"legacy + revised, base TRAIN only",
        "explore":"best unconstrained family rule on base validation, not test",
        "strict":"both pseudo protocol mean base and overall loss <=0.1 pp vs K3",
        "audit":"disjoint pseudo novel classes, shared history",
        "note":"K3 fixed exploratory anchor; no guarantee of test group performance"},indent=2))
    print("O locked",locked,flush=True)
    return locked

def joint_diagnostics(predicted,y,base,start,session,rep):
    k=predicted["K3_risk_ridge"]==y
    n=predicted["N1_core_control"]==y
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    arms=[v==y for key,v in predicted.items() if key.startswith("O")]
    union=torch.stack([k,n,*arms],1).any(1)
    rows=[]
    for name,m in groups.items():
        if not m.any(): continue
        for label,ok in (("K3",k),("N1_core",n),("K3_plus_N1",k|n),("K3_N1_O_union",union)):
            rows.append({"session":session,"repeat":rep,"group":name,"experiment":label,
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; cross=[]; bias_rows=[]; loo_banks={}; joint_rows=[]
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
            locked=fit_o(x,y,t,td,tm,torch.cat(ds),torch.cat(dys),nets,anchors,args,seed,tau,candidates,policy,cfg,model,out)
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
            predicted.update(o_predictions(f,locked))
            for name,pp in predicted.items():
                for ref_name,ref in (("K3",predicted["K3_risk_ridge"]),("N1_core",predicted["N1_core_control"]),("BiMC_dagger",dagger.argmax(1)),("primary",pred[:,0])):
                    count,_=error_counts(pp,ref,targets,base,start)
                    cross.append({"experiment":name,"reference":ref_name,"session":session,"repeat":rep,**count})
            bias_rows.extend(score_diagnostics(f,targets,session,rep))
            joint_rows.extend(joint_diagnostics(predicted,targets,base,start,session,rep))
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
            print("O session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
        write_csv(out/"O_joint_oracle.csv",joint_rows)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)







def self_test():
    torch.manual_seed(11)
    N,C=25,8
    s=standardized(torch.randn(N,C))
    f={"s":s,"base":4,"start":6,"nov":(torch.arange(C)>=4).float(),
       "k3":torch.randint(C,(N,)),"k4":torch.randint(C,(N,)),"k_selected":torch.randint(C,(N,)),
       "rel":torch.rand(C),"loo":torch.randn(C)}
    for n in ("core","dagger","km","raw","text","effect"): f[n]=standardized(torch.randn(N,C))
    p=o_predictions(f)
    assert all(v.shape==(N,) for v in p.values())
    ref=nprev.n_predictions(f,{"N1_core":"N1_core_novel_a0.75_m0.4"})["N1_core_locked"]
    assert torch.equal(p["N1_core_control"],ref)
    locked={a:next(n for n in p if n.startswith(a+"_")) for a in FAMILIES}
    locked["O_selected"]="K3_anchor"
    pp=o_predictions(f,locked)
    assert torch.equal(pp["O_selected"],f["k3"])
    single={k:(v[:1] if torch.is_tensor(v) and k not in ("nov","rel","loo") else v) for k,v in f.items()}
    for n,v in o_predictions(single,locked).items(): assert torch.equal(v,pp[n][:1]),n
    fb=dict(f,base=C,start=0,nov=torch.zeros(C))
    basep=o_predictions(fb)
    assert all(torch.equal(v,f["k3"]) for n,v in basep.items() if n.startswith("O"))
    assert torch.equal(k3_logits(s,f["k3"]).argmax(1),f["k3"])
    print("O1-O8 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base")
    p.add_argument("--k_run")
    p.add_argument("--output",default="output/solution_o1_o8")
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
