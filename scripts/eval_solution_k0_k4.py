"""K0-K4: frozen J classifiers, diagnosis and risk-selective decisions.
Reuse J transfer_base.pt, no C1/CLIP retraining. Candidate set fixed before
official test. Base selection queries are split by query index into gate-fit
and threshold-selection partitions; repeated episodes keep the same split.
Audit novel classes untouched by gate fitting/selection. Official test
labels are used ONLY to record accuracy, oracle and error counts.
Multiple classifiers constitute a selective decision system, not a single
prototype classifier. No batch-dependent test adaptation.
"""
import argparse
import ast
import csv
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
from scripts import eval_solution_j1_j8 as j
from scripts.eval_solution_j1_j8 import (
    unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    encode_dataset,total_cov,shrink_cov,covariance_scores,description_scores,
    masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
    fusion,weights,split_base,desc_pack,sample_support,eval_row,base_support,
    metric_bank,metrics,transfer,restore_base,transitions,standardized,
    ridge_scores,hprev,gprev,fprev,
)

PRIMARY="whitened_C1_D4"
FIXED=("C1_D4","C1_F6","C1_G8D4","J4_subspace_D4","J7_protect","C1_D2D4")
THRESHOLDS=(0.,.01,.025,.05,.10,.20,.35,.5,1.,float("inf"))
ARMS=("K1_margin","K2_evidence","K3_risk_ridge","K4_balanced_risk")
RIDGE=(1.,10.,100.)
BLEND=(.5,1.)

def choose_candidates(out):
    # Pick one analytic configuration per metric using only saved J base
    # validation, and include fixed controls. No official J CSV is read.
    with (out/"selection_summary.csv").open() as f:
        rows=list(csv.DictReader(f))
    result={m:list(FIXED) for m in ("cosine","whitened")}
    for m in result:
        for family in ("J6_balanced","J6_no_prior"):
            rr=[r for r in rows if r["metric"]==m and r["method"].startswith(family+"_")]
            if not rr: raise ValueError("Missing J selection candidates "+m+" "+family)
            win=max(rr,key=lambda r:float(r["selection_score"]))["method"]
            result[m].append(win)
    (out/"candidate_set.json").write_text(json.dumps(result,indent=2))
    return result

class KState(j.State):
    def __init__(self,mb,anchor,args,seed,metric):
        super().__init__(mb,anchor,args,seed,metric)
        # K does not screen random projections again.
        self.random={}
    @torch.no_grad()
    def scores(self,z,names):
        b=self.bank; mb=self.mb
        q=unit(z@mb["W"]); rec=hprev.reconstruction(q,b,self.args)
        p=b["p_C1"]; base=q@p.T; ctrl=base+j.D4*rec
        qch=unit(q*mb["channel"])
        out={"C1_D4":ctrl,
             "C1_F6":base+.5*(.5+2*b["loo"]).clamp(.5,1.5)[None]*rec,
             "C1_G8D4":.5*(base+gprev.gap_remove(q,mb["gap"])@gprev.gap_remove(p,mb["gap"]).T)+j.D4*rec,
             "J4_subspace_D4":q@b["p_J4_subspace"].T+j.D4*rec,
             "J7_protect":q@self.head.T+j.D4*rec,
             "C1_D2D4":.5*(base+qch@unit(p*mb["channel"]).T)+j.D4*rec}
        system=self.linear.system(True)
        for name in names:
            if not name.startswith("J6_"): continue
            family,rs,aa=name.rsplit("_",2)
            r=float(rs[1:]); a=float(aa[1:])
            rr=ridge_scores(q,self.linear,p,True,family=="J6_balanced",False,[r],system)[r]
            out[name]=(1-a)*standardized(ctrl)+a*standardized(rr)
        return {name:out[name] for name in names}

@torch.no_grad()
def collect_scores(states,z,t,base,start,candidates):
    allscores={}
    for m,state in states.items():
        allscores.update({m+"_"+n:s for n,s in state.scores(z,candidates[m]).items()})
    scores={PRIMARY:allscores.pop(PRIMARY),**allscores}
    # Unmodified text evidence and original vision mean evidence; not
    # separately tuned on test. Query normalization is per sample only.
    state=states["whitened"]
    q=unit(z@state.mb["W"])
    b=state.bank
    extra={"text":standardized(unit(z)@unit(t).T),
           "raw":standardized(q@b["raw"].T),
           "reliability":b["loo"].flatten(),
           "counts":state.linear.counts}
    return scores,extra

def gather(s,idx):
    return s.gather(1,idx[:,None])[:,0]

@torch.no_grad()
def gate_features(scores,extra,base,start):
    """[queries, challengers, features], candidate-specific observable risk.
    No y, no other test queries, no test class frequency.
    Positive deltas always favor challenger over primary class.
    """
    ss=[standardized(s) for s in scores.values()]
    pred=torch.stack([s.argmax(1) for s in ss],1)
    a=pred[:,0]; n=len(ss); C=ss[0].shape[1]
    vote=F.one_hot(pred,C).float().mean(1)
    m0=ss[0].topk(2,1).values.diff(dim=1).neg().flatten()
    feats=[]
    for k,s in enumerate(ss[1:],1):
        b=pred[:,k]
        mk=s.topk(2,1).values.diff(dim=1).neg().flatten()
        d0=gather(ss[0],b)-gather(ss[0],a)
        dk=gather(s,b)-gather(s,a)
        dt=gather(extra["text"],b)-gather(extra["text"],a)
        dv=gather(extra["raw"],b)-gather(extra["raw"],a)
        va=gather(vote,a); vb=gather(vote,b)
        ra=extra["reliability"][a]; rb=extra["reliability"][b]
        na=extra["counts"][a].log1p(); nb=extra["counts"][b].log1p()
        ab=(a<base).float(); bb=(b<base).float()
        ac=(a>=start).float() if start else torch.zeros_like(ab)
        bc=(b>=start).float() if start else torch.zeros_like(bb)
        rnk=(ss[0]>gather(ss[0],b)[:,None]).float().sum(1)/(C-1)
        # Method identity makes learned coefficients distinguish classifiers.
        identity=F.one_hot(torch.full_like(a,k-1),n-1).float()
        features=torch.stack((m0,mk,d0,dk,dt,dv,vb-va,va,vb,ra,rb,rb-ra,
                              na,nb,nb-na,ab,bb,ac,bc,ab-bb,rnk,
                              torch.full_like(ab,base/C),
                              torch.full_like(ab,start/C)),1)
        feats.append(torch.cat((features,identity),1))
    X=torch.stack(feats,1)
    return X,pred,pred[:,1:]!=a[:,None]

def policy_values(X,policy):
    # K1: confidence margin and vote only. K2: require corroborating
    # text and raw vision evidence (bounded pairwise deltas).
    margin=.5*(X[:,:,1]-X[:,:,0])+.5*X[:,:,6]
    evidence=.35*X[:,:,3].tanh()+.25*X[:,:,2].tanh()+.20*X[:,:,4].tanh()+.20*X[:,:,5].tanh()
    values={"K1_margin":margin,"K2_evidence":evidence}
    for name in ("K3_risk_ridge","K4_balanced_risk"):
        fit=policy[name]
        x=(X-fit["mean"])/fit["scale"]
        values[name]=x@fit["w"]+fit["bias"]
    return values

def choose_prediction(v,pred,valid,threshold):
    v=v.masked_fill(~valid,-float("inf"))
    best,idx=v.max(1)
    challenger=pred.gather(1,(idx+1)[:,None]).flatten()
    return torch.where(best>threshold,challenger,pred[:,0])

def apply_policy(scores,X,pred,valid,policy):
    vv=policy_values(X,policy)
    out={n:choose_prediction(vv[n],pred,valid,policy["thresholds"][n]) for n in ARMS}
    chosen=policy["chosen"]
    out["K_selected"]=pred[:,0] if chosen=="primary" else out[chosen]
    return out

@torch.no_grad()
def pseudo_records(pools,queries,fit,novel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed,candidates,episodes):
    records=[]
    for ep in range(episodes):
        g=torch.Generator().manual_seed(seed+ep*1009)
        old=list(fit); scenario=("random","hard","reduced_history")[ep%3]
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        way=args.episode_way
        if scenario=="reduced_history":
            old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
            way=max(2,way//2)
        groups=fprev.semantic_groups(order,t,way) if scenario=="hard" else [order[i:i+way] for i in range(0,len(order),way)]
        bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in old])
        states={m:KState(b,anchors[m],args,seed,m) for m,b in mb.items()}
        qs=[]; ys=[]; partitions=[]; seen=[]; offset=0; oldv=None; oldt=None
        for session,ids in enumerate([old]+groups):
            if not session: ss=base_support(pools,ids,seed+ep*1009+555); raw=bv; classes=[pools[i] for i in ids]
            else: ss,_=sample_support(pools,ids,g); raw=unit(ss.mean(1)); classes=list(ss)
            proto,_=transfer(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets,oldv,oldt,not session,args)
            qs.extend(queries[i] for i in ids)
            ys.extend(torch.full((len(queries[i]),),offset+k,device=t.device,dtype=torch.long) for k,i in enumerate(ids))
            # Same original query never appears on both sides, even if
            # repeated across scenarios. No audit query enters this fit.
            partitions.extend(torch.arange(len(queries[i]),device=t.device)%2==0 for i in ids)
            seen.extend(ids)
            for state in states.values(): state.update(ss,raw,t[ids],proto,classes,len(old))
            sc,ext=collect_scores(states,torch.cat(qs),t[seen],len(old),offset,candidates)
            X,pred,valid=gate_features(sc,ext,len(old),offset)
            records.append({"X":X.cpu(),"pred":pred.cpu(),"valid":valid.cpu(),
                            "y":torch.cat(ys).cpu(),"fit":torch.cat(partitions).cpu(),
                            "episode":ep,"session":session,"base":len(old),"start":offset})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("K pseudo episode",ep+1,"/",episodes,flush=True)
    return records

@torch.no_grad()
def learn_risk(records,balanced):
    # Learn expected correctness improvement (+1, -1, or 0) only
    # when the predicted classes differ, using base selection TRAIN queries.
    xs=[]; ys=[]; ws=[]
    for r in records:
        mask=r["valid"]&r["fit"][:,None]
        if not mask.any(): continue
        y=r["y"]
        delta=(r["pred"][:,1:]==y[:,None]).float()-(r["pred"][:,:1]==y[:,None]).float()
        # Per-session sample normalization; optional true-group balancing
        # in base pseudo-training only. Query inference uses no true group.
        w=torch.ones_like(y,dtype=torch.float)
        if balanced and r["session"]:
            a=y<r["base"]
            w=torch.where(a,.5/a.sum().clamp_min(1),.5/(~a).sum().clamp_min(1))
        weights=w[:,None].expand_as(mask)[mask]
        weights=weights/weights.sum().clamp_min(1e-8)
        xs.append(r["X"][mask]); ys.append(delta[mask]); ws.append(weights)
    if not xs: raise ValueError("No candidate disagreement in base gate fitting")
    X=torch.cat(xs).double(); y=torch.cat(ys).double(); w=torch.cat(ws).double(); w=w/w.sum()
    mean=(w[:,None]*X).sum(0)
    scale=((w[:,None]*(X-mean).square()).sum(0)).sqrt().clamp_min(.05)
    X=(X-mean)/scale
    bias=(w*y).sum()
    G=X.T@(w[:,None]*X)
    B=X.T@(w*(y-bias))
    coef=torch.linalg.solve(G+.1*torch.eye(G.shape[0],dtype=G.dtype),B)
    return {"mean":mean.float(),"scale":scale.float(),"w":coef.float(),"bias":bias.float()}

def accuracy_record(pp,r,mask):
    yy=r["y"][mask]; pp=pp[mask]
    if not len(yy): return None
    ok=pp==yy; a=yy<r["base"]; b=~a
    ba=100*float(ok[a].float().mean()) if a.any() else None
    na=100*float(ok[b].float().mean()) if b.any() else None
    return {"acc":100*float(ok.float().mean()),"base_acc":ba,"novel_acc":na,
            "H":None if na is None or ba is None else 2*ba*na/max(ba+na,1e-8),
            "episode":r["episode"],"session":r["session"]}

def aggregate_policy(rows):
    episodes=sorted(set(r["episode"] for r in rows))
    av=[np.mean([r["acc"] for r in rows if r["episode"]==ep]) for ep in episodes]
    hh=[r["H"] for r in rows if r["H"] is not None]
    return {"A_avg":float(np.mean(av)),"H_avg":float(np.mean(hh)) if hh else 0.,
            "episode_std":float(np.std(av))}

@torch.no_grad()
def select_policy(records,policy):
    rows=[]; refs=[]
    for r in records:
        refs.append(accuracy_record(r["pred"][:,0],r,~r["fit"]))
    refs=[r for r in refs if r is not None]
    primary=aggregate_policy(refs)
    # Fit thresholds only on held-out query IDs within the selection classes.
    # Audit classes never participate. Allow no-switch control.
    for n in ARMS:
        for th in THRESHOLDS:
            rr=[]
            for r in records:
                v=policy_values(r["X"],policy)[n]
                pp=choose_prediction(v,r["pred"],r["valid"],th)
                a=accuracy_record(pp,r,~r["fit"])
                if a is not None: rr.append(a)
            agg=aggregate_policy(rr)
            # Penalize instability of paired gain across episodes.
            gains=[]
            for ep in sorted(set(a["episode"] for a in rr)):
                gains.append(np.mean([a["acc"] for a in rr if a["episode"]==ep])-
                             np.mean([a["acc"] for a in refs if a["episode"]==ep]))
            rows.append({"method":n,"threshold":th,**agg,"gain_std":float(np.std(gains)),
                         "selection_score":agg["A_avg"]-.5*float(np.std(gains))})
    best={n:max((r for r in rows if r["method"]==n),key=lambda r:(r["selection_score"],r["H_avg"],r["threshold"])) for n in ARMS}
    policy["thresholds"]={n:r["threshold"] for n,r in best.items()}
    chosen=max(best.values(),key=lambda r:(r["selection_score"],r["H_avg"]))
    policy["chosen"]=chosen["method"] if chosen["selection_score"]>primary["A_avg"] else "primary"
    rows.append({"method":"primary","threshold":float("inf"),**primary,"gain_std":0.,"selection_score":primary["A_avg"]})
    return rows

@torch.no_grad()
def fit_policy(x,y,t,desc,mask,nets,anchors,args,seed,tau,candidates,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=x.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    rr=pseudo_records(pools,queries,fit,sel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+2003,candidates,6)
    policy={"K3_risk_ridge":learn_risk(rr,False),"K4_balanced_risk":learn_risk(rr,True)}
    selrows=select_policy(rr,policy)
    write_csv(out/"K_gate_selection.csv",selrows)
    del rr
    # Strictly independent novel classes; history fit classes are shared.
    au=pseudo_records(pools,queries,fit,audit,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+3007,candidates,3)
    auditrows=[]
    for n in ("primary",*ARMS,"K_selected"):
        rr=[]
        for r in au:
            allpred=apply_policy(None,r["X"],r["pred"],r["valid"],policy)
            pp=r["pred"][:,0] if n=="primary" else allpred[n]
            a=accuracy_record(pp,r,~r["fit"]) # historical gate-fit query IDs excluded
            if a is not None: rr.append(a)
        auditrows.append({"method":n,**aggregate_policy(rr)})
    write_csv(out/"K_gate_audit.csv",auditrows)
    torch.save(policy,out/"K_gate.pt")
    (out/"K_selected.json").write_text(json.dumps({"chosen":policy["chosen"],
        "thresholds":{k:(v if math.isfinite(v) else "never_switch") for k,v in policy["thresholds"].items()},
        "gate_fit":"base selection pseudo queries, even query indices",
        "gate_selection":"odd query indices of base selection classes",
        "audit":"disjoint pseudo novel classes, odd query indices; shared fit history",
        "candidates":candidates},indent=2))
    print("K policy locked:",policy["chosen"],policy["thresholds"],flush=True)
    # Move the learned coefficients to actual feature device after CPU fit.
    for n in ("K3_risk_ridge","K4_balanced_risk"):
        policy[n]={k:v.to(x.device) for k,v in policy[n].items()}
    return policy

def error_counts(pp,ref,y,base,start):
    a=ref==y; b=pp==y
    groups={"all":torch.ones_like(a),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    out={}
    for n,m in groups.items():
        out[n+"_n"]=int(m.sum()); out[n+"_fixed"]=int((m&~a&b).sum()); out[n+"_broken"]=int((m&a&~b).sum())
    return out,None

@torch.no_grad()
def diagnostics(scores,pred,y,base,start):
    names=list(scores); correct=pred==y[:,None]; a=correct[:,0]
    rows=[]; pairs=[]
    groups={"all":torch.ones_like(a),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    for g,m in groups.items():
        n=int(m.sum())
        if not n: continue
        def row(name,ok):
            return {"experiment":name,"group":g,"n":n,"correct":int((ok&m).sum()),
                    "acc":100*float(ok[m].float().mean())}
        rows.append(row("oracle_all_top1",correct.any(1)))
        rows.append(row("oracle_primary_plus_J6",correct[:,[0]+[i for i,name in enumerate(names) if "_J6_" in name]].any(1)))
        top_union={k:torch.zeros_like(a) for k in (1,2,3,5)}
        for i,(name,s) in enumerate(scores.items()):
            top=s.topk(min(5,s.shape[1]),1).indices
            for k in (1,2,3,5):
                ok=(top[:,:k]==y[:,None]).any(1)
                rows.append(row(name+"_top%d"%k,ok))
                top_union[k]|=ok
        for k,v in top_union.items(): rows.append(row("oracle_union_top%d"%k,v))
        for i in range(len(names)):
            for k in range(i+1,len(names)):
                u=correct[:,i]; v=correct[:,k]
                pairs.append({"group":g,"method_a":names[i],"method_b":names[k],"n":n,
                              "both_correct":int((m&u&v).sum()),"a_only":int((m&u&~v).sum()),
                              "b_only":int((m&~u&v).sum()),"both_wrong":int((m&~u&~v).sum()),
                              "oracle_acc":100*float((u|v)[m].float().mean())})
    return rows,pairs

def summarize_oracles(rows,expected):
    groups={}
    for r in rows:
        groups.setdefault((r["experiment"],r["group"],r["repeat"]),[]).append(r)
    rr={}
    for (n,g,rep),v in groups.items():
        # Group-specific base/novel/current/history may start at S1.
        need=expected if g in ("all","base") else expected-1
        if len(v)==need: rr.setdefault((n,g),[]).append(float(np.mean([r["acc"] for r in v])))
    return [{"experiment":n,"group":g,"repeats":len(v),"Avg":float(np.mean(v)),
             "std":float(np.std(v,ddof=1)) if len(v)>1 else 0.} for (n,g),v in sorted(rr.items())]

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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]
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
            policy=fit_policy(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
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
            del scores,extra,xxfeat,pred,valid,predicted
            del ss,classes,proto
            print("K session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        if not session: del x,y,base_classes,basepacks
        else: del ux,uy,xx,yy
        del z,targets,dscore,train_ds,test_ds,zx,zy
        write_csv(out/"accuracy.csv",rows); write_csv(out/"error_transitions.csv",trans)
        if geo: write_csv(out/"class_geometry.csv",geo)
        write_csv(out/"proxy_constraints.csv",proxies)
        write_csv(out/"oracle_topk.csv",oracle); write_csv(out/"pairwise_oracle.csv",pairs)
        write_csv(out/"gate_switches.csv",gates)
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)



def self_test():
    torch.manual_seed(7)
    n,C=64,5
    s={PRIMARY:torch.randn(n,C),"challenger_a":torch.randn(n,C),"challenger_b":torch.randn(n,C)}
    ext={"text":torch.randn(n,C),"raw":torch.randn(n,C),
         "reliability":torch.rand(C),"counts":torch.tensor([100.,100.,100.,5.,5.])}
    X,p,v=gate_features(s,ext,3,3)
    y=torch.randint(C,(n,))
    r={"X":X,"pred":p,"valid":v,"y":y,"fit":torch.arange(n)%2==0,"episode":0,"session":1,"base":3,"start":3}
    policy={"K3_risk_ridge":learn_risk([r],False),"K4_balanced_risk":learn_risk([r],True)}
    select_policy([r],policy)
    out=apply_policy(s,X,p,v,policy)
    assert all(pp.shape==(n,) for pp in out.values())
    assert torch.equal(choose_prediction(torch.ones_like(v,dtype=torch.float),p,v,float("inf")),p[:,0])
    # Each chosen class must have been a candidate top-1.
    assert all(((pp[:,None]==p).any(1)).all() for pp in out.values())
    sc,pa=diagnostics(s,p,y,3,3)
    union=next(q for q in sc if q["experiment"]=="oracle_all_top1" and q["group"]=="all")
    assert union["correct"]==int((p==y[:,None]).any(1).sum())
    assert all(q["both_correct"]+q["a_only"]+q["b_only"]+q["both_wrong"]==q["n"] for q in pa)
    # Exercise official logging call without conflicting method metadata.
    row=eval_row("K_self_test",F.one_hot(out["K_selected"],C).float(),y,3,3,1,0,"selection",k_method="test")
    assert row["k_method"]=="test"
    one={k:a[:1] for k,a in s.items()}
    extra={k:(a[:1] if k in ("text","raw") else a) for k,a in ext.items()}
    X1,p1,v1=gate_features(one,extra,3,3)
    torch.testing.assert_close(X[:1],X1)
    assert torch.equal(p[:1],p1) and torch.equal(v[:1],v1)
    print("K0-K4 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base",help="Completed J transfer_base.pt")
    p.add_argument("--output",default="output/solution_k0_k4")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.resume_base: p.error("--resume_base required")
    path=Path(args.resume_base).expanduser().resolve()
    if not path.is_file(): p.error("Checkpoint not found: "+str(path))
    # Reuse all original J hyperparameters verbatim, including paths, seed
    # and splits. No independently chosen dataset-specific hyperparameters.
    saved=ast.literal_eval((path.parent/"config.txt").read_text().rsplit("\n",1)[1])
    saved.update({"resume_base":str(path),"output":args.output,"self_test":False})
    run(argparse.Namespace(**saved))

if __name__=="__main__":
    main()
