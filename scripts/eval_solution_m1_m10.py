"""M1-M10: score-only interventions with shared frozen visual feature pass.
M1 group affine scaling; M2 reliability offsets; M3 confidence blend;
M4 rollback; M5 group-size score competition; M6 rank consensus;
M7 pair residual; M8 global continuous pair-risk regression;
M9 visual candidate risk; M10 joint risk with K3 anchor.
No official test fitting; base pseudo train/selection query IDs separate.
Same held-out novel-class audit as K/L. K3 is an exploratory fixed control
(and M10 anchor); final family/overall choice uses base selection only.
No new backbone, no gradient optimization. Optional official score dumps
are diagnostic only and must not be used to tune the reported model.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_k0_k4 as kprev
from scripts import eval_solution_l_global as lprev
from scripts import eval_solution_l_visual as vprev
from scripts.eval_solution_l_visual import (
    j,unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    total_cov,shrink_cov,covariance_scores,description_scores,masked_ensemble,
    group_summary,calibrated_visual,repeat_summary,rates,fusion,weights,
    split_base,desc_pack,sample_support,eval_row,base_support,metric_bank,
    metrics,transfer,restore_base,transitions,standardized,ridge_scores,
    hprev,gprev,fprev,PRIMARY,choose_candidates,collect_scores,gate_features,
    apply_policy,error_counts,diagnostics,summarize_oracles,KState,
    VisualBank,global_view,encode_visual,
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

FAMILIES=tuple("M%d"%i for i in range(1,11))
SAVE_SCORES=False
RIDGE=(.03,.3,3.)
STRENGTHS=(.25,.5,1.,2.,4.)
CAPS=(.15,.4,float("inf"))
OFFSETS=(-.15,-.075,-.025,.025,.075,.15)
RISK_THRESHOLD=(0.,.025,.075)

def ranks(s):
    C=s.shape[-1]
    ix=s.argsort(-1,descending=True)
    r=torch.empty_like(ix)
    r.scatter_(-1,ix,torch.arange(C,device=s.device).expand_as(ix))
    return 1-r.float()/max(1,C-1)

def row_gather(a,idx):
    return a.gather(1,idx)

def class_z(a):
    return (a-a.mean())/a.std(unbiased=False).clamp_min(1e-6)

@torch.no_grad()
def make_features(state,z,scores,extra,ev,base,start,k3):
    s=standardized(scores[PRIMARY])
    ks=torch.stack([standardized(a) for a in scores.values()],1)
    vs=torch.stack([standardized(a) for a in ev["global"].values()],1)
    q=unit(z@state.mb["W"]); b=state.bank
    raw=q@b["p_raw"].T; cal=q@b["p_C1"].T
    effect=(cal-raw)/cal.std(1,keepdim=True,unbiased=False).clamp_min(1e-6)
    C=s.shape[1]
    ids=torch.arange(C,device=z.device)
    return {"s":s,"ks":ks,"vs":vs,"raw":standardized(raw),
            "text":extra["text"],"vision":extra["raw"],"effect":effect,
            "rel":extra["reliability"],"count":extra["counts"],
            "base":base,"start":start,"k3":k3,"isnovel":(ids>=base).float(),
            "iscurrent":(ids>=start).float() if start else torch.zeros(C,device=z.device)}

def anchor(f,kind):
    s=f["s"]
    if kind!="M10": return s,s.argmax(1)
    # Encode the K3 decision as an anchor while keeping the original
    # competing score gaps. Only raise its predicted class to top by eps.
    a=f["k3"]
    v=s.clone()
    v.scatter_(1,a[:,None],s.max(1,keepdim=True).values+1e-4)
    return v,a

def candidate_mask(f,kind):
    s,a=anchor(f,kind)
    mask=torch.zeros_like(s,dtype=torch.bool)
    mask.scatter_(1,s.topk(min(5,s.shape[1]),1).indices,True)
    mask.scatter_(1,a[:,None],True)
    if kind in ("M8","M10"):
        mask.scatter_(1,f["ks"].argmax(-1),True)
    if kind in ("M9","M10"):
        mask.scatter_(1,f["vs"].argmax(-1),True)
    return mask

def gate_margin(s):
    v=s.topk(2,1).values
    return v[:,0]-v[:,1]

def soft_conf(s,tau):
    return torch.exp(-gate_margin(s)/tau)[:,None]

@torch.no_grad()
def heuristic_scores(f):
    s=f["s"]; C=s.shape[1]; n=f["isnovel"][None]; cur=f["iscurrent"][None]
    km=f["ks"].mean(1); vm=f["vs"].mean(1)
    text=f["text"]; raw=f["raw"]; vis=f["vision"]; e=f["effect"]
    rel=class_z(f["rel"]).clamp(-3,3)[None]
    out={}
    # M1: global temperature alone cannot change argmax. Instead use
    # group-conditional slope plus offset, with novel mask exactly zero at S0.
    for a in (.85,1.,1.15):
        for b in OFFSETS:
            out["M1_t%g_b%g"%(a,b)]=s+n*((a-1)*s+b)
    # M2: uncertainty/reliability effect may have either sign; selection
    # chooses sign, no assumption that low-shot always deserves a bonus.
    for b in OFFSETS:
        out["M2_rel%g"%b]=s+b*rel
        out["M2_rel_novel%g"%b]=s+b*rel*n
    # M3: query-specific confidence, continuous residual toward alternate scores.
    for a in (.25,.5,1.):
        for tau in (.15,.4,1.):
            for name,v in (("k",km),("visual",vm)):
                out["M3_%s_a%g_t%g"%(name,a,tau)]=s+a*soft_conf(s,tau)*(v-s)
    # M4: rollback only calibration effects contradicted by raw/text evidence;
    # a uniform rollback is a matched control.
    a0=s.argmax(1,keepdim=True)
    corroboration=.5*(text-text.gather(1,a0))+.5*(vis-vis.gather(1,a0))
    ed=e-e.gather(1,a0)
    bad=(ed*corroboration<0).float()
    for a in (.25,.5,1.):
        out["M4_cond%g"%a]=s-a*ed*bad
        out["M4_uniform%g"%a]=s-a*ed
    # M5: class-count and current/history competition. Compute within
    # each group using only this query. No running test statistics.
    if f["base"]<C:
        ids=torch.arange(C,device=s.device)
        groups=[ids[:f["base"]],ids[f["base"]:]]
        if f["start"]>f["base"]:
            groups=[ids[:f["base"]],ids[f["base"]:f["start"]],ids[f["start"]:]]
        corr=torch.zeros_like(s)
        for g in groups:
            if len(g):
                score=s[:,g]
                # subtract group log-mean-exp; a small coefficient avoids
                # erasing strong absolute evidence.
                corr[:,g]=torch.logsumexp(score,1,keepdim=True)-math.log(len(g))
        for a in (.025,.05,.1,.2):
            out["M5_group%g"%a]=s-a*corr
            out["M5_current%g"%a]=s-a*corr+.05*cur
    else:
        for a in (.025,.05,.1,.2):
            out["M5_group%g"%a]=s
            out["M5_current%g"%a]=s
    # M6: rank consensus and top-vote consensus (not a fixed ensemble claim).
    rk=ranks(f["ks"]).mean(1); rv=ranks(f["vs"]).mean(1)
    vk=F.one_hot(f["ks"].argmax(-1),C).float().mean(1)
    vv=F.one_hot(f["vs"].argmax(-1),C).float().mean(1)
    for a in (.25,.5,1.,2.):
        out["M6_rank%g"%a]=s+a*(.5*rk+.5*rv)
        out["M6_vote%g"%a]=s+a*(.5*vk+.5*vv)
    # M7: residual from independently corroborating modalities; limit
    # correction to competitive candidates, not every class.
    shortlist=candidate_mask(f,"M10")
    delta=.5*(text-s)+.5*(vis-s)
    support=((text-text.gather(1,a0))*(vis-vis.gather(1,a0))>0)
    for a in (.25,.5,1.,2.):
        out["M7_pair%g"%a]=s+a*soft_conf(s,.4)*delta.tanh()*support*shortlist
    return out

@torch.no_grad()
def pair_features(f,kind):
    """Query/candidate features, all comparisons against an anchor.
    Model fits expected correctness difference, not raw probability.
    Candidate mask identical at training and inference."""
    s,a=anchor(f,kind); C=s.shape[1]; N=len(s)
    def d(v): return v-v.gather(1,a[:,None])
    def broadcast(v): return v[None].expand(N,-1)
    k=f["ks"]; v=f["vs"]
    rk=ranks(k).mean(1); rv=ranks(v).mean(1)
    vk=F.one_hot(k.argmax(-1),C).float().mean(1)
    vv=F.one_hot(v.argmax(-1),C).float().mean(1)
    rel=broadcast(class_z(f["rel"]).clamp(-3,3))
    count=broadcast(f["count"].log1p())
    nov=broadcast(f["isnovel"]); cur=broadcast(f["iscurrent"])
    mg=gate_margin(s)[:,None].expand_as(s)
    feat=[d(s),d(f["text"]),d(f["vision"]),d(f["raw"]),d(f["effect"]),
          d(rel),d(count),d(nov),d(cur),nov,cur,mg,
          torch.full_like(s,f["base"]/C),torch.full_like(s,f["start"]/C)]
    if kind in ("M8","M10"):
        feat.extend([d(k.mean(1)),d(k.max(1).values),d(k.min(1).values),d(rk),d(vk)])
        feat.extend(d(x) for x in k.unbind(1))
    if kind in ("M9","M10"):
        feat.extend([d(v.mean(1)),d(v.max(1).values),d(v.min(1).values),d(rv),d(vv)])
        feat.extend(d(x) for x in v.unbind(1))
    return torch.stack(feat,-1),candidate_mask(f,kind),s,a

@torch.no_grad()
def learn(records,kind,reg,balanced):
    xs=[]; ys=[]; ws=[]
    for r in records:
        X,mask,s,a=pair_features(r["f"],kind)
        y=r["y"]
        active=mask & r["fit"][:,None]
        active.scatter_(1,a[:,None],False)
        if not active.any(): continue
        target=F.one_hot(y,s.shape[1]).float()-(a==y).float()[:,None]
        # Each pseudo session receives equal total weight; within a session
        # optional balance between actual base and novel training queries.
        w=torch.ones(len(y),device=y.device)
        if balanced and r["session"]:
            b=y<r["base"]
            w=torch.where(b,.5/b.sum().clamp_min(1),.5/(~b).sum().clamp_min(1))
        # Avoid giving queries with many candidate classes more influence.
        w=w/active.sum(1).clamp_min(1)
        wt=w[:,None].expand_as(active)[active]
        xs.append(X[active].double()); ys.append(target[active].double())
        ws.append((wt/wt.sum().clamp_min(1e-8)).double())
    if not xs: raise ValueError("No pseudo candidate pairs")
    x=torch.cat(xs); y=torch.cat(ys); w=torch.cat(ws); w=w/w.sum()
    mu=(w[:,None]*x).sum(0)
    scale=((x-mu).square()*w[:,None]).sum(0).sqrt().clamp_min(.05)
    x=(x-mu)/scale
    bias=(w*y).sum()
    G=x.T@(w[:,None]*x)
    B=x.T@(w*(y-bias))
    coef=torch.linalg.solve(G+reg*torch.eye(G.shape[0],device=G.device,dtype=G.dtype),B)
    return {"mean":mu.float(),"scale":scale.float(),"w":coef.float(),"bias":bias.float()}

def mkey(kind,reg,balanced):
    return "%s_r%g_b%d"%(kind,reg,int(balanced))

@torch.no_grad()
def m_predictions(f,policy,locked=False):
    s=f["s"]
    result={"primary":s.argmax(1),"K3_anchor":f["k3"]}
    want=set(policy["chosen"].values()) if locked else None
    for n,v in heuristic_scores(f).items():
        if want is None or n in want: result[n]=v.argmax(1)
    for kind in ("M8","M9","M10"):
        X,mask,sc,a=pair_features(f,kind)
        gap=gate_margin(s)
        for reg in RIDGE:
            for bal in (False,True):
                k=mkey(kind,reg,bal)
                fit=policy["models"][k]
                risk=((X-fit["mean"])/fit["scale"])@fit["w"]+fit["bias"]
                # Only positive estimated benefit can increase a competing
                # candidate. Subtract the threshold before adding logits.
                for strength in STRENGTHS:
                    for cap in CAPS:
                        for threshold in RISK_THRESHOLD:
                            name="%s_a%g_m%s_h%g"%(k,strength,"inf" if math.isinf(cap) else "%g"%cap,threshold)
                            if want is not None and name not in want: continue
                            correction=strength*(risk-threshold).clamp_min(0)
                            correction=correction.masked_fill(~mask,0.)
                            correction.scatter_(1,a[:,None],0.)
                            # Strict shortlist; other scores retain their original
                            # rank below the anchor. Full continuous score, not
                            # hard choice among existing top-1 outputs.
                            pred=(sc+correction).argmax(1)
                            result[name]=torch.where(gap<=cap,pred,a)
    if not locked: return result
    return {**{f+"_locked":result[policy["chosen"][f]] for f in FAMILIES},
            "M_selected":result[policy["chosen"]["selected"]]}

def cpu_f(f):
    return {k:(v.detach().cpu() if torch.is_tensor(v) else v) for k,v in f.items()}

@torch.no_grad()
def pseudo_m(pools,queries,fit,novel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed,candidates,kpolicy,episodes):
    rr=[]
    for ep in range(episodes):
        g=torch.Generator().manual_seed(seed+ep*1009)
        old=list(fit); scenario=("random","hard","reduced_history")[ep%3]
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        way=args.episode_way
        if scenario=="reduced_history":
            old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]; way=max(2,way//2)
        groups=fprev.semantic_groups(order,t,way) if scenario=="hard" else [order[i:i+way] for i in range(0,len(order),way)]
        gp={i:global_view(pools[i]) for i in old}
        bv=torch.stack([unit(gp[i].mean(0,keepdim=True))[0] for i in old])
        states={m:KState(b,anchors[m],args,seed,m) for m,b in mb.items()}
        vb=VisualBank()
        qs=[]; ys=[]; parts=[]; seen=[]; offset=0; oldv=None; oldt=None
        for session,ids in enumerate([old]+groups):
            if not session:
                ss=base_support(gp,ids,seed+ep*1009+555); raw=bv
                classes=[pools[i] for i in ids]
            else:
                classes=[pools[i][torch.randperm(len(pools[i]),generator=g)[:5].to(t.device)] for i in ids]
                ss=torch.stack([global_view(a) for a in classes]); raw=unit(ss.mean(1))
            proto,_=transfer(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets,oldv,oldt,not session,args)
            qs.extend(queries[i] for i in ids)
            ys.extend(torch.full((len(queries[i]),),offset+h,device=t.device,dtype=torch.long) for h,i in enumerate(ids))
            parts.extend(torch.arange(len(queries[i]),device=t.device)%2==0 for i in ids)
            seen.extend(ids)
            for st in states.values(): st.update(ss,raw,t[ids],proto,[global_view(a) for a in classes],len(old))
            vb.add(classes)
            p=torch.cat(qs); z=global_view(p)
            scores,extra=collect_scores(states,z,t[seen],len(old),offset,candidates)
            X,pred,valid=gate_features(scores,extra,len(old),offset)
            kp=apply_policy(scores,X,pred,valid,kpolicy)
            ev=vb.evidence(p,t[seen],desc[seen],mask[seen],scores[PRIMARY],args)
            f=make_features(states["whitened"],z,scores,extra,ev,len(old),offset,kp["K3_risk_ridge"])
            rr.append({"f":cpu_f(f),"y":torch.cat(ys).cpu(),"fit":torch.cat(parts).cpu(),
                       "base":len(old),"start":offset,"session":session,"episode":ep,
                       "scenario":scenario,"k_selected":kp["K_selected"].cpu()})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("M pseudo episode",ep+1,"/",episodes,flush=True)
    return rr

@torch.no_grad()
def assess(records,policy,locked=False):
    rows=[]
    for r in records:
        p=m_predictions(r["f"],policy,locked)
        p["K_selected_control"]=r["k_selected"]
        if locked:
            p["primary"]=r["f"]["s"].argmax(1)
            p["K3_anchor"]=r["f"]["k3"]
        # Keep odd query IDs for both selection and audit.
        mask=~r["fit"]; y=r["y"][mask]
        names=list(p); pred=torch.stack(list(p.values()),1)[mask]
        ok=pred==y[:,None]
        b=y<r["base"]; n=~b
        acc=100*ok.float().mean(0)
        ba=100*ok[b].float().mean(0)
        na=100*ok[n].float().mean(0) if n.any() else torch.full_like(ba,float("nan"))
        H=2*ba*na/(ba+na).clamp_min(1e-8)
        for key,v in zip(names,torch.stack((acc,ba,na,H),1).tolist()):
            rows.append({"method":key,"episode":r["episode"],"session":r["session"],"scenario":r["scenario"],
                         "acc":v[0],"base_acc":v[1],"novel_acc":v[2],"H":v[3]})
    return rows

@torch.no_grad()
def fit_m(xp,y,t,desc,mask,nets,anchors,args,seed,tau,candidates,kpolicy,out):
    fit,sel,audit,pools,queries=split_base(xp,y,seed)
    bx=torch.cat([global_view(pools[i]) for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    rr=pseudo_m(pools,queries,fit,sel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+2003,candidates,kpolicy,6)
    models={}
    for kind in ("M8","M9","M10"):
        for reg in RIDGE:
            for bal in (False,True):
                models[mkey(kind,reg,bal)]=learn(rr,kind,reg,bal)
    policy={"models":models}
    sr=lprev.aggregate_l(assess(rr,policy))
    ref=next(r for r in sr if r["method"]=="primary")
    kref=next(r for r in sr if r["method"]=="K3_anchor")
    chosen={}
    for fam in FAMILIES:
        win=max((r for r in sr if r["method"].startswith(fam+"_")),key=lambda r:(r["selection_score"],r["H_avg"]))
        base_ref=kref if fam=="M10" else ref
        chosen[fam]=win["method"] if win["selection_score"]>base_ref["selection_score"] else base_ref["method"]
    valid=set(chosen.values())|{"primary","K3_anchor"}
    best=max((r for r in sr if r["method"] in valid),key=lambda r:(r["selection_score"],r["H_avg"]))
    chosen["selected"]=best["method"]
    policy["chosen"]=chosen
    write_csv(out/"M_selection.csv",sr)
    del rr
    au=pseudo_m(pools,queries,fit,audit,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+3007,candidates,kpolicy,3)
    write_csv(out/"M_audit.csv",lprev.aggregate_l(assess(au,policy,True)))
    del au
    torch.save(policy,out/"M_score_policy.pt")
    (out/"M_selected.json").write_text(json.dumps(chosen,indent=2))
    print("M locked:",chosen,flush=True)
    policy["models"]={n:{k:v.to(t.device) for k,v in m.items()} for n,m in models.items()}
    return policy

def m_oracle(pred,methods,y,base,start,session,rep):
    k=(pred==y[:,None]).any(1)
    vv=[v for n,v in methods.items() if n.startswith("visual_only_")]
    mm=[v for n,v in methods.items() if n.startswith("M")]
    vc=(torch.stack(vv,1)==y[:,None]).any(1)
    mc=(torch.stack(mm,1)==y[:,None]).any(1)
    k3=methods["K3_risk_ridge"]==y
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for g,m in groups.items():
        if not m.any(): continue
        for n,ok in (("K_candidates",k),("K_plus_visual",k|vc),("K_plus_visual_plus_M",k|vc|mc),("K3_plus_M",k3|mc)):
            rows.append({"session":session,"repeat":rep,"experiment":n,"group":g,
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
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; vbanks={}; visual_oracle=[]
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
            xp,y=encode_visual(model,train_ds,None,args.encode_batch,dm.num_workers)
            x=global_view(xp); y=y.to(x.device)
            bst=support_stats(x,ids,y); mbs,tr,bv=metrics(x,y,ids,t,args,seed)
            # Enable gradients ONLY for the existing lightweight C1 fit.
            if args.resume_base:
                nets,anchors,jchosen=restore_base(args.resume_base,x,y,t,args,seed,cfg,out)
            else:
                raise ValueError("K requires completed J base checkpoint")
            candidates=choose_candidates(out)
            policy=lprev.fit_policy(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
            mpolicy=fit_m(xp,y,t,td,tm,nets,anchors,args,seed,tau,candidates,policy,out)
            base_visual=[xp[y==int(i)] for i in ids]
            pool={int(i):x[y==int(i)] for i in ids}
            basepacks={r:base_support(pool,ids,seed+555+r*1009) for r in range(args.repeats)}
            base_classes=[pool[int(i)] for i in ids]
            del pool
        else:
            # Encode union of the matched support indices once, not all novel train data.
            selections={r:support_indices(train_ds,ids,5,seed,r) for r in range(args.repeats)}
            union=sorted(set(i for v in selections.values() for i in v)); lookup={i:j for j,i in enumerate(union)}
            up,uy=encode_visual(model,train_ds,union,args.encode_batch,dm.num_workers)
            ux=global_view(up); uy=uy.to(ux.device)
        # Only encode the new test classes; old test features are eval-only cache.
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        zp,zy=encode_visual(model,test_ds,testix,args.encode_batch,dm.num_workers)
        test_cache.append(zp); label_cache.append(zy.to(zp.device))
        packed=torch.cat(test_cache); z=global_view(packed); targets=torch.cat(label_cache)
        dscore=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            if not session: ss=basepacks.pop(rep); st=bst; classes=base_classes; visual_classes=base_visual
            else:
                ix=torch.as_tensor([lookup[i] for i in selections[rep]],device=ux.device)
                xx,yy=ux[ix],uy[ix]; st=support_stats(xx,ids,yy)
                if not bool((st["count"]==5).all()): raise RuntimeError("Invalid novel shot")
                ss=torch.stack([xx[yy==int(i)] for i in ids]); classes=list(ss)
                vp=up[ix]; visual_classes=[vp[yy==int(i)] for i in ids]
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
            if not session: vbanks[rep]=VisualBank()
            vbanks[rep].add(visual_classes)
            primary=scores[PRIMARY]
            ev=vbanks[rep].evidence(packed,t,td,tm,primary,args)
            feats=make_features(active["whitened"],z,scores,extra,ev,base,start,predicted["K3_risk_ridge"])
            lp=m_predictions(feats,mpolicy,locked=True)
            predicted.update(lp)
            # Score tensors cached only for offline evaluation/reproducibility.\n            # Official scores/labels are never read by fit_m.\n            if SAVE_SCORES:\n                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),\n                    y=targets.cpu().numpy(),primary=feats["s"].cpu().numpy(),\n                    k_scores=feats["ks"].cpu().numpy(),visual_scores=feats["vs"].cpu().numpy(),\n                    k_names=np.array(list(scores)),visual_names=np.array(list(ev["global"])),\n                    raw=feats["raw"].cpu().numpy(),text=feats["text"].cpu().numpy(),\n                    effect=feats["effect"].cpu().numpy(),reliability=feats["rel"].cpu().numpy(),\n                    counts=feats["count"].cpu().numpy(),base=np.int64(base),start=np.int64(start))
            # Standalone all-class visual controls; no extra grid on test.
            for name,sc in ev["global"].items():
                predicted["visual_only_"+name]=sc.argmax(1)
            visual_oracle.extend(m_oracle(pred,predicted,targets,base,start,session,rep))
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
            del ss,classes,proto,visual_classes,ev,lp,feats
            print("M session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        if not session: del x,y,xp,base_visual,base_classes,basepacks
        else: del ux,uy,xx,yy,up,vp
        del z,packed,targets,dscore,train_ds,test_ds,zp,zy
        write_csv(out/"accuracy.csv",rows); write_csv(out/"error_transitions.csv",trans)
        if geo: write_csv(out/"class_geometry.csv",geo)
        write_csv(out/"proxy_constraints.csv",proxies)
        write_csv(out/"oracle_topk.csv",oracle); write_csv(out/"pairwise_oracle.csv",pairs)
        write_csv(out/"gate_switches.csv",gates)
        write_csv(out/"visual_oracle.csv",visual_oracle)
        write_csv(out/"visual_oracle_summary.csv",summarize_oracles(visual_oracle,expected))
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)







def self_test():
    torch.manual_seed(9)
    N,C=21,7
    s=standardized(torch.randn(N,C))
    k=torch.randn(N,4,C); v=torch.randn(N,3,C)
    f={"s":s,"ks":standardized(k),"vs":standardized(v),
       "text":standardized(torch.randn(N,C)),"vision":standardized(torch.randn(N,C)),
       "raw":standardized(torch.randn(N,C)),"effect":torch.randn(N,C)*.2,
       "rel":torch.rand(C),"count":torch.tensor([200.,200.,200.,200.,5.,5.,5.]),
       "base":4,"start":5,"isnovel":(torch.arange(C)>=4).float(),
       "iscurrent":(torch.arange(C)>=5).float(),"k3":k[:,1].argmax(1)}
    y=torch.randint(C,(N,))
    rr=[{"f":f,"y":y,"fit":torch.arange(N)%2==0,"base":4,"session":1,
         "episode":0,"scenario":"random","k_selected":s.argmax(1)}]
    models={mkey(n,r,b):learn(rr,n,r,b) for n in ("M8","M9","M10") for r in RIDGE for b in (False,True)}
    policy={"models":models}
    p=m_predictions(f,policy)
    assert all(x.shape==(N,) for x in p.values())
    for n in ("M8","M9","M10"):
        X,mask,sc,a=pair_features(f,n)
        for key,x in p.items():
            if key.startswith(n+"_"): assert mask.gather(1,x[:,None]).all()
    policy["chosen"]={n:next(k for k in p if k.startswith(n+"_")) for n in FAMILIES}
    policy["chosen"]["selected"]=policy["chosen"]["M10"]
    locked=m_predictions(f,policy,True)
    assert torch.equal(locked["M_selected"],p[policy["chosen"]["selected"]])
    # The same query scored alone must have identical predictions.
    g={k:(v[:1] if torch.is_tensor(v) and k in {"s","ks","vs","text","vision","raw","effect","k3"} else v) for k,v in f.items()}
    single=m_predictions(g,policy,True)
    for n,v in locked.items(): assert torch.equal(v[:1],single[n]),n
    row=eval_row("M_self_test",F.one_hot(locked["M_selected"],C).float(),y,4,5,1,0,"selection",k_method="test")
    assert row["k_method"]=="test"
    print("M1-M10 synthetic checks passed")

def main():
    global SAVE_SCORES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base",help="Completed J transfer_base.pt")
    p.add_argument("--k_run",help="Optional compatible K output directory")
    p.add_argument("--output",default="output/solution_m1_m10")
    p.add_argument("--save_scores",action="store_true",help="Save official logits for offline diagnostics only")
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
