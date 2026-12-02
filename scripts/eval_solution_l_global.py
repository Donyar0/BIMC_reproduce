"""L global: fast frozen-CLIP screening on miniImageNet.
L1 fixed base-text relative representation (CODER-inspired, not reproduction).
L3 fixed-dictionary probability matching (TIP-X-inspired class averages).
L6 calibration margin corroboration; L7 separate parallel/orthogonal
corrections; L8 local diagonal regularized pairwise LDA/ridge direction.
No additional image encoding beyond K, no new backbone or C1 fitting.
No historical individual features in persistent L state; only class summaries.
All grid decisions locked on base pseudo selection; audit not used for choice.
Official test labels only record diagnostic and accuracy results.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_k0_k4 as kprev
from scripts.eval_solution_k0_k4 import (
    j,unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    encode_dataset,total_cov,shrink_cov,covariance_scores,description_scores,
    masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
    fusion,weights,split_base,desc_pack,sample_support,eval_row,base_support,
    metric_bank,metrics,transfer,restore_base,transitions,standardized,
    ridge_scores,hprev,gprev,fprev,PRIMARY,choose_candidates,collect_scores,
    gate_features,apply_policy,error_counts,diagnostics,summarize_oracles,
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

FAMILIES=("L1","L3","L6","L7","L8")
TOPS=(2,3)
STRENGTHS=(.25,.5,1.,2.)
TEMPS=(.03,.07)
PROJECTIONS=((0.,1.),(.5,1.),(1.,0.),(1.,.5),(1.5,.5))
SHRINK=(.25,.75)
# Confidence protection: only consider cases in which the top two primary
# logits differ by at most the indicated per-query standardized margin.
CAPS=(.10,.25,.50,float("inf"))

def append(old,new):
    return new if old is None else torch.cat((old,new),0)

class LState(kprev.KState):
    def __init__(self,mb,anchor,args,seed,metric):
        super().__init__(mb,anchor,args,seed,metric)
        self.dictionary=None
        self.sem=None
        self.probs={}
        self.var=None
        self.base_var=None
    @torch.no_grad()
    def update(self,ss,raw,t,proto,classes,base):
        proxy=super().update(ss,raw,t,proto,classes,base)
        if self.metric!="whitened": return proxy
        # Fixed dictionary: base text only, so cached historical class
        # response means remain comparable after novel classes arrive.
        if self.dictionary is None:
            self.dictionary=unit(t.float())
        W=self.mb["W"]
        sem=[]; var=[]; probs={tau:[] for tau in TEMPS}
        for x in classes:
            rel=unit(x.float())@self.dictionary.T
            rel_center=rel-rel.mean(1,keepdim=True)
            sem.append(unit(rel_center).mean(0))
            for tau in TEMPS: probs[tau].append((rel/tau).softmax(1).mean(0))
            a=unit(x@W)
            var.append((a-a.mean(0)).square().mean(0))
        vv=torch.stack(var)
        self.sem=append(self.sem,torch.stack(sem))
        self.var=append(self.var,vv)
        if self.base_var is None:
            self.base_var=vv.mean(0).clamp_min(1e-7)
        for tau in TEMPS: self.probs[tau]=append(self.probs.get(tau),torch.stack(probs[tau]))
        return proxy

def gather(s,idx):
    return s.gather(1,idx)

@torch.no_grad()
def direction_projections(raw,cal,text,rivals=4):
    """Orthogonal projection in the actual scoring space.
    Use raw classifier weights, and transformed text rival directions.
    Recompute on currently seen classes, without historical samples.
    """
    delta=cal-raw
    C=len(raw)
    sim=.5*(raw@raw.T+text@text.T)
    sim.fill_diagonal_(-float("inf"))
    ix=sim.topk(min(rivals,C-1),1).indices
    mat=torch.cat((unit(raw[:,None]-raw[ix]),unit(text[:,None]-text[ix])),1)
    _,sv,U=torch.linalg.svd(mat,full_matrices=False)
    valid=sv>sv[:,:1].clamp_min(1e-8)*1e-4
    parallel=torch.einsum("cr,crd->cd",torch.einsum("cd,crd->cr",delta,U)*valid,U)
    return parallel,delta-parallel

@torch.no_grad()
def local_pair(q,means,var,base_var,idx,shrink):
    """Equal-prior two-class diagonal covariance discriminant.
    On each query, first shortlist item is the reference. Each remaining
    candidate uses its own local pooled within-class variance. Historical
    class means and diagonal variances are sufficient. This is not a full
    covariance solver or separately trained local network.
    """
    a=idx[:,:1]
    b=idx
    va=var[a]; vb=var[b]
    cov=(1-shrink)*.5*(va+vb)+shrink*base_var[None,None]
    cov=cov+.1*base_var.mean()+1e-7
    ma=means[a]; mb=means[b]
    w=(mb-ma)/cov
    # Normalize by projected within-class variance; positive favors b.
    margin=((q[:,None]-.5*(ma+mb))*w).sum(-1)
    scale=(w.square()*cov).sum(-1).sqrt().clamp_min(1e-6)
    return (margin/scale).clamp(-10,10)

@torch.no_grad()
def l_evidence(state,z,t,primary):
    W=state.mb["W"]; b=state.bank
    q=unit(z@W)
    rel=unit(z.float())@state.dictionary.T
    sem=unit(rel-rel.mean(1,keepdim=True))@unit(state.sem).T
    evidence={"L1_sem":standardized(sem)}
    for tau in TEMPS:
        logp=(rel/tau).log_softmax(1)
        prob=logp.exp()
        logbank=state.probs[tau].clamp_min(1e-8).log()
        # Negative KL(query || class mean); query entropy is common to c.
        evidence["L3_tau%g"%tau]=standardized(prob@logbank.T)
    raw=q@b["p_raw"].T
    cal=q@b["p_C1"].T
    text=standardized(unit(z)@unit(t).T)
    visual=standardized(q@b["raw"].T)
    # Use the same scaling for both raw and calibrated margin, so the
    # difference actually corresponds to the prototype correction.
    scale=cal.std(1,keepdim=True,unbiased=False).clamp_min(1e-6)
    effect=(cal-raw)/scale
    features={"effect":effect,"text":text,"visual":visual,
              "raw":raw/scale,"sem":evidence["L1_sem"],"q":q,
              "means":state.linear.means,"var":state.var,"base_var":state.base_var}
    tw=unit(unit(t)@W)
    para,ortho=direction_projections(b["p_raw"],b["p_C1"],tw)
    # Keep D4 identical across all L7 variants.
    rec=hprev.reconstruction(q,b,state.args)
    for a,c in PROJECTIONS:
        p=unit(b["p_raw"]+a*para+c*ortho)
        evidence["L7_p%g_o%g"%(a,c)]=standardized(q@p.T+j.D4*rec)
    return evidence,features

def cap_name(v):
    return "inf" if math.isinf(v) else "%g"%v

@torch.no_grad()
def l_predictions(primary,evidence,features):
    """All candidates include primary top-1; switching only within
    shortlist, and no batch-dependent normalization or test fitting.
    """
    s=standardized(primary)
    out={"primary":s.argmax(1)}
    for top in TOPS:
        idx=s.topk(min(top,s.shape[1]),1).indices
        ref=idx[:,0]
        pri=gather(s,idx)
        margin=pri[:,0]-pri[:,1]
        # Differences are candidate minus reference.
        def diff(v):
            a=gather(v,idx)
            return a-a[:,:1]
        signals={n:diff(v) for n,v in evidence.items() if n.startswith(("L1","L3"))}
        e=diff(features["effect"])
        txt=diff(features["text"])
        vis=diff(features["visual"])
        raw=diff(features["raw"])
        # Corroboration: discount favorable calibration change if text
        # and raw visual evidence both disagree, reward reverse switch
        # if both support it. Separate unverified correction from raw gap.
        agree=(.5*(txt.tanh()+vis.tanh()))
        corroborated=e*agree*e.sign()
        signals["L6_corroborate"]=.5*agree+.5*corroborated.tanh()
        signals["L6_raw_control"]=raw.tanh()
        for n,v in evidence.items():
            if n.startswith("L7"):
                # Replacement direction relative to exact primary score.
                signals[n]=diff(v)-diff(s)
        for shrink in SHRINK:
            signals["L8_shrink%g"%shrink]=local_pair(features["q"],features["means"],features["var"],features["base_var"],idx,shrink).tanh()
        # Shared strength and confidence grid across datasets and methods.
        for n,v in signals.items():
            for a in STRENGTHS:
                p=idx.gather(1,(pri+a*v).argmax(1,keepdim=True)).flatten()
                for cap in CAPS:
                    name="%s_t%d_a%g_m%s"%(n,top,a,cap_name(cap))
                    out[name]=torch.where(margin<=cap,p,ref)
    return out

@torch.no_grad()
def pseudo_l(pools,queries,fit,novel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed,candidates,episodes):
    rows=[]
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
        state=LState(mb["whitened"],anchors["whitened"],args,seed,"whitened")
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None
        for session,ids in enumerate([old]+groups):
            if not session: ss=base_support(pools,ids,seed+ep*1009+555); raw=bv; classes=[pools[i] for i in ids]
            else: ss,_=sample_support(pools,ids,g); raw=unit(ss.mean(1)); classes=list(ss)
            proto,_=transfer(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets,oldv,oldt,not session,args)
            # Independent held-out query IDs, same partition as K threshold selection.
            qq=[queries[i][1::2] for i in ids]
            qs.extend(qq)
            ys.extend(torch.full((len(a),),offset+h,device=t.device,dtype=torch.long) for h,a in enumerate(qq))
            seen.extend(ids)
            state.update(ss,raw,t[ids],proto,classes,len(old))
            q=torch.cat(qs); y=torch.cat(ys)
            sc=state.scores(q,["C1_D4"])["C1_D4"]
            ev,fe=l_evidence(state,q,t[seen],sc)
            pp=l_predictions(sc,ev,fe)
            # Batch all predictions for fast GPU counting, transfer metrics once.
            names=list(pp); p=torch.stack(list(pp.values()),1)
            ok=p==y[:,None]
            a=y<len(old); b=~a
            acc=100*ok.float().mean(0)
            ba=100*ok[a].float().mean(0)
            na=100*ok[b].float().mean(0) if b.any() else torch.full_like(ba,float("nan"))
            hh=2*ba*na/(ba+na).clamp_min(1e-8)
            vals=torch.stack((acc,ba,na,hh),1).cpu().tolist()
            for n,v in zip(names,vals):
                rows.append({"method":n,"episode":ep,"session":session,"scenario":scenario,
                             "acc":v[0],"base_acc":v[1],"novel_acc":v[2],"H":v[3]})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("L pseudo episode",ep+1,"/",episodes,flush=True)
    return rows

def aggregate_l(rows):
    by={}
    for r in rows: by.setdefault((r["method"],r["episode"]),[]).append(r)
    primary={ep:np.mean([r["acc"] for r in v]) for (n,ep),v in by.items() if n=="primary"}
    res={}
    for (n,ep),rr in by.items():
        acc=float(np.mean([r["acc"] for r in rr]))
        h=float(np.mean([r["H"] for r in rr if math.isfinite(r["H"])]))
        res.setdefault(n,[]).append((acc,h,acc-primary[ep]))
    out=[]
    for n,v in res.items():
        a=np.asarray(v)
        out.append({"method":n,"A_avg":float(a[:,0].mean()),"H_avg":float(a[:,1].mean()),
                    "gain_std":float(a[:,2].std()),"selection_score":float(a[:,0].mean()-.5*a[:,2].std())})
    return out

@torch.no_grad()
def fit_l(x,y,t,desc,mask,nets,anchors,args,seed,tau,candidates,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=x.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    rr=pseudo_l(pools,queries,fit,sel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+2003,candidates,3)
    selrows=aggregate_l(rr)
    ref=next(r for r in selrows if r["method"]=="primary")
    chosen={}
    for f in FAMILIES:
        win=max((r for r in selrows if r["method"].startswith(f+"_")),key=lambda r:(r["selection_score"],r["H_avg"]))
        chosen[f]=win["method"] if win["selection_score"]>ref["selection_score"] else "primary"
    best=max(selrows,key=lambda r:(r["selection_score"],r["H_avg"]))
    chosen["selected"]=best["method"] if best["selection_score"]>ref["selection_score"] else "primary"
    write_csv(out/"L_selection.csv",selrows)
    au=aggregate_l(pseudo_l(pools,queries,fit,audit,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+3007,candidates,3))
    write_csv(out/"L_audit.csv",au)
    (out/"L_selected.json").write_text(json.dumps(chosen,indent=2))
    print("L locked:",chosen,flush=True)
    return chosen

# K policy is refitted by the original closed-form routine, unless a
# compatible K run is explicitly supplied. Path is outside J args so the
# J restore function continues to validate original settings exactly.
K_RUN=None
def fit_policy(x,y,t,desc,mask,nets,anchors,args,seed,tau,candidates,out):
    if K_RUN is None:
        return kprev.fit_policy(x,y,t,desc,mask,nets,anchors,args,seed,tau,candidates,out)
    kr=K_RUN
    old=json.loads((kr/"candidate_set.json").read_text())
    if old!=candidates: raise ValueError("K candidate set mismatch")
    oldcfg,oldtxt=(kr/"config.txt").read_text().rsplit("\n",1)
    newcfg=(out/"config.txt").read_text().rsplit("\n",1)[0]
    if oldcfg!=newcfg: raise ValueError("K dataset/trainer mismatch")
    oldargs=ast.literal_eval(oldtxt)
    for key,value in vars(args).items():
        if key not in {"output","resume_base","self_test","encode_batch","query_chunk"} and oldargs.get(key)!=value:
            raise ValueError("K argument mismatch: "+key)
    # Require identical J checkpoint bytes, not just the same architecture.
    import hashlib
    def sha(path):
        h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
        return h.digest()
    if sha(kr/"transfer_base.pt")!=sha(out/"transfer_base.pt"):
        raise ValueError("K used a different J base checkpoint")
    policy=torch.load(kr/"K_gate.pt",map_location="cpu")
    for n in ("K3_risk_ridge","K4_balanced_risk"):
        policy[n]={key:v.to(x.device) for key,v in policy[n].items()}
    print("Restored K policy:",kr,flush=True)
    return policy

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
                raise ValueError("L requires completed J base checkpoint")
            candidates=choose_candidates(out)
            policy=fit_policy(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
            chosen_l=fit_l(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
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
                if not session: states[k]=LState(mb,anchors[m],args,seed,m)
                state=states[k]
                proxy=state.update(ss,raw,t[start:],proto,classes,base)
                proxies.append({"session":session,"repeat":rep,"metric":m,**proxy})
                active[m]=state
            scores,extra=collect_scores(active,z,t,base,start,candidates)
            xxfeat,pred,valid=gate_features(scores,extra,base,start)
            predicted=apply_policy(scores,xxfeat,pred,valid,policy)
            ls,features=l_evidence(active["whitened"],z,t,scores[PRIMARY])
            lp=l_predictions(scores[PRIMARY],ls,features)
            for family,key in chosen_l.items():
                if family!="selected": predicted[family+"_locked"]=lp[key]
            predicted["L_selected"]=lp[chosen_l["selected"]]
            # Retain all candidate configurations as explicitly exploratory rows.
            # Do not use official test results to select grid points.\n            # Locked family choices and primary control only.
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
            # K oracle remains a control; L reranking changes only shortlist members.
            oo,pa=diagnostics(scores,pred,targets,base,start)
            oracle.extend({"session":session,"repeat":rep,**r} for r in oo)
            pairs.extend({"session":session,"repeat":rep,**r} for r in pa)
            # Save per-sample predictions only for offline diagnosis, never fit on these.
            np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,rep)),
                                y=targets.cpu().numpy(),names=np.array(list(scores)),
                                pred=pred.cpu().numpy(),
                                policy_names=np.array(list(predicted)),
                                policy_pred=torch.stack(list(predicted.values()),1).cpu().numpy())
            del scores,extra,xxfeat,pred,valid,predicted,ls,features,lp
            del ss,classes,proto
            print("L session",session,"repeat",rep+1,"/",args.repeats,flush=True)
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
    torch.manual_seed(4)
    q=unit(torch.randn(7,12)); raw=unit(torch.randn(5,12)); cal=unit(raw+.1*torch.randn_like(raw)); text=unit(torch.randn_like(raw))
    pa,pe=direction_projections(raw,cal,text)
    torch.testing.assert_close(pa+pe,cal-raw)
    assert float((pa*pe).sum(1).abs().max())<1e-5
    primary=q@raw.T
    ev={"L1_sem":torch.randn_like(primary),"L3_tau0.03":torch.randn_like(primary),"L7_p0_o1":torch.randn_like(primary)}
    fe={"effect":torch.randn_like(primary),"text":torch.randn_like(primary),"visual":torch.randn_like(primary),
        "raw":primary,"q":q,"means":raw,"var":torch.rand_like(raw),"base_var":torch.rand(12)}
    pp=l_predictions(primary,ev,fe)
    for n,p in pp.items():
        assert p.shape==(7,)
        assert ((primary.topk(3,1).indices==p[:,None]).any(1)).all()
        if n!="primary" and "_t2_" in n: assert ((primary.topk(2,1).indices==p[:,None]).any(1)).all()
    idx=primary.topk(2,1).indices
    v=local_pair(q,raw,fe["var"],fe["base_var"],idx,.75)
    assert torch.isfinite(v).all()
    torch.testing.assert_close(v[:,0],torch.zeros(7))
    # Pair reversal must negate margin for the same two classes.
    rev=local_pair(q,raw,fe["var"],fe["base_var"],idx.flip(1),.75)
    torch.testing.assert_close(v[:,1],-rev[:,1])
    row=eval_row("L_self_test",F.one_hot(pp["primary"],5).float(),torch.arange(7)%5,3,3,1,0,"selection",k_method="test")
    assert row["k_method"]=="test"
    print("L global synthetic checks passed")

def main():
    global K_RUN
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base",help="Completed J transfer_base.pt")
    p.add_argument("--k_run",help="Optional compatible K output directory")
    p.add_argument("--output",default="output/solution_l_global")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.resume_base: p.error("--resume_base required")
    path=Path(args.resume_base).expanduser().resolve()
    if not path.is_file(): p.error("Checkpoint not found: "+str(path))
    K_RUN=Path(args.k_run).expanduser().resolve() if args.k_run else None
    saved=ast.literal_eval((path.parent/"config.txt").read_text().rsplit("\n",1)[1])
    saved.update({"resume_base":str(path),"output":args.output,"self_test":False})
    run(argparse.Namespace(**saved))

if __name__=="__main__":
    main()
