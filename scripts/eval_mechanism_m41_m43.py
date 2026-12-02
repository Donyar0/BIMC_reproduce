"""M41-M43: falsifiable mechanism interventions (diagnostics only).

Extra disjoint train references are privileged information, not legal
5-shot method inputs. Historical reference feature summaries are retained
ONLY for diagnostics; no diagnostic candidate is committed to the bank.
Base full means all fit-partition samples, excluding independent references.
"""
import argparse
import math
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,SOURCES,unit,source_priors,metric_transform,metric_score,
    ordinary_move,validate,write_csv,support_stats,combine_stats,pooled_within,
    calibrated_visual,score_row,repeat_summary,
)
from scripts.eval_m37_risk_calibration import (
    choose_anchor,distribution_probes,choose_candidates,candidate_pool,FIXED,
)
from scripts.eval_mechanism_diagnostics import (
    prepare_probe,risk_for_bank,true_group_risk,strongest_margin,
)
from scripts.eval_discriminative_risk import tangent,log_direction,exp_direction,angular_distance
from scripts.eval_fscil_motivation import class_permutations

ALPHAS=(0.,.25,.5,.75,1.)
FEATURES=("raw_error","linear_white_error","classifier_error",
          "margin_error","boundary_margin_error")


def random_like(x,seed):
    g=torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(x.shape,generator=g,dtype=x.dtype).to(x.device)


def equal_error_random(ref,p,seed):
    """Same spherical distance to reference, independent tangent direction."""
    angle=angular_distance(ref,p)
    direction=unit(tangent(ref,random_like(ref,seed)))
    q=exp_direction(ref,direction*angle[:,None])
    torch.testing.assert_close(angular_distance(ref,q),angle,atol=3e-5,rtol=1e-4)
    return q


def split_reference(x,y,ids,seed,base,cap):
    """Base: fit and reference disjoint. Novel: 5 supports + remaining ref.
    Return reference means from all held-out examples and bounded probes.
    """
    fitx,fity,refs,probes=[],[],[],[]
    perms=class_permutations(x,y,ids,seed,0)
    for cls in ids:
        a=x[perms[int(cls)]]
        if len(a)<6:
            raise ValueError("Need at least six train examples per class")
        n=max(5,len(a)-max(1,len(a)//5)) if base else 5
        fit,ref=a[:n],a[n:]
        fitx.append(fit)
        fity.append(torch.full((len(fit),),int(cls),device=x.device,dtype=torch.long))
        refs.append(unit(ref.mean(0,keepdim=True))[0])
        # Equal probe counts across classes, deterministic cyclic sampling.
        probes.append(ref[torch.arange(cap,device=x.device)%len(ref)])
    return torch.cat(fitx),torch.cat(fity),torch.stack(refs),torch.stack(probes)


def select_five(x,y,ids,seed,rep):
    perms=class_permutations(x,y,ids,seed,rep)
    idx=torch.cat([perms[int(c)][:5] for c in ids])
    return support_stats(x[idx],ids,y[idx])


def contexts(bank,base5,base,start,seed):
    """Shared stratified nested competition sets, identical current prototypes.
    All four contexts use a common query cohort (small pool + current).
    """
    g=torch.Generator(device="cpu").manual_seed(seed)
    dev=bank.device
    b=torch.randperm(base,generator=g).to(dev)
    h=torch.randperm(start-base,generator=g).to(dev)+base
    small=torch.cat((b[:max(1,math.ceil(base*.25))],
                     h[:math.ceil(len(h)*.25)])).sort().values
    cur=torch.arange(start,len(bank),device=dev)
    cohort=torch.cat((small,cur))
    for kind in ("full","five"):
        p=bank.clone()
        if kind=="five":
            p[:base]=base5
        for size in ("small","all"):
            old=small if size=="small" else torch.arange(start,device=dev)
            yield kind,size,torch.cat((old,cur)),cohort,p


def restrict(z,y,ids,cohort):
    mask=torch.isin(y,cohort)
    mapping=torch.full((int(ids.max())+1,),-1,device=y.device,dtype=torch.long)
    mapping[ids]=torch.arange(len(ids),device=y.device)
    target=mapping[y[mask]]
    assert bool((target>=0).all())
    return z[mask],target


def rank_corr(a,b):
    def ranks(v):
        v=np.asarray(v,dtype=float)
        _,inv,cnt=np.unique(v,return_inverse=True,return_counts=True)
        return (np.cumsum(cnt)-(cnt+1)/2)[inv]
    a,b=ranks(a),ranks(b)
    if len(a)<2 or np.std(a)<1e-12 or np.std(b)<1e-12:
        return None
    return float(np.corrcoef(a,b)[0,1])


def m41(z,y,old,raw,nominal,priors,means,counts,cov,W,ref,args,seed,meta):
    """Change only new-class center with fixed covariance, scale and noise.
    Fixed candidate grid for ranking; optimization is evaluated separately.
    """
    start=len(old)
    points=distribution_probes(means,counts,cov,args.probes,seed)
    norm=means[start:].norm(dim=-1,keepdim=True)
    centers={}
    for a in ALPHAS:
        q=exp_direction(raw,a*log_direction(raw,ref))
        centers["reference_%g"%a]=(q,True)
        if a<1:
            centers["equal_error_random_%g"%a]=(equal_error_random(ref,q,seed+1000+int(a*100)),True)
    centers["support"]=(raw,False)
    centers["visual"]=(priors["visual"],False)
    centers["text"]=(priors["text"],False)
    centers["joint"]=(priors["joint"],False)
    centers["calibrated"]=(nominal,False)
    anchor=torch.cat((old,nominal),0)
    base_true=true_group_risk(z,y,anchor,W,start)
    pool=candidate_pool(raw,priors,nominal,True)
    fixed=[("ordinary",nominal),("raw",raw)]+[
        ("candidate_%02d"%i,pool[:,i]) for i in range(pool.shape[1])]
    # Remove identical global banks (candidate directions can duplicate).
    unique=[]
    for label,p in fixed:
        if not any(torch.allclose(p,q,atol=1e-6,rtol=0) for _,q in unique):
            unique.append((label,p))
    true=[true_group_risk(z,y,torch.cat((old,p),0),W,start) for _,p in unique]
    rows,ranking=[],[]
    for label,(center,privileged) in centers.items():
        pp=points.clone()
        pp[start:]+=(center*norm-means[start:])[:,None,:]
        probe=prepare_probe(pp,W)
        values=[risk_for_bank(torch.cat((old,p),0),probe,start) for _,p in unique]
        corr=rank_corr([v[0] for v in values],[v[0] for v in true])
        corr_old=rank_corr([v[1] for v in values],[v[1] for v in true])
        new,detail=choose_candidates(old,raw,nominal,priors,probe,FIXED["adaptive"],args.steps)
        tc,th=true_group_risk(z,y,torch.cat((old,new),0),W,start)
        rows.append({**meta,"center":label,"privileged":privileged,
            "center_error":float((center-ref).square().sum(1).mean()),
            "center_angle_deg":float(angular_distance(center,ref).mean()*180/math.pi),
            "spearman_current":corr,"spearman_history":corr_old,"unique_candidates":len(unique),
            "current_acc_change":100*(base_true[0]-tc),"history_acc_change":100*(base_true[1]-th),
            "overall_acc_change":100*((base_true[0]-tc)*float((y>=start).float().mean())+
                                      (base_true[1]-th)*float((y<start).float().mean())),
            **detail})
        for (name,_),pv,tv in zip(unique,values,true):
            ranking.append({**meta,"center":label,"candidate":name,"privileged":privileged,
                "proxy_current":pv[0],"proxy_history":pv[1],"true_current":tv[0],"true_history":tv[1]})
    return rows,ranking


def pair_metrics(z,y,p,ref,W,c,j):
    """Evaluate fixed pair projected errors and actual multiclass decisions.
    The second moment is implicit through query projections, no matrix fit.
    """
    zz=unit(z@W)
    pp=unit(p@W)
    rr=unit(ref@W)
    e1=zz@(pp[c]-rr[c])
    e2=zz@(pp[j]-rr[j])
    a=float(e1.square().mean())
    b=float(e2.square().mean())
    cross=float(-2*(e1*e2).mean())
    err=float((e1-e2).square().mean())
    assert abs(err-a-b-cross)<2e-6
    ref_margin=zz@(rr[c]-rr[j])
    actual_margin=zz@(pp[c]-pp[j])
    pred=(zz@pp.T).argmax(1)
    binary_pred=torch.where(actual_margin>=0,c,j)
    mask=y==c
    return {"current_projected_error":a,"history_projected_error":b,"interaction":cross,
            "pair_margin_mse":err,"reference_pair_sign_disagree":float(((ref_margin>=0)!=(actual_margin>=0)).float().mean()),
            "pair_binary_acc":100*float((binary_pred==y).float().mean()),
            "pair_multiclass_acc":100*float((pred==y).float().mean()),
            "current_acc":100*float((pred[mask]==y[mask]).float().mean()),
            "history_acc":100*float((pred[~mask]==y[~mask]).float().mean())},pred


def m42(z,y,bank,ref,W,old_ids,base,start,args,seed,meta):
    """2x2 oracle correction for matched rivals, plus equal-error direction.
    Pair selected on frozen anchor scores in the smallest shared old pool.
    """
    rows=[]
    wp=unit(bank@W)
    for c in range(start,len(bank)):
        for group,pool in (("base",old_ids[old_ids<base]),("past_novel",old_ids[old_ids>=base])):
            if not len(pool):
                continue
            # Top actual prototype similarity, never choose based on test labels.
            j=int(pool[(wp[pool]@wp[c]).argmax()])
            mask=(y==c)|(y==j)
            if not (y==c).any() or not (y==j).any():
                continue
            zz,yy=z[mask],y[mask]
            ref0=ref[[c,j]]
            p0=bank[[c,j]]
            rand=equal_error_random(ref0,p0,seed+101*c+37*j)
            arms={"neither":(p0[0],p0[1]),"current_only":(ref0[0],p0[1]),
                  "history_only":(p0[0],ref0[1]),"both":(ref0[0],ref0[1]),
                  "random_current":(rand[0],p0[1]),"random_both":(rand[0],rand[1])}
            baseline,original=pair_metrics(zz,yy,bank,ref,W,c,j)
            for arm,(pc,pj) in arms.items():
                p=bank.clone()
                p[c],p[j]=pc,pj
                metrics,pred=pair_metrics(zz,yy,p,ref,W,c,j)
                good0,good1=original==yy,pred==yy
                rows.append({**meta,"current_id_local":c,"history_id_local":j,
                    "history_group":group,"arm":arm,"n":len(yy),
                    "current_raw_error":float((pc-ref0[0]).square().sum()),
                    "history_raw_error":float((pj-ref0[1]).square().sum()),
                    "baseline_interaction":baseline["interaction"],
                    "baseline_pair_margin_mse":baseline["pair_margin_mse"],
                    "pair_margin_mse_change":metrics["pair_margin_mse"]-baseline["pair_margin_mse"],
                    "pair_acc_change":metrics["pair_multiclass_acc"]-baseline["pair_multiclass_acc"],
                    "broken":int((good0&~good1).sum()),"corrected":int((~good0&good1).sum()),
                    **metrics})
    return rows


def error_features(bank,ref,W,ref_points,start):
    """All diagnostic predictors computed on independent TRAIN references,
    never on the final evaluation queries. Reference is not Bayes optimal.
    Linear-white distance scaled by transform RMS for metric comparability.
    """
    a,b=bank[start:],ref[start:]
    d=a-b
    linear=(d@W).square().sum(1).mean()/W.square().sum().mul(1/len(W)).clamp_min(1e-12)
    n,s,dim=ref_points.shape
    z=ref_points.reshape(n*s,dim)
    labels=torch.arange(n,device=z.device).repeat_interleave(s)
    m0,_=strongest_margin(metric_score(z,ref,W),labels)
    m1,_=strongest_margin(metric_score(z,bank,W),labels)
    # Fixed width chosen a priori, normalized to avoid changing total mass.
    weights=torch.exp(-m0.abs()/.02)
    e=(m1-m0).square()
    # Current-class probes only; history risk reported separately in outcomes.
    mask=labels>=start
    return {"raw_error":float(d.square().sum(1).mean()),
        "linear_white_error":float(linear),
        "classifier_error":float((unit(a@W)-unit(b@W)).square().sum(1).mean()),
        "margin_error":float(e[mask].mean()),
        "boundary_margin_error":float((e[mask]*weights[mask]).sum()/weights[mask].sum().clamp_min(1e-12))}


def m43(z,y,old,raw,nominal,priors,ref,ref_points,W,meta):
    start=len(old)
    pool=candidate_pool(raw,priors,nominal,True)
    anchor=torch.cat((old,nominal),0)
    feat0=error_features(anchor,ref,W,ref_points,start)
    t0,h0=true_group_risk(z,y,anchor,W,start)
    rows=[]
    candidates=[("ordinary",nominal),("raw",raw)]+[
        ("candidate_%02d"%i,pool[:,i]) for i in range(pool.shape[1])]
    unique=[]
    for name,p in candidates:
        if not any(torch.allclose(p,q,atol=1e-6,rtol=0) for _,q in unique):
            unique.append((name,p))
    for name,p in unique:
        bank=torch.cat((old,p),0)
        features=error_features(bank,ref,W,ref_points,start)
        tc,th=true_group_risk(z,y,bank,W,start)
        rows.append({**meta,"candidate":name,"current_error_change":tc-t0,
            "history_error_change":th-h0,**features,
            **{k+"_change":features[k]-feat0[k] for k in FEATURES}})
    return rows


def base_validation(x,y,t,way,args,seed,tau,anchors):
    """Disjoint base-only supports, reference features and held-out queries.
    Fit scalar predictors later, without official test labels. Pseudo classes
    and episode draws differ from official novel classes.
    """
    n=len(t)
    nb=max(2,min(n-1,int(.6*n)))
    rows=[]
    for ep in range(args.val_episodes):
        g=torch.Generator(device="cpu").manual_seed(seed+43001+ep)
        order=torch.randperm(n,generator=g).tolist()
        fitx,fity,means,refs,points,queries,labels=[],[],[],[],[],[],[]
        for i,cls in enumerate(order):
            a=x[y==cls]
            if len(a)<8:
                raise ValueError("Base validation requires >=8 fit examples per class")
            perm=torch.randperm(len(a),generator=g).to(x.device)
            a=a[perm]
            qn=min(20,max(1,(len(a)-5)//3))
            rn=min(32,max(1,(len(a)-5-qn)//2))
            q,r,fit=a[:qn],a[qn:qn+rn],a[qn+rn:]
            if i>=nb:
                fit=fit[:5]
            else:
                fitx.append(fit)
                fity.append(torch.full((len(fit),),i,device=x.device,dtype=torch.long))
            means.append(fit.mean(0))
            refs.append(unit(r.mean(0,keepdim=True))[0])
            points.append(r[torch.arange(args.ref_probes,device=x.device)%len(r)])
            queries.append(q)
            labels.append(torch.full((len(q),),i,device=x.device,dtype=torch.long))
        raw=unit(torch.stack(means))
        ref=torch.stack(refs)
        points=torch.stack(points)
        cov=pooled_within(support_stats(torch.cat(fitx),range(nb),torch.cat(fity)))
        W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
        banks={m:raw[:nb].clone() for m in METRICS}
        start=nb
        for end in list(range(nb+way,n,way))+[n]:
            z,yy=torch.cat(queries[:end]),torch.cat(labels[:end])
            priors=source_priors(raw[:end],t[order][:end],nb,start,tau)
            for metric,w in W.items():
                source,alpha=anchors[metric]
                nominal=ordinary_move(raw[start:end],priors[source],alpha)
                old=banks[metric]
                meta={"episode":ep,"session":start,"metric":metric,
                      "base_kind":"full","competition":"all","split":"base_validation"}
                rows.extend(m43(z,yy,old,raw[start:end],nominal,priors,ref[:end],points[:end],w,meta))
                banks[metric]=torch.cat((old,nominal),0)
            start=end
        print("M43 base diagnostic validation",ep+1,"/",args.val_episodes,flush=True)
    return rows


def fit_predictors(train,test):
    """One scalar slope through origin per feature and metric.
    Fit on base validation only; assess leave-one-episode-out and test.
    No selection on test. Features need independent reference data: not a
    deployable classifier, only comparison of explanatory metrics.
    """
    outputs=[]
    def fit(a,key):
        xx=np.array([r[key+"_change"] for r in a])
        yy=np.array([r["current_error_change"] for r in a])
        return float((xx*yy).sum()/max((xx*xx).sum(),1e-15))
    def evaluate(a,coef,key,meta):
        if not a:
            return
        x=np.array([r[key+"_change"] for r in a])
        y=np.array([r["current_error_change"] for r in a])
        p=coef*x
        mask=(np.abs(y)>1e-8)&(np.abs(p)>1e-8)
        outputs.append({**meta,"feature":key,"slope":coef,"n":len(a),
            "spearman":rank_corr(p,y),"mae":float(np.abs(p-y).mean()),
            "zero_predictor_mae":float(np.abs(y).mean()),
            "sign_agreement":float((np.sign(p[mask])==np.sign(y[mask])).mean()) if mask.any() else None,
            "nonzero_sign_n":int(mask.sum())})
    for metric in METRICS:
        a=[r for r in train if r["metric"]==metric]
        b=[r for r in test if r["metric"]==metric]
        for key in FEATURES:
            for ep in sorted(set(r["episode"] for r in a)):
                fitrows=[r for r in a if r["episode"]!=ep]
                if fitrows:
                    evaluate([r for r in a if r["episode"]==ep],fit(fitrows,key),key,
                             {"metric":metric,"split":"base_LOEO","episode":ep})
            if a:
                coef=fit(a,key)
                for kind in ("full","five"):
                    for comp in ("small","all"):
                        evaluate([r for r in b if r["base_kind"]==kind and r["competition"]==comp],
                            coef,key,{"metric":metric,"split":"official_test_diagnostic",
                                      "base_kind":kind,"competition":comp})
    return outputs


@torch.no_grad()
def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed)
    set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg)
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    suites=set(args.suite.split(","))
    if not suites or not suites<={"m41","m42","m43"}:
        raise ValueError("Invalid suite")
    base=len(dm.class_index_in_task[0])
    expected=len(dm.class_index_in_task)
    if expected<2:
        raise ValueError("Need incremental sessions")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nDIAGNOSTIC ONLY: base fit excludes 20% reference; extra novel references retained only for diagnosis.\n",encoding="utf-8")
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    tau=float(cfg.TRAINER.BiMC.TAU)
    beta=float(cfg.DATASET.BETA)
    histories={rep:[] for rep in range(args.repeats)}
    refs={rep:[] for rep in histories}
    points={rep:[] for rep in histories}
    lowstats={}
    banks={}
    ts=[]
    r41,rank41,r42,r43,val43,acc=[],[],[],[],[],[]
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids)
        start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class IDs")
        names=np.asarray(dm.class_names)[ids]
        tf,_=model.inference_text_feature(names,dm.template,start)
        _,_,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*tf.float()+lam*dp.float())
        t=torch.cat(ts)
        loader=dm.get_dataloader(session,source="train",mode="test",accumulate_past=False)
        x,y,_=model.inference_all_img_feature(loader,start)
        x=unit(x)
        y=y.to(x.device).long().reshape(-1)
        if session==0:
            bx,by,bref,bpoints=split_reference(x,y,ids,seed,True,args.ref_probes)
            base_stats=support_stats(bx,ids,by)
            cov=pooled_within(base_stats)
            W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
            selected,val=validate(bx,by,t,seed,len(dm.class_index_in_task[1]),args,tau)
            anchors=choose_anchor(selected,val)
            write_csv(out/"ordinary_validation.csv",val)
            (out/"selected.json").write_text(json.dumps({"anchors":anchors,
                "base_reference_disjoint":True,"diagnostic_only":True},indent=2),encoding="utf-8")
            if "m43" in suites:
                val43=base_validation(bx,by,t,len(dm.class_index_in_task[1]),args,seed,tau,anchors)
                write_csv(out/"m43_base_validation.csv",val43)
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image)))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        for rep in range(args.repeats):
            if session==0:
                st=base_stats
                ref,ref_points=bref,bpoints
                lowstats[rep]=select_five(bx,by,ids,seed,rep)
            else:
                sx,sy,ref,ref_points=split_reference(x,y,ids,seed+1000003*rep,False,args.ref_probes)
                st=support_stats(sx,ids,sy)
                del sx,sy
            histories[rep].append(st)
            refs[rep].append(ref)
            points[rep].append(ref_points)
            allref=torch.cat(refs[rep])
            allpoints=torch.cat(points[rep])
            stats=combine_stats(histories[rep])
            means=stats["sum"]/stats["count"][:,None]
            counts=stats["count"]
            raw=unit(means)
            low=lowstats[rep]
            lowmean=low["sum"]/low["count"][:,None]
            base5=unit(lowmean)
            v=calibrated_visual(raw,base,cfg,model)
            bimc=unit(beta*t+(1-beta)*v)
            # True BiMC-style core, no ensemble. Base diagnostic fit split.
            acc.append(score_row("bimc_core_fit_split",z@bimc.T,targets,base,start,session,rep,"novel_5",variant="fixed"))
            for metric,w in W.items():
                key=(rep,metric)
                if not session:
                    banks[key]=raw.clone()
                    acc.append(score_row("ordinary_"+metric,metric_score(z,raw,w),targets,base,start,session,rep,"novel_5",variant="fixed"))
                    continue
                source,alpha=anchors[metric]
                priors=source_priors(raw,t,base,start,tau)
                nominal=ordinary_move(raw[start:],priors[source],alpha)
                old=banks[key]
                anchor=torch.cat((old,nominal),0)
                banks[key]=anchor
                acc.append(score_row("ordinary_"+metric,metric_score(z,anchor,w),targets,base,start,session,rep,"novel_5",variant="fixed"))
                for kind,comp,ids2,cohort,p in contexts(anchor,base5,base,start,seed+7919*rep+session):
                    zz2,yy2=restrict(z,targets,ids2,cohort)
                    nold=len(ids2)-len(nominal)
                    old2=p[ids2[:nold]]
                    m=means.clone()
                    k=counts.clone()
                    if kind=="five":
                        m[:base],k[:base]=lowmean,low["count"]
                    rr=allref[ids2]
                    rp=allpoints[ids2]
                    meta={"session":session,"repeat":rep,"metric":metric,"base_kind":kind,
                          "competition":comp,"old_count":nold,"cohort_n":len(yy2),"anchor":source,"alpha":alpha}
                    noise=seed+1009*rep+session
                    if "m41" in suites:
                        a,b=m41(zz2,yy2,old2,raw[start:],nominal,priors,m[ids2],k[ids2],
                                cov,w,ref,args,noise,meta)
                        r41.extend(a)
                        rank41.extend(b)
                    if "m42" in suites:
                        # Rival pools are restricted to common query cohort.
                        small_global=cohort[cohort<start]
                        local=torch.searchsorted(ids2,small_global)
                        local_base=int((ids2<base).sum())
                        for bank_kind in ("ordinary","bimc_core"):
                            if bank_kind=="ordinary":
                                bank2=p[ids2]
                            else:
                                pb=bimc.clone()
                                if kind=="five":
                                    pb[:base]=unit(beta*t[:base]+(1-beta)*base5)
                                bank2=pb[ids2]
                            r42.extend(m42(zz2,yy2,bank2,rr,w,local,local_base,nold,args,noise,
                                {**meta,"bank":bank_kind}))
                    if "m43" in suites:
                        r43.extend(m43(zz2,yy2,old2,raw[start:],nominal,priors,rr,rp,w,
                                       {**meta,"split":"official_test_diagnostic"}))
            print("M41-M43 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        write_csv(out/"accuracy.csv",acc)
        summary,agg=repeat_summary(acc,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"m41_center_intervention.csv",r41)
        write_csv(out/"m41_candidate_ranks.csv",rank41)
        write_csv(out/"m42_pair_factorial.csv",r42)
        write_csv(out/"m43_candidate_errors.csv",r43)
        if val43 and r43:
            write_csv(out/"m43_predictor_evaluation.csv",fit_predictors(val43,r43))
        del x,y,z,targets,zz,yy,loader
        if session==0:
            del bx,by
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(41)
    n,d,base,start=9,12,5,7
    raw=unit(torch.randn(n,d))
    ref=unit(raw+.1*torch.randn_like(raw))
    rand=equal_error_random(ref,raw,41)
    torch.testing.assert_close(angular_distance(ref,raw),angular_distance(ref,rand),atol=3e-5,rtol=1e-4)
    z=unit(torch.randn(90,d))
    y=torch.arange(90)%n
    W=torch.eye(d)
    args=argparse.Namespace(probes=8,steps=1)
    priors=source_priors(raw,unit(torch.randn_like(raw)),base,start,16.)
    nominal=ordinary_move(raw[start:],priors["joint"],.2)
    rows,ranks=m41(z,y,raw[:start],raw[start:],nominal,priors,raw*.8,
        torch.tensor([100.]*base+[5.]*(n-base)),torch.eye(d)*.03,W,ref[start:],args,41,{})
    assert len(rows)==14 and ranks
    arms=m42(z,y,raw,ref,W,torch.arange(start),base,start,args,41,{})
    assert all(abs(r["pair_margin_mse"])<1e-6 for r in arms if r["arm"]=="both")
    pts=unit(torch.randn(n*8,d)).reshape(n,8,d)
    rows=m43(z,y,raw[:start],raw[start:],nominal,priors,ref,pts,W,{})
    assert all(abs(rows[0][k+"_change"])<1e-7 for k in FEATURES)
    assert len(list(contexts(raw,raw[:base],base,start,41)))==4
    print("M41-M43 synthetic checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="m41,m42,m43")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--probes",type=int,default=64)
    p.add_argument("--ref_probes",type=int,default=32)
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--output",default="output/mechanism_m41_m43")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes,args.ref_probes,args.steps)<1 or args.probes<2 or args.probes%2 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
