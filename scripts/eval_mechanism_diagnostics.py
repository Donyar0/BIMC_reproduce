"""M38-M40: mechanism diagnostics, not a new FSCIL method.

M38 exact sample-level score/decision transitions on fixed old banks.
M39 factorial interventions: base prototype sample size, metric statistics,
    number of old competitors, with a shared query cohort.
M40 fixed-noise intervention on the risk-distribution center.
Independent reference features come from the current TRAIN split outside
the support set. Oracle/reference arms are diagnostic only, never committed.
"""
import argparse
import csv
import gzip
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_m37_risk_calibration import (
    METRICS,SOURCES,FIXED,choose_candidates,choose_anchor,distribution_probes,
    candidate_pool,risk_values,
)
from scripts.eval_margin_calibration import (
    source_priors,metric_transform,metric_score,ordinary_move,validate,
    unit,rates,write_csv,covariance_scores,description_scores,masked_ensemble,
    support_stats,combine_stats,total_cov,shrink_cov,pooled_within,
    calibrated_visual,score_row,repeat_summary,angular_distance,
)
from scripts.eval_fscil_motivation import class_permutations,select_support


def strongest_margin(score,y):
    row=torch.arange(len(y),device=y.device)
    wrong=score.clone()
    wrong[row,y]=-torch.inf
    rival=wrong.argmax(1)
    return score[row,y]-wrong[row,rival],rival


def group_gap(score,start):
    return score[:,start:].max(1).values-score[:,:start].max(1).values


def transition_tensors(s0,s1,y,start):
    """Exact score identity, including change in identity of strongest rival."""
    row=torch.arange(len(y),device=y.device)
    m0,j0=strongest_margin(s0,y)
    m1,j1=strongest_margin(s1,y)
    pred0,pred1=s0.argmax(1),s1.argmax(1)
    own=s1[row,y]-s0[row,y]
    fixed=s1[row,j0]-s0[row,j0]
    switch=s1[row,j1]-s1[row,j0]
    torch.testing.assert_close(m1-m0,own-fixed-switch,atol=2e-6,rtol=1e-4)
    d0,d1=group_gap(s0,start),group_gap(s1,start)
    return {"target":y,"pred_before":pred0,"pred_after":pred1,
        "rival_before":j0,"rival_after":j1,"margin_before":m0,"margin_after":m1,
        "true_score_change":own,"fixed_rival_score_change":fixed,
        "rival_switch_cost":switch,"group_gap_before":d0,"group_gap_after":d1,
        "old_to_current":(pred0<start)&(pred1>=start),
        "current_to_old":(pred0>=start)&(pred1<start),
        "broken":(pred0==y)&(pred1!=y),"corrected":(pred0!=y)&(pred1==y)}


def transition_summary(data,base,start,meta):
    y=data["target"]
    masks={"all":torch.ones_like(y,dtype=torch.bool),"base":y<base,
           "history":y<start,"past_novel":(y>=base)&(y<start),"current":y>=start}
    margins=data["margin_before"]
    # Fixed bins in cosine score units; no threshold fit on official tests.
    bins=[("all",torch.ones_like(y,dtype=torch.bool)),
          ("abs_0_001",margins.abs()<.01),
          ("abs_001_003",(margins.abs()>=.01)&(margins.abs()<.03)),
          ("abs_003_005",(margins.abs()>=.03)&(margins.abs()<.05)),
          ("abs_ge_005",margins.abs()>=.05)]
    rows=[]
    for group,gmask in masks.items():
        for band,bmask in bins:
            mask=gmask&bmask
            if not mask.any():
                continue
            row={**meta,"group":group,"margin_bin":band,"n":int(mask.sum())}
            for key in ("broken","corrected","old_to_current","current_to_old"):
                row[key+"_count"]=int(data[key][mask].sum())
                row[key+"_pct"]=100*float(data[key][mask].float().mean())
            for key in ("margin_before","margin_after","true_score_change",
                        "fixed_rival_score_change","rival_switch_cost",
                        "group_gap_before","group_gap_after"):
                row[key]=float(data[key][mask].mean())
            row["acc_change"]=100*(row["corrected_count"]-row["broken_count"])/row["n"]
            rows.append(row)
    return rows


def append_samples(path,data,meta):
    """Stream gzip instead of retaining millions of Python dicts in RAM."""
    first=not path.exists()
    keys=list(data)
    arrays=[data[k].detach().cpu().numpy().tolist() for k in keys]
    with gzip.open(path,"at",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        if first:
            writer.writerow(list(meta)+["query_index"]+keys)
        for i,values in enumerate(zip(*arrays)):
            writer.writerow([*meta.values(),i,*values])


def reference_errors(p0,p1,ref,start,meta):
    a=p0[start:]
    b=p1[start:]
    err0=(a-ref).square().sum(1)
    err1=(b-ref).square().sum(1)
    delta=b-a
    exact=2*((a-ref)*delta).sum(1)+delta.square().sum(1)
    torch.testing.assert_close(err1-err0,exact,atol=2e-6,rtol=1e-4)
    return [{**meta,"class_id":start+i,"error_before":float(err0[i]),
             "error_after":float(err1[i]),"error_change":float(err1[i]-err0[i]),
             "move_angle_deg":float(angular_distance(a[i:i+1],b[i:i+1])[0]*180/math.pi)}
            for i in range(len(ref))]


def m38(z,y,old,raw,nominal,priors,probe,ref,base,start,args,meta,out):
    W=probe[0]
    before=torch.cat((old,raw),0)
    ordinary=torch.cat((old,nominal),0)
    boundary,_=choose_candidates(old,raw,nominal,priors,probe,FIXED["boundary_sum"],args.steps)
    adaptive,_=choose_candidates(old,raw,nominal,priors,probe,FIXED["adaptive"],args.steps)
    banks={"raw":before,"ordinary":ordinary,
           "boundary":torch.cat((old,boundary),0),"adaptive":torch.cat((old,adaptive),0)}
    scores={k:metric_score(z,p,W) for k,p in banks.items()}
    rows,errors=[],[]
    for a,b in (("raw","ordinary"),("ordinary","boundary"),("ordinary","adaptive")):
        mm={**meta,"before":a,"after":b}
        data=transition_tensors(scores[a],scores[b],y,start)
        rows.extend(transition_summary(data,base,start,mm))
        ee=reference_errors(banks[a],banks[b],ref,start,mm)
        for r in ee:
            mask=y==r["class_id"]
            r["n"]=int(mask.sum())
            r["class_acc_change"]=100*float((data["corrected"][mask].float()-data["broken"][mask].float()).mean())
            r["mean_margin_change"]=float((data["margin_after"]-data["margin_before"])[mask].mean())
            r["other_broken_count"]=int(data["broken"][~mask].sum())
            r["other_corrected_count"]=int(data["corrected"][~mask].sum())
        errors.extend(ee)
        if not args.no_sample_csv:
            append_samples(out/"m38_samples.csv.gz",data,mm)
    return rows,errors


def m39(z,y,bank,base5,cov_full,cov5,base,start,args,seed,meta):
    """Full factorial, same novel prototypes and fixed common query cohort.
    Base prototype replacement and covariance replacement independent.
    Old competitor pools nested per repeat; all current classes included.
    Restrict evaluation labels to smallest old pool + all current classes.
    """
    gen=torch.Generator(device="cpu").manual_seed(seed)
    # Stratify base/past-novel competitors so composition changes less.
    bp=torch.randperm(base,generator=gen).to(y.device)
    hp=torch.randperm(start-base,generator=gen).to(y.device)+base
    def old_pool(f):
        return torch.cat((bp[:max(1,math.ceil(len(bp)*f))],
                          hp[:math.ceil(len(hp)*f)])).sort().values
    cohort_old=old_pool(.25)
    current=torch.arange(start,len(bank),device=y.device)
    cohort=torch.cat((cohort_old,current))
    mask=torch.isin(y,cohort)
    yy=y[mask]
    zz=z[mask]
    rows=[]
    for base_kind in ("full","five"):
        p=bank.clone()
        if base_kind=="five":
            p[:base]=base5
        for metric,cov in (("cosine",cov_full),("white_full",cov_full),("white_five",cov5)):
            W=metric_transform(cov,"cosine" if metric=="cosine" else "whitened",args.ridge)
            full=metric_score(zz,p,W)
            for fraction in (.25,.5,1.):
                old=old_pool(fraction)
                candidates=torch.cat((old,current))
                sc=full[:,candidates]
                pred=candidates[sc.argmax(1)]
                old_mask=yy<start
                cur_mask=~old_mask
                gap=sc[:,len(old):].max(1).values-sc[:,:len(old)].max(1).values
                row={**meta,"base_prototype":base_kind,"metric_stats":metric,
                     "old_fraction":fraction,"old_competitors":len(old),
                     "base_competitors":int((old<base).sum()),"current_competitors":len(current),
                     "cohort_old_classes":len(cohort_old),"cohort_n":len(yy),
                     "history_acc":100*float((pred[old_mask]==yy[old_mask]).float().mean()),
                     "current_acc":100*float((pred[cur_mask]==yy[cur_mask]).float().mean()),
                     "all_acc":100*float((pred==yy).float().mean()),
                     "current_to_history_pct":100*float((pred[cur_mask]<start).float().mean()),
                     "history_to_current_pct":100*float((pred[old_mask]>=start).float().mean()),
                     "current_group_gap":float(gap[cur_mask].mean()),
                     "history_group_gap":float(gap[old_mask].mean())}
                rows.append(row)
    return rows


def prepare_probe(points,W):
    n,s,d=points.shape
    z=unit(points.reshape(n*s,d)@W)
    y=torch.arange(n,device=z.device).repeat_interleave(s)
    return W,z,y,s


def risk_for_bank(bank,probe,start):
    W,z,y,s=probe
    c,h,_=risk_values(z@unit(bank@W).T,y,start,len(bank),s,"adaptive",.03)
    return float(c),float(h)


def true_group_risk(z,y,bank,W,start):
    p=metric_score(z,bank,W).argmax(1)
    good=p==y
    return float((~good[y>=start]).float().mean()),float((~good[y<start]).float().mean())


def m40(z,y,old,raw,nominal,priors,means,counts,cov,W,ref,reference_features,start,args,seed,meta):
    """Same covariance, common noise, and fixed old prototype history.
    Only current class probe center changes; use support mean norm for
    directional centers to isolate orientation, not concentration.
    Reference/empirical arms use extra train data and are diagnostics only.
    """
    points=distribution_probes(means,counts,cov,args.probes,seed)
    norm=means[start:].norm(dim=1,keepdim=True)
    shifts={"support":means[start:],"text":priors["text"]*norm,
            "visual":priors["visual"]*norm,"joint":priors["joint"]*norm,
            "calibrated":nominal*norm,"reference":ref*norm}
    probes={}
    for label,center in shifts.items():
        pp=points.clone()
        pp[start:]+= (center-means[start:])[:,None,:]
        probes[label]=prepare_probe(pp,W)
    # Additional distribution-shape control: real held-out TRAIN features,
    # equal probe count per class. Only current classes are replaced.
    pp=points.clone()
    for i,feat in enumerate(reference_features):
        gen=torch.Generator(device="cpu").manual_seed(seed+10007*i)
        if len(feat)>=args.probes:
            idx=torch.randperm(len(feat),generator=gen)[:args.probes]
        else:
            idx=torch.randint(len(feat),(args.probes,),generator=gen)
        pp[start+i]=feat[idx.to(feat.device)]
    probes["empirical_reference"]=prepare_probe(pp,W)
    anchor=torch.cat((old,nominal),0)
    before_true=true_group_risk(z,y,anchor,W,start)
    results=[]
    # Candidate ranking: identical global candidate banks, including rejection.
    # Test labels only evaluate candidate quality after construction.
    pool=candidate_pool(raw,priors,nominal,True)
    candidates=[("ordinary",nominal),("raw",raw)]
    candidates.extend(("candidate_%02d"%i,pool[:,i]) for i in range(pool.shape[1]))
    for label,probe in probes.items():
        current,detail=choose_candidates(old,raw,nominal,priors,probe,FIXED["adaptive"],args.steps)
        candidates.append(("optimized_"+label,current))
    for name,new in candidates:
        bank=torch.cat((old,new),0)
        tc,th=true_group_risk(z,y,bank,W,start)
        for label,probe in probes.items():
            pc,ph=risk_for_bank(bank,probe,start)
            bc,bh=risk_for_bank(anchor,probe,start)
            results.append({**meta,"probe_center":label,"candidate":name,
                "privileged_probe":label in ("reference","empirical_reference"),
                "privileged_candidate":name in ("optimized_reference","optimized_empirical_reference"),
                "proxy_current_risk":pc,"proxy_history_risk":ph,
                "proxy_current_change":pc-bc,"proxy_history_change":ph-bh,
                "true_current_error":tc,"true_history_error":th,
                "true_current_change":tc-before_true[0],"true_history_change":th-before_true[1],
                "mean_move_deg":float(angular_distance(raw,new).mean()*180/math.pi),
                "rejection_fraction":float((angular_distance(raw,new)<1e-5).float().mean()),
                "reference_error":float((new-ref).square().sum(1).mean())})
    return results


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
    if not suites or not suites<={"m38","m39","m40"}:
        raise ValueError("Invalid suite")
    base=len(dm.class_index_in_task[0])
    expected=len(dm.class_index_in_task)
    if expected<2:
        raise ValueError("Need incremental sessions")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nDIAGNOSTIC: disjoint extra current train images used only for M38/M40 reference arms.\n",encoding="utf-8")
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    tau=float(cfg.TRAINER.BiMC.TAU)
    beta=float(cfg.DATASET.BETA)
    histories={rep:[] for rep in range(args.repeats)}
    cov_banks={}
    anchors=None
    banks={}
    ts,ds,dys=[],[],[]
    rows,r38,e38,r39,r40=[],[],[],[],[]
    base5,cov5={},{}
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids)
        start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class ids")
        names=np.asarray(dm.class_names)[ids]
        tf,_=model.inference_text_feature(names,dm.template,start)
        desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*tf.float()+lam*dp.float())
        ds.append(desc.float())
        dys.append(labels)
        t=torch.cat(ts)
        # Current train features encoded once. Only five selected supports
        # enter normal prototype banks; unused features are diagnostic only.
        loader=dm.get_dataloader(session,source="train",mode="test",accumulate_past=False)
        x,y,_=model.inference_all_img_feature(loader,start)
        x=unit(x)
        y=y.to(x.device).long().reshape(-1)
        if session==0:
            base_stats=support_stats(x,ids,y)
            cov=pooled_within(base_stats)
            transforms={m:metric_transform(cov,m,args.ridge) for m in METRICS}
            selected,val=validate(x,y,t,seed,len(dm.class_index_in_task[1]),args,tau)
            anchors=choose_anchor(selected,val)
            write_csv(out/"ordinary_validation.csv",val)
            (out/"selected.json").write_text(json.dumps({"anchor":anchors,
                "selection":"base_train_pseudo_A_avg","ensemble_for_candidates":False,
                "reference_arms_diagnostic_only":True},indent=2),encoding="utf-8")
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image)))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            perms=class_permutations(x,y,ids,seed,rep)
            if session==0:
                st=base_stats
                if "m39" in suites:
                    sx,sy=select_support(x,y,ids,perms,5)
                    low=support_stats(sx,ids,sy)
                    base5[rep]=unit(low["sum"]/low["count"][:,None])
                    cov5[rep]=pooled_within(low)
                    del sx,sy,low
            else:
                sx,sy=select_support(x,y,ids,perms,5)
                st=support_stats(sx,ids,sy)
                del sx,sy
                if suites&{"m38","m40"}:
                    reference_features=[x[perms[int(c)][5:]] for c in ids]
                    if any(not len(a) for a in reference_features):
                        raise ValueError("No disjoint reference data")
                    ref=torch.stack([unit(a.mean(0,keepdim=True))[0] for a in reference_features])
            histories[rep].append(st)
            weighted=shrink_cov(total_cov(st),cfg.TRAINER.BiMC.GAMMA_BASE if session==0 else
                                cfg.TRAINER.BiMC.GAMMA_INC)*len(ids)
            cov_banks[rep]=weighted if session==0 else cov_banks[rep]+weighted
            combined=combine_stats(histories[rep])
            counts=combined["count"]
            means=combined["sum"]/counts[:,None]
            raw=unit(means)
            v=calibrated_visual(raw,base,cfg,model)
            core=z@unit(beta*t+(1-beta)*v).T
            mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
            dagger=masked_ensemble(core,mgc,desc_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            def record(name,score):
                rows.append(score_row(name,score,targets,base,start,session,rep,"novel_5",variant="fixed"))
            record("baseline_bimc",core)
            record("baseline_bimc_dagger",dagger)
            for metric,W in transforms.items():
                key=(rep,metric)
                record("baseline_"+metric+"_raw",metric_score(z,raw,W))
                if not session:
                    banks[key]=raw.clone()
                    record("ordinary_"+metric,metric_score(z,banks[key],W))
                    continue
                source,alpha=anchors[metric]
                priors=source_priors(raw,t,base,start,tau)
                nominal=ordinary_move(raw[start:],priors[source],alpha)
                old=banks[key]
                anchor=torch.cat((old,nominal),0)
                # Commit ONLY ordinary support-based anchor, never any diagnostic arm.
                banks[key]=anchor
                record("ordinary_"+metric,metric_score(z,anchor,W))
                meta={"session":session,"repeat":rep,"metric":metric,"anchor":source,
                      "alpha":alpha}
                noise_seed=seed+rep*1009+session
                if "m38" in suites:
                    probe=prepare_probe(distribution_probes(means,counts,cov,args.probes,noise_seed),W)
                    a,b=m38(z,targets,old,raw[start:],nominal,priors,probe,ref,base,start,args,meta,out)
                    r38.extend(a)
                    e38.extend(b)
                if "m39" in suites and metric=="whitened":
                    r39.extend(m39(z,targets,anchor,base5[rep],cov,cov5[rep],base,start,args,
                                   seed+rep*7919+session,meta))
                if "m40" in suites:
                    r40.extend(m40(z,targets,old,raw[start:],nominal,priors,means,counts,cov,W,ref,
                                   reference_features,start,args,noise_seed,meta))
            if session and suites&{"m38","m40"}:
                del reference_features,ref
            print("M38-M40 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,agg=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"m38_transitions.csv",r38)
        write_csv(out/"m38_class_errors.csv",e38)
        write_csv(out/"m39_factorial.csv",r39)
        write_csv(out/"m40_risk_candidates.csv",r40)
        del x,y,z,targets,zz,yy,loader,desc_score
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(38)
    n,d,start,base=8,12,6,4
    p=unit(torch.randn(n,d))
    z=unit(torch.randn(80,d))
    y=torch.arange(80)%n
    p2=p.clone()
    p2[start:]=unit(p[start:]+.1*torch.randn_like(p[start:]))
    data=transition_tensors(z@p.T,z@p2.T,y,start)
    rows=transition_summary(data,base,start,{"session":1})
    allrow=next(r for r in rows if r["group"]=="all" and r["margin_bin"]=="all")
    actual=100*float(((z@p2.T).argmax(1)==y).float().mean()-((z@p.T).argmax(1)==y).float().mean())
    assert abs(actual-allrow["acc_change"])<1e-5
    ref=p[start:].clone()
    assert len(reference_errors(p,p2,ref,start,{}))==n-start
    cov=torch.eye(d)*.03
    args=argparse.Namespace(ridge=.5,probes=8,steps=1)
    r=m39(z,y,p,p[:base],cov,cov,base,start,args,1,{})
    assert len(r)==18 and len(set(a["cohort_n"] for a in r))==1
    # identical base prototypes and covariances imply same outcomes.
    for frac in (.25,.5,1.):
        rr=[a for a in r if a["old_fraction"]==frac and a["metric_stats"]=="white_full"]
        assert rr[0]["current_acc"]==rr[1]["current_acc"]
    means=p*.8
    counts=torch.tensor([100.]*base+[5.]*(n-base))
    t=unit(torch.randn_like(p))
    priors=source_priors(p,t,base,start,16.)
    nominal=ordinary_move(p[start:],priors["joint"],.2)
    W=metric_transform(cov,"whitened",.5)
    rr=m40(z,y,p[:start],p[start:],nominal,priors,means,counts,cov,W,ref,
           [unit(torch.randn(12,d)) for _ in range(n-start)],start,args,1,{})
    assert len(set(a["probe_center"] for a in rr))==7
    assert all(abs(a["true_current_change"])<1e-7 for a in rr if a["candidate"]=="ordinary")
    print("M38-M40 synthetic checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="m38,m39,m40")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--probes",type=int,default=64)
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--no_sample_csv",action="store_true")
    p.add_argument("--output",default="output/mechanism_diagnostics")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes,args.steps)<1 or args.probes<2 or args.probes%2 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
