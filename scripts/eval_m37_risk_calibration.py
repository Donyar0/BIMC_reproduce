"""M37: distributional boundary risk with optional rejection.
No old image replay, test adaptation or ensemble in candidate classifiers.
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    SOURCES,METRICS,source_priors,metric_transform,metric_score,ordinary_move,
    pseudo_episodes,validate,support_indices,encode_dataset,group_summary,
    unit,rates,write_csv,covariance_scores,description_scores,masked_ensemble,
    support_stats,combine_stats,total_cov,shrink_cov,pooled_within,
    calibrated_visual,score_row,repeat_summary,log_direction,exp_direction,angular_distance,
)

MODES=("mean_sum","sample_sum","boundary_sum","constrained","adaptive")
FIXED={m:(m,.03,.01) for m in MODES}
CONFIGS=list(FIXED.values())+[
    ("adaptive",.03,0.),("adaptive",.03,.03),("adaptive",.06,.01),
    ("ordinary",.03,.01)]

def config_name(c):
    return "%s|temp=%.3f|eps=%.3f"%c

def distribution_probes(means,counts,cov,n,seed):
    """Shared covariance shape, class-specific shrunk trace, predictive inflation.
    Unit support features imply scatter trace K*(1-||mean||^2).
    Synthetic Gaussian probes are estimates, not actual historical samples.
    """
    cov=(cov+cov.T)*.5
    tr=cov.trace().clamp_min(1e-8)
    k=counts.clamp_min(1.)
    scatter=k*(1-means.square().sum(-1)).clamp_min(0)
    trace=(scatter+20*tr)/(k-1+20)
    scale=(trace/tr).clamp(.25,4.)*(1+1/k)
    cov=.9*cov+.1*tr/len(cov)*torch.eye(len(cov),device=cov.device,dtype=cov.dtype)
    eig,basis=torch.linalg.eigh(cov)
    root=basis*eig.clamp_min(0).sqrt()
    gen=torch.Generator(device="cpu").manual_seed(seed)
    noise=torch.randn(len(means),n//2,means.shape[1],generator=gen).to(means.device)
    noise=noise@root.T
    noise=torch.cat((noise,-noise),1)
    return means[:,None,:]+noise*scale.sqrt()[:,None,None]

def candidate_pool(raw,priors,nominal,adaptive):
    """Same nominal-radius direction pool for all non-adaptive arms.
    Adaptive adds smaller radii and zero. No true reference means used.
    """
    angles=angular_distance(raw,nominal)
    original=unit(log_direction(raw,nominal))
    ds=[unit(log_direction(raw,priors[s])) for s in SOURCES]
    dirs=[original]+ds+[unit(ds[a]+ds[b]) for a,b in ((0,1),(0,2),(1,2))]
    result=[nominal]
    for fraction in ((1.,.75,.5,.25) if adaptive else (1.,)):
        for d in dirs:
            d=torch.where((d.norm(dim=-1)>1e-8)[:,None],d,original)
            p=exp_direction(raw,d*(angles*fraction)[:,None])
            result.append(torch.where((d.norm(dim=-1)>1e-8)[:,None],p,nominal))
    if adaptive:
        result.append(raw)
    return torch.stack(result,1)

def make_probes(means,counts,cov,W,args,seed):
    samples=distribution_probes(means,counts,cov,args.probes,seed)
    out={}
    for metric,transform in W.items():
        for kind,points in (("mean",means[:,None,:]),("sample",samples)):
            n,s,d=points.shape
            z=unit(points.reshape(n*s,d)@transform)
            y=torch.arange(n,device=z.device).repeat_interleave(s)
            out[metric,kind]=(transform,z,y,s)
    return out

def probe_for(probes,metric,c):
    return probes[metric,"mean" if c[0]=="mean_sum" else "sample"]

def loss_fn(margin,mode,temp):
    if mode in ("mean_sum","sample_sum"):
        return F.softplus(-margin/temp)
    return torch.sigmoid(-margin/temp)

def risk_values(scores,y,start,n,s,mode,temp):
    row=torch.arange(len(y),device=y.device)
    wrong=scores.clone()
    wrong[row,y]=-torch.inf
    margin=scores[row,y]-wrong.max(1).values
    loss=loss_fn(margin,mode,temp).reshape(n,s).mean(1)
    return loss[start:].mean(),loss[:start].mean(),loss

def candidate_margins(scores,candidate_scores,y,c):
    row=torch.arange(len(y),device=y.device)
    other=scores.clone()
    other[:,c]=-torch.inf
    other[row,y]=-torch.inf
    rival=other.max(1).values[:,None]
    true=scores[row,y][:,None]
    return torch.where((y==c)[:,None],candidate_scores-rival,
                       true-torch.maximum(rival,candidate_scores))

@torch.no_grad()
def choose_candidates(old,raw,nominal,priors,probe,config,steps):
    """Coordinate search with full seen-class competition.
    C/D minimize current risk under old-group and individual old-class caps
    relative to ordinary calibration on the identical history.
    """
    mode,temp,eps=config
    start=len(old)
    W,z,y,s=probe
    n=start+len(raw)
    bank=torch.cat((old,nominal),0).clone()
    if mode=="ordinary":
        return bank[start:],{}
    pool=candidate_pool(raw,priors,nominal,mode=="adaptive")
    scores=z@unit(bank@W).T
    bc,bh,bcls=risk_values(scores,y,start,n,s,mode,temp)
    accepted=0
    constrained=mode in ("constrained","adaptive")
    for _ in range(steps):
        changed=False
        for i in range(len(raw)):
            c=start+i
            cand=pool[i]
            cs=torch.cat((scores[:,c:c+1],z@unit(cand@W).T),1)
            margins=candidate_margins(scores,cs,y,c)
            loss=loss_fn(margins,mode,temp).reshape(n,s,-1).mean(1)
            cur=loss[start:].mean(0)
            hist=loss[:start].mean(0)
            if constrained:
                feasible=(hist<=bh+eps+1e-7)&(
                    (loss[:start]-bcls[:start,None]).max(0).values<=.10+eps+1e-7)
                value=cur.masked_fill(~feasible,torch.inf)
            else:
                value=cur+hist
            idx=int(value.argmin())
            if idx and float(value[idx])<float(value[0])-1e-7:
                bank[c]=cand[idx-1]
                scores[:,c]=cs[:,idx]
                accepted+=1
                changed=True
        if not changed:
            break
    ac,ah,acls=risk_values(scores,y,start,n,s,mode,temp)
    angle=angular_distance(raw,bank[start:])
    nominal_angle=angular_distance(raw,nominal)
    if constrained:
        assert float(ah)<=float(bh)+eps+2e-6
        assert float(ac)<=float(bc)+2e-6
        assert float((acls[:start]-bcls[:start]).max())<=.10+eps+2e-6
    else:
        assert float(ac+ah)<=float(bc+bh)+2e-6
    if mode!="adaptive":
        torch.testing.assert_close(angle,nominal_angle,atol=4e-5,rtol=1e-4)
    else:
        assert bool((angle<=nominal_angle+4e-5).all())
    return bank[start:],{"current_risk_before":float(bc),"current_risk_after":float(ac),
        "old_risk_before":float(bh),"old_risk_after":float(ah),
        "max_old_class_risk_increase":float((acls[:start]-bcls[:start]).max()),
        "accepted_moves":accepted,"mean_nominal_deg":float(nominal_angle.mean()*180/math.pi),
        "mean_actual_deg":float(angle.mean()*180/math.pi),
        "rejected_fraction":float(((angle<1e-5)&(nominal_angle>1e-5)).float().mean()),
        "reduced_fraction":float((angle<nominal_angle-1e-5).float().mean())}

def choose_anchor(selected,val):
    result={}
    for metric in METRICS:
        row=max((r for r in val if r["metric"]==metric and r["alpha"]==selected[metric,r["source"]]),
                key=lambda r:(r["A_avg"],r["A_navg"],r["source"]))
        result[metric]=(row["source"],row["alpha"])
    return result

def method_validation(x,y,t,seed,way,args,tau,anchors):
    """Actual optimized methods, held-out base-training queries.
    New episode seeds vs ordinary alpha selection; no official test selection.
    Each configuration has its own frozen sequential prototype bank.
    """
    keys=[(m,c) for m in METRICS for c in CONFIGS]
    results={k:[] for k in keys}
    for ep,(means,counts,te,cov,nb,zz,yy) in enumerate(
            pseudo_episodes(x,y,t,seed+37000,args.val_episodes,way)):
        raw=unit(means)
        W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
        banks={key:raw[:nb].clone() for key in keys}
        traj={key:[] for key in keys}
        start=0
        for end in [nb]+list(range(nb+way,len(te),way))+[len(te)]:
            z=torch.cat(zz[:end])
            target=torch.cat(yy[:end])
            if start:
                priors=source_priors(raw[:end],te[:end],nb,start,tau)
                probes=make_probes(means[:end],counts[:end],cov,W,args,seed+ep*1009+end)
                for metric,config in keys:
                    source,alpha=anchors[metric]
                    nominal=ordinary_move(raw[start:end],priors[source],alpha)
                    old=banks[metric,config]
                    new,_=choose_candidates(old,raw[start:end],nominal,priors,
                        probe_for(probes,metric,config),config,args.steps)
                    banks[metric,config]=torch.cat((old,new),0)
            for key in keys:
                traj[key].append(100*float((metric_score(z,banks[key],W[key[0]]).argmax(1)==target).float().mean()))
            start=end
        for key,a in traj.items():
            results[key].append((a[0],sum(a[1:])/len(a[1:]),sum(a)/len(a)))
        print("M37 actual-method base validation",ep+1,"/",args.val_episodes,flush=True)
    rows=[]
    selected={}
    for (metric,config),values in results.items():
        a=np.mean(values,axis=0)
        rows.append({"metric":metric,"config_id":config_name(config),"mode":config[0],
                     "temperature":config[1],"epsilon":config[2],
                     "A_base":float(a[0]),"A_navg":float(a[1]),"A_avg":float(a[2])})
    for metric in METRICS:
        best=max((r for r in rows if r["metric"]==metric),
                 key=lambda r:(r["A_avg"],r["A_navg"],r["mode"]=="ordinary"))
        selected[metric]=next(c for c in CONFIGS if config_name(c)==best["config_id"])
    return selected,rows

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
    base=len(dm.class_index_in_task[0])
    expected=len(dm.class_index_in_task)
    if expected<2:
        raise ValueError("At least one incremental session required")
    shots=sorted(set(int(k) for k in args.shots.split(",")))
    if not shots or min(shots)<1 or 5 not in shots:
        raise ValueError("Positive support sizes including 5 required")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nOnly sampled novel supports encoded; no test adaptation.\n",encoding="utf-8")
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    tau=float(cfg.TRAINER.BiMC.TAU)
    beta=float(cfg.DATASET.BETA)
    histories={(r,k):[] for r in range(args.repeats) for k in shots}
    cov_banks={}
    # Methods keep separate frozen prototype histories across sessions.
    banks={}
    ts,ds,dys=[],[],[]
    rows,diag,paired=[],[],[]
    anchors=None
    selected_method=None
    selected=None
    cov=None
    W=None
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids)
        start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class order")
        names=np.asarray(dm.class_names)[ids]
        tf,_=model.inference_text_feature(names,dm.template,start)
        desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*tf.float()+lam*dp.float())
        ds.append(desc.float())
        dys.append(labels)
        t=torch.cat(ts)
        dataset=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        if session==0:
            x,y=encode_dataset(model,dataset,None,dm.train_batchsize_base,dm.num_workers,start)
            base_stats=support_stats(x,ids,y)
            cov=pooled_within(base_stats)
            W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
            selected,val=validate(x,y,t,seed,len(dm.class_index_in_task[1]),args,tau)
            write_csv(out/"m37_ordinary_validation.csv",val)
            anchors=choose_anchor(selected,val)
            selected_method,method_val=method_validation(x,y,t,seed,len(dm.class_index_in_task[1]),args,tau,anchors)
            write_csv(out/"m37_method_validation.csv",method_val)
            (out/"m37_selected.json").write_text(json.dumps({
                "selection":"ordinary_base_train_pseudo_A_avg",
                "alpha":{m+"_"+s:a for (m,s),a in selected.items()},
                "anchor":anchors,"method":selected_method,"ensemble":False,
                "historical_prototypes_frozen":True},indent=2),encoding="utf-8")
            del x,y
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image)))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            if session:
                # Use max-shot prefix for this replicate; all smaller shots are
                # exact nested subsets and do not share data across replicates.
                indices=support_indices(dataset,ids,max(shots),seed,rep)
                x,y=encode_dataset(model,dataset,indices,dm.train_batchsize_inc,dm.num_workers,start)
                support_by_cls={int(c):x[y==int(c)] for c in ids}
                if any(len(a)!=max(shots) for a in support_by_cls.values()):
                    raise RuntimeError("Unexpected support count")
            for shot in shots:
                key=(rep,shot)
                if session==0:
                    st=base_stats
                else:
                    sx=torch.cat([support_by_cls[int(c)][:shot] for c in ids])
                    sy=torch.arange(start,start+len(ids),device=sx.device).repeat_interleave(shot)
                    st=support_stats(sx,ids,sy)
                    del sx,sy
                histories[key].append(st)
                weighted=shrink_cov(total_cov(st),cfg.TRAINER.BiMC.GAMMA_BASE if session==0 else
                                    cfg.TRAINER.BiMC.GAMMA_INC)*len(ids)
                cov_banks[key]=weighted if session==0 else cov_banks[key]+weighted
                allstats=combine_stats(histories[key])
                counts=allstats["count"]
                means=allstats["sum"]/counts[:,None]
                raw=unit(means)
                v=calibrated_visual(raw,base,cfg,model)
                core=z@unit(beta*t+(1-beta)*v).T
                mgc=covariance_scores(z,v,cov_banks[key]/len(t))
                dagger=masked_ensemble(core,mgc,desc_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
                setting="novel_%d"%shot
                def record(name,score,variant="fixed"):
                    rows.append(score_row(name,score,targets,base,start,session,rep,setting,
                                          config_id=variant,variant=variant))
                record("baseline_bimc",core)
                record("baseline_bimc_dagger",dagger)
                record("baseline_visual_raw",z@raw.T)
                record("baseline_visual_calibrated",z@v.T)
                record("baseline_text",z@unit(t).T)
                if session:
                    priors=source_priors(raw,t,base,start,tau)
                    probes=make_probes(means,counts,cov,W,args,seed+rep*1009+session)
                for metric in METRICS:
                    transform=W[metric]
                    record("baseline_"+metric+"_raw",metric_score(z,raw,transform))
                    record("baseline_"+metric+"_calibrated",metric_score(z,v,transform))
                    for source in SOURCES:
                        method="m37_"+metric+"_ordinary_"+source
                        bk=(rep,shot,method)
                        if not session:
                            banks[bk]=raw.clone()
                        else:
                            alpha=selected[metric,source]
                            banks[bk]=torch.cat((banks[bk],ordinary_move(raw[start:],priors[source],alpha)),0)
                        record(method,metric_score(z,banks[bk],transform))
                    source,alpha=anchors[metric]
                    anchor_key=(rep,shot,"m37_"+metric+"_ordinary_"+source)
                    methods={**FIXED,"selected":selected_method[metric]}
                    for mode,config in methods.items():
                        method="m37_"+metric+"_"+mode
                        bk=(rep,shot,method)
                        if not session:
                            banks[bk]=raw.clone()
                        else:
                            nominal=ordinary_move(raw[start:],priors[source],alpha)
                            old=banks[bk]
                            new,detail=choose_candidates(old,raw[start:],nominal,priors,
                                probe_for(probes,metric,config),config,args.steps)
                            banks[bk]=torch.cat((old,new),0)
                            torch.testing.assert_close(banks[bk][:start],old,rtol=0,atol=0)
                            diag.append({"session":session,"repeat":rep,"shot":shot,
                                "metric":metric,"method":mode,"anchor":source,
                                "config":config_name(config),**detail})
                            # One-session paired intervention, same anchor history.
                            # Never commit paired diagnostic results.
                            same_old=banks[anchor_key][:start]
                            pp,pd=choose_candidates(same_old,raw[start:],nominal,priors,
                                probe_for(probes,metric,config),config,args.steps)
                            for label,p in (("ordinary",nominal),("optimized",pp)):
                                pred=metric_score(z,torch.cat((same_old,p),0),transform).argmax(1)
                                paired.append({"session":session,"repeat":rep,"shot":shot,
                                    "metric":metric,"method":mode,"arm":label,
                                    "anchor":source,"config":config_name(config),
                                    "history_acc":100*float((pred[targets<start]==targets[targets<start]).float().mean()),
                                    "current_to_history_pct":100*float((pred[targets>=start]<start).float().mean()),
                                    "history_to_current_pct":100*float((pred[targets<start]>=start).float().mean()),
                                    **rates(pred,targets,base,start),**pd})
                        record(method,metric_score(z,banks[bk],transform),config_name(config))
            if session:
                del x,y,support_by_cls
            print("Session",session,"repeat",rep+1,"/",args.repeats,"complete",flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        write_csv(out/"m37_group_summary.csv",group_summary(rows))
        write_csv(out/"m37_risk_diagnostics.csv",diag)
        write_csv(out/"m37_common_history.csv",paired)
        del dataset,z,targets,zz,yy,desc_score
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(37)
    means=unit(torch.randn(9,12))*.8
    raw=unit(means)
    t=unit(torch.randn(9,12))
    counts=torch.tensor([100.]*5+[5.]*4)
    cov=torch.eye(12)*.03
    W={m:metric_transform(cov,m,.5) for m in METRICS}
    args=argparse.Namespace(probes=16)
    probes=make_probes(means,counts,cov,W,args,37)
    a=distribution_probes(means,counts,cov,16,37)
    torch.testing.assert_close(a.mean(1),means,atol=1e-6,rtol=1e-5)
    priors=source_priors(raw,t,5,5,16.)
    nominal=ordinary_move(raw[5:],priors["joint"],.4)
    for metric in METRICS:
        for config in CONFIGS:
            new,detail=choose_candidates(raw[:5],raw[5:],nominal,priors,
                probe_for(probes,metric,config),config,2)
            assert new.shape==nominal.shape and torch.isfinite(new).all()
            zero,_=choose_candidates(raw[:5],raw[5:],raw[5:],priors,
                probe_for(probes,metric,config),config,2)
            torch.testing.assert_close(zero,raw[5:],atol=1e-5,rtol=1e-5)
    # Exact one-column margin calculation vs full recomputation.
    W0,z,y,s=probes["cosine","sample"]
    scores=z@raw.T
    c=6
    row=torch.arange(len(y))
    sc=z@nominal[1]
    margin=candidate_margins(scores,sc[:,None],y,c)[:,0]
    modified=scores.clone()
    modified[:,c]=sc
    wrong=modified.clone()
    wrong[row,y]=-torch.inf
    torch.testing.assert_close(margin,modified[row,y]-wrong.max(1).values)
    print("M37 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--shots",default="5")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--probes",type=int,default=64)
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--output",default="output/m37_risk_calibration")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes,args.steps)<1 or args.probes<2 or args.probes%2 or not 0<args.ridge<=1:
        p.error("Invalid settings: probes must be positive even count")
    run(args)

if __name__=="__main__":
    main()
