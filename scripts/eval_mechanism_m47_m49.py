"""M47-M49: natural adaptive fusion and shared-displacement compensation.

M47: support-only uncertainty/text reliability heuristic, uniform and
same-mean controls. M48: stage or base-response shared-shift correction,
linear/renormalized/constant-score controls and matched random shift.
M49: select exclusively on held-out base TRAIN pseudo-FSCIL episodes,
then freeze hyperparameters and run standard full-base / five-shot FSCIL.
No extra novel images, no test adaptation, no historical image replay.
BiMC dagger is an isolated benchmark, never part of our classifier.
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,metric_transform,write_csv,support_stats,combine_stats,
    pooled_within,calibrated_visual,score_row,repeat_summary,rates,
    support_indices,encode_dataset,total_cov,shrink_cov,
    covariance_scores,description_scores,masked_ensemble,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_mechanism_m41_m43 import random_like
from scripts.eval_mechanism_diagnostics import group_gap

STRENGTHS=(.25,.5,1.)
MODES=("naive","matched_stage","shared_only","stage_linear","stage_unit",
       "base_linear","base_unit","stage_scalar","base_scalar","random_linear")
SELECTABLE=("stage_linear","stage_unit","base_linear","base_unit","stage_scalar","base_scalar")


def visual_calibration(raw,base,cfg,model):
    return calibrated_visual(raw,base,cfg,model)


def reliability(means,counts,t,base,trace):
    """Support-only plug-in proxy, NOT an unbiased optimal beta estimator.
    For unit samples, scatter trace = K(1-||mean||^2).
    Text proxy is aligned using base gap for reliability estimation only.
    Fusion still uses original BiMC text weights.
    """
    k=counts.clamp_min(1.)
    raw=unit(means)
    tr=trace.clamp_min(1e-8)
    scatter=k*(1-means.square().sum(1)).clamp_min(0)
    var=((scatter+10*tr)/(k-1+10))/k
    text=unit(t)
    gap=(raw[:base]-text[:base]).mean(0,keepdim=True)
    aligned=unit(text+gap)
    distance=(raw-aligned).square().sum(1)
    # Subtract approximate sampling variance; avoid degenerate denominator.
    mismatch=(distance-var).clamp_min(.005)
    rho=(var/(var+mismatch)).clamp(0,1)
    return rho,var,mismatch


def beta_values(rho,anchor,strength):
    return ((1-strength)*anchor+strength*rho).clamp(0,1)


def base_response(t,v,W,base,anchor,b):
    """Mean base-class response to exactly the novel class beta.
    Estimate a shared shift using only base prototype summaries.
    Computed in final classifier weight coordinates, not raw CLIP space.
    """
    tb=t[:base]
    vb=v[:base]
    p0=weights(fusion(tb,vb,anchor),W)
    # Batch [novel classes, base classes, features].
    bb=b[:,None,None]
    p=unit(bb*tb[None]+(1-bb)*vb[None])
    p=unit(p@W)
    return (p-p0[None]).mean(1)


def candidate_arms(t,v,W,base,start,anchor,strength,rho,qbar,seed):
    """All arms share the SAME class-wise beta, reference anchor and support.
    Returns new weights, optional scalar biases, diagnostic information.
    Unit arms re-normalize final-space weights; linear arms do not.
    """
    b=beta_values(rho[start:],anchor,strength)
    p0=weights(fusion(t[start:],v[start:],anchor),W)
    pn=weights(fusion(t[start:],v[start:],b[:,None]),W)
    d=pn-p0
    g=d.mean(0,keepdim=True)
    residual=d-g
    gb=base_response(t,v,W,base,anchor,b)
    gr=unit(random_like(g,seed))*g.norm()
    zero=pn.new_zeros(len(pn))
    stage_linear=pn-g
    base_linear=pn-gb
    # Query-dependent score subtraction z@g is exactly the linear arm.
    # Constant score correction uses frozen base mean query direction only.
    arms={
        "naive":(pn,zero),
        "matched_stage":(weights(fusion(t[start:],v[start:],float(b.mean())),W),zero),
        "shared_only":(p0+g,zero),
        "stage_linear":(stage_linear,zero),
        "stage_unit":(unit(stage_linear),zero),
        "base_linear":(base_linear,zero),
        "base_unit":(unit(base_linear),zero),
        "stage_scalar":(pn,(-qbar@g.T).flatten().expand_as(zero)),
        "base_scalar":(pn,-gb@qbar),
        "random_linear":(pn-gr,zero),
    }
    torch.testing.assert_close(stage_linear,p0+residual,atol=2e-6,rtol=1e-4)
    torch.testing.assert_close((stage_linear-p0).mean(0),torch.zeros_like(g[0]),atol=2e-6,rtol=0)
    info={"beta":b,"p0":p0,"naive":pn,"delta":d,"shared":g,"base_shared":gb,
          "residual":residual,"random_shared":gr}
    return arms,info


def score(z,bank):
    p,b=bank
    return z@p.T+b


def append(bank,new):
    return torch.cat((bank[0],new[0]),0),torch.cat((bank[1],new[1]),0)


def base_bank(t,v,W,anchor):
    p=weights(fusion(t,v,anchor),W)
    return p,p.new_zeros(len(p))


def pseudo_data(x,y,t,seed,episodes,way):
    """Held-out base training queries; all pseudo support subsets disjoint.
    Only fit pseudo-base classes supply covariance, query mean and prior.
    """
    n=len(t)
    nb=max(2,min(n-1,int(.6*n)))
    for ep in range(episodes):
        gen=torch.Generator(device="cpu").manual_seed(seed+47001+ep)
        order=torch.randperm(n,generator=gen).tolist()
        means,counts,fitx,fity,queries,labels=[],[],[],[],[],[]
        for j,cls in enumerate(order):
            a=x[y==cls]
            if len(a)<6:
                raise ValueError("Need >=6 base training samples per class")
            perm=torch.randperm(len(a),generator=gen).to(x.device)
            nq=min(20,len(a)-5,max(1,len(a)//5))
            q=a[perm[:nq]]
            fit=a[perm[nq:]]
            if j>=nb:
                fit=fit[:5]
            else:
                fitx.append(fit)
                fity.append(torch.full((len(fit),),j,device=x.device,dtype=torch.long))
            means.append(fit.mean(0))
            counts.append(len(fit))
            queries.append(q)
            labels.append(torch.full((len(q),),j,device=x.device,dtype=torch.long))
        bx,by=torch.cat(fitx),torch.cat(fity)
        cov=pooled_within(support_stats(bx,range(nb),by))
        yield torch.stack(means),x.new_tensor(counts),t[order],cov,bx,nb,queries,labels


def trajectory_keys():
    return [("uniform",0.)]+[(m,s) for s in STRENGTHS for m in MODES]


def best(rows):
    # deterministic tie preference: smaller strength, then simpler mode.
    return max(rows,key=lambda r:(r["A_avg"],r["A_navg"],-r.get("strength",0.)))


def validate(x,y,t,cfg,model,seed,way,args):
    """Two-stage base-only selection. Stage A chooses uniform anchor.
    Stage B independently selects naive and corrected families and paired
    correction of best naive strength. No final test result enters choice.
    """
    grid=sorted(set([0.,.25,.5,.75,1.,float(cfg.DATASET.BETA)]))
    uniform=[]
    for ep,(means,k,te,cov,bx,nb,qs,ys) in enumerate(
        pseudo_data(x,y,t,seed,args.val_episodes,way)):
        raw=unit(means)
        v=visual_calibration(raw,nb,cfg,model)
        ends=[nb]+list(range(nb+way,len(te),way))+[len(te)]
        for metric in METRICS:
            W=metric_transform(cov,metric,args.ridge)
            for b in grid:
                p=weights(fusion(te,v,b),W)
                acc=[]
                for end in ends:
                    z=unit(torch.cat(qs[:end])@W)
                    yy=torch.cat(ys[:end])
                    acc.append(100*float(((z@p[:end].T).argmax(1)==yy).float().mean()))
                uniform.append({"episode":ep,"metric":metric,"anchor":b,
                    "A_base":acc[0],"A_navg":float(np.mean(acc[1:])),"A_avg":float(np.mean(acc))})
    ua=[]
    for metric in METRICS:
        for b in grid:
            a=[r for r in uniform if r["metric"]==metric and r["anchor"]==b]
            ua.append({"metric":metric,"anchor":b,**{key:float(np.mean([r[key] for r in a]))
                for key in ("A_base","A_navg","A_avg")}})
    anchors={m:best([r for r in ua if r["metric"]==m])["anchor"] for m in METRICS}
    rawrows=[]
    # Different pseudo-episode sampling seeds from anchor selection.
    for ep,(means,k,te,cov,bx,nb,qs,ys) in enumerate(
        pseudo_data(x,y,t,seed+170003,args.val_episodes,way)):
        raw=unit(means)
        v=visual_calibration(raw,nb,cfg,model)
        rho,_,_=reliability(means,k,te,nb,cov.trace())
        ends=[nb]+list(range(nb+way,len(te),way))+[len(te)]
        for metric in METRICS:
            W=metric_transform(cov,metric,args.ridge)
            qbar=unit(bx@W).mean(0)
            anchor=anchors[metric]
            keys=trajectory_keys()
            banks={key:base_bank(te[:nb],v[:nb],W,anchor) for key in keys}
            traj={key:[] for key in keys}
            start=0
            for end in ends:
                z=unit(torch.cat(qs[:end])@W)
                yy=torch.cat(ys[:end])
                if start:
                    uni=base_bank(te[start:end],v[start:end],W,anchor)
                    banks[("uniform",0.)]=append(banks[("uniform",0.)],uni)
                    for strength in STRENGTHS:
                        arms,_=candidate_arms(te[:end],v[:end],W,nb,start,anchor,strength,
                                             rho[:end],qbar,seed+ep*1009+start)
                        for mode in MODES:
                            key=(mode,strength)
                            banks[key]=append(banks[key],arms[mode])
                for key in keys:
                    traj[key].append(100*float((score(z,banks[key]).argmax(1)==yy).float().mean()))
                start=end
            for (mode,strength),a in traj.items():
                rawrows.append({"episode":ep,"metric":metric,"anchor":anchor,"mode":mode,
                    "strength":strength,"A_base":a[0],"A_navg":float(np.mean(a[1:])),
                    "A_avg":float(np.mean(a))})
        print("M49 base-only adaptive validation",ep+1,"/",args.val_episodes,flush=True)
    agg=[]
    for metric in METRICS:
        for mode,strength in trajectory_keys():
            a=[r for r in rawrows if (r["metric"],r["mode"],r["strength"])==(metric,mode,strength)]
            agg.append({"metric":metric,"anchor":anchors[metric],"mode":mode,"strength":strength,
                **{key:float(np.mean([r[key] for r in a])) for key in ("A_base","A_navg","A_avg")}})
    selected={}
    for metric in METRICS:
        a=[r for r in agg if r["metric"]==metric]
        naive=best([r for r in a if r["mode"]=="naive"])
        corrected=best([r for r in a if r["mode"] in SELECTABLE])
        matched=best([r for r in a if r["mode"] in SELECTABLE and r["strength"]==naive["strength"]])
        chosen=best([r for r in a if r["mode"] in ("uniform","naive")+SELECTABLE])
        selected[metric]={"anchor":anchors[metric],"naive":naive,"corrected":corrected,
                          "matched_corrected":matched,"selected":chosen}
    # Cross-metric selection is also locked before official test.
    final=best([selected[m]["selected"] for m in METRICS])
    return selected,final,uniform,ua,rawrows,agg


def paired_rows(q,y,old,arms,info,base,start,meta):
    """Common history intervention: same naive history for every arm.
    Never commit these paired counterfactual banks.
    """
    baseline=score(q,append(old,arms["naive"]))
    p0=baseline.argmax(1)
    good0=p0==y
    cur=y>=start
    hist=~cur
    gap0=group_gap(baseline,start)
    shared=info["shared"]
    out=[]
    for mode,new in arms.items():
        s=score(q,append(old,new))
        p=s.argmax(1)
        good=p==y
        gap=group_gap(s,start)
        row={**meta,"mode":mode,**rates(p,y,base,start),
            "all_acc_change":100*float((good.float()-good0.float()).mean()),
            "current_acc_change":100*float((good[cur].float()-good0[cur].float()).mean()),
            "history_acc_change":100*float((good[hist].float()-good0[hist].float()).mean()),
            "current_to_history_pct":100*float((p[cur]<start).float().mean()),
            "history_to_current_pct":100*float((p[hist]>=start).float().mean()),
            "broken":int((good0&~good).sum()),"corrected":int((~good0&good).sum()),
            "current_gap_change":float((gap-gap0)[cur].mean()),
            "history_gap_change":float((gap-gap0)[hist].mean()),
            "weight_norm":float(new[0].norm(dim=1).mean()),
            "bias_mean":float(new[1].mean())}
        if mode=="stage_linear":
            expected=-(q@shared.T).flatten()
            torch.testing.assert_close(gap-gap0,expected,atol=3e-6,rtol=1e-4)
            row["exact_gap_mae"]=float((gap-gap0-expected).abs().mean())
        out.append(row)
    return out


def mechanism_row(q,y,info,anchor,base,start,meta):
    d,g,r=info["delta"],info["shared"],info["residual"]
    gb=info["base_shared"]
    b=info["beta"]
    energy=d.square().sum(1).mean()
    ge=g.square().sum()
    re=r.square().sum(1).mean()
    torch.testing.assert_close(energy,ge+re,atol=2e-6,rtol=1e-4)
    shared_score=(q@g.T).flatten()
    cur=y>=start
    return {**meta,"anchor_beta":anchor,"beta_mean":float(b.mean()),
        "beta_std":float(b.std(unbiased=False)),"beta_min":float(b.min()),"beta_max":float(b.max()),
        "beta_abs_change":float((b-anchor).abs().mean()),"delta_energy":float(energy),
        "shared_energy":float(ge),"residual_energy":float(re),
        "shared_fraction":float(ge/energy.clamp_min(1e-12)),
        "base_estimated_shared_energy":float(gb.square().sum(1).mean()),
        "base_stage_shared_cos":float((unit(g)*unit(gb.mean(0,keepdim=True))).sum()),
        "shared_score_current":float(shared_score[cur].mean()),
        "shared_score_history":float(shared_score[~cur].mean()),
        "shared_score_rms":float(shared_score.square().mean().sqrt())}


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
        raise ValueError("Need incremental sessions")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nFull base, five novel supports; base-only pseudo-validation; no extra novel reference or replay.\n",encoding="utf-8")
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    configured=float(cfg.DATASET.BETA)
    histories={r:[] for r in range(args.repeats)}
    cov_banks={}
    banks={}
    beta_history={}
    ts,ds,dys=[],[],[]
    rows,mechanism,paired,class_rows,global_controls=[],[],[],[],[]
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids)
        start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class IDs")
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
            x=unit(x.float())
            y=y.to(x.device)
            base_stats=support_stats(x,ids,y)
            cov=pooled_within(base_stats)
            transforms={m:metric_transform(cov,m,args.ridge) for m in METRICS}
            qbars={m:unit(x@w).mean(0) for m,w in transforms.items()}
            selected,final,u,ua,vr,va=validate(x,y,t,cfg,model,seed,len(dm.class_index_in_task[1]),args)
            write_csv(out/"m49_uniform_validation_episodes.csv",u)
            write_csv(out/"m49_uniform_validation.csv",ua)
            write_csv(out/"m49_adaptive_validation_episodes.csv",vr)
            write_csv(out/"m49_adaptive_validation.csv",va)
            (out/"m49_selected.json").write_text(json.dumps({"per_metric":selected,"final":final,
                "selection":"base_train_only_A_avg","full_base":True,"novel_shot":5,
                "historical_weights_frozen":True,"ensemble_for_our_methods":False},indent=2),encoding="utf-8")
            del x,y
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image).float()))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            if session==0:
                st=base_stats
            else:
                idx=support_indices(dataset,ids,5,seed,rep)
                x,y=encode_dataset(model,dataset,idx,dm.train_batchsize_inc,dm.num_workers,start)
                x=unit(x.float())
                y=y.to(x.device)
                st=support_stats(x,ids,y)
                if not bool((st["count"]==5).all()):
                    raise RuntimeError("Unexpected novel support count")
                del x,y
            histories[rep].append(st)
            weighted=shrink_cov(total_cov(st),cfg.TRAINER.BiMC.GAMMA_BASE if session==0 else
                                cfg.TRAINER.BiMC.GAMMA_INC)*len(ids)
            cov_banks[rep]=weighted if session==0 else cov_banks[rep]+weighted
            stat=combine_stats(histories[rep])
            counts=stat["count"]
            means=stat["sum"]/counts[:,None]
            raw=unit(means)
            v=visual_calibration(raw,base,cfg,model)
            core=z@fusion(t,v,configured).T
            mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
            dagger=masked_ensemble(core,mgc,desc_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            rho,var,mismatch=reliability(means,counts,t,base,cov.trace())
            def record(name,s):
                rows.append(score_row(name,s,targets,base,start,session,rep,"novel_5",variant="fixed"))
            record("baseline_bimc",core)
            record("baseline_bimc_dagger",dagger)
            record("baseline_visual_raw",z@raw.T)
            record("baseline_text",z@unit(t).T)
            for metric,W in transforms.items():
                q=unit(z@W)
                anchor=selected[metric]["anchor"]
                record("configured_beta_"+metric,q@weights(fusion(t,v,configured),W).T)
                prefix=(rep,metric)
                keys=trajectory_keys()
                if not session:
                    for mode,strength in keys:
                        banks[prefix+(mode,strength)]=base_bank(t,v,W,anchor)
                    for strength in STRENGTHS:
                        beta_history[prefix+(strength,)]=q.new_full((len(t),),anchor)
                else:
                    k0=prefix+("uniform",0.)
                    old=banks[k0]
                    banks[k0]=append(old,base_bank(t[start:],v[start:],W,anchor))
                    for strength in STRENGTHS:
                        arms,info=candidate_arms(t,v,W,base,start,anchor,strength,rho,
                                                 qbars[metric],seed+rep*1009+session)
                        old_naive=banks[prefix+("naive",strength)]
                        meta={"session":session,"repeat":rep,"metric":metric,"strength":strength}
                        mechanism.append(mechanism_row(q,targets,info,anchor,base,start,meta))
                        paired.extend(paired_rows(q,targets,old_naive,arms,info,base,start,meta))
                        bk=prefix+(strength,)
                        beta_history[bk]=torch.cat((beta_history[bk],info["beta"]))
                        # Global mean matched control: retrospective rebuild of
                        # all weights from stored prototypes; never committed.
                        mean_beta=float(beta_history[bk].mean())
                        sc=q@weights(fusion(t,v,mean_beta),W).T
                        global_controls.append({**meta,"mean_beta":mean_beta,
                            **rates(sc.argmax(1),targets,base,start)})
                        for i,c in enumerate(ids):
                            class_rows.append({**meta,"class_id":int(c),"shot":float(counts[c]),
                                "rho":float(rho[c]),"mean_variance":float(var[c]),
                                "text_mismatch":float(mismatch[c]),"beta":float(info["beta"][i]),
                                "delta_norm":float(info["delta"][i].norm()),
                                "residual_norm":float(info["residual"][i].norm()),
                                "base_shared_norm":float(info["base_shared"][i].norm())})
                        for mode in MODES:
                            key=prefix+(mode,strength)
                            old=banks[key]
                            banks[key]=append(old,arms[mode])
                            torch.testing.assert_close(banks[key][0][:start],old[0],atol=0,rtol=0)
                            torch.testing.assert_close(banks[key][1][:start],old[1],atol=0,rtol=0)
                for mode,strength in keys:
                    record("m47_48_%s_%s_s%g"%(metric,mode,strength),
                           score(q,banks[prefix+(mode,strength)]))
                for family in ("naive","corrected","matched_corrected","selected"):
                    choice=selected[metric][family]
                    record("m49_%s_%s"%(metric,family),score(q,banks[prefix+(choice["mode"],choice["strength"])]))
                if metric==final["metric"]:
                    record("m49_final_selected",score(q,banks[prefix+(final["mode"],final["strength"])]))
            print("M47-M49 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        write_csv(out/"m47_natural_shift.csv",mechanism)
        write_csv(out/"m47_class_reliability.csv",class_rows)
        write_csv(out/"m47_global_mean_control.csv",global_controls)
        write_csv(out/"m48_common_history.csv",paired)
        del dataset,z,targets,zz,yy,desc_score
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(47)
    n,d,base,start=9,12,5,7
    means=unit(torch.randn(n,d))*.8
    counts=torch.tensor([100.]*base+[5.]*(n-base))
    t=unit(torch.randn(n,d))
    v=unit(means)
    W=torch.eye(d)
    q=unit(torch.randn(90,d))
    y=torch.arange(90)%n
    qbar=q.mean(0)
    rho,var,mismatch=reliability(means,counts,t,base,torch.tensor(.5))
    assert bool(((rho>=0)&(rho<=1)).all())
    arms,info=candidate_arms(t,v,W,base,start,.65,.5,rho,qbar,47)
    assert len(arms)==len(MODES)
    old=base_bank(t[:start],v[:start],W,.65)
    rows=paired_rows(q,y,old,arms,info,base,start,{})
    assert len(rows)==len(MODES)
    assert next(r for r in rows if r["mode"]=="stage_linear")["exact_gap_mae"]<1e-6
    zero,detail=candidate_arms(t,v,W,base,start,.65,0.,rho,qbar,47)
    for p,b in zero.values():
        torch.testing.assert_close(p,detail["p0"],atol=2e-6,rtol=1e-4)
        torch.testing.assert_close(b,torch.zeros_like(b),atol=2e-6,rtol=0)
    mechanism_row(q,y,info,.65,base,start,{})
    print("M47-M49 synthetic checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--output",default="output/mechanism_m47_m49")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes)<1 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
