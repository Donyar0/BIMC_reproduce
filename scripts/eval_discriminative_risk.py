"""M32-M35: discriminative risk of cross-modal prototype calibration.

Frozen CLIP. M32-M34 use independent training reference means ONLY in
diagnostics. M35 uses observed support and base train statistics only.
All test-set sweeps and synthetic perturbations are diagnostic, not selection.
"""
import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_motivating_experiments import (
    unit, span_basis, project, rates, write_csv, covariance_scores,
    description_scores, masked_ensemble, covariance_spectrum,
    distribution_metric, reliability_visual_proto, split_offset_proto,
)
from scripts.eval_fscil_motivation import (
    support_stats, combine_stats, raw_protos, total_cov, shrink_cov,
    pooled_within, class_permutations, select_support, calibrated_visual,
    score_row, repeat_summary,
)


def tangent(p,a):
    return a-(a*p).sum(-1,keepdim=True)*p


def log_direction(p,a):
    """Log map of unit a at unit p, with angle in radians."""
    dot=(p*a).sum(-1,keepdim=True).clamp(-1,1)
    u=tangent(p,a)
    angle=torch.atan2(u.norm(dim=-1,keepdim=True),dot)
    return unit(u)*angle


def exp_direction(p,d):
    angle=d.norm(dim=-1,keepdim=True)
    return unit(torch.cos(angle)*p+torch.sin(angle)*unit(d))


def angular_distance(p,a):
    return torch.atan2(tangent(p,a).norm(dim=-1),(p*a).sum(-1).clamp(-1,1))


def closest(p,bank,indices):
    if not len(indices):
        return None
    return int(indices[(bank[indices]@p).argmax()])


def tangent_basis(p,directions):
    if not directions.numel():
        return p.new_zeros((p.numel(),0))
    d=tangent(p,directions)
    _,s,vh=torch.linalg.svd(d,full_matrices=False)
    if not len(s) or float(s.max())<1e-8:
        return p.new_zeros((p.numel(),0))
    k=int((s>s.max()*1e-5).sum())
    return vh[:k].T.contiguous()


def rival_indices(c,t,v,base,k):
    """Use text similarity to identify rivals, their visual means for directions.
    Balance base/novel candidate pools to avoid selecting only base neighbors.
    """
    similarity=unit(t)@unit(t[c:c+1]).T
    similarity=similarity.flatten()
    ids=torch.arange(len(t),device=t.device)
    out=[]
    for pool in (ids[ids<base],ids[(ids>=base)&(ids!=c)]):
        pool=pool[pool!=c]
        if len(pool):
            out.extend(pool[similarity[pool].topk(min(k,len(pool))).indices].tolist())
    return out


def matched_random_basis(p,k,seed):
    if not k:
        return p.new_zeros((p.numel(),0))
    gen=torch.Generator(device="cpu").manual_seed(seed)
    a=torch.randn(k,p.numel(),generator=gen).to(p.device)
    return tangent_basis(p,a)


def risk_prototypes(t,v,raw_norm,counts,base,cov,strength,mode,k,seed,q=None,
                    match_angles=None):
    """One visual-space prototype per class, no fixed BiMC beta or ensemble.

    Signal proxy: base residual second moment about aligned text prior.
    Noise proxy: delta-method tangent covariance of normalized sample mean.
    The calibrated visual mean's sampling covariance is approximated, not exact.
    Directional version shrinks rival-span and orthogonal residual separately.
    Base visual means unchanged. Same prior and strength for matched controls.
    """
    v=unit(v)
    g=(v[:base]-t[:base]).mean(0,keepdim=True)
    prior=unit(t+g)
    residual=v[:base]-prior[:base]
    result=v.clone()
    info=[]
    for c in range(base,len(v)):
        p=v[c]
        toward=log_direction(p,prior[c])
        theta=toward.norm()
        # Delta-method tangent covariance, trace corrected for normalization.
        scale=(counts[c]*raw_norm[c].square().clamp_min(.05)).clamp_min(1e-8)
        cov_p=cov@p
        noise=(cov.trace()-p@cov_p).clamp_min(0)/scale
        # Compare a common base residual second moment in target tangent space.
        rr=tangent(p,residual)
        signal=rr.square().sum(-1).mean().clamp_min(1e-8)
        if mode=="shot":
            a=strength/(counts[c]+strength)
            delta=a*toward
            ni=noise
            si=signal
            rank=0
        elif mode in ("isotropic","angle_matched"):
            a=strength*noise/(signal+strength*noise).clamp_min(1e-8)
            delta=a*toward
            ni=noise
            si=signal
            rank=0
        else:
            rivals=rival_indices(c,t,v,base,k)
            rival_q=tangent_basis(p,v[rivals])
            if mode=="rival":
                b=rival_q
            elif mode=="random":
                b=matched_random_basis(p,rival_q.shape[1],seed+7919*c)
            elif mode=="semantic":
                # Match rival rank, use top text-span directions in tangent space.
                b=tangent_basis(p,q.T)[:,:rival_q.shape[1]]
            else:
                raise ValueError("Unknown risk mode "+mode)
            rank=b.shape[1]
            inside=project(toward[None,:],b)[0]
            outside=toward-inside
            ni=torch.minimum((b*(cov@b)).sum().clamp_min(0)/scale,noise)
            no=(noise-ni).clamp_min(0)
            si=(rr@b).square().sum(-1).mean().clamp_min(1e-8)
            so=(signal-si).clamp_min(1e-8)
            ai=strength*ni/(si+strength*ni).clamp_min(1e-8)
            ao=strength*no/(so+strength*no).clamp_min(1e-8)
            delta=ai*inside+ao*outside
        if match_angles is not None:
            target=match_angles[c]
            if float(target)>1e-10 and float(delta.norm())<1e-10:
                # Degenerate direction: use the common prior direction.
                delta=toward
            delta=unit(delta[None,:])[0]*target
        result[c]=exp_direction(p,delta)
        info.append({"class_id":c,"mode":mode,"rank":rank,
                     "shot":int(counts[c]),"strength":strength,
                     "prior_angle_deg":float(theta*180/math.pi),
                     "move_angle_deg":float(angular_distance(p,result[c])*180/math.pi),
                     "noise_total":float(noise),"signal_total":float(signal),
                     "noise_span":float(ni),"signal_span":float(si)})
    return result,info


def metric_scores(z,p,spectrum,args):
    if spectrum is None:
        return z@unit(p).T
    return distribution_metric(z,p,spectrum,args.ridge,args.retain)


MODES=("shot","isotropic","semantic","random","rival")
STRENGTHS=(0.,.5,1.,2.,4.,8.)


def validate_risk(x,y,t,cfg,model,args,seed,base_way):
    """Pseudo-FSCIL on base TRAIN only; disjoint held-out queries.
    Tune each mode on complete pseudo trajectories; no reference means.
    """
    n=len(t)
    nb=max(1,min(n-1,int(.6*n)))
    results={(metric,mode,s):[] for metric in ("cosine","whitened")
             for mode in MODES for s in STRENGTHS}
    for ep in range(args.val_episodes):
        gen=torch.Generator(device="cpu").manual_seed(seed+35001+ep)
        order=torch.randperm(n,generator=gen).tolist()
        means,counts,train_x,train_y,zz,yy=[],[],[],[],[],[]
        for j,old in enumerate(order):
            a=x[y==old]
            if len(a)<6:
                raise ValueError("Need >=6 base training images per class")
            perm=torch.randperm(len(a),generator=gen).to(x.device)
            nh=min(20,len(a)-5,max(1,len(a)//5))
            val=a[perm[:nh]]
            train=a[perm[nh:]]
            if j>=nb:
                train=train[:5]
            else:
                train_x.append(train)
                train_y.append(torch.full((len(train),),j,device=x.device,dtype=torch.long))
            means.append(train.mean(0))
            counts.append(len(train))
            zz.append(val)
            yy.append(torch.full((len(val),),j,device=x.device,dtype=torch.long))
        mu=torch.stack(means)
        raw=unit(mu)
        v=calibrated_visual(raw,nb,cfg,model)
        ns=x.new_tensor(counts)
        cov=pooled_within(support_stats(torch.cat(train_x),range(nb),torch.cat(train_y)))
        te=t[order]
        trajectory={key:[] for key in results}
        for end in [nb]+list(range(nb+base_way,n,base_way))+[n]:
            z=torch.cat(zz[:end])
            target=torch.cat(yy[:end])
            q=span_basis(te[:end])
            q=q[:,:min(args.rank,q.shape[1])]
            spectrum=covariance_spectrum(cov,q)
            for mode in MODES:
                for s in STRENGTHS:
                    p,_=risk_prototypes(te[:end],v[:end],mu[:end].norm(dim=-1),
                        ns[:end],nb,cov,s,mode,args.rivals,seed,q)
                    for metric,spec in (("cosine",None),("whitened",spectrum)):
                        pred=metric_scores(z,p,spec,args).argmax(-1)
                        trajectory[(metric,mode,s)].append(100*float((pred==target).float().mean()))
        for key,acc in trajectory.items():
            results[key].append((acc[0],sum(acc[1:])/len(acc[1:]),sum(acc)/len(acc)))
        print("M35 base pseudo-validation",ep+1,"/",args.val_episodes,flush=True)
    rows=[]
    selected={}
    for (metric,mode,s),values in results.items():
        m=np.mean(values,axis=0)
        rows.append({"metric":metric,"mode":mode,"strength":s,
                     "A_base":float(m[0]),"A_navg":float(m[1]),"A_avg":float(m[2])})
    for metric in ("cosine","whitened"):
        for mode in MODES:
            best=max((r for r in rows if r["metric"]==metric and r["mode"]==mode),
                     key=lambda r:(r["A_avg"],r["A_navg"],-r["strength"]))
            selected[metric,mode]=best["strength"]
    return selected,rows


def single_column_stats(z,y,bank,c,new,old_score=None):
    """Efficiently replace ONE prototype. All other logits stay fixed."""
    scores=z@unit(bank).T if old_score is None else old_score
    old=scores[:,c]
    new_score=z@unit(new[None,:]).T
    new_score=new_score[:,0]
    rest=scores.clone()
    rest[:,c]=-torch.inf
    rival,rival_id=rest.max(-1)
    pred=torch.where(new_score>rival,torch.full_like(rival_id,c),rival_id)
    # Exact tie behavior agrees with torch.argmax (lowest index).
    pred=torch.where((new_score==rival)&(c<rival_id),torch.full_like(pred,c),pred)
    old_pred=scores.argmax(-1)
    mask=y==c
    other=~mask
    def mean(a):
        return float(a.float().mean()) if a.numel() else None
    return {"class_acc":100*mean(pred[mask]==c) if mask.any() else None,
            "class_margin":mean((new_score-rival)[mask]),
            "class_margin_change":mean((new_score-old)[mask]),
            "all_acc":100*mean(pred==y),
            "other_acc":100*mean(pred[other]==y[other]) if other.any() else None,
            "false_positive_to_class_pct":100*mean(pred[other]==c) if other.any() else None,
            "broken_count":int(((old_pred==y)&(pred!=y)).sum()),
            "corrected_count":int(((old_pred!=y)&(pred==y)).sum())},pred


def risk_projection(e,b):
    return float((e@b).square().sum()) if b.numel() else 0.


def m32_m34(z,y,t,v,raw,refs,ids,base,shot,session,repeat,args,beta,run32,run34):
    """Per-class intervention, fixed other prototypes; reference diagnostic only."""
    rows,changes=[],[]
    g=(v[:base]-t[:base]).mean(0,keepdim=True)
    q=span_basis(t)
    q=q[:,:min(args.rank,q.shape[1])]
    core=unit(beta*t+(1-beta)*v)
    aligned=unit(t+g)
    scores=z@v.T
    for i,c in enumerate(ids):
        c=int(c)
        ref=refs[i]
        rivals=rival_indices(c,t,v,base,args.rivals)
        b=tangent_basis(ref,v[rivals])
        e0=v[c]-ref
        variants={"visual_raw":raw[c],"visual_calibrated":v[c],"text_aligned":aligned[c],
                  "bimc_fused":core[c],"reference_oracle":ref}
        for weight in (0.,.25,.5,.75,1.):
            variants["aligned_mix_%.2f"%weight]=unit(((1-weight)*v[c]+weight*aligned[c])[None,:])[0]
        base_stats,_=single_column_stats(z,y,v,c,v[c],scores)
        for name,p in variants.items():
            e=p-ref
            stat,pred=single_column_stats(z,y,v,c,p,scores)
            meta={"session":session,"repeat":repeat,"shot":shot,"class_id":c,
                  "variant":name,"reference_n":args.reference_counts[c],
                  "rival_rank":b.shape[1]}
            err=float(e.square().sum())
            competitor_error=risk_projection(e,b)
            if run32:
                rows.append({**meta,"sq_error":err,
                    "angular_error_deg":float(angular_distance(ref,p)*180/math.pi),
                    "rival_projected_error":competitor_error,
                    "nonrival_error":max(0.,err-competitor_error),
                    **stat})
            if run34 and name not in ("visual_calibrated","reference_oracle"):
                delta=p-v[c]
                error_change=float(e.square().sum()-e0.square().sum())
                # Exact squared error identity: change = 2 e0^T delta + ||delta||^2.
                linear=2*float(e0@delta)
                move=float(delta.square().sum())
                margin_change=stat["class_margin"]-base_stats["class_margin"]
                changes.append({**meta,"error_before":float(e0.square().sum()),
                    "error_after":err,"error_change":error_change,
                    "linear_error_term":linear,"move_energy":move,
                    "error_identity_residual":error_change-linear-move,
                    "rival_error_change":competitor_error-risk_projection(e0,b),
                    "inside_error_change":float((e@q).square().sum()-(e0@q).square().sum()),
                    "outside_error_change":float((e-project(e[None,:],q)[0]).square().sum()-
                                                 (e0-project(e0[None,:],q)[0]).square().sum()),
                    "class_acc_change":stat["class_acc"]-base_stats["class_acc"],
                    "margin_change":margin_change,
                    "error_decreased_margin_decreased":int(error_change< -1e-8 and margin_change< -1e-8),
                    "error_decreased_acc_decreased":int(error_change< -1e-8 and stat["class_acc"]<base_stats["class_acc"]),
                    "novel_to_base_pct":100*float((pred[y>=base]<base).float().mean()),
                    **stat})
    return rows,changes


def m33(z,y,t,v,refs,ids,base,shot,session,repeat,args):
    """One reference-centered intervention at a time; equal angular length."""
    rows=[]
    g=(v[:base]-t[:base]).mean(0,keepdim=True)
    ids_all=torch.arange(len(v),device=v.device)
    for i,c in enumerate(ids):
        c=int(c)
        ref=refs[i]
        bank=v.clone()
        bank[c]=ref
        scores=z@bank.T
        b=closest(ref,bank,ids_all[:base])
        n=closest(ref,bank,ids_all[(ids_all>=base)&(ids_all!=c)])
        toward=tangent(ref,bank[b])
        if float(toward.norm())<1e-8:
            continue
        toward=unit(toward[None,:])[0]
        gen=torch.Generator(device="cpu").manual_seed(args.seed_used+33013+repeat*1009+c)
        random=tangent(ref,torch.randn(ref.shape,generator=gen).to(ref.device))
        orth=random-(random@toward)*toward
        # Orthogonal to nearest base direction AND reference, not all boundaries.
        directions={"toward_base":toward,"away_base":-toward,
                    "orthogonal_base":orth,"random":random,
                    "shared_gap":tangent(ref,g[0]),
                    "class_residual":tangent(ref,v[c]-t[c]-g[0])}
        if n is not None:
            directions["toward_novel"]=tangent(ref,bank[n])
        baseline,_=single_column_stats(z,y,bank,c,ref,scores)
        for angle in args.angles_parsed:
            for direction,d in directions.items():
                if float(d.norm())<1e-8:
                    continue
                p=exp_direction(ref,unit(d[None,:])[0]*(angle*math.pi/180))
                actual=float(angular_distance(ref,p)*180/math.pi)
                assert abs(actual-angle)<1e-3
                stat,pred=single_column_stats(z,y,bank,c,p,scores)
                rows.append({"session":session,"repeat":repeat,"shot":shot,"class_id":c,
                             "direction":direction,"angle_deg":angle,"actual_angle_deg":actual,
                             "nearest_base":b,"nearest_novel":n,
                             "sq_error":float((p-ref).square().sum()),
                             "class_acc_change":stat["class_acc"]-baseline["class_acc"],
                             "all_acc_change":stat["all_acc"]-baseline["all_acc"],
                             "class_margin_change":stat["class_margin"]-baseline["class_margin"],
                             "class_to_base_pct":100*float((pred[y==c]<base).float().mean()),
                             **stat})
    return rows


def summarize_diagnostics(rows,keys,metrics):
    groups={}
    for row in rows:
        key=tuple(row[k] for k in keys)
        groups.setdefault(key,[]).append(row)
    out=[]
    for key,rr in groups.items():
        row=dict(zip(keys,key))
        row["observations"]=len(rr)
        for m in metrics:
            values=[r[m] for r in rr if r.get(m) is not None]
            row[m]=float(np.mean(values)) if values else None
        out.append(row)
    return out


@torch.no_grad()
def run(args):
    import json
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    seed=cfg.SEED if args.seed is None else args.seed
    args.seed_used=seed
    set_seed(seed)
    set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg)
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    suites=set(args.suite.split(","))
    if not suites or not suites<={"m32","m33","m34","m35"}:
        raise ValueError("Invalid suite")
    shots=sorted(set(int(v) for v in args.shots.split(",")))
    if not shots or min(shots)<1 or 5 not in shots:
        raise ValueError("Positive shots including 5 required")
    max_shot=max(shots)
    args.angles_parsed=[float(a) for a in args.angles.split(",")]
    if any(not 0<a<90 for a in args.angles_parsed):
        raise ValueError("Angles must be in (0,90)")
    args.reference_counts={}
    base=len(dm.class_index_in_task[0])
    expected=len(dm.class_index_in_task)
    if expected<2:
        raise ValueError("Need at least one novel session")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nReference means and test labels NEVER used for M35 fitting.\n",encoding="utf-8")
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    histories={(rep,k):[] for rep in range(args.repeats) for k in shots}
    cov_banks={}
    ts,ds,dys=[],[],[]
    rows,rows32,rows33,rows34,info35=[],[],[],[],[]
    prior_cov=None
    selected=None
    beta=float(cfg.DATASET.BETA)
    w=1-beta
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids)
        start=sum(len(a) for a in ts)
        if not np.array_equal(ids,np.arange(start,start+len(ids))):
            raise RuntimeError("Expected contiguous class IDs")
        names=np.asarray(dm.class_names)[ids]
        loader=dm.get_dataloader(session,source="train",mode="test",accumulate_past=False)
        x,y,_=model.inference_all_img_feature(loader,int(ids[0]))
        x=unit(x)
        y=y.to(x.device).long().reshape(-1)
        tf,_=model.inference_text_feature(names,dm.template,int(ids[0]))
        desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,int(ids[0]))
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*tf.float()+lam*dp.float())
        ds.append(desc.float())
        dys.append(labels)
        t=torch.cat(ts)
        if session==0:
            base_stats=support_stats(x,ids,y)
            prior_cov=pooled_within(base_stats)
            if "m35" in suites:
                selected,validation=validate_risk(x,y,t,cfg,model,args,seed,len(dm.class_index_in_task[1]))
                write_csv(out/"m35_validation.csv",validation)
                (out/"m35_selected.json").write_text(json.dumps(
                    {"selection":"base_train_pseudo_A_avg",
                     "parameters":{m+"_"+s:v for (m,s),v in selected.items()},
                     "ensemble":False},indent=2),encoding="utf-8")
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image)))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        q=span_basis(t)
        q=q[:,:min(args.rank,q.shape[1])]
        spectrum=covariance_spectrum(prior_cov,q)
        desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            perms=class_permutations(x,y,ids,seed,rep)
            refs=None
            if session and suites&{"m32","m33","m34"}:
                # Current-session references are disjoint from ALL shot prefixes.
                ref_list=[]
                for c in ids:
                    idx=perms[int(c)][max_shot:]
                    if not len(idx):
                        raise ValueError("No disjoint reference for class %s"%c)
                    args.reference_counts[int(c)]=len(idx)
                    ref_list.append(unit(x[idx].mean(0,keepdim=True))[0])
                refs=torch.stack(ref_list)
            for shot in shots:
                key=(rep,shot)
                if session==0:
                    st=base_stats
                else:
                    sx,sy=select_support(x,y,ids,perms,shot)
                    st=support_stats(sx,ids,sy)
                    del sx,sy
                histories[key].append(st)
                weighted=shrink_cov(total_cov(st),cfg.TRAINER.BiMC.GAMMA_BASE if session==0 else
                                    cfg.TRAINER.BiMC.GAMMA_INC)*len(ids)
                cov_banks[key]=weighted if session==0 else cov_banks[key]+weighted
                combined=combine_stats(histories[key])
                counts=combined["count"]
                raw_mean=combined["sum"]/counts[:,None]
                raw=unit(raw_mean)
                v=calibrated_visual(raw,base,cfg,model)
                g=(v[:base]-t[:base]).mean(0,keepdim=True)
                core=unit(beta*t+w*v)
                core_score=z@core.T
                setting="novel_%d"%shot
                def record(name,score,variant="fixed"):
                    rows.append(score_row(name,score,targets,base,int(ids[0]),session,rep,setting,
                                          config_id=variant,variant=variant))
                # BiMC dagger is an isolated benchmark only.
                mgc=covariance_scores(z,v,cov_banks[key]/len(t))
                dagger=masked_ensemble(core_score,mgc,desc_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
                record("baseline_bimc",core_score)
                record("baseline_bimc_dagger",dagger)
                record("baseline_visual_raw",z@raw.T)
                record("baseline_visual_calibrated",z@v.T)
                record("baseline_text",z@unit(t).T)
                p14=split_offset_proto(t,g,v-t-g,q,w,w,w*args.rho)
                record("baseline_m14",z@unit(p14).T)
                p28,_,_=reliability_visual_proto(t,v,g,q,prior_cov,counts,base,args.m28_strength)
                record("baseline_m28_single",metric_scores(z,p28,spectrum,args))
                if refs is not None:
                    if suites&{"m32","m34"}:
                        a,b=m32_m34(z,targets,t,v,raw,refs,ids,base,shot,session,rep,args,beta,
                                     "m32" in suites,"m34" in suites)
                        rows32.extend(a)
                        rows34.extend(b)
                    if "m33" in suites:
                        rows33.extend(m33(z,targets,t,v,refs,ids,base,shot,session,rep,args))
                if "m35" in suites:
                    for metric,spec in (("cosine",None),("whitened",spectrum)):
                        # independently validation-selected parameters
                        for mode in MODES:
                            strength=selected[metric,mode]
                            p,info=risk_prototypes(t,v,raw_mean.norm(dim=-1),counts,base,prior_cov,
                                strength,mode,args.rivals,seed,q)
                            record("m35_"+metric+"_"+mode,metric_scores(z,p,spec,args),
                                   "selected_strength=%s"%strength)
                            if mode=="rival":
                                info35.extend({"session":session,"repeat":rep,"shot_setting":shot,
                                               "metric":metric,**a} for a in info)
                        # Match actual angular movement per class with the rival method.
                        strength=selected[metric,"rival"]
                        rival,_=risk_prototypes(t,v,raw_mean.norm(dim=-1),counts,base,prior_cov,
                            strength,"rival",args.rivals,seed,q)
                        angles=angular_distance(v,rival)
                        for mode in ("isotropic","random","semantic"):
                            matched,_=risk_prototypes(t,v,raw_mean.norm(dim=-1),counts,base,prior_cov,
                                strength,mode,args.rivals,seed,q,angles)
                            torch.testing.assert_close(angular_distance(v,matched),angles,atol=2e-5,rtol=1e-4)
                            record("m35_"+metric+"_angle_matched_"+mode,metric_scores(z,matched,spec,args),
                                   "rival_strength=%s"%strength)
                        record("m35_"+metric+"_no_denoise",metric_scores(z,v,spec,args))
            print("Session",session,"repeat",rep+1,"/",args.repeats,"complete",flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        write_csv(out/"m32_error_accuracy.csv",rows32)
        write_csv(out/"m32_summary.csv",summarize_diagnostics(rows32,["shot","variant"],
            ["sq_error","angular_error_deg","rival_projected_error","nonrival_error","class_acc","class_margin"]))
        write_csv(out/"m33_equal_angle.csv",rows33)
        write_csv(out/"m33_summary.csv",summarize_diagnostics(rows33,["shot","angle_deg","direction"],
            ["actual_angle_deg","sq_error","class_acc_change","all_acc_change","class_margin_change","class_to_base_pct"]))
        write_csv(out/"m34_calibration_effect.csv",rows34)
        write_csv(out/"m34_summary.csv",summarize_diagnostics(rows34,["shot","variant"],
            ["error_change","linear_error_term","move_energy","rival_error_change","inside_error_change",
             "outside_error_change","class_acc_change","margin_change","error_decreased_margin_decreased",
             "error_decreased_acc_decreased"]))
        write_csv(out/"m35_risk_details.csv",info35)
        del x,y,loader,z,targets,zz,yy,desc_score
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(7)
    p=unit(torch.randn(8,12))
    a=unit(torch.randn(8,12))
    torch.testing.assert_close(exp_direction(p,log_direction(p,a)),a,atol=1e-5,rtol=1e-5)
    d=unit(tangent(p,a))*.2
    torch.testing.assert_close(angular_distance(p,exp_direction(p,d)),torch.full((8,),.2),atol=1e-6,rtol=1e-5)
    z=unit(torch.randn(40,12))
    y=torch.arange(40)%8
    stats,pred=single_column_stats(z,y,p,4,a[4])
    replacement=p.clone()
    replacement[4]=a[4]
    assert torch.equal(pred,(z@replacement.T).argmax(-1))
    cov=torch.eye(12)*.03
    counts=torch.tensor([100.]*4+[5.]*4)
    q=span_basis(a)
    rival,_=risk_prototypes(a,p,torch.ones(8),counts,4,cov,2.,"rival",2,1,q)
    torch.testing.assert_close(rival[:4],p[:4])
    angles=angular_distance(p,rival)
    for mode in MODES:
        r,_=risk_prototypes(a,p,torch.ones(8),counts,4,cov,2.,mode,2,1,q)
        assert torch.isfinite(r).all()
        torch.testing.assert_close(r[:4],p[:4])
        zero,_=risk_prototypes(a,p,torch.ones(8),counts,4,cov,0.,mode,2,1,q)
        torch.testing.assert_close(zero,p,atol=1e-6,rtol=1e-5)
    for mode in ("isotropic","random","semantic"):
        r,_=risk_prototypes(a,p,torch.ones(8),counts,4,cov,2.,mode,2,1,q,angles)
        torch.testing.assert_close(angular_distance(p,r),angles,atol=2e-5,rtol=1e-4)
    args=argparse.Namespace(rank=8,rivals=2,reference_counts={4:30},angles_parsed=[5.,10.],seed_used=1)
    r32,r34=m32_m34(z,y,a,p,p,p[4:5],[4],4,5,1,0,args,.6,True,True)
    assert r32 and r34 and max(abs(r["error_identity_residual"]) for r in r34)<1e-5
    r33=m33(z,y,a,p,p[4:5],[4],4,5,1,0,args)
    assert r33 and max(abs(r["actual_angle_deg"]-r["angle_deg"]) for r in r33)<1e-3
    print("M32-M35 synthetic checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="m32,m33,m34,m35")
    p.add_argument("--shots",default="1,5,10")
    p.add_argument("--angles",default="5,10,20")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--rank",type=int,default=64)
    p.add_argument("--rivals",type=int,default=2,help="Nearest semantic rivals per base/novel group")
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--retain",type=float,default=.5)
    p.add_argument("--rho",type=float,default=.5)
    p.add_argument("--m28_strength",type=float,default=1.)
    p.add_argument("--output",default="output/discriminative_risk")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes,args.rank,args.rivals)<1:
        p.error("Positive repeat/episode/rank/rival counts required")
    if not 0<args.ridge<=1 or not 0<=args.retain<=1 or not 0<=args.rho<=1 or args.m28_strength<0:
        p.error("Invalid baseline parameters")
    run(args)


if __name__=="__main__":
    main()
