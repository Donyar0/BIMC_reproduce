"""M36: source-controlled decision-aware prototype calibration for FSCIL.

No CLIP training, old support replay, extra novel images or test adaptation.
BiMC dagger is an isolated benchmark. Base-train pseudo-FSCIL selects the
ordinary calibration strength for each source/metric, then shares it with
the decision-aware arm. Each arm freezes previously committed prototypes.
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
from scripts.eval_motivating_experiments import (
    unit, rates, write_csv, covariance_scores, description_scores, masked_ensemble,
)
from scripts.eval_fscil_motivation import (
    support_stats, combine_stats, total_cov, shrink_cov, pooled_within,
    calibrated_visual, score_row, repeat_summary,
)
from scripts.eval_discriminative_risk import tangent, log_direction, exp_direction, angular_distance

SOURCES=("visual","text","joint")
METRICS=("cosine","whitened")
ALPHAS=(0.,.1,.2,.4,.6)


def source_priors(raw,t,base,start,tau):
    # Visual prior uses NO text information; historical base means only.
    u=raw[start:]
    visual=unit((tau*u@raw[:base].T).softmax(-1)@raw[:base])
    gap=(raw[:base]-t[:base]).mean(0,keepdim=True)
    text=unit(t[start:]+gap)
    return {"visual":visual,"text":text,"joint":unit(visual+text)}


def metric_transform(cov,metric,ridge):
    if metric=="cosine":
        return torch.eye(len(cov),device=cov.device,dtype=cov.dtype)
    eigen,basis=torch.linalg.eigh((cov+cov.T)*.5)
    eigen=eigen.clamp_min(0)
    reg=((1-ridge)*eigen+ridge*eigen.mean().clamp_min(1e-10)).clamp_min(1e-10)
    return basis*reg.rsqrt()


def metric_score(z,p,W):
    return unit(z@W)@unit(p@W).T


def pair_indices(raw,W,start,k):
    """Same rival pairs for every knowledge source, no candidate/query labels.
    For each current class, select top-k old and top-k other current classes.
    Include both ordered directions; deduplicate current-current pairs.
    """
    h=unit(raw@W)
    pairs=set()
    n=len(raw)
    ids=torch.arange(n,device=raw.device)
    for c in range(start,n):
        for pool in (ids[:start],ids[(ids>=start)&(ids!=c)]):
            if len(pool):
                rivals=pool[(h[pool]@h[c]).topk(min(k,len(pool))).indices]
                for j in rivals.tolist():
                    pairs.add((c,j))
                    pairs.add((j,c))
    if not pairs:
        raise ValueError("No class competitors")
    a,b=zip(*sorted(pairs))
    return (torch.tensor(a,device=raw.device),torch.tensor(b,device=raw.device))


def risk_context(means,counts,cov,W,start,k,reg=.1):
    # z is approximated by a Gaussian BEFORE query normalization;
    # normalization multiplies all scores of one query by a positive scalar.
    # Pairwise standardized margins therefore approximate ranking risk.
    raw=unit(means)
    a,b=pair_indices(raw,W,start,k)
    c=(cov+cov.T)*.5
    scale=c.diag().mean().clamp_min(1e-10)
    c=(1-reg)*c+reg*scale*torch.eye(len(c),device=c.device,dtype=c.dtype)
    return {"mu":means@W,"cov":W.T@c@W,"counts":counts,"W":W,
            "a":a,"b":b,"start":start}


def pair_risk(bank,ctx,old_weight):
    # Delta-method / Gaussian predictive proxy. Class means are independent
    # of candidate motion, but estimated from observed supports, not truth.
    p=unit(bank@ctx["W"])
    a,b=ctx["a"],ctx["b"]
    d=p[a]-p[b]
    mean=(ctx["mu"][a]*d).sum(-1)
    var=((d@ctx["cov"])*d).sum(-1).clamp_min(1e-10)
    var=var*(1+ctx["counts"][a].reciprocal())
    standardized=mean/var.sqrt()
    # Softplus retains useful gradients for hard confusions.
    losses=F.softplus(-standardized)
    novel=a>=ctx["start"]
    current_loss=losses[novel].mean()
    old_loss=losses[~novel].mean() if (~novel).any() else losses.new_zeros(())
    return current_loss+old_weight*old_loss,current_loss,old_loss


def ordinary_move(raw,prior,alpha,angles=None):
    direction=log_direction(raw,prior)
    if angles is not None:
        direction=unit(direction)*angles[:,None]
    else:
        direction=alpha*direction
    return exp_direction(raw,direction)


def guarded_move(old,raw,nominal,ctx,args):
    """Optimize only current prototypes on fixed-angle spheres around raw.

    Shared risk objective accounts for both directions of each rival pair:
    current->old and old->current, plus current->current. At each step search
    tangent directions with a monotone surrogate acceptance rule. Historical
    prototypes never change. This is NOT a guarantee of true test risk.
    """
    angles=angular_distance(raw,nominal)
    direction=unit(log_direction(raw,nominal))
    def bank_from(d):
        return torch.cat((old,exp_direction(raw,d*angles[:,None])),dim=0)
    def assess(d):
        return pair_risk(bank_from(d),ctx,args.old_weight)
    before=assess(direction)
    best=before[0].detach()
    accepted=0
    if float(angles.max())>1e-8:
        for _ in range(args.steps):
            with torch.enable_grad():
                variable=direction.detach().requires_grad_(True)
                loss=assess(variable)[0]
                grad=torch.autograd.grad(loss,variable)[0]
            # Project gradient onto tangent to raw, then tangent to direction.
            grad=tangent(raw,grad)
            grad=tangent(direction,grad)
            step=unit(grad)
            chosen=None
            for size in (.5,.25,.1,.05):
                candidate=unit(tangent(raw,direction-size*step))
                # Zero-motion rows remain unchanged.
                candidate=torch.where((angles>1e-8)[:,None],candidate,direction)
                value=assess(candidate)[0].detach()
                if bool(torch.isfinite(value)) and float(value)<float(best)-1e-8:
                    best=value
                    chosen=candidate.detach()
            if chosen is None:
                break
            direction=chosen
            accepted+=1
    final=bank_from(direction)[len(old):]
    after=assess(direction)
    torch.testing.assert_close(angular_distance(raw,final),angles,atol=3e-5,rtol=1e-4)
    if float(after[0])>float(before[0])+1e-6:
        raise RuntimeError("Risk surrogate increased despite line search")
    return final,{"risk_before":float(before[0]),"risk_after":float(after[0]),
                  "current_risk_before":float(before[1]),"current_risk_after":float(after[1]),
                  "old_risk_before":float(before[2]),"old_risk_after":float(after[2]),
                  "mean_move_deg":float(angles.mean()*180/math.pi),
                  "max_angle_mismatch_deg":float((angular_distance(raw,final)-angles).abs().max()*180/math.pi),
                  "accepted_steps":accepted}


def pseudo_episodes(x,y,t,seed,episodes,way):
    """Only base-training images: held-out queries, disjoint from supports."""
    n=len(t)
    nb=max(1,min(n-1,int(.6*n)))
    for ep in range(episodes):
        gen=torch.Generator(device="cpu").manual_seed(seed+36001+ep)
        order=torch.randperm(n,generator=gen).tolist()
        means,counts,train_x,train_y,zz,yy=[],[],[],[],[],[]
        for j,old in enumerate(order):
            a=x[y==old]
            if len(a)<6:
                raise ValueError("Need >=6 base train images per class")
            perm=torch.randperm(len(a),generator=gen).to(x.device)
            nh=min(20,len(a)-5,max(1,len(a)//5))
            valid=a[perm[:nh]]
            train=a[perm[nh:]]
            if j>=nb:
                train=train[:5]
            else:
                train_x.append(train)
                train_y.append(torch.full((len(train),),j,device=x.device,dtype=torch.long))
            means.append(train.mean(0))
            counts.append(len(train))
            zz.append(valid)
            yy.append(torch.full((len(valid),),j,device=x.device,dtype=torch.long))
        cov=pooled_within(support_stats(torch.cat(train_x),range(nb),torch.cat(train_y)))
        yield torch.stack(means),x.new_tensor(counts),t[order],cov,nb,zz,yy


def validate(x,y,t,seed,way,args,tau):
    """Select alpha for ordinary calibration, share exactly with guarded arm.
    No guarded hyperparameter or final test result enters selection.
    """
    keys=[(metric,source,a) for metric in METRICS for source in SOURCES for a in ALPHAS]
    values={k:[] for k in keys}
    for ep,(means,counts,te,cov,nb,zz,yy) in enumerate(
            pseudo_episodes(x,y,t,seed,args.val_episodes,way)):
        raw=unit(means)
        W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
        banks={k:raw[:nb].clone() for k in keys}
        traj={k:[] for k in keys}
        start=0
        for end in [nb]+list(range(nb+way,len(te),way))+[len(te)]:
            z=torch.cat(zz[:end])
            labels=torch.cat(yy[:end])
            if start:
                priors=source_priors(raw[:end],te[:end],nb,start,tau)
                for metric,source,a in keys:
                    p=ordinary_move(raw[start:end],priors[source],a)
                    key=(metric,source,a)
                    banks[key]=torch.cat((banks[key],p),dim=0)
            for key in keys:
                score=metric_score(z,banks[key],W[key[0]])
                traj[key].append(100*float((score.argmax(-1)==labels).float().mean()))
            start=end
        for key,acc in traj.items():
            values[key].append((acc[0],sum(acc[1:])/len(acc[1:]),sum(acc)/len(acc)))
        print("M36 base pseudo-validation",ep+1,"/",args.val_episodes,flush=True)
    rows=[]
    selected={}
    for (metric,source,a),v in values.items():
        m=np.mean(v,axis=0)
        rows.append({"metric":metric,"source":source,"alpha":a,
                     "A_base":float(m[0]),"A_navg":float(m[1]),"A_avg":float(m[2])})
    for metric in METRICS:
        for source in SOURCES:
            best=max((r for r in rows if r["metric"]==metric and r["source"]==source),
                     key=lambda r:(r["A_avg"],r["A_navg"],-r["alpha"]))
            selected[metric,source]=best["alpha"]
    return selected,rows


def support_indices(dataset,ids,shot,seed,repeat):
    # Reproduce previous class-local nested sampling without encoding any
    # unselected novel images. Labels used only to sample the support set.
    y=np.asarray(dataset.labels)
    selected=[]
    for cls in ids:
        pos=np.flatnonzero(y==int(cls))
        if len(pos)<shot:
            raise ValueError("Insufficient supports for class %s"%cls)
        gen=torch.Generator(device="cpu").manual_seed(seed+1000003*repeat+7919*int(cls))
        order=torch.randperm(len(pos),generator=gen).numpy()
        selected.extend(pos[order[:shot]].tolist())
    return selected


def encode_dataset(model,dataset,indices,batch_size,workers,start):
    from torch.utils.data import DataLoader,Subset
    subset=dataset if indices is None else Subset(dataset,indices)
    loader=DataLoader(subset,batch_size=batch_size,shuffle=False,
                      num_workers=workers,drop_last=False,pin_memory=True)
    x,y,_=model.inference_all_img_feature(loader,start)
    return unit(x),y.long().reshape(-1)


def group_summary(rows):
    # Session-averaged base/novel metrics per repeat, then repeat averages.
    groups={}
    metrics=("base_acc","incremental_acc","harmonic_acc",
             "novel_to_base_pct","base_to_novel_pct")
    for r in rows:
        if r["session"]==0:
            continue
        key=(r["experiment"],r["setting"],r["variant"],r["repeat"])
        groups.setdefault(key,[]).append(r)
    per=[]
    for (name,setting,variant,rep),rr in groups.items():
        out={"experiment":name,"setting":setting,"variant":variant,"repeat":rep}
        for k in metrics:
            v=[float(r[k]) for r in rr if r.get(k) is not None]
            out[k]=float(np.mean(v)) if v else None
        per.append(out)
    groups={}
    for r in per:
        groups.setdefault((r["experiment"],r["setting"],r["variant"]),[]).append(r)
    result=[]
    for (name,setting,variant),rr in groups.items():
        row={"experiment":name,"setting":setting,"variant":variant,"repeats":len(rr)}
        for k in metrics:
            v=[r[k] for r in rr if r[k] is not None]
            row[k]=float(np.mean(v)) if v else None
            row[k+"_std"]=float(np.std(v,ddof=1)) if len(v)>1 else None
        result.append(row)
    return result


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
    rows,diag=[],[]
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
            write_csv(out/"m36_validation.csv",val)
            (out/"m36_selected.json").write_text(json.dumps({
                "selection":"ordinary_base_train_pseudo_A_avg",
                "alpha":{m+"_"+s:a for (m,s),a in selected.items()},
                "shared_alpha_with_guarded":True,"ensemble":False,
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
                    # Across-source common angle: no extrapolation beyond any
                    # source prior, and no matching using test performance.
                    common=torch.stack([angular_distance(raw[start:],p) for p in priors.values()]).min(0).values
                    common=common.clamp_max(args.match_degrees*math.pi/180)
                for metric in METRICS:
                    transform=W[metric]
                    record("baseline_"+metric+"_raw",metric_score(z,raw,transform))
                    record("baseline_"+metric+"_calibrated",metric_score(z,v,transform))
                    ctx=risk_context(means,counts,cov,transform,start,args.rivals) if session else None
                    for source in SOURCES:
                        alpha=selected[metric,source]
                        for control in ("selected","equal_angle"):
                            variant="alpha=%s"%alpha if control=="selected" else "cap_deg=%s"%args.match_degrees
                            for guard in (False,True):
                                method="m36_%s_%s_%s_%s"%(metric,source,"guarded" if guard else "ordinary",control)
                                bk=(rep,shot,method)
                                if session==0:
                                    banks[bk]=raw.clone()
                                else:
                                    old=banks[bk]
                                    nominal=ordinary_move(raw[start:],priors[source],alpha,
                                                          common if control=="equal_angle" else None)
                                    if guard:
                                        p,detail=guarded_move(old,raw[start:],nominal,ctx,args)
                                        diag.append({"session":session,"repeat":rep,"shot":shot,
                                                     "metric":metric,"source":source,"control":control,
                                                     "alpha":alpha,**detail})
                                    else:
                                        p=nominal
                                    banks[bk]=torch.cat((old,p),dim=0)
                                    torch.testing.assert_close(banks[bk][:start],old,rtol=0,atol=0)
                                record(method,metric_score(z,banks[bk],transform),variant)
            if session:
                del x,y,support_by_cls
            print("Session",session,"repeat",rep+1,"/",args.repeats,"complete",flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        write_csv(out/"m36_group_summary.csv",group_summary(rows))
        write_csv(out/"m36_risk_diagnostics.csv",diag)
        del dataset,z,targets,zz,yy,desc_score
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(36)
    means=unit(torch.randn(9,12))*.8
    raw=unit(means)
    t=unit(torch.randn(9,12))
    counts=torch.tensor([100.]*5+[5.]*4)
    cov=torch.eye(12)*.03
    args=argparse.Namespace(steps=3,old_weight=1.)
    priors=source_priors(raw,t,5,5,16.)
    alternate=source_priors(raw,unit(torch.randn_like(t)),5,5,16.)
    torch.testing.assert_close(priors["visual"],alternate["visual"])
    for metric in METRICS:
        W=metric_transform(cov,metric,.5)
        ctx=risk_context(means,counts,cov,W,5,2)
        for source in SOURCES:
            nominal=ordinary_move(raw[5:],priors[source],.4)
            p,detail=guarded_move(raw[:5],raw[5:],nominal,ctx,args)
            torch.testing.assert_close(angular_distance(raw[5:],p),angular_distance(raw[5:],nominal),atol=3e-5,rtol=1e-4)
            assert detail["risk_after"]<=detail["risk_before"]+1e-6
            assert torch.isfinite(p).all()
            zero,_=guarded_move(raw[:5],raw[5:],raw[5:],ctx,args)
            torch.testing.assert_close(zero,raw[5:],atol=1e-6,rtol=1e-5)
    # Ensure zero-shot prior independence and exact support nesting.
    dataset=argparse.Namespace(labels=np.repeat(np.arange(3),12))
    a=support_indices(dataset,np.arange(3),1,1,0)
    b=support_indices(dataset,np.arange(3),5,1,0)
    assert a==b[::5]
    print("M36 synthetic checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--shots",default="5")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--rivals",type=int,default=5,help="Competitors per old/current pool")
    p.add_argument("--steps",type=int,default=3,help="Fixed tangent search steps, not training epochs")
    p.add_argument("--old_weight",type=float,default=1.)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--match_degrees",type=float,default=5.)
    p.add_argument("--output",default="output/margin_calibration")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes,args.rivals,args.steps)<1:
        p.error("Positive counts required")
    if not 0<args.ridge<=1 or not 0<args.match_degrees<90 or args.old_weight<0:
        p.error("Invalid risk parameters")
    run(args)


if __name__=="__main__":
    main()
