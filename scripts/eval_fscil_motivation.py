"""M29-M31: controlled FSCIL motivation experiments, frozen CLIP.

Run from repository root. The all-class/offline arms and full-shot arms are
diagnostic controls, NOT standard 5-shot FSCIL results. Test labels only
evaluate metrics. No method is chosen by test-set accuracy.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_motivating_experiments import (
    unit, span_basis, project, split_offset_proto, rates, write_csv,
    summarize_rows, reliability_visual_proto, covariance_spectrum,
    distribution_metric, covariance_scores, description_scores, masked_ensemble,
)


def support_stats(x,ids,y):
    """Only sufficient statistics survive the session."""
    sums,counts,scatters=[],[],[]
    for cls in ids:
        a=x[y==int(cls)]
        if not len(a):
            raise ValueError("Empty support class %s"%cls)
        sums.append(a.sum(0))
        counts.append(len(a))
        centered=a-a.mean(0)
        scatters.append(centered.T@centered)
    sums=torch.stack(sums)
    counts=x.new_tensor(counts)
    return {"sum":sums,"count":counts,"within":torch.stack(scatters).sum(0)}


def combine_stats(stats):
    return {"sum":torch.cat([s["sum"] for s in stats]),
            "count":torch.cat([s["count"] for s in stats]),
            "within":sum(s["within"] for s in stats)}


def raw_protos(st):
    return unit(st["sum"]/st["count"][:,None])


def total_cov(st):
    # Exact pooled sample covariance via class means and within-class scatter.
    n=st["count"].sum()
    mu=st["sum"].sum(0)/n
    means=st["sum"]/st["count"][:,None]
    centered=means-mu
    scatter=st["within"]+(centered.T*st["count"])@centered
    return scatter/max(float(n)-1.,1.)


def shrink_cov(cov,gamma):
    # Official BiMC default: diagonal shrinkage, off-diagonal alpha2=0.
    cov=(cov+cov.T)*.5
    return cov+float(gamma)*cov.diag().mean()*torch.eye(len(cov),device=cov.device,dtype=cov.dtype)


def pooled_within(st):
    return st["within"]/max(float(st["count"].sum())-len(st["count"]),1.)


def class_permutations(x,y,ids,seed,repeat):
    result={}
    for cls in ids:
        idx=(y==int(cls)).nonzero(as_tuple=True)[0]
        gen=torch.Generator(device="cpu").manual_seed(seed+1000003*repeat+7919*int(cls))
        result[int(cls)]=idx[torch.randperm(len(idx),generator=gen).to(idx.device)]
    return result


def select_support(x,y,ids,perms,shot):
    take=[]
    for cls in ids:
        order=perms[int(cls)]
        if shot!=-1 and len(order)<shot:
            raise ValueError("Class %s has %s samples, needs %s"%(cls,len(order),shot))
        take.append(order if shot==-1 else order[:shot])
    idx=torch.cat(take)
    return x[idx],y[idx]


def calibrated_visual(raw,base_n,cfg,model):
    if len(raw)==base_n or not cfg.TRAINER.BiMC.VISION_CALIBRATION:
        return raw
    return torch.cat((raw[:base_n],model.soft_calibration(raw[:base_n],raw[base_n:])),dim=0)


def score_row(name,score,y,base,current,session,repeat,setting,config_id="fixed",**meta):
    return {"experiment":name,"metric":"accuracy","session":session,"repeat":repeat,
            "setting":setting,"config_id":"repeat=%s|setting=%s|%s"%(repeat,setting,config_id),
            **meta,**rates(score.argmax(-1),y,base,current)}


def simple_m28(z,t,v,g,counts,base,prior,q,args,spectrum=None):
    p,si,so=reliability_visual_proto(t,v,g,q,prior,counts,base,args.strength)
    spectrum=covariance_spectrum(prior,q) if spectrum is None else spectrum
    score=distribution_metric(z,p,spectrum,args.ridge,args.retain)
    return score,p


def independent_errors(x,y,ids,perms,shots,q,session,repeat):
    """Common reference is disjoint from all finite-shot support prefixes.
    Full-shot has no independent reference; don't report a tautological zero.
    Reference is used ONLY to quantify errors, never for classification.
    """
    kmax=max(k for k in shots if k>0)
    rows=[]
    for cls in ids:
        idx=perms[int(cls)]
        refidx=idx[kmax:]
        if not len(refidx):
            raise ValueError("No independent reference after max finite shot, class %s"%cls)
        reference=x[refidx]
        raw_ref=reference.mean(0)
        ref=unit(raw_ref[None,:])[0]
        for shot in shots:
            if shot==-1:
                continue
            a=x[idx[:shot]]
            mu=a.mean(0)
            err=unit(mu[None,:])[0]-ref
            inside=project(err[None,:],q)[0]
            outside=err-inside
            raw_err=mu-raw_ref
            rows.append({"session":session,"repeat":repeat,"class_id":int(cls),
                         "shot":shot,"reference_n":len(refidx),
                         "rank":q.shape[1],"raw_mean_sq_error":float(raw_err.square().sum()),
                         "normalized_sq_error":float(err.square().sum()),
                         "inside_sq_error":float(inside.square().sum()),
                         "outside_sq_error":float(outside.square().sum()),
                         "cosine_to_reference":float((unit(mu[None,:])[0]*ref).sum())})
    return rows


def normalized_prob(score,already_prob=False):
    if already_prob:
        return score/score.sum(-1,keepdim=True).clamp_min(1e-12)
    return score.softmax(-1)


def confidence_rows(score,y,base,session,repeat,name,probability):
    """Within-method normalized score diagnostics, not calibrated probabilities."""
    prob=normalized_prob(score,probability)
    pred=prob.argmax(-1)
    good=pred==y
    true=prob.gather(1,y[:,None]).flatten()
    rival=prob.clone()
    rival.scatter_(1,y[:,None],-torch.inf)
    other=rival.max(-1).values
    max_b=prob[:,:base].max(-1).values
    max_n=prob[:,base:].max(-1).values if prob.shape[1]>base else None
    conf=prob.max(-1).values
    output=[]
    for group,mask in (("all",torch.ones_like(good)),("base",y<base),("novel",y>=base)):
        if not mask.any():
            continue
        # Fixed 15-bin ECE: confidence diagnostics, not a claim of calibration.
        c=conf[mask]
        ok=good[mask].float()
        bins=torch.clamp((c*15).long(),max=14)
        ece=0.
        for b in range(15):
            sel=bins==b
            if sel.any():
                ece+=float(sel.float().mean()*(c[sel].mean()-ok[sel].mean()).abs())
        output.append({"session":session,"repeat":repeat,"classifier":name,"group":group,
                       "n":int(mask.sum()),"accuracy":100*float(ok.mean()),
                       "true_probability_mean":float(true[mask].mean()),
                       "rival_probability_mean":float(other[mask].mean()),
                       "margin_mean":float((true-other)[mask].mean()),
                       "max_base_probability":float(max_b[mask].mean()),
                       "max_novel_probability":float(max_n[mask].mean()) if max_n is not None else None,
                       "base_minus_novel_max":float((max_b-max_n)[mask].mean()) if max_n is not None else None,
                       "base_probability_mass":float(prob[mask,:base].sum(-1).mean()),
                       "novel_probability_mass":float(prob[mask,base:].sum(-1).mean()),
                       "confidence":float(c.mean()),"ece":ece,
                       "predict_base_pct":100*float((pred[mask]<base).float().mean())})
    return output


def masked_controls(core,cov,nn,base,alpha):
    p=core.softmax(-1)
    pc=(cov/512.).softmax(-1)
    pn=nn.softmax(-1)
    original=masked_ensemble(core,cov,nn,base,alpha)
    swapped=torch.cat((alpha*p[:,:base]+(1-alpha)*pn[:,:base],
                       alpha*p[:,base:]+(1-alpha)*pc[:,base:]),dim=1)
    return {"core":p,"mahalanobis_all":pc,"cmnn_all":pn,
            "masked_original":original,"masked_swapped":swapped,
            "mgc_all_mix":alpha*p+(1-alpha)*pc,
            "cmnn_all_mix":alpha*p+(1-alpha)*pn,
            "all_three_mix":alpha*p+(1-alpha)*(.5*pc+.5*pn)}


def run_scores(z,t,desc_score,stats,cov,base,current,cfg,model,args,spectrum=None):
    raw=raw_protos(stats)
    v=calibrated_visual(raw,base,cfg,model)
    g=(v[:base]-t[:base]).mean(0,keepdim=True)
    q=span_basis(t)
    q=q[:,:min(args.rank,q.shape[1])]
    w=1-float(cfg.DATASET.BETA)
    full=(1-w)*t+w*v
    score=z@unit(full).T
    cov_score=covariance_scores(z,v,cov)
    p14=split_offset_proto(t,g,v-t-g,q,w,w,w*args.rho)
    return raw,v,g,q,full,score,cov_score,p14


def repeat_summary(rows,expected):
    """First average sessions per repeat, THEN average independent repeats."""
    summary=summarize_rows(rows,expected)
    mapping={r["config_id"]:r for r in rows}
    for r in summary:
        src=mapping[r["config_id"]]
        r.update({k:src[k] for k in ("setting","repeat","variant") if k in src})
    groups={}
    for r in summary:
        if not r["complete"]:
            continue
        key=(r["experiment"],r.get("setting"),r.get("variant","fixed"))
        groups.setdefault(key,[]).append(r)
    aggregate=[]
    for (name,setting,variant),rr in groups.items():
        row={"experiment":name,"setting":setting,"variant":variant,"repeats":len(rr)}
        for key in ("A_base","A_navg","A_avg","Final_acc","PD"):
            vals=[float(r[key]) for r in rr if r[key] is not None]
            row[key]=float(np.mean(vals)) if vals else None
            row[key+"_std"]=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        aggregate.append(row)
    return summary,sorted(aggregate,key=lambda r:(r["setting"],-r["A_avg"],r["experiment"]))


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
    if not suites or not suites<={"m29","m30","m31"}:
        raise ValueError("suite must be m29,m30,m31 or comma-separated subset")
    shots=sorted(set(int(s) for s in args.shots.split(",") if int(s)>0))
    if not shots or 5 not in shots or args.repeats<1 or args.rank<1:
        raise ValueError("Include 5 in positive shots; repeats and rank must be positive")
    if any(int(s)==-1 for s in args.shots.split(",")):
        shots.append(-1)
    base=len(dm.class_index_in_task[0])
    expected=len(dm.class_index_in_task)
    if expected<2:
        raise ValueError("At least one incremental session required")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+"\nNested sampling uses per-class CPU generators; full shots are diagnostic.\n",encoding="utf-8")
    # Access full training split only for CURRENT session, never future classes.
    # Within each experimental repeat/arm, selected support stats are independent.
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    settings=[("novel_%s"%("all" if s==-1 else s),-1,s) for s in shots] if "m29" in suites else [("novel_5",-1,5)]
    if "m30" in suites:
        settings.append(("all_5",5,5))
    histories={(rep,name):[] for rep in range(args.repeats) for name,_,_ in settings}
    priors={}
    cov_banks={}
    ts,ds,dys=[],[],[]
    rows,errors,score_diag,offline=[],[],[],[]
    gamma_base=cfg.TRAINER.BiMC.GAMMA_BASE
    gamma_inc=cfg.TRAINER.BiMC.GAMMA_INC
    alpha=float(cfg.DATASET.ENSEMBLE_ALPHA)
    beta=float(cfg.DATASET.BETA)
    w=1-beta
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids)
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class order")
        names=np.asarray(dm.class_names)[ids]
        # Only encode each current-session training image once.
        loader=dm.get_dataloader(session,source="train",mode="test",accumulate_past=False)
        x,y,_=model.inference_all_img_feature(loader,int(ids[0]))
        x=unit(x)
        y=y.to(x.device).long().reshape(-1)
        text_features,_=model.inference_text_feature(names,dm.template,int(ids[0]))
        desc,labels,desc_proto=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,int(ids[0]))
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*text_features.float()+lam*desc_proto.float())
        ds.append(desc.float())
        dys.append(labels)
        t=torch.cat(ts)
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            images,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(images)))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        q0=span_basis(t)
        q0=q0[:,:min(args.rank,q0.shape[1])]
        for rep in range(args.repeats):
            perms=class_permutations(x,y,ids,seed,rep)
            if session and "m29" in suites:
                errors.extend(independent_errors(x,y,ids,perms,shots,q0,session,rep))
            # Cache statistics by support size within this session.
            cached={}
            spectra={}
            for setting,base_shot,novel_shot in settings:
                shot=base_shot if session==0 else novel_shot
                if shot not in cached:
                    sx,sy=select_support(x,y,ids,perms,shot)
                    cached[shot]=support_stats(sx,ids,sy)
                    del sx,sy
                st=cached[shot]
                key=(rep,setting)
                histories[key].append(st)
                cov_session=shrink_cov(total_cov(st),gamma_base if session==0 else gamma_inc)
                weighted=cov_session*len(ids)
                cov_banks[key]=weighted if session==0 else cov_banks[key]+weighted
                if session==0:
                    priors[key]=pooled_within(st)
                combined=combine_stats(histories[key])
                cov=cov_banks[key]/len(t)
                raw,v,g,q,p,core,mgc,p14=run_scores(z,t,desc_score,combined,cov,base,int(ids[0]),cfg,model,args)
                # Same base support -> same prior and spectrum across shot arms.
                if base_shot not in spectra:
                    spectra[base_shot]=covariance_spectrum(priors[key],q)
                simple,sp=simple_m28(z,t,v,g,combined["count"],base,priors[key],q,args,spectra[base_shot])
                dagger=masked_ensemble(core,mgc,desc_score,base,alpha)
                classifiers={"visual_raw":z@raw.T,"visual_calibrated":z@v.T,
                             "text":z@unit(t).T,"bimc_core":core,"bimc_dagger":dagger,
                             "m14_fixed":z@unit(p14).T,"m28_single_fixed":simple}
                for name,score in classifiers.items():
                    rows.append(score_row(name,score,targets,base,int(ids[0]),session,rep,setting,
                        support_min=int(combined["count"].min()),support_max=int(combined["count"].max()),
                        variant="fixed"))
                if "m29" in suites and setting!="all_5":
                    # Test curves are diagnostic sweeps, not model selection.
                    for b in (0.,.25,.5,.75,1.):
                        score=z@unit(b*t+(1-b)*v).T
                        rows.append(score_row("m29_beta_curve",score,targets,base,int(ids[0]),session,rep,setting,
                                              config_id="beta=%s"%b,variant="beta=%s"%b,beta=b))
                    for rho in (0.,.25,.5,.75,1.):
                        proto=split_offset_proto(t,g,v-t-g,q,w,w,w*rho)
                        rows.append(score_row("m29_rho_curve",z@unit(proto).T,targets,base,int(ids[0]),session,rep,setting,
                                              config_id="rho=%s"%rho,variant="rho=%s"%rho,rho=rho))
                if "m31" in suites and setting=="novel_5":
                    branch=masked_controls(core,mgc,desc_score,base,alpha)
                    # Same original prototypes for all original-core branches.
                    # MGC and CMNN by definition use visual means/text descriptions.
                    # M28 is separate replacement classifier, not a fixed-proto control.
                    for name,score in branch.items():
                        rows.append(score_row("m31_"+name,score,targets,base,int(ids[0]),session,rep,setting,variant="fixed"))
                        score_diag.extend(confidence_rows(score,targets,base,session,rep,name,True))
                    score_diag.extend(confidence_rows(simple,targets,base,session,rep,"m28_single_fixed",False))
                    spec=spectra[base_shot]
                    matched=distribution_metric(z,p,spec,args.ridge,args.retain)
                    rows.append(score_row("m31_m28_metric_original_proto",matched,targets,base,int(ids[0]),session,rep,setting,variant="fixed"))
                    score_diag.extend(confidence_rows(matched,targets,base,session,rep,"m28_metric_original_proto",False))
                if "m30" in suites and session==expected-1 and setting in ("novel_5","all_5"):
                    # Offline rebuild with same support & same statistical policy.
                    # Exact sufficient stats remove any need to reread old images.
                    rebuilt=combine_stats(histories[key])
                    rebuilt_cov=sum(shrink_cov(total_cov(s),gamma_base if j==0 else gamma_inc)*len(s["count"])
                                    for j,s in enumerate(histories[key]))/len(t)
                    _,vv,gg,qq,pp,cc,mm,_=run_scores(z,t,desc_score,rebuilt,rebuilt_cov,base,int(ids[0]),cfg,model,args)
                    oo,_=simple_m28(z,t,vv,gg,rebuilt["count"],base,pooled_within(histories[key][0]),qq,args)
                    offline_scores={"bimc_core":cc,"bimc_dagger":masked_ensemble(cc,mm,desc_score,base,alpha),
                                    "m28_single_fixed":oo}
                    # Alternate pooled covariance estimator; it can also be
                    # maintained online using sufficient statistics. Not a pure
                    # sequence effect and not attributed to access to old images.
                    pcov=shrink_cov(total_cov(rebuilt),gamma_base)
                    global_mgc=covariance_scores(z,vv,pcov)
                    pooled_dagger=masked_ensemble(cc,global_mgc,desc_score,base,alpha)
                    pooled_simple,_=simple_m28(z,t,vv,gg,rebuilt["count"],base,pooled_within(rebuilt),qq,args)
                    for name,online in (("bimc_core",core),("bimc_dagger",dagger),("m28_single_fixed",simple)):
                        for mode,score in (("incremental",online),("offline_same_policy",offline_scores[name])):
                            offline.append({"setting":setting,"repeat":rep,"experiment":name,"mode":mode,
                                "session":session,"prediction_disagreement_vs_incremental_pct":
                                100*float((score.argmax(-1)!=online.argmax(-1)).float().mean()),
                                "max_score_difference_vs_incremental":float((score-online).abs().max()),
                                **rates(score.argmax(-1),targets,base,int(ids[0]))})
                    for name,score,online in (("bimc_dagger",pooled_dagger,dagger),("m28_single_fixed",pooled_simple,simple)):
                        offline.append({"setting":setting,"repeat":rep,"experiment":name,"mode":"pooled_statistics_control",
                            "session":session,"prediction_disagreement_vs_incremental_pct":
                            100*float((score.argmax(-1)!=online.argmax(-1)).float().mean()),
                            "max_score_difference_vs_incremental":float((score-online).abs().max()),
                            **rates(score.argmax(-1),targets,base,int(ids[0]))})
            print("Session",session,"repeat",rep+1,"/",args.repeats,"complete",flush=True)
        write_csv(out/"accuracy.csv",rows)
        write_csv(out/"m29_prototype_error.csv",errors)
        write_csv(out/"m30_final_controls.csv",offline)
        write_csv(out/"m31_score_diagnostics.csv",score_diag)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        del x,y,loader,zz,yy,z,targets,desc_score
    print("Results:",out,flush=True)


def self_test():
    torch.manual_seed(7)
    x=unit(torch.randn(48,8))
    y=torch.arange(4).repeat_interleave(12)
    ids=list(range(4))
    perms=class_permutations(x,y,ids,1,0)
    x1,y1=select_support(x,y,ids,perms,1)
    x5,y5=select_support(x,y,ids,perms,5)
    torch.testing.assert_close(x1,x5.reshape(4,5,8)[:,0])
    st=support_stats(x5,ids,y5)
    torch.testing.assert_close(total_cov(st),torch.cov(x5.T),atol=1e-6,rtol=1e-5)
    a=support_stats(x5[:10],[0,1],y5[:10])
    b=support_stats(x5[10:],[2,3],y5[10:])
    torch.testing.assert_close(total_cov(combine_stats([a,b])),total_cov(st))
    t=unit(torch.randn(4,8))
    q=span_basis(t)
    rr=independent_errors(x,y,ids,perms,[1,5,-1],q,1,0)
    assert len(rr)==8 and all(r["reference_n"]==7 for r in rr)
    assert all(abs(r["normalized_sq_error"]-r["inside_sq_error"]-r["outside_sq_error"])<1e-5 for r in rr)
    z=unit(torch.randn(20,8))
    labels=torch.arange(20)%4
    score=z@t.T
    branch=masked_controls(score,score,score,2,.6)
    torch.testing.assert_close(branch["masked_original"],masked_ensemble(score,score,score,2,.6))
    for s in branch.values():
        assert len(confidence_rows(s,labels,2,1,0,"toy",True))==3
    test=[score_row("toy",score,labels,2,2,i,j,"novel_5",variant="fixed") for j in range(2) for i in range(3)]
    summary,agg=repeat_summary(test,3)
    assert len(summary)==2 and len(agg)==1 and agg[0]["repeats"]==2
    print("M29-M31 synthetic checks passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="m29,m30,m31")
    p.add_argument("--shots",default="1,5,10,20,-1",help="-1 means full current-session train split")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--rank",type=int,default=64)
    p.add_argument("--rho",type=float,default=.5,help="Fixed M14 outside offset retention")
    p.add_argument("--strength",type=float,default=1.,help="Fixed M28 shrinkage strength")
    p.add_argument("--ridge",type=float,default=.5,help="Fixed M28 covariance regularization")
    p.add_argument("--retain",type=float,default=.5,help="Fixed M28 complement multiplier")
    p.add_argument("--output",default="output/fscil_motivation")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if not 0<=args.rho<=1 or not 0<args.ridge<=1 or not 0<=args.retain<=1 or args.strength<0:
        p.error("Invalid fixed diagnostic parameters")
    run(args)


if __name__=="__main__":
    main()
