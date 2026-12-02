"""M53-M55: final targeted motivating experiments, NOT a proposed method.

M53: adaptive fusion decomposition with visual and same-fusion references.
M54: signed projection onto ideal correction, orthogonal and equal-norm
random controls. Reference-dependent arms are privileged diagnostics.
M55: visual/text/joint priors, angle-matched moves, common historical bank,
and stage-score controls across nested 1/5/10/20-shot supports.

Base uses all train examples; current reference is disjoint from ALL
finite-shot support prefixes. Reference images are encoded only here for
diagnosis and never enter support-only banks. Official test labels are
used only for evaluation. Historical raw images are not retained.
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
from scripts.eval_fscil_motivation import (
    class_permutations,select_support,support_stats,combine_stats,pooled_within,
    calibrated_visual,score_row,repeat_summary,
)
from scripts.eval_margin_calibration import METRICS,unit,metric_transform,write_csv,rates
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_mechanism_m47_m49 import reliability,beta_values
from scripts.eval_mechanism_m50_m52 import episode_scan,summarize_validation,choose
from scripts.eval_mechanism_m41_m43 import random_like
from scripts.eval_discriminative_risk import tangent,log_direction,exp_direction,angular_distance
from scripts.eval_mechanism_diagnostics import group_gap

STRENGTHS=(.25,1.)
FRACTIONS=(.5,1.)

def energy(x):
    return x.square().sum(-1)

def reference_split(x,y,ids,perms,shots):
    """Identical references across shot counts, nested support prefixes."""
    k=max(shots)
    if any(len(perms[int(c)])<=k for c in ids):
        raise ValueError("Each novel class needs > max(shots) train examples; lower --shots.")
    r=torch.stack([unit(x[perms[int(c)][k:]].mean(0,keepdim=True))[0] for c in ids])
    return r,{s:select_support(x,y,ids,perms,s) for s in shots}

def controls(p,p0,qbar):
    """Linear final-space controls; no normalization after subtraction.
    Stage scalar aligns mean base-query score change; stage vector removes
    the complete common shift. Both preserve within-current score differences.
    """
    d=p-p0
    g=d.mean(0,keepdim=True)
    zero=p.new_zeros(len(p))
    return {
        "uncontrolled":(p,zero),
        "stage_scalar":(p,(-(g@qbar)).expand_as(zero)),
        "stage_vector":(p-g,zero),
        "class_scalar":(p,-d@qbar),
    }

def assess(q,y,old,p,bias,p0,ref,base,start,meta,per_class=False):
    """Fixed historical weights and fixed query cohort.
    Full score vs anchor; current-only top1 excludes history competition.
    No oracle selection from test results.
    """
    old_score=q@old.T
    cur_score=q@p.T+bias
    anchor_score=q@p0.T
    s=torch.cat((old_score,cur_score),1)
    s0=torch.cat((old_score,anchor_score),1)
    pred=s.argmax(1)
    pred0=s0.argmax(1)
    good,good0=pred==y,pred0==y
    cur=y>=start
    hist=~cur
    within=cur_score[cur].argmax(1)+start
    within0=anchor_score[cur].argmax(1)+start
    gap=group_gap(s,start)-group_gap(s0,start)
    a=energy(p-p0)
    e0=energy(p0-ref)
    e1=energy(p-ref)
    row={**meta,**rates(pred,y,base,start),
        "all_acc_change":100*float((good.float()-good0.float()).mean()),
        "current_acc_change":100*float((good[cur].float()-good0[cur].float()).mean()),
        "history_acc_change":100*float((good[hist].float()-good0[hist].float()).mean()),
        "within_current_acc":100*float((within==y[cur]).float().mean()),
        "within_current_acc_change":100*float(((within==y[cur]).float()-(within0==y[cur]).float()).mean()),
        "current_to_history_pct":100*float((pred[cur]<start).float().mean()),
        "history_to_current_pct":100*float((pred[hist]>=start).float().mean()),
        "weight_error_before":float(e0.mean()),"weight_error_after":float(e1.mean()),
        "weight_error_change":float((e1-e0).mean()),"move_energy":float(a.mean()),
        "weight_norm":float(p.norm(dim=1).mean()),"bias_mean":float(bias.mean()),
        "current_gap_change":float(gap[cur].mean()),"history_gap_change":float(gap[hist].mean()),
        "broken":int((good0&~good).sum()),"corrected":int((~good0&good).sum())}
    cr=[]
    if per_class:
        for i in range(len(p)):
            c=start+i
            mask=y==c
            if not mask.any():
                continue
            local=cur_score[mask].argmax(1)+start
            local0=anchor_score[mask].argmax(1)+start
            cr.append({**meta,"class_id":c,"n":int(mask.sum()),
                "weight_error_before":float(e0[i]),"weight_error_after":float(e1[i]),
                "weight_error_change":float(e1[i]-e0[i]),"move_energy":float(a[i]),
                "class_acc":100*float(good[mask].float().mean()),
                "class_acc_change":100*float((good[mask].float()-good0[mask].float()).mean()),
                "within_current_acc_change":100*float(((local==c).float()-(local0==c).float()).mean())})
    return row,cr

def m53(q,y,t,v,W,old,p0,ref,raw_ref,base,start,rho,qbar,meta):
    rows,classes=[],[]
    zero=p0.new_zeros(len(p0))
    for strength in STRENGTHS:
        b=beta_values(rho[start:],meta["anchor"],strength)
        pn=weights(fusion(t[start:],v[start:],b[:,None]),W)
        d=pn-p0
        g=d.mean(0,keepdim=True)
        r=d-g
        torch.testing.assert_close(energy(d).mean(),energy(g).sum()+energy(r).mean(),atol=2e-6,rtol=1e-4)
        arms={"uniform":(p0,zero),"full":(pn,zero),
              "shared_only":(p0+g,zero),"residual_only":(p0+r,zero),
              "residual_unit":(unit(p0+r),zero),
              "full_scalar":(pn,(-(g@qbar)).expand_as(zero))}
        for ref_kind,rr in (("same_fusion",ref),("visual",raw_ref)):
            # Same-fusion reference keeps anchor beta, text and visual
            # calibration rule fixed. Visual reference is structural contrast.
            for name,(p,bias) in arms.items():
                mm={**meta,"strength":strength,"arm":name,"reference":ref_kind,
                    "shared_fraction":float(energy(g).sum()/energy(d).mean().clamp_min(1e-12)),
                    "residual_energy":float(energy(r).mean())}
                a,c=assess(q,y,old,p,bias,p0,rr,base,start,mm,True)
                rows.append(a); classes.extend(c)
    return rows,classes

def projection_parts(r,h):
    """Exact Euclidean decomposition in FINAL weight coordinates.
    h is the ideal reference correction, not a Bayes-optimal direction.
    Signed projection may point away from reference or overshoot it.
    """
    hn=energy(h)
    coef=(r*h).sum(1)/hn.clamp_min(1e-12)
    coef=torch.where(hn>1e-12,coef,torch.zeros_like(coef))
    parallel=coef[:,None]*h
    orth=r-parallel
    torch.testing.assert_close(energy(r),energy(parallel)+energy(orth),atol=2e-6,rtol=1e-4)
    return parallel,orth,coef

def m54(q,y,t,v,W,old,p0,ref,base,start,rho,qbar,seed,meta):
    rows,geo=[],[]
    zero=p0.new_zeros(len(p0))
    h=ref-p0
    for strength in STRENGTHS:
        b=beta_values(rho[start:],meta["anchor"],strength)
        pn=weights(fusion(t[start:],v[start:],b[:,None]),W)
        d=pn-p0
        r=d-d.mean(0,keepdim=True)
        par,orth,coef=projection_parts(r,h)
        rand=unit(random_like(r,seed))*r.norm(dim=1,keepdim=True)
        # Signed projection, positive-only projection, and ideal equal norm
        # separate wrong direction, overshoot and orthogonal movement.
        pos=coef.clamp(0,1)[:,None]*h
        ideal=unit(h)*r.norm(dim=1,keepdim=True)
        for i in range(len(r)):
            e0=energy(h)[i]
            delta=energy(r)[i]-2*(r[i]*h[i]).sum()
            e1=energy(p0+r-ref)[i]
            torch.testing.assert_close(e1-e0,delta,atol=2e-6,rtol=1e-4)
            geo.append({**meta,"strength":strength,"class_id":start+i,
                "reference":"same_fusion","ideal_energy":float(e0),
                "residual_energy":float(energy(r)[i]),"parallel_energy":float(energy(par)[i]),
                "orthogonal_energy":float(energy(orth)[i]),"signed_coefficient":float(coef[i]),
                "cos_to_ideal":float((unit(r[i:i+1])*unit(h[i:i+1])).sum()),
                "error_change":float(delta),"negative_alignment":bool(coef[i]<0),
                "overshoot":bool(coef[i]>1),
                "linear_cross_term":float(-2*(r[i]*h[i]).sum())})
        for name,movement in (("residual",r),("signed_parallel",par),("orthogonal",orth),
                               ("positive_clipped",pos),("equal_norm_random",rand),
                               ("equal_norm_ideal",ideal),("reference",h)):
            # Recenter each projected movement for an additional fair
            # stage-offset control. Centering can alter norms/projection,
            # so exact geometry statistics are reported before centering.
            for control in ("linear","stage_scalar","stage_vector"):
                g=movement.mean(0,keepdim=True)
                p=p0+movement
                bias=zero
                if control=="stage_scalar":
                    bias=(-(g@qbar)).expand_as(zero)
                elif control=="stage_vector":
                    p=p-g
                mm={**meta,"strength":strength,"arm":name,"control":control,
                    "reference":"same_fusion","privileged":name in
                    ("signed_parallel","orthogonal","positive_clipped","equal_norm_ideal","reference")}
                a,_=assess(q,y,old,p,bias,p0,ref,base,start,mm)
                rows.append(a)
    return rows,geo

def priors(raw,t,base,start,tau):
    """All directions support-only, aligned text prior and base visual prior.
    Unit normalize each source before joint prior. No old image access.
    """
    r=raw[start:]
    text=unit(t)
    gap=(raw[:base]-text[:base]).mean(0,keepdim=True)
    aligned=unit(text[start:]+gap)
    visual=unit((tau*(r@raw[:base].T)).softmax(1)@raw[:base])
    return {"visual":visual,"text":aligned,"joint":unit(visual+aligned)}

def source_moves(raw,t,base,start,tau,seed):
    r=raw[start:]
    pp=priors(raw,t,base,start,tau)
    directions={k:log_direction(r,v) for k,v in pp.items()}
    common=torch.stack([v.norm(dim=1) for v in directions.values()]).min(0).values
    random=unit(tangent(r,random_like(r,seed)))
    directions["random"]=random
    out=[("raw",0.,r,common)]
    for fraction in FRACTIONS:
        for name,d in directions.items():
            move=exp_direction(r,unit(d)*(fraction*common)[:,None])
            torch.testing.assert_close(angular_distance(r,move),fraction*common,atol=3e-5,rtol=1e-4)
            out.append((name,fraction,move,common))
    return out

def m55(q,y,raw,t,W,old,p0,visual_ref,ref,base,start,tau,qbar,seed,meta):
    """Compare knowledge sources in SAME fusion representation.
    Matched geodesic angle in raw visual space; post-fusion movement can
    differ and is explicitly logged. Source candidates replace raw current
    vision in an identical fixed-beta fusion. No reference in candidate.
    """
    rows,classes=[],[]
    r=raw[start:]
    for name,fraction,v,common in source_moves(raw,t,base,start,tau,seed):
        p=weights(fusion(t[start:],v,meta["anchor"]),W)
        # Use a raw-visual fusion anchor and reference (not BiMC visual
        # calibration) for every source, including the no-move control.
        for ctrl,(pc,bias) in controls(p,p0,qbar).items():
            mm={**meta,"source":name,"fraction":fraction,"control":ctrl,
                "reference":"same_raw_fusion","privileged":False,
                "matched_angle_deg":float(angular_distance(r,v).mean()*180/math.pi),
                "available_angle_deg":float(common.mean()*180/math.pi),
                "visual_error_before":float(energy(r-visual_ref).mean()),
                "visual_error_after":float(energy(v-visual_ref).mean()),
                "visual_error_change":float((energy(v-visual_ref)-energy(r-visual_ref)).mean()),
                "final_move_energy_before_control":float(energy(p-p0).mean())}
            a,c=assess(q,y,old,pc,bias,p0,ref,base,start,mm,True)
            rows.append(a)
            for i,rr in enumerate(c):
                # c rows contain explicit IDs, not assume all query classes present.
                j=rr["class_id"]-start
                rr.update({"visual_error_before":float(energy(r-visual_ref)[j]),
                    "visual_error_after":float(energy(v-visual_ref)[j]),
                    "visual_error_change":float(energy(v-visual_ref)[j]-energy(r-visual_ref)[j])})
            classes.extend(c)
    return rows,classes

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
    shots=sorted(set(int(a) for a in args.shots.split(",")))
    suites=set(args.suite.split(","))
    if min(shots)<1 or 5 not in shots or not suites<={"m53","m54","m55"}:
        raise ValueError("Need positive shots including 5 and valid suite")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nDIAGNOSTIC: all novel train features encoded once; reference excludes max-shot prefix; oracle arms not deployable.\n",encoding="utf-8")
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    tau=float(cfg.TRAINER.BiMC.TAU)
    beta=float(cfg.DATASET.BETA)
    histories={(r,k):[] for r in range(args.repeats) for k in shots}
    ts=[]
    rows,r53,c53,r54,g54,r55,c55=[],[],[],[],[],[],[]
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
        x=unit(x.float())
        y=y.to(x.device).long().reshape(-1)
        if session==0:
            base_stats=support_stats(x,ids,y)
            cov=pooled_within(base_stats)
            transforms={m:metric_transform(cov,m,args.ridge) for m in METRICS}
            qbars={m:unit(x@W).mean(0) for m,W in transforms.items()}
            val=episode_scan(x,y,t,cfg,model,seed,args.val_episodes,len(dm.class_index_in_task[1]),args)
            va=summarize_validation(val)
            anchors={m:choose([r for r in va if r["metric"]==m])["anchor"] for m in METRICS}
            write_csv(out/"base_uniform_validation.csv",va)
            (out/"design.json").write_text(json.dumps({"anchors":anchors,"shots":shots,
                "reference_excludes_prefix":max(shots),"full_base":True,
                "historical_control":"fixed_5shot or same_shot",
                "reference_arms_diagnostic_only":True,"no_ensemble":True},indent=2),encoding="utf-8")
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image).float()))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        for rep in range(args.repeats):
            if session:
                perms=class_permutations(x,y,ids,seed,rep)
                reference,supports=reference_split(x,y,ids,perms,shots)
            # Build all support banks first, so fixed 5-shot history exists
            # even when evaluating 1-shot current classes.
            states={}
            for shot in shots:
                st=base_stats if not session else support_stats(supports[shot][0],ids,supports[shot][1])
                histories[(rep,shot)].append(st)
                stat=combine_stats(histories[(rep,shot)])
                means=stat["sum"]/stat["count"][:,None]
                raw=unit(means)
                v=calibrated_visual(raw,base,cfg,model)
                states[shot]=(means,stat["count"],raw,v)
            for shot,(means,counts,raw,v) in states.items():
                rho,_,_=reliability(means,counts,t,base,cov.trace())
                def record(name,s):
                    rows.append(score_row(name,s,targets,base,start,session,rep,"novel_%d"%shot,variant="fixed"))
                record("baseline_bimc",z@fusion(t,v,beta).T)
                for metric,W in transforms.items():
                    anchor=anchors[metric]
                    q=unit(z@W)
                    p=weights(fusion(t,v,anchor),W)
                    record("uniform_"+metric,q@p.T)
                    if not session:
                        continue
                    refv=reference
                    if cfg.TRAINER.BiMC.VISION_CALIBRATION:
                        refv=model.soft_calibration(raw[:base],reference)
                    ref=weights(fusion(t[start:],refv,anchor),W)
                    ref_visual=weights(reference,W)
                    meta={"session":session,"repeat":rep,"metric":metric,"shot":shot,"anchor":anchor}
                    noise=seed+rep*1009+session
                    # Same historical support-shot bank for M53/M54.
                    mm={**meta,"history":"same_shot"}
                    if "m53" in suites:
                        a,c=m53(q,targets,t,v,W,p[:start],p[start:],ref,ref_visual,
                                base,start,rho,qbars[metric],mm)
                        r53.extend(a); c53.extend(c)
                    if "m54" in suites:
                        a,g=m54(q,targets,t,v,W,p[:start],p[start:],ref,base,start,
                                rho,qbars[metric],noise,mm)
                        r54.extend(a); g54.extend(g)
                    if "m55" in suites:
                        p0=weights(fusion(t[start:],raw[start:],anchor),W)
                        rr=weights(fusion(t[start:],reference,anchor),W)
                        for history,hraw in (("same_shot",raw),("fixed_5shot",states[5][2])):
                            # Identical raw-visual fusion rule on all old classes.
                            # fixed_5shot isolates the CURRENT shot intervention.
                            old=weights(fusion(t[:start],hraw[:start],anchor),W)
                            a,c=m55(q,targets,raw,t,W,old,p0,reference,rr,base,start,
                                    tau,qbars[metric],noise,{**meta,"history":history})
                            r55.extend(a); c55.extend(c)
            if session:
                del supports,reference
            print("M53-M55 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        write_csv(out/"m53_components.csv",r53)
        write_csv(out/"m53_class_errors.csv",c53)
        write_csv(out/"m54_direction_interventions.csv",r54)
        write_csv(out/"m54_direction_geometry.csv",g54)
        write_csv(out/"m55_source_controls.csv",r55)
        write_csv(out/"m55_class_errors.csv",c55)
        del x,y,z,targets,zz,yy,loader
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(53)
    n,d,base,start=9,12,5,7
    raw=unit(torch.randn(n,d))
    t=unit(torch.randn(n,d))
    W=torch.eye(d)
    q=unit(torch.randn(90,d))
    y=torch.arange(90)%n
    ref=unit(raw[start:]+.1*torch.randn_like(raw[start:]))
    rho,_,_=reliability(raw*.8,torch.tensor([100.]*base+[5.]*(n-base)),t,base,torch.tensor(.5))
    p=weights(fusion(t,raw,.5),W)
    rr=weights(fusion(t[start:],ref,.5),W)
    meta={"anchor":.5}
    a,c=m53(q,y,t,raw,W,p[:start],p[start:],rr,ref,base,start,rho,q.mean(0),meta)
    assert len(a)==24 and len(c)==48
    # Within-current decisions identical under removal of common score.
    for s in STRENGTHS:
        full=next(v for v in a if v["strength"]==s and v["reference"]=="same_fusion" and v["arm"]=="full")
        res=next(v for v in a if v["strength"]==s and v["reference"]=="same_fusion" and v["arm"]=="residual_only")
        assert abs(full["within_current_acc"]-res["within_current_acc"])<1e-5
    a,g=m54(q,y,t,raw,W,p[:start],p[start:],rr,base,start,rho,q.mean(0),53,meta)
    assert len(a)==42 and len(g)==4
    a,c=m55(q,y,raw,t,W,p[:start],p[start:],ref,rr,base,start,16.,q.mean(0),53,meta)
    assert len(a)==36 and len(c)==72
    x=unit(torch.randn(2*25,d)); labels=torch.arange(2).repeat_interleave(25)
    perms=class_permutations(x,labels,[0,1],53,0)
    reference,supports=reference_split(x,labels,[0,1],perms,[1,5,10,20])
    assert reference.shape==(2,d) and len(supports[20][0])==40
    print("M53-M55 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--shots",default="1,5,10,20")
    p.add_argument("--suite",default="m53,m54,m55")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--output",default="output/mechanism_m53_m55")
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
