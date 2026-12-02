"""M44-M46: shared cross-modal displacement and incremental consistency.

Diagnostic only: references use independent held-out TRAIN features.
All normal banks use only support statistics. Base fit excludes 20% for
independent reference. No official test-based selection, no ensemble.

M44 distinguishes visual-reference displacement from same-fusion estimation
error. M45 separates exact final-weight translations from re-normalized
cosine classifiers. M46 induces beta inconsistency using support-only banks;
this is a stress test, NOT a claim that original BiMC uses inconsistent beta.
"""
import argparse
import math
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,metric_transform,write_csv,support_stats,combine_stats,
    pooled_within,calibrated_visual,score_row,repeat_summary,rates,
)
from scripts.eval_mechanism_m41_m43 import split_reference,random_like
from scripts.eval_mechanism_diagnostics import transition_tensors,transition_summary,group_gap

def fusion(t,v,beta):
    return unit(beta*t+(1-beta)*v)

def weights(p,W):
    return unit(p@W)

def vector_summary(e,g,zz):
    r=e-g
    a=e.square().sum(1).mean()
    b=g.square().sum()
    c=r.square().sum(1).mean()
    d=2*(r*g).sum(1).mean()
    torch.testing.assert_close(a,b+c+d,atol=2e-6,rtol=1e-4)
    proj=zz@e.T
    shared=zz@g.T
    res=proj-shared
    return {"error_energy":float(a),"shared_energy":float(b),
            "residual_energy":float(c),"shared_residual_cross":float(d),
            "shared_energy_ratio":float(b/a.clamp_min(1e-12)),
            "projected_error_energy":float(proj.square().mean()),
            "projected_shared_energy":float(shared.square().mean()),
            "projected_residual_energy":float(res.square().mean()),
            "projected_cross":float(2*(res*shared).mean())}

def pair_rows(z,y,p,ref,base,start,meta):
    """Rivals selected only from baseline classifier geometry.
    Pair projections use test queries as retrospective diagnosis.
    Reference margins are not assumed to be optimal decision margins.
    """
    e=p-ref
    g=e[:base].mean(0,keepdim=True)
    rows=[]
    for c in range(start,len(p)):
        for group,ids in (("base",torch.arange(base,device=p.device)),
                          ("past_novel",torch.arange(base,start,device=p.device))):
            if not len(ids):
                continue
            j=int(ids[(p[ids]@p[c]).argmax()])
            mask=(y==c)|(y==j)
            if not mask.any():
                continue
            zz=z[mask]
            a=zz@e[c]
            b=zz@e[j]
            s=zz@g[0]
            cross=-2*(a*b).mean()
            den=a.square().mean()+b.square().mean()
            err=(a-b).square().mean()
            torch.testing.assert_close(err,den+cross,atol=2e-6,rtol=1e-4)
            # A common translation cancels exactly in fixed-pair margins.
            torch.testing.assert_close(a-b,(a-s)-(b-s),atol=2e-6,rtol=1e-4)
            rows.append({**meta,"current_id":c,"history_id":j,"history_group":group,
                "n":int(mask.sum()),"current_projected_error":float(a.square().mean()),
                "history_projected_error":float(b.square().mean()),"interaction":float(cross),
                "pair_margin_mse":float(err),"cancellation_fraction":float(-cross/den.clamp_min(1e-12)),
                "shared_projected_energy":float(s.square().mean()),
                "current_residual_projected_energy":float((a-s).square().mean()),
                "history_residual_projected_energy":float((b-s).square().mean()),
                "residual_interaction":float(-2*((a-s)*(b-s)).mean()),
                "current_only_margin_mse":float(b.square().mean()),
                "history_only_margin_mse":float(a.square().mean()),
                "only_current_shared_removed_mse":float((a-b-s).square().mean()),
                "only_current_residual_removed_mse":float((s-b).square().mean())})
    return rows

def m44(zz,y,p,ref,base,start,meta):
    e=p-ref
    g=e[:base].mean(0,keepdim=True)
    rows=[]
    for group,idx in (("base",slice(0,base)),("past_novel",slice(base,start)),
                      ("current",slice(start,len(p))),("all",slice(0,len(p)))):
        a=e[idx]
        if not len(a):
            continue
        own=a.mean(0,keepdim=True)
        cos=float((unit(g)*unit(own)).sum())
        rows.append({**meta,"group":group,"n_classes":len(a),"base_shared_cos":cos,
            "own_shared_energy":float(own.square().sum()),
            "own_shared_fraction":float(own.square().sum()/a.square().sum(1).mean().clamp_min(1e-12)),
            **vector_summary(a,g,zz)})
    return rows,pair_rows(zz,y,p,ref,base,start,meta)

def result_row(zz,y,p0,p1,ref,base,start,meta):
    s0=zz@p0.T
    s1=zz@p1.T
    pred0,pred1=s0.argmax(1),s1.argmax(1)
    a,b=rates(pred0,y,base,start),rates(pred1,y,base,start)
    cur=y>=start
    old=~cur
    good0,good1=pred0==y,pred1==y
    row={**meta,**b}
    for key in ("all_acc","base_acc","incremental_acc","current_acc","past_incremental_acc","harmonic_acc","novel_to_base_pct"):
        if a.get(key) is not None and b.get(key) is not None:
            row[key+"_change"]=b[key]-a[key]
    row.update({"history_acc":100*float(good1[old].float().mean()),
        "history_acc_change":100*float((good1[old].float()-good0[old].float()).mean()),
        "current_to_history_pct":100*float((pred1[cur]<start).float().mean()),
        "history_to_current_pct":100*float((pred1[old]>=start).float().mean()),
        "current_to_history_change":100*float(((pred1[cur]<start).float()-(pred0[cur]<start).float()).mean()),
        "history_to_current_change":100*float(((pred1[old]>=start).float()-(pred0[old]>=start).float()).mean()),
        "broken":int((good0&~good1).sum()),"corrected":int((~good0&good1).sum()),
        "current_error_before":float((p0[start:]-ref[start:]).square().sum(1).mean()),
        "current_error_after":float((p1[start:]-ref[start:]).square().sum(1).mean()),
        "old_error_before":float((p0[:start]-ref[:start]).square().sum(1).mean()),
        "old_error_after":float((p1[:start]-ref[:start]).square().sum(1).mean()),
        "current_move":float((p1[start:]-p0[start:]).square().sum(1).sqrt().mean()),
        "old_move":float((p1[:start]-p0[:start]).square().sum(1).sqrt().mean()),
        "current_weight_norm":float(p1[start:].norm(dim=1).mean()),
        "old_weight_norm":float(p1[:start].norm(dim=1).mean()),
        "gap_change_current":float((group_gap(s1,start)-group_gap(s0,start))[cur].mean()),
        "gap_change_history":float((group_gap(s1,start)-group_gap(s0,start))[old].mean())})
    return row

def m45(zz,y,p,ref,base,start,seed,meta):
    """Reference-based decomposition in FINAL classifier weight space.
    Linear interventions may leave sphere; renormalized arms are separate.
    Base-only shared estimate; no fit to official test labels.
    """
    e=p-ref
    g=e[:base].mean(0,keepdim=True)
    r=e-g
    n=len(p)
    # For equal-energy random shared control, retain a COMMON vector.
    random=unit(random_like(g,seed))*g.norm()
    zero=torch.zeros_like(p)
    dc=zero.clone(); dc[start:]=g
    dr=zero.clone(); dr[start:]=r[start:]
    dh=zero.clone(); dh[:start]=g
    rand=zero.clone(); rand[start:]=random
    # Same per-class residual displacement size, randomized directions.
    rr=zero.clone(); rr[start:]=unit(random_like(r[start:],seed+1))*r[start:].norm(dim=1,keepdim=True)
    arms={"none":zero,"current_shared":dc,"history_shared":dh,
          "all_shared":g.expand_as(p),"current_residual":dr,
          "current_all_error":dc+dr,"all_residual":r,"all_error":e,
          "current_random_shared":rand,"current_random_residual":rr}
    rows,trans=[],[]
    s0=zz@p.T
    for arm,d in arms.items():
        for mode in ("linear","unit"):
            q=p-d
            if mode=="unit":
                q=unit(q)
            s1=zz@q.T
            if mode=="linear" and arm=="all_shared":
                torch.testing.assert_close(s1-s0,(-zz@g.T).expand_as(s0),atol=3e-6,rtol=1e-4)
                torch.testing.assert_close(group_gap(s1,start),group_gap(s0,start),atol=3e-6,rtol=1e-4)
            if mode=="linear" and arm=="current_shared":
                torch.testing.assert_close(group_gap(s1,start)-group_gap(s0,start),
                                           -(zz@g.T).flatten(),atol=3e-6,rtol=1e-4)
            mm={**meta,"arm":arm,"weight_mode":mode,"privileged":True}
            row=result_row(zz,y,p,q,ref,base,start,mm)
            # Deviation from exact common-score prediction under normalization.
            if arm in ("current_shared","all_shared"):
                expected=-(zz@g.T).flatten() if arm=="current_shared" else zz.new_zeros(len(zz))
                actual=group_gap(s1,start)-group_gap(s0,start)
                row["shared_gap_prediction_mae"]=float((actual-expected).abs().mean())
            rows.append(row)
            if arm in ("current_shared","all_shared","current_residual","current_all_error"):
                trans.extend(transition_summary(transition_tensors(s0,s1,y,start),base,start,mm))
    return rows,trans

def m46(zz,y,t,v,W,ref,base,start,stage,beta,meta):
    """Support-only controlled beta mismatch. Uniform anchor is frozen.
    Compare each heterogeneous bank with BOTH nominal beta and same
    class-weighted mean beta. Interventions use only known classifier
    deltas, never references; references are used for reporting errors.
    """
    p=weights(fusion(t,v,beta),W)
    rows=[]
    n=len(v)
    for step in (-.4,-.2,0.,.2,.4):
        cur_beta=min(1.,max(0.,beta+step))
        b=torch.full((n,1),beta,device=v.device,dtype=v.dtype)
        b[start:]=cur_beta
        mixed=weights(fusion(t,v,b),W)
        mean_beta=float(b.mean())
        uniform=weights(fusion(t,v,mean_beta),W)
        delta=mixed[start:]-p[start:]
        g=delta.mean(0,keepdim=True)
        residual=delta-g
        # Restore common displacement alone, or residual alone, to the
        # fixed-beta bank. Do not update history, do not estimate test risk.
        shared=mixed.clone(); shared[start:]-=g
        res=mixed.clone(); res[start:]-=residual
        restored=mixed.clone(); restored[start:]-=delta
        torch.testing.assert_close(restored,p,atol=2e-6,rtol=1e-4)
        for arm,q in (("heterogeneous",mixed),("uniform_same_mean",uniform),
                      ("restore_shared_linear",shared),("restore_shared_unit",unit(shared)),
                      ("restore_residual_linear",res),("restore_residual_unit",unit(res)),
                      ("restore_all",restored)):
            row=result_row(zz,y,p,q,ref,base,start,
                {**meta,"design":"current_only","arm":arm,"base_beta":beta,"current_beta":cur_beta,
                 "mean_beta":mean_beta,"beta_delta":cur_beta-beta,"privileged":False,
                 "shift_energy":float(g.square().sum()),"residual_energy":float(residual.square().sum(1).mean())})
            # Signed gap intervention, not a guarantee of improving true risk.
            rows.append(row)
    # Across-session alternating schedule, with same mean-beta control.
    # Reconstruct each class from its arrival-stage beta; no old images.
    for amplitude in (.2,.4):
        b=(beta+amplitude*torch.where(stage%2==0,1.,-1.)).clamp(0,1)[:,None]
        mixed=weights(fusion(t,v,b),W)
        mean_beta=float(b.mean())
        uniform=weights(fusion(t,v,mean_beta),W)
        delta=mixed-p
        g=torch.zeros_like(delta)
        for sid in stage.unique().tolist():
            mask=stage==sid
            g[mask]=delta[mask].mean(0,keepdim=True)
        for arm,q in (("heterogeneous",mixed),("uniform_same_mean",uniform),
                      ("restore_shared_linear",mixed-g),("restore_shared_unit",unit(mixed-g)),
                      ("restore_residual_linear",p+g),("restore_residual_unit",unit(p+g)),
                      ("restore_all",p)):
            rows.append(result_row(zz,y,p,q,ref,base,start,
                {**meta,"design":"alternating_stage","arm":arm,"base_beta":beta,
                 "current_beta":float(b[-1]),"mean_beta":mean_beta,"beta_delta":amplitude,
                 "privileged":False,"shift_energy":float(g.square().sum(1).mean()),
                 "residual_energy":float((delta-g).square().sum(1).mean())}))
    return rows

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
    if not suites or not suites<={"m44","m45","m46"}:
        raise ValueError("Invalid suite")
    base=len(dm.class_index_in_task[0])
    expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    beta=float(cfg.DATASET.BETA)
    beta_grid=sorted(set([0.,.25,.5,.75,1.,beta]))
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args))+
        "\nDIAGNOSTIC: 20% base holdout and disjoint novel references; no ensemble; beta interventions are controlled stress tests.\n",encoding="utf-8")
    (out/"design.json").write_text(json.dumps({"configured_beta":beta,"beta_grid":beta_grid,
        "reference_types":["visual","same_fusion"],"base_fit_fraction_approx":.8,
        "m45_privileged":True,"m46_support_only_intervention":True,
        "m46_reference_metrics_diagnostic_only":True},indent=2),encoding="utf-8")
    histories={r:[] for r in range(args.repeats)}
    refs={r:[] for r in histories}
    ts,stage_ids=[],[]
    r44,p44,r45,t45,r46,acc=[],[],[],[],[],[]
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
        stage_ids.extend([session]*len(ids))
        stage=torch.tensor(stage_ids,device=t.device)
        loader=dm.get_dataloader(session,source="train",mode="test",accumulate_past=False)
        x,y,_=model.inference_all_img_feature(loader,start)
        x=unit(x.float())
        y=y.to(x.device).long().reshape(-1)
        if session==0:
            bx,by,bref,_=split_reference(x,y,ids,seed,True,1)
            base_stats=support_stats(bx,ids,by)
            cov=pooled_within(base_stats)
            transforms={m:metric_transform(cov,m,args.ridge) for m in METRICS}
            del bx,by
        zz,yy=[],[]
        for batch in dm.get_dataloader(session,source="test",mode="test"):
            image,target=model.parse_batch(batch)
            zz.append(unit(model.extract_img_feature(image).float()))
            yy.append(target.long().reshape(-1))
        z,targets=torch.cat(zz),torch.cat(yy)
        for rep in range(args.repeats):
            if session==0:
                st,ref=base_stats,bref
            else:
                sx,sy,ref,_=split_reference(x,y,ids,seed+1000003*rep,False,1)
                st=support_stats(sx,ids,sy)
                del sx,sy
            histories[rep].append(st)
            refs[rep].append(ref)
            ref=torch.cat(refs[rep])
            stats=combine_stats(histories[rep])
            raw=unit(stats["sum"]/stats["count"][:,None])
            v=calibrated_visual(raw,base,cfg,model)
            # Same-fusion reference: use identical text and identical fixed
            # base calibration anchors; replace only support visual centers.
            vr=ref.clone()
            if session and cfg.TRAINER.BiMC.VISION_CALIBRATION:
                vr[base:]=model.soft_calibration(raw[:base],ref[base:])
            for metric,W in transforms.items():
                q=unit(z@W)
                for b in beta_grid:
                    p=weights(fusion(t,v,b),W)
                    name="uniform_beta_%g_%s"%(b,metric)
                    acc.append(score_row(name,q@p.T,targets,base,start,session,rep,"novel_5",
                                         variant="fit_split"))
                    if not session:
                        continue
                    references={"visual":weights(ref,W),"same_fusion":weights(fusion(t,vr,b),W)}
                    for ref_kind,r in references.items():
                        meta={"session":session,"repeat":rep,"metric":metric,"beta":b,"reference":ref_kind}
                        if "m44" in suites:
                            a,bb=m44(q,targets,p,r,base,start,meta)
                            r44.extend(a); p44.extend(bb)
                        # Configured BiMC and visual-only control. All beta
                        # values still appear in M44 decomposition.
                        if "m45" in suites and (b==beta or b==0.):
                            a,bb=m45(q,targets,p,r,base,start,seed+rep*1009+session,meta)
                            r45.extend(a); t45.extend(bb)
                if session and "m46" in suites:
                    meta={"session":session,"repeat":rep,"metric":metric,"reference":"visual"}
                    r46.extend(m46(q,targets,t,v,W,weights(ref,W),base,start,stage,beta,meta))
            print("M44-M46 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        write_csv(out/"accuracy.csv",acc)
        summary,agg=repeat_summary(acc,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"m44_shared_decomposition.csv",r44)
        write_csv(out/"m44_pair_interaction.csv",p44)
        write_csv(out/"m45_interventions.csv",r45)
        write_csv(out/"m45_boundary_transitions.csv",t45)
        write_csv(out/"m46_beta_consistency.csv",r46)
        del x,y,z,targets,zz,yy,loader
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(44)
    n,d,base,start=9,12,5,7
    ref=unit(torch.randn(n,d))
    p=unit(ref+.2*torch.randn_like(ref))
    z=unit(torch.randn(90,d))
    y=torch.arange(90)%n
    W=torch.eye(d)
    a,b=m44(z,y,p,ref,base,start,{})
    assert len(a)==4 and len(b)==4
    a,b=m45(z,y,p,ref,base,start,44,{})
    exact=next(r for r in a if r["arm"]=="all_shared" and r["weight_mode"]=="linear")
    assert abs(exact["all_acc_change"])<1e-5
    assert exact["shared_gap_prediction_mae"]<1e-6
    oracle=next(r for r in a if r["arm"]=="all_error" and r["weight_mode"]=="linear")
    assert oracle["current_error_after"]<1e-10
    t=unit(torch.randn_like(p))
    stage=torch.tensor([0]*base+[1]*(start-base)+[2]*(n-start))
    a=m46(z,y,t,ref,W,ref,base,start,stage,.5,{})
    assert len(a)==49
    assert all(abs(r["all_acc_change"])<1e-5 for r in a if r["arm"]=="restore_all")
    print("M44-M46 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="m44,m45,m46")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--output",default="output/mechanism_m44_m46")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if args.repeats<1 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
