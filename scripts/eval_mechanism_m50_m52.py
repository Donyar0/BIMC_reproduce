"""M50-M52: partial shared shift, scalar-bias controls, base-only selection.

M50 sweeps gamma; M51 compares query-dependent vector correction against
same-mean scalar, freely tuned constant logit bias, and centered correction.
M52 locks selection on base TRAIN pseudo-episodes and reports a fresh
pseudo-episode audit plus standard full-base/5-shot FSCIL trajectories.
All score offsets/weights are frozen when classes arrive. No replay, no
extra novel examples, no official test-based selection.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,metric_transform,write_csv,support_stats,combine_stats,
    pooled_within,score_row,repeat_summary,rates,support_indices,encode_dataset,
    total_cov,shrink_cov,covariance_scores,description_scores,masked_ensemble,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_mechanism_m47_m49 import (
    STRENGTHS,visual_calibration,reliability,beta_values,base_response,
    pseudo_data,base_bank,append,score,mechanism_row,
)
from scripts.eval_mechanism_diagnostics import group_gap
from scripts.eval_mechanism_m41_m43 import random_like

GAMMAS=(.25,.5,.75,1.,1.25,1.5)
BIASES=(-.08,-.04,-.02,-.01,-.005,0.,.005,.01,.02,.04,.08)
# Base response is per-class, stage response is shared by the current group.
VECTOR=("stage_linear","base_linear","stage_unit","base_unit")
SCALAR=("stage_scalar","base_scalar")
CENTERED=("stage_centered","base_centered")
# Tuple: mode, adaptive strength, gamma OR scalar bias.
def trajectory_keys():
    keys=[("uniform",0.,0.)]
    keys.extend(("uniform_bias",0.,b) for b in BIASES if b!=0.)
    for s in STRENGTHS:
        keys.append(("naive",s,0.))
        keys.extend(("naive_bias",s,b) for b in BIASES if b!=0.)
        for gamma in GAMMAS:
            keys.extend((m,s,gamma) for m in VECTOR+SCALAR+CENTERED+("random_linear",))
    return keys

def family(mode):
    if mode=="uniform":
        return "uniform"
    if mode=="naive":
        return "naive"
    if mode in VECTOR:
        return "vector"
    if mode in SCALAR or mode in ("naive_bias","uniform_bias"):
        return "scalar"
    if mode in CENTERED:
        return "centered"
    return "random"

def key_name(key):
    mode,s,v=key
    return "%s_s%g_%s%g"%(mode,s,"bias" if mode.endswith("_bias") else "g",v)

def candidate_grid(t,v,W,base,start,anchor,rho,qbar,seed):
    p0=weights(fusion(t[start:],v[start:],anchor),W)
    zero=p0.new_zeros(len(p0))
    arms={("uniform",0.,0.):(p0,zero)}
    for b in BIASES:
        if b!=0.:
            arms[("uniform_bias",0.,b)]=(p0,zero+b)
    info={}
    for s in STRENGTHS:
        beta=beta_values(rho[start:],anchor,s)
        pn=weights(fusion(t[start:],v[start:],beta[:,None]),W)
        d=pn-p0
        g=d.mean(0,keepdim=True)
        gb=base_response(t,v,W,base,anchor,beta)
        gr=unit(random_like(g,seed))*g.norm()
        info[s]={"beta":beta,"p0":p0,"naive":pn,"delta":d,
                 "shared":g,"base_shared":gb,"residual":d-g,"random_shared":gr}
        arms[("naive",s,0.)]=(pn,zero)
        for b in BIASES:
            if b!=0.:
                arms[("naive_bias",s,b)]=(pn,zero+b)
        for gamma in GAMMAS:
            for tag,h in (("stage",g.expand_as(pn)),("base",gb)):
                bias=-gamma*(h@qbar)
                w=pn-gamma*h
                arms[(tag+"_linear",s,gamma)]=(w,zero)
                arms[(tag+"_unit",s,gamma)]=(unit(w),zero)
                arms[(tag+"_scalar",s,gamma)]=(pn,bias)
                # Vector minus its mean score effect. Correction is
                # -gamma*(q-qbar)@h, so mean on fit base queries is zero.
                arms[(tag+"_centered",s,gamma)]=(w,-bias)
            arms[("random_linear",s,gamma)]=(pn-gamma*gr,zero)
    assert set(arms)==set(trajectory_keys())
    return arms,info

def choose(rows):
    # deterministic tie preference for simpler and weaker interventions
    order={"uniform":0,"naive":1,"scalar":2,"vector":3,"centered":4,"random":5}
    return max(rows,key=lambda r:(r["A_avg"],r["A_navg"],-order[family(r["mode"])],
                                 -r["strength"],-abs(r["value"])))

def row_key(r):
    return r["mode"],r["strength"],r["value"]

def summarize_validation(rows):
    grouped={}
    for r in rows:
        grouped.setdefault((r["metric"],r["anchor"],r["mode"],r["strength"],r["value"]),[]).append(r)
    return [{"metric":m,"anchor":b,"mode":mode,"strength":s,"value":v,
             "family":family(mode),"episodes":len(rr),
             **{k:float(np.mean([r[k] for r in rr])) for k in ("A_base","A_navg","A_avg")}}
            for (m,b,mode,s,v),rr in grouped.items()]

def episode_scan(x,y,t,cfg,model,seed,episodes,way,args,anchors=None,limited=None):
    """If anchors absent, scan uniform fusion only. Otherwise evaluate frozen
    trajectories. limited is a per-metric subset for post-selection audit.
    """
    rows=[]
    grid=sorted(set([0.,.25,.5,.75,1.,float(cfg.DATASET.BETA)]))
    for ep,(means,k,te,cov,bx,nb,qs,ys) in enumerate(
        pseudo_data(x,y,t,seed,episodes,way)):
        raw=unit(means)
        v=visual_calibration(raw,nb,cfg,model)
        rho,_,_=reliability(means,k,te,nb,cov.trace())
        ends=[nb]+list(range(nb+way,len(te),way))+[len(te)]
        for metric in METRICS:
            W=metric_transform(cov,metric,args.ridge)
            qbar=unit(bx@W).mean(0)
            q=unit(torch.cat(qs)@W)
            labels=torch.cat(ys)
            # Query prefix ends depend on per-class held-out counts.
            offsets=np.cumsum([len(a) for a in qs])
            if anchors is None:
                for anchor in grid:
                    p=weights(fusion(te,v,anchor),W)
                    acc=[]
                    for end in ends:
                        nn=int(offsets[end-1])
                        acc.append(100*float(((q[:nn]@p[:end].T).argmax(1)==labels[:nn]).float().mean()))
                    rows.append({"episode":ep,"metric":metric,"anchor":anchor,"mode":"uniform",
                        "strength":0.,"value":0.,"A_base":acc[0],"A_navg":float(np.mean(acc[1:])),
                        "A_avg":float(np.mean(acc))})
                continue
            anchor=anchors[metric]
            keys=trajectory_keys() if limited is None else limited[metric]
            banks={key:base_bank(te[:nb],v[:nb],W,anchor) for key in keys}
            traj={key:[] for key in keys}
            start=0
            for end in ends:
                nn=int(offsets[end-1])
                if start:
                    arms,_=candidate_grid(te[:end],v[:end],W,nb,start,anchor,rho[:end],
                                         qbar,seed+ep*1009+start)
                    for key in keys:
                        banks[key]=append(banks[key],arms[key])
                for key in keys:
                    traj[key].append(100*float((score(q[:nn],banks[key]).argmax(1)==labels[:nn]).float().mean()))
                start=end
            for (mode,s,val),a in traj.items():
                rows.append({"episode":ep,"metric":metric,"anchor":anchor,"mode":mode,
                    "strength":s,"value":val,"A_base":a[0],"A_navg":float(np.mean(a[1:])),
                    "A_avg":float(np.mean(a))})
        print("M52 pseudo episodes",seed,ep+1,"/",episodes,flush=True)
    return rows

def validate(x,y,t,cfg,model,seed,way,args):
    u=episode_scan(x,y,t,cfg,model,seed,args.val_episodes,way,args)
    ua=summarize_validation(u)
    anchors={m:choose([r for r in ua if r["metric"]==m])["anchor"] for m in METRICS}
    r=episode_scan(x,y,t,cfg,model,seed+170003,args.val_episodes,way,args,anchors)
    a=summarize_validation(r)
    selected={}
    for m in METRICS:
        rr=[v for v in a if v["metric"]==m]
        get=lambda pred:choose([v for v in rr if pred(v)])
        vector=get(lambda v:v["mode"] in VECTOR)
        # Matched scalar uses identical beta, gamma and shift estimator.
        tag=vector["mode"].split("_")[0]
        matched_scalar=next(v for v in rr if row_key(v)==(tag+"_scalar",vector["strength"],vector["value"]))
        matched_centered=next(v for v in rr if row_key(v)==(tag+"_centered",vector["strength"],vector["value"]))
        matched_naive=next(v for v in rr if row_key(v)==("naive",vector["strength"],0.))
        selected[m]={"anchor":anchors[m],"uniform":get(lambda v:v["mode"]=="uniform"),
            "naive":get(lambda v:v["mode"]=="naive"),
            "vector":vector,
            "full_vector":get(lambda v:v["mode"] in VECTOR and v["value"]==1.),
            "partial_vector":get(lambda v:v["mode"] in VECTOR and v["value"]<1.),
            "scalar":get(lambda v:family(v["mode"])=="scalar"),
            "uniform_bias":get(lambda v:v["mode"]=="uniform_bias"),
            "naive_bias":get(lambda v:v["mode"]=="naive_bias"),
            "centered":get(lambda v:family(v["mode"])=="centered"),
            "matched_scalar":matched_scalar,"matched_centered":matched_centered,"matched_naive":matched_naive,
            "selected":get(lambda v:family(v["mode"]) not in ("random","centered"))}
    final=choose([selected[m]["selected"] for m in METRICS])
    # Fresh draws: audit only, not used for selection. Same base classes
    # may reappear, so this is an episode audit, not class-disjoint CV.
    limited={m:sorted(set(row_key(v) for k,v in selected[m].items() if k!="anchor")) for m in METRICS}
    audit=episode_scan(x,y,t,cfg,model,seed+340007,args.audit_episodes,way,args,anchors,limited)
    return selected,final,u,ua,r,a,audit,summarize_validation(audit)

def paired_scan(q,y,old,arms,info,base,start,metric,strength,session,rep,qbar):
    """Fixed naive historical bank for all interventions at this strength.
    Uniform+scalar is also scored on this same history for diagnosis.
    """
    sc0=score(q,append(old,arms[("naive",strength,0.)]))
    pred0=sc0.argmax(1)
    good0=pred0==y
    cur=y>=start
    hist=~cur
    gap0=group_gap(sc0,start)
    rows=[]
    for key,new in arms.items():
        mode,s,val=key
        if s not in (0.,strength):
            continue
        sc=score(q,append(old,new))
        pred=sc.argmax(1)
        good=pred==y
        diff=good.float()-good0.float()
        gap=group_gap(sc,start)-gap0
        row={"session":session,"repeat":rep,"metric":metric,"strength":strength,
            "arm_strength":s,"mode":mode,"value":val,"family":family(mode),
            **rates(pred,y,base,start),"all_acc_change":100*float(diff.mean()),
            "current_acc_change":100*float(diff[cur].mean()),
            "history_acc_change":100*float(diff[hist].mean()),
            "current_to_history_pct":100*float((pred[cur]<start).float().mean()),
            "history_to_current_pct":100*float((pred[hist]>=start).float().mean()),
            "broken":int((good0&~good).sum()),"corrected":int((~good0&good).sum()),
            "current_gap_change":float(gap[cur].mean()),"history_gap_change":float(gap[hist].mean()),
            "bias_mean":float(new[1].mean()),"weight_norm":float(new[0].norm(dim=1).mean())}
        if mode=="stage_linear":
            expected=-val*(q@info["shared"].T).flatten()
            torch.testing.assert_close(gap,expected,atol=3e-6,rtol=1e-4)
            row["exact_gap_mae"]=float((gap-expected).abs().mean())
        if mode in ("stage_linear","base_linear"):
            h=info["shared"].expand_as(info["naive"]) if mode=="stage_linear" else info["base_shared"]
            proj=-val*(q@h.T)
            mean=-val*(h@qbar)
            row["score_shift_mean"]=float(proj.mean())
            row["score_shift_centered_rms"]=float((proj-mean).square().mean().sqrt())
        rows.append(row)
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
    ts,ds,dys=[],[],[]
    rows,mechanism,paired,class_rows=[],[],[],[]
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
            selected,final,u,ua,vr,va,audit,aa=validate(x,y,t,cfg,model,seed,len(dm.class_index_in_task[1]),args)
            write_csv(out/"m52_uniform_validation_episodes.csv",u)
            write_csv(out/"m52_uniform_validation.csv",ua)
            write_csv(out/"m52_grid_validation_episodes.csv",vr)
            write_csv(out/"m52_grid_validation.csv",va)
            write_csv(out/"m52_audit_episodes.csv",audit)
            write_csv(out/"m52_audit.csv",aa)
            (out/"m52_selected.json").write_text(json.dumps({"per_metric":selected,"final":final,
                "selection":"base_train_only_A_avg","audit_not_used_for_selection":True,"full_base":True,"novel_shot":5,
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
                    for key in keys:
                        banks[prefix+key]=base_bank(t,v,W,anchor)
                else:
                    arms,info=candidate_grid(t,v,W,base,start,anchor,rho,qbars[metric],
                                             seed+rep*1009+session)
                    for strength in STRENGTHS:
                        data=info[strength]
                        meta={"session":session,"repeat":rep,"metric":metric,"strength":strength}
                        mechanism.append(mechanism_row(q,targets,data,anchor,base,start,meta))
                        old_naive=banks[prefix+("naive",strength,0.)]
                        paired.extend(paired_scan(q,targets,old_naive,arms,data,base,start,metric,
                                                  strength,session,rep,qbars[metric]))
                        for i,c in enumerate(ids):
                            class_rows.append({**meta,"class_id":int(c),"shot":float(counts[c]),
                                "rho":float(rho[c]),"mean_variance":float(var[c]),
                                "text_mismatch":float(mismatch[c]),"beta":float(data["beta"][i]),
                                "delta_norm":float(data["delta"][i].norm()),
                                "residual_norm":float(data["residual"][i].norm())})
                    for key in keys:
                        old=banks[prefix+key]
                        banks[prefix+key]=append(old,arms[key])
                        torch.testing.assert_close(banks[prefix+key][0][:start],old[0],atol=0,rtol=0)
                        torch.testing.assert_close(banks[prefix+key][1][:start],old[1],atol=0,rtol=0)
                for key in keys:
                    record("m50_51_"+metric+"_"+key_name(key),score(q,banks[prefix+key]))
                for fam,choice in selected[metric].items():
                    if fam=="anchor":
                        continue
                    record("m52_"+metric+"_"+fam,score(q,banks[prefix+row_key(choice)]))
                if metric==final["metric"]:
                    record("m52_final_selected",score(q,banks[prefix+row_key(final)]))
            print("M50-M52 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        write_csv(out/"accuracy.csv",rows)
        summary,aggregate=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"summary_across_repeats.csv",aggregate)
        write_csv(out/"m50_natural_shift.csv",mechanism)
        write_csv(out/"m50_class_reliability.csv",class_rows)
        write_csv(out/"m51_common_history.csv",paired)
        del dataset,z,targets,zz,yy,desc_score
    print("Results:",out,flush=True)




def self_test():
    torch.manual_seed(50)
    n,d,base,start=9,12,5,7
    means=unit(torch.randn(n,d))*.8
    counts=torch.tensor([100.]*base+[5.]*(n-base))
    t=unit(torch.randn(n,d))
    v=unit(means)
    W=torch.eye(d)
    q=unit(torch.randn(90,d))
    y=torch.arange(90)%n
    qbar=q.mean(0)
    rho,_,_=reliability(means,counts,t,base,torch.tensor(.5))
    arms,info=candidate_grid(t,v,W,base,start,.65,rho,qbar,50)
    assert len(arms)==len(trajectory_keys())
    for s in STRENGTHS:
        p=arms[("naive",s,0.)][0]
        for tag in ("stage","base"):
            for gamma in GAMMAS:
                linear=arms[(tag+"_linear",s,gamma)]
                scalar=arms[(tag+"_scalar",s,gamma)]
                centered=arms[(tag+"_centered",s,gamma)]
                # Exactly split vector correction into mean score + centered.
                torch.testing.assert_close(score(q,linear)-q@p.T,
                    (score(q,scalar)-q@p.T)+(score(q,centered)-q@p.T),atol=2e-6,rtol=1e-4)
                torch.testing.assert_close((score(q,centered)-q@p.T).mean(0),
                    torch.zeros(len(p)),atol=2e-6,rtol=0)
        rows=paired_scan(q,y,base_bank(t[:start],v[:start],W,.65),arms,info[s],
                         base,start,"cosine",s,1,0,qbar)
        assert all(r.get("exact_gap_mae",0)<1e-6 for r in rows)
    # Exercise selection and trajectory code with synthetic pseudo-data.
    from types import SimpleNamespace
    cfg=SimpleNamespace(DATASET=SimpleNamespace(BETA=.65),
        TRAINER=SimpleNamespace(BiMC=SimpleNamespace(VISION_CALIBRATION=False)))
    x=unit(torch.randn(9*12,d))
    yy=torch.arange(9).repeat_interleave(12)
    args=argparse.Namespace(val_episodes=1,audit_episodes=1,ridge=.5)
    selected,final,*_=validate(x,yy,t,cfg,None,50,2,args)
    assert row_key(final) in trajectory_keys()
    assert all(row_key(v) in trajectory_keys() for a in selected.values()
               for k,v in a.items() if k!="anchor")
    print("M50-M52 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--audit_episodes",type=int,default=2)
    p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--output",default="output/mechanism_m50_m52")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.val_episodes,args.audit_episodes)<1 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
