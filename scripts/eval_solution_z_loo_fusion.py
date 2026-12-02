"""Support-only leave-one-out reliability for Z dual-reference fusion. Frozen CLIP; fixed arms; no test fitting."""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_i1_i8 as ip
from scripts import eval_solution_h1_h8 as hp
from scripts import eval_solution_v1_v8 as vp
from scripts.eval_solution_o1_o8 import standardized
from scripts.eval_solution_i1_i8 import (
    unit,write_csv,support_stats,combine_stats,support_indices,total_cov,
    shrink_cov,covariance_scores,description_scores,masked_ensemble,
    group_summary,calibrated_visual,repeat_summary,fusion,weights,
    desc_pack,eval_row,base_support,split_indices,train_c1,build_metrics,
    get_c1,make_chunk,text_pack,pools_from,
)

from scripts import eval_solution_y1_y10 as yp
from scripts import eval_solution_w1_w8 as wp
DATASETS=("miniimagenet","cifar100","cub200")
encode=yp.encode
transform=yp.transform
score=yp.score
batch_pack=yp.batch_pack


from scripts.eval_solution_z1_z8 import (
    make_front,episode_loss,arrival_margin,reliable_group,fit_dictionary,optimize_lowrank,
)
ALPHAS=(0.,.25,.5,.75,1.)

from scripts.eval_solution_z_fusion import fit_two
# Fixed shrinkage: 5 validation examples vs 10 neutral pseudo-observations.
# Arrival reliability is frozen, not recomputed using historical images.
BRANCHES=("identity","Z1_expert_e10","Z2_joint_e10","dagger")

def gather(s,p):
    return s.gather(1,p[:,None]).flatten()

def margin(s):
    v=s.topk(2,dim=1).values
    return v[:,0:1]-v[:,1:2]

def old_part(bank,start):
    return {k:v[:start] for k,v in bank.items()}

@torch.no_grad()
def loo_scores(supports,oldbanks,old_dict,mbs,dictionary,anchor,t,de,ma,bv,t0,tr,tau,nets,
               ids,alltext,descriptions,description_labels,history,old_cov,base,cfg,model,args):
    """Five folds, each holding out one sample PER current class.
    All current classifier statistics, C1, subspaces and Z8 optimization
    are rebuilt from the remaining four supports per class. Frozen base
    and previously committed historical banks are shared. No test data.
    """
    C,K,D=supports["identity"].shape
    start=int(ids[0])
    if K!=5 or start<base: raise ValueError("Expected incremental 5-shot episode")
    labels=torch.as_tensor(ids,device=t.device,dtype=torch.long)
    folds=[]
    for k in range(K):
        keep=[i for i in range(K) if i!=k]
        ss={n:v[:,keep] for n,v in supports.items()}
        held={n:v[:,k] for n,v in supports.items()}
        raw={n:unit(v.mean(1)) for n,v in ss.items()}
        delta=get_c1(ss["identity"],raw["identity"],t,de,ma,bv,t0,tr,tau,nets,False)-raw["identity"]
        z={}
        for n in ("identity","Z1_expert_e10"):
            ch=make_chunk(ss[n],raw[n],delta,t,mbs[n],anchor)
            z[n]=score(held[n],hp.append_bank(oldbanks[n],ch),mbs[n],args)
        n="Z2_joint_e10"
        ch=make_chunk(ss[n],raw[n],delta,t,mbs[n],anchor)
        p,_=optimize_lowrank(ch,old_dict,ss[n],mbs[n],dictionary,args)
        ch["p_C1"]=p
        z[n]=score(held[n],hp.append_bank(old_dict,ch),mbs[n],args)
        # Exact BiMC dagger score construction, using only historical
        # sufficient statistics and the four current supports per class.
        st=support_stats(ss["identity"].reshape(-1,D),ids,labels.repeat_interleave(K-1))
        stat=combine_stats([*history,st])
        proto=unit(stat["sum"]/stat["count"][:,None])
        v=calibrated_visual(proto,base,cfg,model)
        h=held["identity"]
        core=h@fusion(alltext,v,float(cfg.DATASET.BETA)).T
        cov=old_cov+shrink_cov(total_cov(st),cfg.TRAINER.BiMC.GAMMA_INC)*C
        mgc=covariance_scores(h,v,cov/len(alltext))
        dscr=description_scores(h,descriptions,description_labels,len(alltext))
        z["dagger"]=masked_ensemble(core,mgc,dscr,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
        # Re-normalize independently for every held-out query.
        a=torch.stack([standardized(z[n]) for n in BRANCHES],dim=1)
        own=a.gather(2,labels[:,None,None].expand(C,len(BRANCHES),1)).squeeze(2)
        other=a.masked_fill(F.one_hot(labels,a.shape[-1]).bool()[:,None,:],-float("inf"))
        all_margin=own-other.amax(2)
        base_margin=own-a[:,:,:base].amax(2)
        novel_margin=own-other[:,:,base:].amax(2)
        correct=a.argmax(2).eq(labels[:,None])
        folds.append((all_margin,base_margin,novel_margin,correct))
    vals=[torch.stack([v[i] for v in folds],dim=1) for i in range(4)]
    # Store only class-level summary and fold diagnostics, not images.
    means=torch.stack([v.float().mean(1) for v in vals],dim=-1) # C x 4 branches x 4 metrics
    if not torch.isfinite(means).all(): raise RuntimeError("Nonfinite LOO reliability")
    return means,vals

def reliability_predictions(o,a,z,d,B,rel):
    """All inputs are row-standardized continuous scores.
    rel[c,branch,metric] is arrival LOO mean margin/accuracy;
    base classes have neutral zeros (not an in-sample validation).
    Group weights are fixed, no test-based fitting.
    """
    r=.5*(o+d)
    w=torch.sigmoid(margin(z)-margin(a))
    e=(1-w)*a+w*z
    p={"D1_dual_fixed":vp.grouped(r,.5*(a+z),B,.75,.25,.25),
       "D2_dual_dynamic":vp.grouped(r,e,B,.75,.25,.25),
       "Z8":vp.grouped(o,z,B,.75,.25,.25)}
    anchor=p["Z8"]; proposal=p["D2_dual_dynamic"]
    p["P_Z8_novel"]=torch.where(anchor>=B,anchor,proposal)
    dp=d.argmax(1)
    p["P_dagger_novel"]=torch.where(dp>=B,dp,proposal)
    if rel.shape!=(o.shape[1],4,4): raise ValueError("LOO summary shape")
    if B==o.shape[1]:
        for name in ("L1_enhanced","L2_reference","L3_joint","L4_cross","L5_joint_cross","L6_accuracy","L7_guard_Z8","L8_guard_dagger"):
            p[name]=proposal
        return p
    shrink=1./3.
    # Use margin against the relevant competitor group, not test labels.
    # Metric indices: all rival, base rival, novel rival, accuracy.
    def dif(i,j,k): return shrink*(rel[:,i,k]-rel[:,j,k]).clamp(-3,3)
    # Adapt learned-branch mixture on NOVEL classes only. Base decision
    # retains D2; no base reliability inferred from in-sample supports.
    wn=torch.sigmoid(margin(z)-margin(a)+dif(2,1,2)[None,:])
    en=(1-wn)*a+wn*z
    # Adapt reference mixture for novel candidates; zero difference on base.
    vr=torch.sigmoid(dif(3,0,2))[None,:]
    rn=(1-vr)*o+vr*d
    def decide(rn,en,cross=False,accuracy=False):
        b=(.25*r[:,:B]+.75*e[:,:B]).argmax(1)
        n=(.75*rn[:,B:]+.25*en[:,B:]).argmax(1)+B
        mr=gather(r,b)-gather(r,n)
        me=gather(e,b)-gather(e,n)
        if cross:
            # Positive LOO enhanced-versus-reference base-rival margin
            # increases trust in enhancement for the proposed novel class.
            gain=.5*(rel[:,1,1]+rel[:,2,1])-.5*(rel[:,0,1]+rel[:,3,1])
            weight=.5*torch.sigmoid(shrink*gain[n].clamp(-3,3))
        else: weight=.25
        return torch.where((1-weight)*mr+weight*me>=0,b,n)
    p["L1_enhanced"]=decide(r,en)
    p["L2_reference"]=decide(rn,e)
    p["L3_joint"]=decide(rn,en)
    p["L4_cross"]=decide(r,e,True)
    p["L5_joint_cross"]=decide(rn,en,True)
    wa=torch.sigmoid(margin(z)-margin(a)+dif(2,1,3)[None,:])
    p["L6_accuracy"]=decide(r,(1-wa)*a+wa*z)
    p["L7_guard_Z8"]=torch.where(anchor>=B,anchor,p["L5_joint_cross"])
    p["L8_guard_dagger"]=torch.where(dp>=B,dp,p["L5_joint_cross"])
    assert torch.equal(p["L7_guard_Z8"][anchor>=B],anchor[anchor>=B])
    assert torch.equal(p["L8_guard_dagger"][dp>=B],dp[dp>=B])
    return p

def load_fronts(args,ds,device,D):
    # Optional explicit checkpoint reuse. Default rebuild reproduces original
    # schedule; avoids accidentally picking a different experimental config.
    root=Path(args.front_root)/ds
    runs=[]
    for protocol in root.rglob("fusion_protocol.json"):
        p=protocol.parent
        if p.name.startswith("seed_%d_"%args.seed) and all((p/(n+".pt")).is_file() for n in BRANCHES[1:3]):
            meta=json.loads(protocol.read_text())
            if meta.get("seed")==args.seed: runs.append(p)
    if not runs: raise FileNotFoundError("No matching Z fusion checkpoints under "+str(root))
    p=sorted(runs)[-1]
    result={}
    for n,kind in zip(BRANCHES[1:3],("expert","joint")):
        net=make_front(D,kind,args.adapter_width).to(device)
        net.load_state_dict(torch.load(p/(n+".pt"),map_location=device,weights_only=True),strict=True)
        net.eval()
        for v in net.parameters(): v.requires_grad_(False)
        result[n]=net
    print("Reusing front checkpoints:",p,flush=True)
    return result,str(p)

@torch.no_grad()
def run_dataset(args,dataset):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg or "configs/datasets/"+dataset+".yaml",args.train_cfg)
    seed=args.seed; set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1; dm.num_inc_shot=-1
    args.workers=dm.num_workers if args.workers<0 else args.workers
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)
    dev=next(model.parameters()).device; base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False); (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time(); tau=float(cfg.TRAINER.BiMC.TAU); beta=float(cfg.DATASET.BETA)
    ds=dm.get_dataset(0,source="train",mode="test",accumulated_past=False)
    pack,x_cpu,y_cpu=encode(model,ds,range(len(ds)),args)
    x=x_cpu.to(dev); y=y_cpu.to(dev)
    t,d,dy=text_pack(model,dm,np.arange(base),cfg,args); t0=t
    desc,mask=desc_pack(d,dy,range(base),args.desc_limit)
    fit,sel,audit,train,query=split_indices(ds.labels,seed)
    # C1 same fit-only protocol as X, no test information.
    # The outer evaluation scope disables autograd. C1 training itself
    # requires gradients, just like fit_fronts (decorated enable_grad).
    with torch.enable_grad():
        nets,tr,clog=train_c1(x,t,desc,mask,fit,train,args,seed,tau)
    op=pools_from(x,train); oq=pools_from(x,query)
    bx=torch.cat([op[i] for i in fit]); by=torch.cat([torch.full((len(op[i]),),i,device=dev,dtype=torch.long) for i in fit])
    mb,_,_=build_metrics(bx,by,fit,t,args,seed)
    anchors,ar=hp.choose_anchors(op,oq,fit,sel,t,mb,beta,args,seed)
    del op,oq,bx,by,mb
    write_csv(out/"anchor_selection.csv",ar); write_csv(out/"c1_train_loss.csv",clog)
    # Every Y model fixed and fitted BEFORE formal test data encoding.
    if args.front_root:
        fronts,front_source=load_fronts(args,cfg.DATASET.NAME,dev,x.shape[1])
    else:
        fronts=fit_two(pack,x_cpu,y_cpu,t,args,dev,out); front_source="retrained_original_schedule"
    modes=tuple(fronts)
    mbs={}; means={}; packs={}; dictionaries={}
    dict_modes=("Z2_joint_e10",)
    for mode in ("identity",)+modes:
        z=x if mode=="identity" else transform(fronts[mode],pack,x_cpu,args,dev)
        mb,_,means[mode]=build_metrics(z,y,range(base),t,args,seed); mbs[mode]=mb["whitened"]
        pool={i:z[y==i] for i in range(base)}
        for r in range(args.repeats): packs[mode,r]=base_support(pool,range(base),seed+555+r*1009)
        del pool
        if mode in dict_modes:
            dictionaries[mode]=fit_dictionary(z,y,t,mbs[mode],anchors["whitened"],seed)
        del z
    bv=means["identity"]
    bst=support_stats(x,range(base),y)
    meta={"dataset":cfg.DATASET.NAME,"seed":seed,"front_source":front_source,
          "protocol":"fixed exploratory LOO arms; no test-label fitting; independent seed/validation needed",
          "loo":"five folds, one holdout per current class; full C1/subspace/lowrank/diagonal statistics rebuilt on four supports",
          "history":"arrival reliability frozen; no historical image replay; base reliability neutral",
          "primary":"L5_joint_cross","save_scores":args.save_scores}
    (out/"loo_protocol.json").write_text(json.dumps(meta,indent=2))
    # Base pack is not used in incremental learning after summaries.
    del x,y,pack,x_cpu,y_cpu,ds
    banks={}; history={}; covbank={}; rows=[]; relbanks={}; dictbanks={}; optrows=[]; transitions=[]
    ts=[]; dslist=[]; dys=[]; qlabels=[]
    loobank={}; loorows=[]; foldrows=[]
    qfeatures={n:[] for n in ("identity",)+modes}
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        t,d,dy=text_pack(model,dm,ids,cfg,args)
        ts.append(t); dslist.append(d); dys.append(dy); alltext=torch.cat(ts)
        de,ma=desc_pack(d,dy,ids,args.desc_limit)
        train_ds=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        if session:
            selix={r:support_indices(train_ds,ids,5,seed,r) for r in range(args.repeats)}
            union=sorted(set(i for a in selix.values() for i in a)); lookup={i:j for j,i in enumerate(union)}
            sp,sx,sy=encode(model,train_ds,union,args)
            sr={"identity":sx.to(dev)}
            for mode in modes: sr[mode]=transform(fronts[mode],sp,sx,args,dev)
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        qp,qx,qy=encode(model,test_ds,testix,args)
        qlabels.append(qy)
        qfeatures["identity"].append(qx.to(dev))
        for mode in modes: qfeatures[mode].append(transform(fronts[mode],qp,qx,args,dev))
        q={n:torch.cat(a) for n,a in qfeatures.items()}; target=torch.cat(qlabels).to(dev)
        # Query cache is evaluation-only.
        for rep in range(args.repeats):
            if not session:
                supports={n:packs.pop((n,rep)) for n in ("identity",)+modes}
                raw={n:means[n] for n in supports}; st=bst
            else:
                ix=torch.tensor([lookup[i] for i in selix[rep]],dtype=torch.long); lab=sy[ix]
                supports={n:torch.stack([z[ix[lab==int(i)].to(dev)] for i in ids]) for n,z in sr.items()}
                if supports["identity"].shape[1]!=5: raise RuntimeError("Expected exactly five supports")
                raw={n:unit(z.mean(1)) for n,z in supports.items()}
                st=support_stats(sr["identity"][ix.to(dev)],ids,lab.to(dev))
            if session:
                # Capture immutable historical banks before appending current classes.
                histbanks={n:banks[n,rep] for n in supports}
                histdict=dictbanks["Z2_joint_e10",rep]
                histstats=list(history[rep]); histcov=covbank[rep]
                means_loo,folds=loo_scores(supports,histbanks,histdict,mbs,dictionaries["Z2_joint_e10"],
                    anchors["whitened"],t,de,ma,bv,t0,tr,tau,nets,ids,alltext,torch.cat(dslist),torch.cat(dys),
                    histstats,histcov,base,cfg,model,args)
                loobank[rep]=torch.cat((loobank[rep],means_loo),0)
                for ci,cls in enumerate(ids):
                    for bi,bname in enumerate(BRANCHES):
                        v=means_loo[ci,bi]
                        loorows.append(dict(session=session,repeat=rep,class_id=int(cls),branch=bname,
                            margin=float(v[0]),base_margin=float(v[1]),novel_margin=float(v[2]),accuracy=float(v[3])))
                        for k in range(5):
                            foldrows.append(dict(session=session,repeat=rep,class_id=int(cls),branch=bname,fold=k,
                                margin=float(folds[0][ci,k,bi]),base_margin=float(folds[1][ci,k,bi]),
                                novel_margin=float(folds[2][ci,k,bi]),correct=int(folds[3][ci,k,bi])))
            else:
                loobank[rep]=torch.zeros(base,4,4,device=dev)
            delta=get_c1(supports["identity"],raw["identity"],t,de,ma,bv,t0,tr,tau,nets,not session)-raw["identity"]
            sc={}
            for mode,ss in supports.items():
                ch=make_chunk(ss,raw[mode],delta,t,mbs[mode],anchors["whitened"])
                k=(mode,rep); old=banks.get(k); banks[k]=hp.append_bank(old,ch)
                if old is not None: assert torch.equal(banks[k]["p_C1"][:start],old["p_C1"])
                sc[mode]=score(q[mode],banks[k],mbs[mode],args)
            so=sc["identity"]; ns=standardized(so); predictions={}
            def add(name,s):
                rows.append(eval_row(name,s,target,base,start,session,rep,"whitened"))
                predictions[name]=s.argmax(1)
            add("identity_C1_D4",so)
            history.setdefault(rep,[]).append(st); stat=combine_stats(history[rep])
            proto=unit(stat["sum"]/stat["count"][:,None]); v=calibrated_visual(proto,base,cfg,model)
            core=q["identity"]@fusion(alltext,v,beta).T
            gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
            cov=shrink_cov(total_cov(st),gamma)*len(ids); covbank[rep]=cov if not session else covbank[rep]+cov
            mgc=covariance_scores(q["identity"],v,covbank[rep]/len(alltext))
            dscr=description_scores(q["identity"],torch.cat(dslist),torch.cat(dys),len(alltext))
            add("baseline_bimc",core)
            dagger=masked_ensemble(core,mgc,dscr,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            add("baseline_bimc_dagger",dagger)
            for mode in modes:
                a=standardized(sc[mode])
                add(mode+"_direct",sc[mode]); add(mode+"_mix",.5*ns+.5*a)
                pred=vp.grouped(ns,a,base,.75,.25,.25)
                add(mode+"_group",F.one_hot(pred,len(alltext)).float())
                # Fixed conservative original-space novel ranking.
                p=vp.grouped(ns,a,base,.75,0.,0.)
                add(mode+"_preserve",F.one_hot(p,len(alltext)).float())
            for mode in dict_modes:
                a=standardized(sc[mode]); key=(mode,rep)
                # Arrival support reliability stored once per class. No
                # old sample replay, no test queries in fitting.
                r0=arrival_margin(supports["identity"],banks["identity",rep],mbs["identity"],start)
                r1=arrival_margin(supports[mode],banks[key],mbs[mode],start)
                rr=(r1-r0).clamp(-3,3)
                relbanks[key]=rr if not start else torch.cat((relbanks[key],rr))
                pred=reliable_group(ns,a,base,relbanks[key])
                add("Z8_"+mode+"_reliable",F.one_hot(pred,len(alltext)).float())
                ch=make_chunk(supports[mode],raw[mode],delta,t,mbs[mode],anchors["whitened"])
                old=dictbanks.get(key)
                if start:
                    p,diag=optimize_lowrank(ch,old,supports[mode],mbs[mode],dictionaries[mode],args)
                    ch["p_C1"]=p; optrows.append({"method":mode,"session":session,"repeat":rep,**diag})
                dictbanks[key]=hp.append_bank(old,ch)
                if start: assert torch.equal(dictbanks[key]["p_C1"][:start],old["p_C1"])
                dsco=standardized(score(q[mode],dictbanks[key],mbs[mode],args))
                add("Z8_"+mode+"_dict_direct",score(q[mode],dictbanks[key],mbs[mode],args))
                p=vp.grouped(ns,dsco,base,.75,.25,.25)
                add("Z8_"+mode+"_dict_group",F.one_hot(p,len(alltext)).float())
                p=reliable_group(ns,dsco,base,relbanks[key])
                add("Z8_"+mode+"_joint",F.one_hot(p,len(alltext)).float())
            a1=standardized(sc["Z1_expert_e10"]); a8=dsco
            preds=reliability_predictions(ns,a1,a8,standardized(dagger),base,loobank[rep])
            for name,p in preds.items(): add(name,F.one_hot(p,len(alltext)).float())
            if args.save_scores:
                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                     y=target.cpu().numpy().astype(np.int16),base=np.array(base),
                     original=so.cpu().numpy().astype(np.float32),
                     z1=sc["Z1_expert_e10"].cpu().numpy().astype(np.float32),
                     z8=score(q["Z2_joint_e10"],dictbanks["Z2_joint_e10",rep],mbs["Z2_joint_e10"],args).cpu().numpy().astype(np.float32),
                     bimc=core.cpu().numpy().astype(np.float32),dagger=dagger.cpu().numpy().astype(np.float32),loo=loobank[rep].cpu().numpy().astype(np.float32))
            refs=["identity_C1_D4","baseline_bimc_dagger","Z8","D2_dual_dynamic"]
            for refname in refs:
                if refname not in predictions: continue
                ref=predictions[refname]
                for name,p in predictions.items():
                    for group,m in (("all",torch.ones_like(target,dtype=torch.bool)),("base",target<base),("novel",target>=base),("history",target<start),("current",target>=start)):
                        if not m.any(): continue
                        fix=m&(ref!=target)&(p==target); broken=m&(ref==target)&(p!=target)
                        transitions.append({"reference":refname,"method":name,"session":session,"repeat":rep,"group":group,
                                            "fixed":int(fix.sum()),"broken":int(broken.sum()),"net":int(fix.sum())-int(broken.sum())})
            if args.save_predictions:
                np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,rep)),y=target.cpu().numpy().astype(np.int16),
                                    names=np.array(list(predictions)),pred=torch.stack(list(predictions.values()),1).cpu().numpy().astype(np.int16))
        if session: del sp,sx,sy,sr
        if loorows: write_csv(out/"loo_class_reliability.csv",loorows); write_csv(out/"loo_fold_diagnostics.csv",foldrows)
        print("LOO fusion session",session,"/",expected-1,flush=True)
        write_csv(out/"accuracy.csv",rows)
        write_csv(out/"loo_transitions.csv",transitions)
        if optrows: write_csv(out/"Z_incremental_optimization.csv",optrows)
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)




def self_test():
    torch.manual_seed(8)
    for B in (4,8):
        o,a,z,d=[standardized(torch.randn(128,8)) for _ in range(4)]
        rel=torch.zeros(8,4,4)
        p=reliability_predictions(o,a,z,d,B,rel)
        assert all(v.shape==(128,) and v.min()>=0 and v.max()<8 for v in p.values())
        for name in ("L1_enhanced","L2_reference","L3_joint","L4_cross","L5_joint_cross","L6_accuracy"):
            assert torch.equal(p[name],p["D2_dual_dynamic"]),name
        rel[B:]=torch.randn_like(rel[B:])
        p=reliability_predictions(o,a,z,d,B,rel)
        assert torch.equal(p["L7_guard_Z8"][p["Z8"]>=B],p["Z8"][p["Z8"]>=B])
        dp=d.argmax(1)
        assert torch.equal(p["L8_guard_dagger"][dp>=B],dp[dp>=B])
    print("LOO fusion synthetic decision checks passed (full fold rebuild tested by dataset run)")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="miniimagenet")
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg",default="configs/trainers/bimc.yaml")
    p.add_argument("--seed",type=int,default=1); p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--horizon",type=int,default=30); p.add_argument("--abl_epochs",type=int,default=10)
    p.add_argument("--epi_batches",type=int,default=40); p.add_argument("--inc_steps",type=int,default=20)
    p.add_argument("--inc_lr",type=float,default=.01); p.add_argument("--enhance_lr",type=float,default=.001)
    p.add_argument("--adapter_width",type=int,default=256); p.add_argument("--train_batch",type=int,default=256)
    p.add_argument("--encode_batch",type=int,default=32); p.add_argument("--workers",type=int,default=-1)
    p.add_argument("--checkpoints",default="5,10,20,30")
    p.add_argument("--train_steps",type=int,default=600); p.add_argument("--episode_way",type=int,default=5)
    p.add_argument("--val_episodes",type=int,default=3); p.add_argument("--width",type=int,default=128)
    p.add_argument("--steps",type=int,default=4); p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--desc_limit",type=int,default=12); p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--random_dim",type=int,default=1024); p.add_argument("--query_chunk",type=int,default=512)
    p.add_argument("--output",default="output/solution_z_loo_fusion"); p.add_argument("--save_predictions",action="store_true")
    p.add_argument("--front_root",default=None,help="Optional prior solution_z_fusion root; reuse matched epoch-10 adapters")
    p.add_argument("--save_scores",action="store_true")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.dataset=="all" and args.data_cfg: p.error("--data_cfg requires a single dataset")
    if min(args.horizon,args.abl_epochs,args.train_batch,args.encode_batch,args.repeats,args.epi_batches,args.adapter_width,args.inc_steps)<1 or args.adapter_width%4 or args.enhance_lr<=0: p.error("Invalid Z settings")
    if args.horizon!=30 or args.abl_epochs!=10: p.error("Fusion experiment requires original 30-epoch horizon and 10-epoch checkpoint")
    args.checkpoints=[10]
    if min(args.checkpoints)<1 or max(args.checkpoints)>args.horizon: p.error("Checkpoints and ablation epochs must be within horizon")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        print("Z dataset",dataset,flush=True)
        run_dataset(copy.copy(args),dataset)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__=="__main__":
    main()

