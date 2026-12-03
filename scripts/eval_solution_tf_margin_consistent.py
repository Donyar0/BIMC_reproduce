"""Training-free calibration on a common BiMC classifier geometry.
Frozen CLIP, single cosine classifier per proposed arm. No gradient updates,
adapters, replay, test fitting or covariance classifier in proposed arms.
BiMC core and dagger are independent controls. Fixed exploratory protocol.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
DATASETS=("miniimagenet","cifar100","cub200")
ARMS=("T0_anchor","T_fixed","T1_uncertainty","T2_guard_fixed","T3_uncertainty_guard")

def unit(x):
    return F.normalize(x.float(),dim=-1,eps=1e-12)

def summarize(x,y,ids):
    mu=[]; var=[]; count=[]
    for c in ids:
        a=x[y==int(c)]
        if not len(a): raise ValueError("Missing class %s"%c)
        m=a.mean(0)
        mu.append(m); var.append((a-m).square().sum()/max(len(a)-1,1)); count.append(len(a))
    return torch.stack(mu),torch.stack(var),x.new_tensor(count)

def prior_statistics(mu,t):
    v=unit(mu); t=unit(t)
    diff=v-t
    g=diff.mean(0)
    loo=(diff.sum(0,keepdim=True)-diff)/(len(v)-1)
    error=(unit(t+loo)-v).square().sum(1).mean().clamp_min(1e-8)
    return g,error

def uncertainty_alpha(mu,var,n,base_var,error):
    dof=(n-1).clamp_min(0)
    # Shrink noisy few-shot scatter toward the class-balanced base variance.
    shrunk=(dof*var+5*base_var)/(dof+5)
    u=shrunk/(n*mu.square().sum(1).clamp_min(1e-6))
    return u/(u+error),u

def candidate(v,t,a):
    return unit((1-a[...,None])*v+a[...,None]*t)

def guard(v,t,alpha,old,old_mu,rho=.5,grid=32):
    """Largest tested feasible step on the normalized interpolation path.
    For each old class mean q_j with positive original margin against
    a new class, retain at least rho times that margin. Old weights fixed.
    No guarantee for unobserved historical queries or nonpositive margins.
    """
    q=unit(old_mu); own=(q*old).sum(1)
    m0=own[:,None]-q@v.T
    a=alpha[:,None]*torch.linspace(0,1,grid+1,device=v.device)
    p=candidate(v[:,None,:],t[:,None,:],a)
    norm_ok=p.norm(dim=-1)>.999
    m=own[:,None,None]-torch.einsum("hd,cgd->hcg",q,p)
    valid=(((m>=rho*m0[:,:,None])|(m0[:,:,None]<=0)).all(0))&norm_ok
    # Zero is feasible by construction; use the original unit prototype.
    valid[:,0]=True
    idx=torch.where(valid,torch.arange(grid+1,device=v.device),-1).max(1).values
    ci=torch.arange(len(v),device=v.device)
    chosen=torch.where((idx==0)[:,None],v,p[ci,idx]); step=a[ci,idx]
    after=own[:,None]-q@chosen.T
    if bool(((m0>0)&(after<rho*m0-3e-6)).any()):
        raise RuntimeError("Representative margin guard violated")
    return chosen,step

def diagnostics(old,mu,v,p,rho):
    q=unit(mu); own=(q*old).sum(1,keepdim=True)
    before=own-q@v.T; after=own-q@p.T; pos=before>0
    return dict(positive_pairs=int(pos.sum()),nonpositive_pairs=int((~pos).sum()),margin_flip=int((pos&(after<0)).sum()),
                guard_violations=int((pos&(after<rho*before-3e-6)).sum()),
                mean_margin_change=float((after-before).mean()),
                worst_margin_change=float((after-before).min()))

@torch.no_grad()
def run_dataset(args,dataset):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    from scripts.eval_margin_calibration import (
        encode_dataset,support_indices,support_stats,combine_stats,total_cov,
        shrink_cov,calibrated_visual,covariance_scores,description_scores,
        masked_ensemble,write_csv,repeat_summary,group_summary)
    from scripts.eval_solution_a11_a17_b1_b5 import eval_row
    from scripts.eval_mechanism_m44_m46 import fusion
    cfg=setup_cfg(args.data_cfg or "configs/datasets/"+dataset+".yaml",args.train_cfg)
    set_seed(args.seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1; dm.num_inc_shot=-1
    workers=dm.num_workers if args.workers<0 else args.workers
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)
    dev=next(model.parameters()).device
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    beta=float(cfg.DATASET.BETA)
    if not 0<=beta<=1: raise ValueError("Expected beta in [0,1]")
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(args.seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time()
    def encode(ds,ix,start):
        x,y=encode_dataset(model,ds,ix,args.encode_batch,workers,start)
        return unit(x).to(dev),y.to(dev).long()
    banks={}; hist_mu={}; stats={}; covbank={}; checks=[]
    ts=[]; desc=[]; desc_y=[]; qx=[]; qy=[]
    rows=[]; class_rows=[]; pair_rows=[]; transitions=[]
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        if not np.array_equal(ids,np.arange(start,start+len(ids))):
            raise ValueError("Expected contiguous class ids")
        names=np.asarray(dm.class_names)[ids]
        t,_=model.inference_text_feature(names,dm.template,start)
        d,dy,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        lam=float(cfg.TRAINER.BiMC.LAMBDA_T) if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        t=((1-lam)*t.float()+lam*dp.float()).to(dev)
        ts.append(t); desc.append(d.float()); desc_y.append(dy)
        alltext=torch.cat(ts)
        train=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        if not session:
            x,y=encode(train,None,start)
            mu,var,n=summarize(x,y,ids)
            base_var=var.mean(); gap,error=prior_statistics(mu,t)
            head=fusion(t,unit(mu),beta); base_visual=unit(mu)
            st0=support_stats(x,ids,y)
            (out/"protocol.json").write_text(json.dumps(dict(dataset=cfg.DATASET.NAME,seed=args.seed,
                repeats=args.repeats,primary="T3_uncertainty_guard",base_head="BiMC core, shared",
                fixed_alpha=.5,rho=args.rho,grid=args.grid,base_variance=float(base_var),
                prior_error=float(error),guard="positive historical mean margins relative to BiMC current head, normalized grid",
                target="same BiMC fusion with aligned text prior in visual slot; fixed alpha is interpolation strength",
                adaptive="scalar shrinkage proxy, not calibrated posterior",
                protocol="fixed exploratory arms; no test fitting or gradient updates"),indent=2))
            del x,y
        else:
            sel={r:support_indices(train,ids,5,args.seed,r) for r in range(args.repeats)}
            union=sorted(set(i for v in sel.values() for i in v))
            lookup={i:j for j,i in enumerate(union)}
            x,y=encode(train,union,start)
        # Commit prototypes before reading current test features.
        for r in range(args.repeats):
            if not session:
                for name in ARMS: banks[name,r]=head.clone()
                hist_mu[r]=mu.clone(); stats[r]=[st0]
            else:
                ix=torch.tensor([lookup[i] for i in sel[r]],device=dev)
                xx=x[ix]; yy=y[ix]
                m,var,n=summarize(xx,yy,ids)
                if not bool((n==5).all()): raise RuntimeError("Expected 5-shot")
                stats[r].append(support_stats(xx,ids,yy))
                v=unit(m); prior=unit(unit(t)+gap)
                # Same modality mixture for every class and every arm.
                vcal=model.soft_calibration(base_visual,v).float() if cfg.TRAINER.BiMC.VISION_CALIBRATION else v
                anchor=fusion(t,vcal,beta)
                destination=fusion(t,prior,beta)
                adapt,u=uncertainty_alpha(m,var,n,base_var,error)
                for name in ARMS:
                    old=banks[name,r]
                    if name=="T0_anchor": nominal=torch.zeros_like(adapt)
                    elif name in ("T_fixed","T2_guard_fixed"): nominal=torch.full_like(adapt,.5)
                    else: nominal=adapt
                    if name in ("T2_guard_fixed","T3_uncertainty_guard"):
                        p,a=guard(anchor,destination,nominal,old,hist_mu[r],args.rho,args.grid)
                    else:
                        a=nominal; p=anchor if name=="T0_anchor" else candidate(anchor,destination,a)
                    for i,c in enumerate(ids):
                        class_rows.append(dict(experiment=name,session=session,repeat=r,class_id=int(c),
                            alpha_requested=float(nominal[i]),alpha_used=float(a[i]),
                            support_uncertainty=float(u[i]),prior_error=float(error),
                            move_norm=float((p[i]-anchor[i]).norm())))
                    pair_rows.append(dict(experiment=name,session=session,repeat=r,
                        **diagnostics(old,hist_mu[r],anchor,p,args.rho)))
                    banks[name,r]=torch.cat((old,p))
                    assert torch.equal(banks[name,r][:start],old)
                hist_mu[r]=torch.cat((hist_mu[r],m))
            st=stats[r][-1]
            gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
            cov=shrink_cov(total_cov(st),gamma)*len(ids)
            covbank[r]=cov if not session else covbank[r]+cov
        if session: del x,y,xx,yy
        test=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test.labels)>=start).tolist()
        z,y=encode(test,testix,start); qx.append(z); qy.append(y)
        q=torch.cat(qx); target=torch.cat(qy)
        for r in range(args.repeats):
            # Extra covariance and descriptions are ONLY the BiMC dagger control.
            st=combine_stats(stats[r]); raw=unit(st["sum"]/st["count"][:,None])
            vis=calibrated_visual(raw,base,cfg,model)
            core_head=fusion(alltext,vis,beta)
            core=q@core_head.T
            zero_head=banks["T0_anchor",r]
            head_err=float((zero_head-core_head).abs().max())
            if head_err>1e-5: raise RuntimeError("Zero calibration prototype mismatch: %g"%head_err)
            mgc=covariance_scores(q,vis,covbank[r]/len(alltext))
            ds=description_scores(q,torch.cat(desc),torch.cat(desc_y),len(alltext))
            dagger=masked_ensemble(core,mgc,ds,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            scores={"baseline_bimc":core,"baseline_bimc_dagger":dagger}
            scores.update({name:q@banks[name,r].T for name in ARMS})
            pred={name:s.argmax(1) for name,s in scores.items()}
            mismatch=int((pred["T0_anchor"]!=pred["baseline_bimc"]).sum())
            checks.append(dict(session=session,repeat=r,head_max_abs_error=head_err,prediction_mismatches=mismatch))
            if mismatch: raise RuntimeError("Zero calibration prediction mismatch: %d"%mismatch)
            for name,s in scores.items():
                rows.append(eval_row(name,s,target,base,start,session,r,"cosine"))
                for ref in ("T_fixed","T1_uncertainty","baseline_bimc"):
                    for group,mask in (("base",target<base),("novel",target>=base),
                                       ("history",target<start),("current",target>=start)):
                        if not bool(mask.any()): continue
                        f=int((mask&(pred[ref]!=target)&(pred[name]==target)).sum())
                        b=int((mask&(pred[ref]==target)&(pred[name]!=target)).sum())
                        transitions.append(dict(experiment=name,reference=ref,session=session,
                            repeat=r,group=group,fixed=f,broken=b,net=f-b))
            if args.save_predictions:
                np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,r)),
                    y=target.cpu().numpy().astype(np.int16),names=np.array(list(pred)),
                    pred=torch.stack(list(pred.values()),1).cpu().numpy().astype(np.int16))
        write_csv(out/"accuracy.csv",rows)
        sm,ag=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",sm); write_csv(out/"summary_across_repeats.csv",ag)
        write_csv(out/"group_summary.csv",group_summary(rows))
        write_csv(out/"transitions.csv",transitions)
        write_csv(out/"calibration_strength.csv",class_rows)
        write_csv(out/"historical_margins.csv",pair_rows)
        write_csv(out/"endpoint_checks.csv",checks)
        print("Session",session,"/",expected-1,flush=True)
        for name in scores:
            vals=[v["all_acc"] for v in rows if v["session"]==session and v["experiment"]==name]
            print(name,round(float(np.mean(vals)),4),flush=True)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    v=unit(torch.tensor([[1.,0.],[0.,1.]]))
    old=unit(torch.tensor([[0.,1.]])); t=v.flip(0)
    p,a=guard(v,t,torch.tensor([1.,.7]),old,old,.5,32)
    assert 0<float(a[0])<1 and float(p[0,1])<=.500003
    assert torch.allclose(p.norm(dim=1),torch.ones(2),atol=1e-6)
    q,s=guard(v,t,torch.zeros(2),old,old,.5,32)
    assert torch.equal(q,v) and not bool(s.any())
    w,_=uncertainty_alpha(v,torch.ones(2),torch.tensor([5.,100.]),torch.tensor(1.),torch.tensor(.2))
    assert 0<float(w[1])<float(w[0])<1
    g,e=prior_statistics(v,v)
    assert torch.allclose(g,torch.zeros(2)) and e>0
    print("Training-free calibration self-test passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg",default="configs/trainers/bimc.yaml")
    p.add_argument("--seed",type=int,default=1); p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--encode_batch",type=int,default=32); p.add_argument("--workers",type=int,default=-1)
    p.add_argument("--rho",type=float,default=.5); p.add_argument("--grid",type=int,default=32)
    p.add_argument("--output",default="output/solution_tf_margin_consistent")
    p.add_argument("--save_predictions",action="store_true"); p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.dataset=="all" and args.data_cfg: p.error("--data_cfg requires one dataset")
    if not 0<=args.rho<=1 or min(args.grid,args.repeats,args.encode_batch)<1: p.error("Invalid settings")
    for ds in DATASETS if args.dataset=="all" else (args.dataset,):
        run_dataset(args,ds)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__=="__main__": main()
