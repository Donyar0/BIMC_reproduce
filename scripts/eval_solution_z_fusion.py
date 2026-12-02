"""Focused score fusion of Z1_preserve and Z8, retaining exact endpoints.
No new trainable modules; rebuild only the two original epoch-10 fronts.
Fixed ratios for exploratory reporting, 0.5 primary, no test selection.
"""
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

def group_fusion(s,a1,a8,B,w):
    # Z1 preserve: (.75,0,0); Z8 group: (.75,.25,.25).
    # Linear interpolation of both decision rules, not of hard labels.
    bs=.25*s+.75*((1-w)*a1+w*a8)
    if B>=s.shape[1]: return bs.argmax(1)
    ns=(1-.25*w)*s+.25*w*a8
    b=bs[:,:B].argmax(1); n=ns[:,B:].argmax(1)+B
    return torch.where(ns.gather(1,b[:,None]).flatten()>=ns.gather(1,n[:,None]).flatten(),b,n)

def limited_change(s,safe,proposal,threshold):
    # If protected decision is novel and the original score favors it
    # strongly over proposal, refuse correction. Other queries unchanged
    # by this gate unless the two candidate predictions disagree.
    diff=s.gather(1,safe[:,None]).flatten()-s.gather(1,proposal[:,None]).flatten()
    return torch.where(diff>threshold,safe,proposal)

@torch.enable_grad()
def fit_two(pack,x,y,t,args,device,out):
    C,D=t.shape; ty=unit(t); n=len(y)
    mu=unit(torch.stack([x[y==i].mean(0) for i in range(C)]).to(device))
    pools=[torch.where(y==i)[0] for i in range(C)]
    # name, architecture, epoch checkpoints, schedule horizon, episode mode
    cp=[10]
    specs=[("Z1_expert","expert",cp,30,"none"),("Z2_joint","joint",cp,30,"none")]
    nets={}; logs=[]
    for name,kind,checks,horizon,epi in specs:
        torch.manual_seed(args.seed+701)
        net=make_front(D,kind,args.adapter_width).to(device)
        head=nn.Parameter(fusion(ty,mu,.5).detach().clone())
        opt=torch.optim.AdamW([*net.parameters(),head],lr=args.enhance_lr,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=horizon)
        for ep in range(max(checks)):
            net.train(); sums=np.zeros(4); count=0; ec=0; cross=0
            order=torch.randperm(n,generator=torch.Generator().manual_seed(args.seed+ep*101))
            g=torch.Generator().manual_seed(args.seed+4007+ep*103)
            # Attach exactly epi_batches (capped at batch count) episodic
            # terms to ordinary supervised updates, not extra optimizer steps.
            nb=math.ceil(n/args.train_batch)
            epsteps=set(np.linspace(0,nb-1,min(nb,args.epi_batches),dtype=int).tolist()) if epi!="none" else set()
            for bi,ix in enumerate(order.split(args.train_batch)):
                p=batch_pack(pack,x,ix,device); lab=y[ix].to(device); z0=p[:,0]
                opt.zero_grad(set_to_none=True); z=net(p); s=z@ty.T; so=z0@ty.T
                ce=.5*F.cross_entropy(30*s,lab)+.5*F.cross_entropy(30*z@unit(head).T,lab)
                kd=(1-(z*z0).sum(1)).mean()
                kl=F.kl_div(F.log_softmax(20*s,dim=1),F.softmax(20*so,dim=1),reduction="batchmean")
                loss=ce+4*kd+.2*kl; e=z0.new_zeros(())
                if bi in epsteps:
                    e,ee,cc=episode_loss(net,pack,x,pools,ty,args,device,g,epi=="competition")
                    loss=loss+e; ec+=float(ee); cross+=float(cc)
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite "+name)
                loss.backward(); torch.nn.utils.clip_grad_norm_([*net.parameters(),head],1.); opt.step()
                sums+=np.array([float(v.detach()) for v in (loss,ce,kd,e)])*len(ix); count+=len(ix)
            sch.step()
            logs.append({"method":name,"epoch":ep+1,"horizon":horizon,"loss":sums[0]/count,
                         "ce":sums[1]/count,"distill":sums[2]/count,
                         "episode_loss":sums[3]/count,"episode_ce":ec/max(1,len(epsteps)),
                         "cross_margin":cross/max(1,len(epsteps))})
            print("Z train",name,ep+1,"/",max(checks),"loss",round(sums[0]/count,5),flush=True)
            write_csv(out/"Z_train.csv",logs)
            if ep+1 in checks:
                label=name+"_e%d"%(ep+1) if name.startswith(("Z1_","Z2_")) else name
                frozen=copy.deepcopy(net).eval()
                for v in frozen.parameters(): v.requires_grad_(False)
                nets[label]=frozen
                torch.save(frozen.state_dict(),out/(label+".pt"))
        del net,head,opt
    return nets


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
    fronts=fit_two(pack,x_cpu,y_cpu,t,args,dev,out)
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
    meta={"dataset":cfg.DATASET.NAME,"seed":seed,"modes":list(fronts),
          "protocol":"fixed exploratory ratios, primary 0.5; no test-label fitting or selection; independent validation needed",
          "training":"only Z1/Z2 epoch 10, original 30-epoch cosine horizon",
          "alpha":"weight of Z8; exact group-rule endpoints",
          "reference":"C1+D4, BiMC core, BiMC dagger; dagger fusion reported separately",
          "guard":"preserve the reference novel ranking and cross-group margins",
          "save_scores":args.save_scores}
    (out/"fusion_protocol.json").write_text(json.dumps(meta,indent=2))
    # Base pack is not used in incremental learning after summaries.
    del x,y,pack,x_cpu,y_cpu,ds
    banks={}; history={}; covbank={}; rows=[]; relbanks={}; dictbanks={}; optrows=[]; transitions=[]
    ts=[]; dslist=[]; dys=[]; qlabels=[]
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
            for alpha in ALPHAS:
                tag="%g"%alpha
                # Ordinary score fusion: original reference retained at 0.5.
                blend=(1-alpha)*a1+alpha*a8
                add("linear_"+tag,.5*ns+.5*blend)
                # Fuse the actual components of the two group decision rules.
                p=group_fusion(ns,a1,a8,base,alpha)
                add("group_fusion_"+tag,F.one_hot(p,len(alltext)).float())
                # Reference-only cross-group and novel decisions, with
                # both learned models contributing to base selection.
                for refname,ref in (("C1",ns),("BiMC",standardized(core)),("dagger",standardized(dagger))):
                    p=vp.grouped(ref,blend,base,.75,0.,0.)
                    # The preservation property is label-free: for every
                    # query whose reference winner is novel, never change it.
                    refp=ref.argmax(1)
                    assert torch.equal(p[refp>=base],refp[refp>=base])
                    add("preserve_"+refname+"_"+tag,F.one_hot(p,len(alltext)).float())
                # Hybrid uses exact Z8 low-rank head and the original
                # classification reference; no external BiMC ensemble.
                if alpha in (.25,.5,.75):
                    p=vp.grouped(standardized(core),blend,base,.75,.25*alpha,.25*alpha)
                    add("core_group_"+tag,F.one_hot(p,len(alltext)).float())
            # Confidence-gated correction, fixed margin threshold in
            # row-standardized C1+D4 units. Only disagreement matters.
            pp=group_fusion(ns,a1,a8,base,.5)
            safe=vp.grouped(ns,.5*a1+.5*a8,base,.75,0.,0.)
            for threshold in (.25,.5,1.):
                p=limited_change(ns,safe,pp,threshold)
                add("limited_"+str(threshold),F.one_hot(p,len(alltext)).float())
            if args.save_scores:
                np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                     y=target.cpu().numpy().astype(np.int16),base=np.array(base),
                     original=so.cpu().numpy().astype(np.float32),
                     z1=sc["Z1_expert_e10"].cpu().numpy().astype(np.float32),
                     z8=score(q["Z2_joint_e10"],dictbanks["Z2_joint_e10",rep],mbs["Z2_joint_e10"],args).cpu().numpy().astype(np.float32),
                     bimc=core.cpu().numpy().astype(np.float32),dagger=dagger.cpu().numpy().astype(np.float32))
            refs=["identity_C1_D4","baseline_bimc_dagger","Z1_expert_e10_preserve","Z8_Z2_joint_e10_dict_group"]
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
        print("Fusion session",session,"/",expected-1,flush=True)
        write_csv(out/"accuracy.csv",rows)
        write_csv(out/"fusion_transitions.csv",transitions)
        if optrows: write_csv(out/"Z_incremental_optimization.csv",optrows)
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)




def self_test():
    torch.manual_seed(8)
    for B in (4,8):
        s=torch.randn(128,8); a1=torch.randn_like(s); a8=torch.randn_like(s)
        for w in ALPHAS:
            p=group_fusion(s,a1,a8,B,w)
            assert p.shape==(128,) and p.min()>=0 and p.max()<8
            safe=vp.grouped(s,(1-w)*a1+w*a8,B,.75,0.,0.)
            ref=s.argmax(1)
            assert torch.equal(safe[ref>=B],ref[ref>=B])
        assert torch.equal(group_fusion(s,a1,a8,B,0.),vp.grouped(s,a1,B,.75,0.,0.))
        assert torch.equal(group_fusion(s,a1,a8,B,1.),vp.grouped(s,a8,B,.75,.25,.25))
        p=group_fusion(s,a1,a8,B,.5)
        assert torch.equal(limited_change(s,p,p,.5),p)
    print("Z fusion endpoint and novel-preservation checks passed")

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
    p.add_argument("--output",default="output/solution_z_fusion"); p.add_argument("--save_predictions",action="store_true")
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

