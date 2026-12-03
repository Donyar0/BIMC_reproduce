"""Matched structural deletion of Z8; no new architecture or fusion trick."""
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

@torch.enable_grad()
def fit_slim(pack,x,y,t,args,device,out):
    C,D=t.shape; ty=unit(t); n=len(y)
    mu=unit(torch.stack([x[y==i].mean(0) for i in range(C)]).to(device))
    pools=[torch.where(y==i)[0] for i in range(C)]
    # name, architecture, epoch checkpoints, schedule horizon, episode mode
    cp=[10]
    specs=[("Z1_expert","expert",cp,30,"none"),("Z2_joint","joint",cp,30,"none"),("Slim_no_patch","no_patch",cp,30,"none"),("Slim_no_layer","no_layer",cp,30,"none"),("Slim_dense_only","dense_only",cp,30,"none")]
    nets={}; logs=[]
    for name,kind,checks,horizon,epi in specs:
        torch.manual_seed(args.seed+701)
        net=(yp.Front(D,"control_dense",args.adapter_width) if kind=="dense_only" else make_front(D,kind,args.adapter_width)).to(device)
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


@torch.enable_grad()
def lowrank_variant(ch,old,ss,mb,B,args,geom_on):
    C,K,D=ss.shape; n=len(old["raw"]); p0=ch["p_C1"].detach()
    oldp=old["p_C1"].detach(); q=unit(ss.reshape(-1,D)@mb["W"]).detach()
    geom=hp.append_bank({k:old[k] for k in ("U","center")},{k:ch[k] for k in ("U","center")})
    rec=.5*hp.reconstruction(q,geom,args).detach() if geom_on else q.new_zeros((len(q),n+C))
    proxy=hp.replay_points(old,n).flatten(0,1).detach()
    pr=.5*hp.reconstruction(proxy,geom,args).detach() if geom_on else proxy.new_zeros((len(proxy),n+C))
    oldmax=(proxy@oldp.T+pr[:,:n]).amax(1)
    y=torch.arange(n,n+C,device=q.device).repeat_interleave(K)
    a=torch.zeros(C,B.shape[1],device=q.device,requires_grad=True)
    opt=torch.optim.AdamW([a],lr=args.inc_lr,weight_decay=0.)
    def parts():
        d=a@B.T; d=d*(.15/d.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        p=unit(p0+d)
        s=q@torch.cat((oldp,p)).T+rec
        ce=F.cross_entropy(30*s,y)
        own=s.gather(1,y[:,None]).flatten()
        cross=F.relu(.05+s[:,:n].amax(1)-own).mean()
        protect=F.relu((proxy@p.T+pr[:,n:]).amax(1)-oldmax+.02).mean()
        loss=ce+cross+2*protect+2*(p-p0).square().sum(1).mean()
        return p,ce,loss
    first=None
    for _ in range(args.inc_steps):
        opt.zero_grad(set_to_none=True); p,ce,loss=parts()
        if first is None: first=float(ce.detach())
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite Z8")
        loss.backward(); torch.nn.utils.clip_grad_norm_([a],1.); opt.step()
    with torch.no_grad():
        p,ce,_=parts()
        return p.detach(),{"ce_before":first,"ce_after":float(ce),"head_shift":float((p-p0).norm(dim=1).mean()),"trainable":a.numel()}


def slim_score(z,b,mb,args,geom):
    if geom: return score(z,b,mb,args)
    return unit(z@mb["W"])@b["p_C1"].T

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
    dev=next(model.parameters()).device
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False); (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time(); tau=float(cfg.TRAINER.BiMC.TAU); beta=float(cfg.DATASET.BETA)
    ds=dm.get_dataset(0,source="train",mode="test",accumulated_past=False)
    pack,x_cpu,y_cpu=encode(model,ds,range(len(ds)),args)
    x=x_cpu.to(dev); y=y_cpu.to(dev)
    t,d,dy=text_pack(model,dm,np.arange(base),cfg,args); t0=t
    desc,mask=desc_pack(d,dy,range(base),args.desc_limit)
    fit,sel,audit,train,query=split_indices(ds.labels,seed)
    with torch.enable_grad():
        nets,tr,clog=train_c1(x,t,desc,mask,fit,train,args,seed,tau)
    op=pools_from(x,train); oq=pools_from(x,query)
    bx=torch.cat([op[i] for i in fit]); by=torch.cat([torch.full((len(op[i]),),i,device=dev,dtype=torch.long) for i in fit])
    mb,_,_=build_metrics(bx,by,fit,t,args,seed)
    anchors,ar=hp.choose_anchors(op,oq,fit,sel,t,mb,beta,args,seed)
    del op,oq,bx,by,mb
    write_csv(out/"anchor_selection.csv",ar); write_csv(out/"c1_train_loss.csv",clog)
    fronts=fit_slim(pack,x_cpu,y_cpu,t,args,dev,out)
    modes=("identity",)+tuple(fronts)
    joint="Z2_joint_e10"
    if joint not in fronts: raise RuntimeError("Missing joint control")
    mbs={}; means={}; packs={}; dictionaries={}
    for mode in modes:
        z=x if mode=="identity" else transform(fronts[mode],pack,x_cpu,args,dev)
        mb,_,means[mode]=build_metrics(z,y,range(base),t,args,seed)
        mbs[mode]=mb["whitened"]
        pool={i:z[y==i] for i in range(base)}
        for r in range(args.repeats):
            packs[mode,r]=base_support(pool,range(base),seed+555+r*1009)
        del pool
        if mode!="identity":
            dictionaries[mode]=fit_dictionary(z,y,t,mbs[mode],anchors["whitened"],seed)
        del z
    bv=means["identity"]; bst=support_stats(x,range(base),y)
    # Use identical front, sampled supports and frozen metric in matched removals.
    # Each arm has its own historical classifier bank, no old image replay.
    arms=[("full",joint,"C1",True,True),("no_lowrank",joint,"C1",False,True),
          ("no_geom",joint,"C1",True,False),("no_C1",joint,"raw",True,True),
          ("no_C1_no_lowrank",joint,"raw",False,True),("no_C1_no_geom_no_lowrank",joint,"raw",False,False)]
    for m in fronts:
        if m==joint: continue
        arms.append((m,m,"C1",True,True))
        arms.append((m+"_no_lowrank",m,"C1",False,True))
    meta={"dataset":cfg.DATASET.NAME,"seed":seed,"arms":arms,"primary":"full_group",
          "protocol":"fixed exploratory deletion; no test fitting or selection",
          "geometry":"no_geom removes positive reconstruction term from BOTH score and lowrank objective; proxy replay still uses subspace",
          "C1":"raw removes learned C1 transfer only; text fusion remains; C1 training shared for experimental controls",
          "front_parameters":{n:sum(p.numel() for p in net.parameters()) for n,net in fronts.items()}}
    (out/"slim_protocol.json").write_text(json.dumps(meta,indent=2))
    del x,y,pack,x_cpu,y_cpu,ds
    banks={}; rows=[]; optrows=[]; transitions=[]; ts=[]; dslist=[]; dys=[]; qlabels=[]
    qfeatures={n:[] for n in modes}
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        t,d,dy=text_pack(model,dm,ids,cfg,args)
        ts.append(t); dslist.append(d); dys.append(dy); alltext=torch.cat(ts)
        de,ma=desc_pack(d,dy,ids,args.desc_limit)
        train_ds=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        if session:
            selix={r:support_indices(train_ds,ids,5,seed,r) for r in range(args.repeats)}
            union=sorted(set(i for a in selix.values() for i in a)); lookup={i:j for j,i in enumerate(union)}
            sp,sx,sy=encode(model,train_ds,union,args); sr={"identity":sx.to(dev)}
            for mode in fronts: sr[mode]=transform(fronts[mode],sp,sx,args,dev)
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        qp,qx,qy=encode(model,test_ds,testix,args)
        qlabels.append(qy); qfeatures["identity"].append(qx.to(dev))
        for mode in fronts: qfeatures[mode].append(transform(fronts[mode],qp,qx,args,dev))
        q={n:torch.cat(a) for n,a in qfeatures.items()}; target=torch.cat(qlabels).to(dev)
        for rep in range(args.repeats):
            if not session:
                supports={n:packs.pop((n,rep)) for n in modes}
                raw={n:means[n] for n in modes}
            else:
                ix=torch.tensor([lookup[i] for i in selix[rep]],dtype=torch.long); lab=sy[ix]
                supports={n:torch.stack([z[ix[lab==int(i)].to(dev)] for i in ids]) for n,z in sr.items()}
                if supports["identity"].shape[1]!=5: raise RuntimeError("Expected five supports")
                raw={n:unit(z.mean(1)) for n,z in supports.items()}
            delta=get_c1(supports["identity"],raw["identity"],t,de,ma,bv,t0,tr,tau,nets,not session)-raw["identity"]
            zero=torch.zeros_like(delta); anchor=anchors["whitened"]
            pred={}
            def add(name,s):
                rows.append(eval_row(name,s,target,base,start,session,rep,"whitened"))
                pred[name]=s.argmax(1)
            def update(name,mode,correction,lowrank,geom):
                ch=make_chunk(supports[mode],raw[mode],correction,t,mbs[mode],anchor)
                key=(name,rep); old=banks.get(key)
                if start and lowrank:
                    p,diag=lowrank_variant(ch,old,supports[mode],mbs[mode],dictionaries[mode],args,geom)
                    ch["p_C1"]=p; optrows.append(dict(method=name,session=session,repeat=rep,**diag))
                banks[key]=hp.append_bank(old,ch)
                if old is not None: assert torch.equal(banks[key]["p_C1"][:start],old["p_C1"])
                return slim_score(q[mode],banks[key],mbs[mode],args,geom)
            original=update("original","identity",delta,False,True)
            rawref=update("rawref","identity",zero,False,True)
            plainref=update("plainref","identity",zero,False,False)
            refs={"C1":original,"raw":rawref,"plain":plainref}
            for name,s in refs.items(): add("reference_"+name,s)
            for name,mode,cal,lr,geom in arms:
                s=update(name,mode,delta if cal=="C1" else zero,lr,geom)
                ref=refs["C1" if cal=="C1" else ("raw" if geom else "plain")]
                # Matched no-geometry also removes geometry from reference.
                if name=="no_geom":
                    ref=unit(q["identity"]@mbs["identity"]["W"])@banks["original",rep]["p_C1"].T
                add(name+"_direct",s)
                p=vp.grouped(standardized(ref),standardized(s),base,.75,.25,.25)
                add(name+"_group",F.one_hot(p,len(alltext)).float())
                if args.save_scores and name=="full":
                    np.savez_compressed(out/("scores_s%02d_r%d.npz"%(session,rep)),
                        y=target.cpu().numpy().astype(np.int16),original=original.cpu().numpy(),z8=s.cpu().numpy())
            for name,p in pred.items():
                for group,m in (("base",target<base),("novel",target>=base)):
                    if not m.any(): continue
                    ref=pred["full_group"]; fix=m&(ref!=target)&(p==target); broken=m&(ref==target)&(p!=target)
                    transitions.append(dict(reference="full_group",method=name,session=session,repeat=rep,group=group,
                                            fixed=int(fix.sum()),broken=int(broken.sum()),net=int(fix.sum())-int(broken.sum())))
            if args.save_predictions:
                np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,rep)),y=target.cpu().numpy().astype(np.int16),
                                    names=np.array(list(pred)),pred=torch.stack(list(pred.values()),1).cpu().numpy().astype(np.int16))
        if session: del sp,sx,sy,sr
        print("Slim structure session",session,"/",expected-1,flush=True)
        write_csv(out/"accuracy.csv",rows); write_csv(out/"transitions.csv",transitions)
        if optrows: write_csv(out/"incremental_optimization.csv",optrows)
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(5)
    x=torch.randn(6,16); p=unit(torch.randn(4,16))
    bank={"p_C1":p,"U":torch.randn(4,3,16),"center":torch.zeros(4,3)}
    from types import SimpleNamespace
    a=SimpleNamespace(query_chunk=32); mb={"W":torch.eye(16)}
    assert torch.allclose(slim_score(x,bank,mb,a,False),unit(x)@p.T)
    assert torch.allclose(slim_score(x,bank,mb,a,True),score(x,bank,mb,a))
    print("Slim structure score self-test passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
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
    p.add_argument("--output",default="output/solution_z_slim_structure"); p.add_argument("--save_predictions",action="store_true")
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

