"""X1-X8: actual late-layer CLIP token prompts, matched three-dataset screen.
Reuses I-series C1/metric/data helpers. All CLIP weights frozen. Each
predeclared base arm uses the same number of complete base TRAIN epochs.
No formal test selection; fixed arms and mixing weights reported together.
X1 shallow visual, X2 deep visual, X3 class-specific text, X4 joint deep,
X5 relation distillation, X6 new-class token-only incremental learning,
X7 learned visual prompt-token readouts, X8 fixed dual-space competition.
Not a full SGLC reproduction. No history images or test adaptation.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_i1_i8 as ip
from scripts import eval_solution_v1_v8 as vp
from scripts import eval_solution_h1_h8 as hp
from scripts.eval_solution_o1_o8 import standardized
from scripts.eval_solution_i1_i8 import (
    unit,write_csv,support_stats,combine_stats,support_indices,total_cov,
    shrink_cov,covariance_scores,description_scores,masked_ensemble,
    group_summary,calibrated_visual,repeat_summary,fusion,weights,
    desc_pack,eval_row,base_support,tokenize_names,split_indices,
    train_c1,build_metrics,get_c1,make_chunk,text_pack,pools_from,
)
ARMS=("X1_shallow","X2_deep","X3_class_text","X4_joint","X5_distill","X7_local")
DATASETS=("miniimagenet","cifar100","cub200")

class Prompt(nn.Module):
    def __init__(self,clip,arm,base,nctx=2,depth=6):
        super().__init__()
        object.__setattr__(self,"clip",clip)
        self.arm=arm; self.base=base; self.nctx=nctx
        self.vdepth=min(depth,len(clip.visual.transformer.resblocks))
        self.tdepth=min(depth,len(clip.transformer.resblocks))
        self.vstart=len(clip.visual.transformer.resblocks)-self.vdepth
        self.tstart=len(clip.transformer.resblocks)-self.tdepth
        self.vp=None; self.shared=None; self.cls=None; self.deep=None
        self.local=arm=="X7_local"
        if arm!="X3_class_text":
            vd=1 if arm=="X1_shallow" else self.vdepth
            self.vp=nn.Parameter(torch.empty(vd,nctx,clip.visual.conv1.out_channels))
            nn.init.normal_(self.vp,std=.02)
        if arm in ("X3_class_text","X4_joint","X5_distill","X7_local"):
            D=clip.token_embedding.embedding_dim
            self.shared=nn.Parameter(torch.empty(nctx,D))
            nn.init.normal_(self.shared,std=.02)
            self.cls=nn.Parameter(torch.zeros(base,nctx,D))
            if arm!="X3_class_text" and self.tdepth>1:
                self.deep=nn.Parameter(torch.zeros(self.tdepth-1,nctx,D))
                nn.init.normal_(self.deep,std=.02)

    def visual(self,image,original=None):
        clip=self.clip
        if self.vp is None:
            if original is None:
                with torch.no_grad(): original=unit(clip.encode_image(image).float())
            return original,None
        v=clip.visual; n=self.nctx
        with torch.no_grad():
            x=v.conv1(image.to(clip.dtype)).flatten(2).permute(0,2,1)
            cls=v.class_embedding.to(x.dtype)[None,None].expand(len(x),1,-1)
            x=v.ln_pre(torch.cat((cls,x),1)+v.positional_embedding.to(x.dtype)).permute(1,0,2)
            for b in v.transformer.resblocks[:self.vstart]: x=b(x)
        for i,b in enumerate(v.transformer.resblocks[self.vstart:]):
            if i==0 or len(self.vp)>1:
                if i: x=torch.cat((x[:1],x[1+n:]),0)
                prompt=self.vp[min(i,len(self.vp)-1)].to(x.dtype)[:,None].expand(-1,x.shape[1],-1)
                x=torch.cat((x[:1],prompt,x[1:]),0)
            x=b(x)
        def project(z):
            z=v.ln_post(z)
            return unit((z@v.proj if v.proj is not None else z).float())
        z=project(x[0])
        # Two separately learned prompt token readouts in the same visual
        # pass. Not independent crops or SGLC's two separate visual paths.
        local=project(x[1:1+n].permute(1,0,2)) if self.local else None
        return z,local

    def context(self,ids):
        avg=self.cls.mean(0,keepdim=True)
        p=avg.expand(len(ids),-1,-1)
        return torch.where((ids<self.base)[:,None,None],self.cls[ids.clamp(max=self.base-1)],p)

    def text(self,tokens,original,ids,override=None):
        if self.shared is None: return original
        clip=self.clip; n=self.nctx; L=tokens.shape[1]
        eot=tokens.argmax(-1)
        if bool((eot+n>=L).any()): raise ValueError("Prompt exceeds context length")
        cc=self.context(ids) if override is None else override
        ctx=self.shared[None]+cc
        x=clip.token_embedding(tokens).to(clip.dtype)
        x=torch.cat((x[:,:1],ctx.to(x.dtype),x[:,1:L-n]),1)
        x=(x+clip.positional_embedding.to(x.dtype)).permute(1,0,2)
        for i,b in enumerate(clip.transformer.resblocks):
            if self.deep is not None and i>self.tstart:
                k=i-self.tstart-1
                p=(ctx+self.deep[k][None]).to(x.dtype)
                p=p+clip.positional_embedding[1:1+n].to(x.dtype)[None]
                x=torch.cat((x[:1],p.permute(1,0,2),x[1+n:]),0)
            x=b(x)
        x=clip.ln_final(x.permute(1,0,2)).to(clip.dtype)
        p=unit((x[torch.arange(len(x),device=x.device),eot+n]@clip.text_projection).float())
        # Fixed semantic anchor to the original BiMC description fusion.
        return unit(.5*p+.5*unit(original))

def loader(ds,indices,args,batch,shuffle=False,seed=1):
    return DataLoader(Subset(ds,list(indices)),batch_size=batch,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),num_workers=args.workers,
                      pin_memory=True,drop_last=False)

@torch.no_grad()
def encode(model,net,ds,indices,args,orig=None):
    if net is None:
        return ip.encode_original(model,ds,indices,args)
    if net.vp is None:
        if orig is None: orig=ip.encode_original(model,ds,indices,args)[0]
        return orig,None
    zs=[]; ls=[]; pos=0
    for batch in loader(ds,indices,args,args.encode_batch):
        im,_=model.parse_batch(batch)
        z,l=net.visual(im,None)
        zs.append(z)
        if l is not None: ls.append(l)
        pos+=len(z)
    return torch.cat(zs),torch.cat(ls) if ls else None

def hard_margin(s,y):
    own=s.gather(1,y[:,None]).flatten()
    rival=s.masked_fill(F.one_hot(y,s.shape[1]).bool(),-float("inf")).amax(1)
    return F.relu(.08+rival-own).mean()

@torch.enable_grad()
def train_prompt(model,net,ds,x,y,t,tokens,args,seed,out):
    dev=x.device; ids=torch.arange(len(t),device=dev)
    teacher=unit(t)
    mu=unit(torch.stack([x[y==i].mean(0) for i in ids]))
    head=nn.Parameter(fusion(t,mu,float(model.cfg.DATASET.BETA)).detach().clone())
    opt=torch.optim.AdamW([*net.parameters(),head],lr=args.prompt_lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.prompt_lr*.05)
    amp=dev.type=="cuda" and not args.fp32
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    logs=[]
    for epoch in range(args.epochs):
        net.train()
        sums=np.zeros(5); count=0
        batches=loader(ds,range(len(ds)),args,args.train_batch,True,seed+epoch*101)
        for batch in batches:
            im,lab=model.parse_batch(batch); lab=lab.long().flatten()
            idx=batch["idx"].long().to(dev); z0=x[idx]
            if not torch.equal(y[idx],lab): raise RuntimeError("Train index alignment mismatch")
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                z,l=net.visual(im,z0)
                p=net.text(tokens,t,ids)
            # Scores/loss in fp32 for stable gradients.
            z=z.float(); p=p.float()
            s=z@p.T; s0=z0@teacher.T
            ce=.5*F.cross_entropy(30*s,lab)+.5*F.cross_entropy(30*z@unit(head).T,lab)
            kd=(1-(z*z0).sum(1)).mean()+(1-(p*teacher).sum(1)).mean()
            kl=F.kl_div(F.log_softmax(20*s,dim=1),F.softmax(20*s0,dim=1),reduction="batchmean")
            pair=hard_margin(s,lab)
            loss=ce
            # X4/X5 differ only in preservation losses. X7 adds local
            # feature supervision to the X5 objective.
            if net.arm in ("X5_distill","X7_local"): loss=loss+4*kd+.5*kl+2*pair
            loc=z.new_zeros(())
            if l is not None:
                l=l.float(); ls=torch.einsum("nkd,cd->nkc",l,p)
                loc=F.cross_entropy(30*ls.flatten(0,1),lab.repeat_interleave(l.shape[1]))
                if l.shape[1]>1:
                    corr=l@l.transpose(1,2)
                    eye=torch.eye(l.shape[1],device=dev,dtype=torch.bool)
                    loc=loc+.2*F.relu(corr[:,~eye]-.8).mean()
                loc=loc+.5*(1-(l*z[:,None]).sum(-1)).mean()
                loss=loss+.5*loc
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite X loss "+net.arm)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([*net.parameters(),head],1.)
            scaler.step(opt); scaler.update()
            sums+=np.array([float(a.detach()) for a in (loss,ce,kd,kl,loc)])*len(lab); count+=len(lab)
        sched.step()
        logs.append({"arm":net.arm,"epoch":epoch+1,"samples":count,
                     **dict(zip(("loss","ce","distill","relation_KL","local"),(sums/count).tolist()))})
        print("X train",net.arm,"epoch",epoch+1,"/",args.epochs,"loss",round(sums[0]/count,5),flush=True)
        write_csv(out/("train_"+net.arm+".csv"),logs)
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    torch.save(net.state_dict(),out/(net.arm+".pt"))
    return logs

def bank_score(z,b,mb,args):
    q=unit(z@mb["W"])
    return q@b["p_C1"].T+.5*hp.reconstruction(q,b,args)

@torch.enable_grad()
def learn_new_tokens(net,tokens,t,ids,ss,raw,delta,mb,beta,old,ch,args):
    """Freeze all shared/old prompts. Optimize only current class context
    tensors, using current 5-shot and historical aggregate proxies.
    Historical classifier vectors and geometry are immutable."""
    n=len(old["raw"]); C,K,D=ss.shape; W=mb["W"]
    initial=net.context(ids).detach()
    residual=torch.zeros_like(initial,requires_grad=True)
    opt=torch.optim.AdamW([residual],lr=args.inc_lr,weight_decay=0.)
    q=unit(ss.reshape(-1,D)@W).detach()
    geom=hp.append_bank({k:old[k] for k in ("U","center")},{k:ch[k] for k in ("U","center")})
    rec=.5*hp.reconstruction(q,geom,args).detach()
    proxy=hp.replay_points(old,n).flatten(0,1).detach()
    pr=.5*hp.reconstruction(proxy,geom,args).detach()
    oldp=old["p_C1"].detach()
    oldmax=(proxy@oldp.T+pr[:,:n]).amax(1).detach()
    y=torch.arange(n,n+C,device=q.device).repeat_interleave(K)
    prior=ch["p_C1"].detach()
    teacher=unit(t)
    def pred():
        # Bound per-class token update norm. Only new tokens are learned.
        r=residual*(1./residual.flatten(1).norm(dim=1).clamp_min(1e-8)).clamp(max=1.)[:,None,None]
        txt=net.text(tokens,t,ids,initial+r)
        p=weights(fusion(txt,unit(raw+delta),beta),W)
        return p,txt
    first=None
    for _ in range(args.inc_steps):
        opt.zero_grad(set_to_none=True)
        p,txt=pred(); s=q@torch.cat((oldp,p)).T+rec
        ce=F.cross_entropy(30*s,y)
        own=s.gather(1,y[:,None]).flatten()
        cross=F.relu(.05+s[:,:n].amax(1)-own).mean()
        protect=F.relu((proxy@p.T+pr[:,n:]).amax(1)-oldmax+.02).mean()
        sem=F.relu((net.text(tokens,t,ids,initial).detach()*teacher).sum(1)-(txt*teacher).sum(1)).mean()
        loss=ce+2*sem+2*protect+cross+2*(p-prior).square().sum(1).mean()
        if first is None: first=float(ce.detach())
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite X6")
        loss.backward(); torch.nn.utils.clip_grad_norm_([residual],1.); opt.step()
    with torch.no_grad():
        p,txt=pred()
        return p.detach(),{"ce_before":first,"ce_after":float(F.cross_entropy(30*(q@torch.cat((oldp,p)).T+rec),y)),
                            "head_shift":float((p-prior).norm(dim=1).mean()),
                            "trainable":residual.numel()}

@torch.no_grad()
def evaluate_arm(model,net,dm,cfg,args,seed,nets,tr,tau,anchors,base_ds,x0,y0,t0,orig_cache,out,rows,inc_rows):
    arm="identity" if net is None else net.arm
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    dev=x0.device; beta=anchors["whitened"]
    x1,lbase=(x0,None) if net is None else encode(model,net,base_ds,range(len(base_ds)),args,x0)
    mb0,_,bv0=build_metrics(x0,y0,range(base),t0,args,seed)
    ids0=torch.arange(base,device=dev)
    tt0=t0 if net is None else net.text(tokenize_names(np.asarray(dm.class_names)[:base],dev),t0,ids0)
    mb1,_,bv1=build_metrics(x1,y0,range(base),tt0,args,seed)
    m0=mb0["whitened"]; m1=mb1["whitened"]
    pool0={i:x0[y0==i] for i in range(base)}; pool1={i:x1[y0==i] for i in range(base)}
    packs0={r:base_support(pool0,range(base),seed+555+r*1009) for r in range(args.repeats)}
    packs1={r:base_support(pool1,range(base),seed+555+r*1009) for r in range(args.repeats)}
    if lbase is not None:
        local_base=unit(torch.stack([lbase[y0==i].mean(0) for i in range(base)]))
    del pool0,pool1
    b0={}; b1={}; b6={}; localbank={}; history={}; covbank={}
    texts=[]; descriptions=[]; dyl=[]; test0=[]; test1=[]; testl=[]; testy=[]
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0]); ixcls=torch.as_tensor(ids,device=dev)
        t,ds,dy=text_pack(model,dm,ids,cfg,args); texts.append(t); descriptions.append(ds); dyl.append(dy)
        alltext=torch.cat(texts); de,mask=desc_pack(ds,dy,ids,args.desc_limit)
        toks=tokenize_names(np.asarray(dm.class_names)[ids],dev)
        at=t if net is None else net.text(toks,t,ixcls)
        train_ds=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        if session not in orig_cache:
            oz,oy=encode(model,None,test_ds,testix,args)
            recs={}
            if session:
                for rep in range(args.repeats):
                    ix=support_indices(train_ds,ids,5,seed,rep)
                    ax,ay=encode(model,None,train_ds,ix,args)
                    recs[rep]=(ix,ax,ay)
            orig_cache[session]=(oz,oy,recs)
        oz,oy,recs=orig_cache[session]
        az,al=(oz,None) if net is None else encode(model,net,test_ds,testix,args,oz)
        test0.append(oz); test1.append(az); testy.append(oy)
        if al is not None: testl.append(al)
        z0=torch.cat(test0); z1=torch.cat(test1); targets=torch.cat(testy)
        for rep in range(args.repeats):
            if not session:
                ss0=packs0.pop(rep); ss1=packs1.pop(rep); raw0=bv0; raw1=bv1
                st=support_stats(x0,ids,y0)
                if lbase is not None: lc=local_base
            else:
                ix,ox,oy0=recs[rep]
                ax,al=(ox,None) if net is None else encode(model,net,train_ds,ix,args,ox)
                ss0=torch.stack([ox[oy0==i] for i in ids]); ss1=torch.stack([ax[oy0==i] for i in ids])
                if ss0.shape[1]!=5: raise RuntimeError("Expected 5-shot")
                raw0=unit(ss0.mean(1)); raw1=unit(ss1.mean(1)); st=support_stats(ox,ids,oy0)
                if al is not None: lc=unit(torch.stack([al[oy0==i].mean(0) for i in ids]))
            delta=get_c1(ss0,raw0,t,de,mask,bv0,t0,tr,tau,nets,not session)-raw0
            ch0=make_chunk(ss0,raw0,delta,t,m0,beta)
            ch1=make_chunk(ss1,raw1,delta,at,m1,beta)
            b0[rep]=hp.append_bank(b0.get(rep),ch0)
            b1[rep]=hp.append_bank(b1.get(rep),ch1)
            so=bank_score(z0,b0[rep],m0,args)
            sa=bank_score(z1,b1[rep],m1,args)
            pred={}
            def add(name,s):
                rows.append(eval_row(name,s,targets,base,start,session,rep,"whitened"))
                pred[name]=s.argmax(1)
            if net is None:
                add("identity_C1_D4",so)
                history.setdefault(rep,[]).append(st)
                stat=combine_stats(history[rep]); raw=unit(stat["sum"]/stat["count"][:,None])
                v=calibrated_visual(raw,base,cfg,model); core=z0@fusion(alltext,v,float(cfg.DATASET.BETA)).T
                gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
                weighted=shrink_cov(total_cov(st),gamma)*len(ids)
                covbank[rep]=weighted if not session else covbank[rep]+weighted
                mgc=covariance_scores(z0,v,covbank[rep]/len(alltext))
                dscore=description_scores(z0,torch.cat(descriptions),torch.cat(dyl),len(alltext))
                add("baseline_bimc",core)
                add("baseline_bimc_dagger",masked_ensemble(core,mgc,dscore,base,float(cfg.DATASET.ENSEMBLE_ALPHA)))
            else:
                add(arm+"_C1_D4",sa)
                add(arm+"_raw_D4",unit(z1@m1["W"])@b1[rep]["p_raw"].T+.5*hp.reconstruction(unit(z1@m1["W"]),b1[rep],args))
                # Predeclared score fusion and grouped competition, no test tuning.
                mix=.5*standardized(so)+.5*standardized(sa)
                add(arm+"_mix",mix)
                gp=vp.grouped(standardized(so),standardized(sa),base,.75,.25,.25)
                add(arm+"_group",F.one_hot(gp,len(alltext)).float())
                if arm=="X5_distill":
                    new=dict(ch1)
                    if start:
                        old=b6[rep]
                        p,diag=learn_new_tokens(net,toks,t,ixcls,ss1,raw1,delta,m1,beta,old,ch1,args)
                        new["p_C1"]=p
                        inc_rows.append({"session":session,"repeat":rep,**diag})
                    b6[rep]=hp.append_bank(b6.get(rep),new)
                    if start: assert torch.equal(b6[rep]["p_C1"][:start],old["p_C1"])
                    s6=bank_score(z1,b6[rep],m1,args)
                    add("X6_new_tokens",s6)
                    add("X6_new_tokens_mix",.5*standardized(so)+.5*standardized(s6))
                    p=vp.grouped(standardized(so),standardized(s6),base,.75,.25,.25)
                    add("X8_joint_group",F.one_hot(p,len(alltext)).float())
                if net.local:
                    localbank[rep]=lc if not start else torch.cat((localbank[rep],lc))
                    ql=torch.cat(testl)
                    local=torch.einsum("nkd,ckd->nc",ql,localbank[rep])/ql.shape[1]
                    add("X7_local_only",local)
                    joint=.75*standardized(sa)+.25*standardized(local)
                    add("X7_global_local",joint)
                    p=vp.grouped(standardized(so),joint,base,.75,.25,.25)
                    add("X8_local_group",F.one_hot(p,len(alltext)).float())
            np.savez_compressed(out/("pred_%s_s%02d_r%d.npz"%(arm,session,rep)),
                                y=targets.cpu().numpy().astype(np.int16),names=np.array(list(pred)),
                                pred=torch.stack(list(pred.values()),1).cpu().numpy().astype(np.int16))
        print("X eval",arm,"session",session,"/",expected-1,flush=True)
        write_csv(out/"accuracy.csv",rows)
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
        if inc_rows: write_csv(out/"X_incremental_optimization.csv",inc_rows)
    return

def run_dataset(args,dataset):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    data_cfg=args.data_cfg or "configs/datasets/"+dataset+".yaml"
    cfg=setup_cfg(data_cfg,args.train_cfg); seed=args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1; dm.num_inc_shot=-1
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    model.clip_model.float().eval()
    for p in model.parameters(): p.requires_grad_(False)
    base=len(dm.class_index_in_task[0]); args.workers=dm.num_workers if args.workers<0 else args.workers
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time(); tau=float(cfg.TRAINER.BiMC.TAU); beta=float(cfg.DATASET.BETA)
    ds=dm.get_dataset(0,source="train",mode="test",accumulated_past=False)
    x,y=encode(model,None,ds,range(len(ds)),args); y=y.to(x.device)
    t,d,dy=text_pack(model,dm,np.arange(base),cfg,args)
    desc,mask=desc_pack(d,dy,range(base),args.desc_limit)
    toks=tokenize_names(np.asarray(dm.class_names)[:base],x.device)
    fit,sel,audit,train,query=split_indices(ds.labels,seed)
    # Existing C1 and its anchor use base-only fit/select as in I.
    # X arms themselves are fixed, trained on full allowed base data.
    nets,tr,clog=train_c1(x,t,desc,mask,fit,train,args,seed,tau)
    op=pools_from(x,train); oq=pools_from(x,query)
    bx=torch.cat([op[i] for i in fit]); by=torch.cat([torch.full((len(op[i]),),i,device=x.device,dtype=torch.long) for i in fit])
    mb,_,_=build_metrics(bx,by,fit,t,args,seed)
    anchors,ar=hp.choose_anchors(op,oq,fit,sel,t,mb,beta,args,seed)
    del op,oq,bx,by,mb
    write_csv(out/"anchor_selection.csv",ar); write_csv(out/"c1_train_loss.csv",clog)
    chosen=[a for a in args.arms.split(",") if a]
    if len(set(chosen))!=len(chosen) or any(a not in ARMS for a in chosen): raise ValueError("Invalid X arms")
    # Complete all fixed base training BEFORE any formal test is encoded.
    states={}
    for arm in chosen:
        torch.manual_seed(seed+901)
        net=Prompt(model.clip_model,arm,base,args.prompt_tokens,args.depth).to(x.device)
        train_prompt(model,net,ds,x,y,t,toks,args,seed,out)
        states[arm]={k:v.detach().cpu() for k,v in net.state_dict().items()}
        del net
    meta={"dataset":cfg.DATASET.NAME,"seed":seed,"epochs":args.epochs,"arms":chosen,
          "anchor":anchors,"protocol":"predeclared arms; no official test selection; C1 anchor base-only",
          "base_training":"all base TRAIN images, deterministic transforms, same epochs per arm",
          "novel_training":"5-shot only; X6 learns current class token residual; other prompts frozen",
          "X8":"fixed V2 group weights .75/.25/.25; original C1_D4, not Q2",
          "backbone":"original frozen CLIP ViT-B/16; no ImageNet fine tuning",
          "local":"learned prompt readout tokens, not full SGLC OT",
          "parameter_counts":{a:sum(p.numel() for p in sd.values()) for a,sd in states.items()}}
    (out/"X_protocol.json").write_text(json.dumps(meta,indent=2))
    rows=[]; inc_rows=[]; cache={}
    evaluate_arm(model,None,dm,cfg,args,seed,nets,tr,tau,anchors,ds,x,y,t,cache,out,rows,inc_rows)
    for arm in chosen:
        net=Prompt(model.clip_model,arm,base,args.prompt_tokens,args.depth).to(x.device)
        net.load_state_dict(states[arm]); net.eval()
        for p in net.parameters(): p.requires_grad_(False)
        evaluate_arm(model,net,dm,cfg,args,seed,nets,tr,tau,anchors,ds,x,y,t,cache,out,rows,inc_rows)
        del net
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    from models.clip.model import CLIP
    torch.manual_seed(3)
    clip=CLIP(32,32,3,64,16,16,64,64,1,3).float().eval()
    for p in clip.parameters(): p.requires_grad_(False)
    im=torch.randn(4,3,32,32); tok=torch.zeros(4,16,dtype=torch.long)
    tok[:,0]=62; tok[:,1]=3; tok[:,2]=63
    with torch.no_grad(): t=unit(clip.encode_text(tok).float())
    ids=torch.arange(4)
    for arm in ARMS:
        net=Prompt(clip,arm,4,2,2)
        z,l=net.visual(im); p=net.text(tok,t,ids)
        loss=F.cross_entropy(30*z@p.T,ids)
        if l is not None: loss=loss+.1*l.square().mean()
        loss.backward()
        assert z.shape==p.shape==(4,32) and torch.isfinite(loss)
        assert any(a.grad is not None and a.grad.abs().sum()>0 for a in net.parameters())
        assert all(a.grad is None for a in clip.parameters())
        if net.shared is not None:
            cc=net.context(torch.arange(4,8))
            assert cc.shape==(4,2,64)
    print("X1-X8 synthetic prompt/gradient checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg",default="configs/trainers/bimc.yaml")
    p.add_argument("--seed",type=int,default=1); p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--epochs",type=int,default=5); p.add_argument("--prompt_lr",type=float,default=.001)
    p.add_argument("--prompt_tokens",type=int,default=2); p.add_argument("--depth",type=int,default=6)
    p.add_argument("--train_batch",type=int,default=16); p.add_argument("--encode_batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=-1); p.add_argument("--fp32",action="store_true")
    p.add_argument("--inc_steps",type=int,default=20); p.add_argument("--inc_lr",type=float,default=.01)
    p.add_argument("--arms",default=",".join(ARMS))
    p.add_argument("--train_steps",type=int,default=600); p.add_argument("--episode_way",type=int,default=5)
    p.add_argument("--val_episodes",type=int,default=3); p.add_argument("--width",type=int,default=128)
    p.add_argument("--steps",type=int,default=4); p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--desc_limit",type=int,default=12); p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--random_dim",type=int,default=1024); p.add_argument("--query_chunk",type=int,default=512)
    p.add_argument("--output",default="output/solution_x1_x8"); p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.dataset=="all" and args.data_cfg: p.error("--data_cfg requires a single dataset")
    if min(args.epochs,args.prompt_tokens,args.depth,args.train_batch,args.encode_batch,args.repeats,args.inc_steps)<1: p.error("Invalid X settings")
    import copy
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        print("X dataset",dataset,flush=True)
        run_dataset(copy.copy(args),dataset)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__=="__main__":
    main()
