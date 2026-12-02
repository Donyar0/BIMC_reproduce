"""Y1-Y10: cached multi-layer attention and feature enhancement for FSCIL.
Predeclared shared settings on three datasets; all base TRAIN, no test
selection/adaptation. CLIP frozen. Original BiMC and C1+D4 controls.
Y1 channel gate; Y2 layer attention; Y3 text-guided patch attention;
Y4 CLS-patch cross-attention; Y5 antisymmetric competitor attention;
Y6 multi-expert residual vs dense parameter-matched control;
Y7 episodic support attention; Y8 mixup/dropout matched dense control;
Y9 base variance transfer (synthetic geometry only); Y10 fixed joint.
Not integrated with X prompts yet; use original CLIP cache for screening.
CPU fp16 token cache plus exact fp32 CLS; no historical image replay.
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
DATASETS=("miniimagenet","cifar100","cub200")
MODES=("Y1_channel","Y2_layer","Y4_global_local","control_dense",
       "Y6_experts","Y8_mixdrop","Y10_joint")
GRID=3
# pack order: final CLS, block 6/8/10 CLS, 9 spatial cells.
LAYERS=4

@torch.no_grad()
def extract(model,images):
    clip=model.clip_model; v=clip.visual
    if len(v.transformer.resblocks)!=12: raise ValueError("Y requires 12-block CLIP ViT")
    h=v.conv1(images.to(clip.dtype)); gh,gw=h.shape[-2:]
    h=h.flatten(2).transpose(1,2)
    cls=v.class_embedding.to(h.dtype)[None,None].expand(len(h),1,-1)
    h=v.ln_pre(torch.cat((cls,h),1)+v.positional_embedding.to(h.dtype)).permute(1,0,2)
    def project(a):
        a=v.ln_post(a); a=a@v.proj if v.proj is not None else a
        return unit(F.normalize(a,dim=-1).float())
    mid=[]
    for i,b in enumerate(v.transformer.resblocks):
        h=b(h)
        if i in (5,7,9): mid.append(project(h[0]))
    z=project(h[0])
    p=project(h[1:].permute(1,0,2)).transpose(1,2).reshape(len(z),z.shape[-1],gh,gw)
    p=unit(F.adaptive_avg_pool2d(p,(GRID,GRID)).flatten(2).transpose(1,2))
    return torch.cat((torch.stack((z,*mid),1),p),1),z

@torch.no_grad()
def encode(model,ds,indices,args):
    loader=DataLoader(Subset(ds,list(indices)),batch_size=args.encode_batch,
                      shuffle=False,num_workers=args.workers,pin_memory=True)
    pp=[]; xx=[]; yy=[]
    for i,b in enumerate(loader):
        im,y=model.parse_batch(b); p,z=extract(model,im)
        if i==0:
            ref=unit(F.normalize(model.clip_model.encode_image(im),dim=-1).float())
            torch.testing.assert_close(z,ref,rtol=.003,atol=.0003)
        pp.append(p.cpu().half()); xx.append(z.cpu()); yy.append(y.cpu().long().flatten())
        if (i+1)%100==0: print("Y encode",i+1,"/",len(loader),flush=True)
    return torch.cat(pp),torch.cat(xx),torch.cat(yy)

def batch_pack(p,x,ix,device):
    a=unit(p[ix].to(device).float()); a[:,0]=x[ix].to(device)
    return a

def cap_res(z,r,cap=.5):
    return unit(z+cap*r/(1+r.norm(dim=-1,keepdim=True)))

class Dense(nn.Module):
    def __init__(self,d,w):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,w),nn.GELU(),nn.Linear(w,d))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,z): return self.net(z)

class Experts(nn.Module):
    def __init__(self,d,w):
        super().__init__()
        self.blocks=nn.ModuleList([Dense(d,w//4) for _ in range(4)])
        self.route=nn.Linear(d,4)
        # Shared total hidden width; router and extra LayerNorm are small
        # additional parameters reported separately, not exact equality.
    def forward(self,z):
        a=self.route(z).softmax(1)
        r=torch.stack([e(z) for e in self.blocks],1)
        return (r*a[:,:,None]).sum(1)*4

class LayerPool(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.q=nn.Linear(d,64,bias=False); self.k=nn.Linear(d,64,bias=False)
        self.bias=nn.Parameter(torch.tensor([1.,0.,0.,0.]))
        self.val=nn.Linear(d,d,bias=False)
        nn.init.eye_(self.val.weight)
    def forward(self,p):
        q=unit(self.q(p[:,0])); k=unit(self.k(p[:,:LAYERS]))
        a=(8*torch.einsum("nd,nld->nl",q,k)+self.bias).softmax(1)
        return unit((self.val(p[:,:LAYERS])*a[:,:,None]).sum(1))

class PatchPool(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.q=nn.Linear(d,64,bias=False); self.k=nn.Linear(d,64,bias=False)
        self.v=nn.Linear(d,d,bias=False)
        nn.init.eye_(self.v.weight)
    def forward(self,z,p):
        q=unit(self.q(z)); k=unit(self.k(p))
        a=(8*torch.einsum("nd,npd->np",q,k)).softmax(1)
        return unit((self.v(p)*a[:,:,None]).sum(1))

class Front(nn.Module):
    def __init__(self,d,mode,width):
        super().__init__(); self.mode=mode
        self.channel=None; self.layer=None; self.patch=None; self.res=None
        if mode=="Y1_channel":
            self.channel=nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Linear(64,d))
            nn.init.zeros_(self.channel[-1].weight); nn.init.zeros_(self.channel[-1].bias)
        if mode in ("Y2_layer","Y10_joint"): self.layer=LayerPool(d)
        if mode in ("Y4_global_local","Y10_joint"): self.patch=PatchPool(d)
        if mode in ("control_dense","Y8_mixdrop"): self.res=Dense(d,width)
        if mode in ("Y6_experts","Y10_joint"): self.res=Experts(d,width)
    def forward(self,p):
        z=p[:,0]; h=z
        if self.channel is not None: h=unit(z*(1+.5*self.channel(z).tanh()))
        if self.layer is not None: h=unit(.75*h+.25*self.layer(p))
        if self.patch is not None: h=unit(.75*h+.25*self.patch(h,p[:,LAYERS:]))
        if self.res is not None: h=cap_res(h,self.res(h))
        return h

class TextPatch(nn.Module):
    def __init__(self,d):
        super().__init__(); self.q=nn.Linear(d,64,bias=False); self.k=nn.Linear(d,64,bias=False)
    def forward(self,p,t):
        # Each candidate text queries image patches. No true test label.
        q=unit(self.q(t)); k=unit(self.k(p))
        a=(8*torch.einsum("cd,npd->ncp",q,k)).softmax(-1)
        sim=torch.einsum("cd,npd->ncp",unit(t),p)
        return (a*sim).sum(-1)

class PairPatch(nn.Module):
    def __init__(self,d):
        super().__init__(); self.q=nn.Linear(d,64,bias=False); self.k=nn.Linear(d,64,bias=False)
    def forward(self,p,ti,tj):
        # Antisymmetry by construction: swapping i,j flips sign, while
        # symmetric positive/negative attention preserves weights.
        diff=unit(ti-tj)
        a=8*torch.einsum("nd,npd->np",unit(self.q(diff)),unit(self.k(p)))
        w=.5*(a.softmax(1)+(-a).softmax(1))
        v=(p*w[:,:,None]).sum(1)
        return (v*diff).sum(1)

class SetPool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.q=nn.Linear(d,64,bias=False); self.k=nn.Linear(d,64,bias=False)
        self.rel=nn.Sequential(nn.Linear(2,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,ss,t):
        mean=unit(ss.mean(1)); q=unit(self.q(t+mean)); k=unit(self.k(ss))
        ev=torch.stack(((ss*mean[:,None]).sum(-1),(ss*unit(t)[:,None]).sum(-1)),2)
        score=8*torch.einsum("cd,ckd->ck",q,k)+self.rel(ev).squeeze(-1)
        p=unit((ss*score.softmax(1)[:,:,None]).sum(1))
        return unit(.5*mean+.5*p)

@torch.enable_grad()
def fit_fronts(pack,x,y,t,args,device,out):
    C,D=t.shape; nets={}; logs=[]
    mu=unit(torch.stack([x[y==i].mean(0) for i in range(C)]).to(device))
    ty=unit(t); n=len(y)
    for mode in MODES+("Y3_text_patch","Y5_pair_patch"):
        torch.manual_seed(args.seed+701)
        net=(TextPatch(D) if mode=="Y3_text_patch" else PairPatch(D) if mode=="Y5_pair_patch"
             else Front(D,mode,args.adapter_width)).to(device)
        # Matched global heads for representation arms; local heads train
        # through fixed text evidence to keep deployment objective aligned.
        head=nn.Parameter(fusion(ty,mu,.5).detach().clone())
        opt=torch.optim.AdamW([*net.parameters(),head],lr=args.enhance_lr,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
        for ep in range(args.epochs):
            net.train(); sums=np.zeros(3); count=0
            order=torch.randperm(n,generator=torch.Generator().manual_seed(args.seed+ep*101))
            for ix in order.split(args.train_batch):
                p=batch_pack(pack,x,ix,device); lab=y[ix].to(device); z0=p[:,0]
                so=z0@ty.T; opt.zero_grad(set_to_none=True)
                kd=z0.new_zeros(())
                if mode=="Y3_text_patch":
                    loc=net(p[:,LAYERS:],ty)
                    ce=F.cross_entropy(30*(.75*so+.25*loc),lab); loss=ce
                elif mode=="Y5_pair_patch":
                    # Hardest non-target text rival, train true-vs-rival
                    # margin, with the raw frozen text margin retained.
                    rival=so.masked_fill(F.one_hot(lab,C).bool(),-float("inf")).argmax(1)
                    delta=net(p[:,LAYERS:],ty[lab],ty[rival])
                    own=so.gather(1,lab[:,None]).flatten(); oth=so.gather(1,rival[:,None]).flatten()
                    ce=F.softplus(-30*(own-oth+.25*delta)).mean(); loss=ce
                else:
                    z=net(p); s=z@ty.T
                    ce=.5*F.cross_entropy(30*s,lab)+.5*F.cross_entropy(30*z@unit(head).T,lab)
                    kd=(1-(z*z0).sum(1)).mean()
                    kl=F.kl_div(F.log_softmax(20*s,dim=1),F.softmax(20*so,dim=1),reduction="batchmean")
                    loss=ce+4*kd+.2*kl
                    if mode=="Y8_mixdrop":
                        # Same dense network as control; additional mixup
                        # soft-label CE and dropout on the mixed tokens.
                        a=.5; perm=torch.randperm(len(p),device=device)
                        mix=unit(a*p+(1-a)*p[perm])
                        mix=unit(F.dropout(mix,p=.10,training=True))
                        zm=net(mix); sm=30*zm@unit(head).T
                        loss=loss+.5*(a*F.cross_entropy(sm,lab)+(1-a)*F.cross_entropy(sm,lab[perm]))
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite "+mode)
                loss.backward(); torch.nn.utils.clip_grad_norm_([*net.parameters(),head],1.); opt.step()
                sums+=np.array([float(v.detach()) for v in (loss,ce,kd)])*len(ix); count+=len(ix)
            sch.step()
            logs.append({"method":mode,"epoch":ep+1,"loss":sums[0]/count,"ce":sums[1]/count,"distill":sums[2]/count})
            print("Y train",mode,ep+1,"/",args.epochs,"loss",round(sums[0]/count,5),flush=True)
            write_csv(out/"Y_train.csv",logs)
        net.eval()
        for v in net.parameters(): v.requires_grad_(False)
        nets[mode]=net
        torch.save(net.state_dict(),out/(mode+".pt"))
    # Disjoint support/query samples inside each episodic base task.
    torch.manual_seed(args.seed+701)
    net=SetPool(D).to(device); opt=torch.optim.AdamW(net.parameters(),lr=args.enhance_lr)
    pools=[torch.where(y==i)[0] for i in range(C)]
    g=torch.Generator().manual_seed(args.seed+701)
    for ep in range(args.epochs):
        total=0.
        for _ in range(args.set_episodes):
            ids=torch.randperm(C,generator=g)[:min(16,C)]
            ss=[]; qq=[]; yy=[]
            for j,i in enumerate(ids):
                ix=pools[int(i)]; ix=ix[torch.randperm(len(ix),generator=g)]
                if len(ix)<6: raise ValueError("Need six base samples for episodic SetPool")
                ss.append(x[ix[:5]]); qq.append(x[ix[5:13]])
                yy.append(torch.full((len(qq[-1]),),j,dtype=torch.long))
            ss=torch.stack(ss).to(device); q=torch.cat(qq).to(device); lab=torch.cat(yy).to(device)
            pt=ty[ids.to(device)]; p=net(ss,pt)
            ce=F.cross_entropy(30*q@fusion(pt,p,.5).T,lab)
            loss=ce+2*(1-(p*unit(ss.mean(1))).sum(1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); total+=float(loss.detach())
        print("Y train Y7_set",ep+1,"/",args.epochs,"loss",round(total/args.set_episodes,5),flush=True)
        logs.append({"method":"Y7_set","epoch":ep+1,"loss":total/args.set_episodes,"ce":None,"distill":None})
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    nets["Y7_set"]=net; torch.save(net.state_dict(),out/"Y7_set.pt")
    write_csv(out/"Y_train.csv",logs)
    return nets

@torch.no_grad()
def transform(net,p,x,args,device):
    return torch.cat([net(batch_pack(p,x,ix,device)) for ix in torch.arange(len(x)).split(args.train_batch)])

@torch.no_grad()
def local_scores(net,p,x,t,args,device):
    return torch.cat([net(batch_pack(p,x,ix,device)[:,LAYERS:],t) for ix in torch.arange(len(x)).split(args.train_batch)])

@torch.no_grad()
def pair_prediction(net,p,x,t,s,args,device):
    # Candidate-local, no test labels; exact antisymmetry tested below.
    out=[]
    for ix in torch.arange(len(x)).split(args.train_batch):
        a=batch_pack(p,x,ix,device); sc=s[ix.to(device)]
        top=sc.topk(2,1).indices; i,j=top[:,0],top[:,1]
        ev=net(a[:,LAYERS:],t[i],t[j])
        gap=sc.gather(1,i[:,None]).flatten()-sc.gather(1,j[:,None]).flatten()
        out.append(torch.where(gap+.25*ev>=0,i,j))
    return torch.cat(out)

@torch.no_grad()
def variance_support(ss,raw,bv,bvar,seed):
    # Borrow diagonal class variance from nearest base classes.
    # Symmetric synthetic samples alter geometry, not real shot count.
    C,K,D=ss.shape; w=(20*raw@bv.T).softmax(1)
    var=w@bvar
    g=torch.Generator().manual_seed(seed)
    eps=torch.randn(C,3,D,generator=g).to(ss.device)*var.clamp_min(0).sqrt()[:,None]
    eps=eps*(.20/eps.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
    return torch.cat((ss,unit(raw[:,None]+eps),unit(raw[:,None]-eps)),1)

def score(z,b,mb,args):
    q=unit(z@mb["W"])
    return q@b["p_C1"].T+.5*hp.reconstruction(q,b,args)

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
    fronts=fit_fronts(pack,x_cpu,y_cpu,t,args,dev,out)
    reps={"identity":x}
    for mode in MODES: reps[mode]=transform(fronts[mode],pack,x_cpu,args,dev)
    mbs={}; means={}; packs={}
    for mode,z in reps.items():
        mb,_,means[mode]=build_metrics(z,y,range(base),t,args,seed); mbs[mode]=mb["whitened"]
        pool={i:z[y==i] for i in range(base)}
        for r in range(args.repeats): packs[mode,r]=base_support(pool,range(base),seed+555+r*1009)
        del pool
    bv=means["identity"]; bvar=torch.stack([x[y==i].var(0,unbiased=False) for i in range(base)])
    bst=support_stats(x,range(base),y)
    meta={"dataset":cfg.DATASET.NAME,"seed":seed,"epochs":args.epochs,"modes":list(fronts),
          "base_training":"full base TRAIN; deterministic CLIP features",
          "selection":"predeclared methods; no test-label selection; no independent Y audit yet",
          "C1":"fit-only original-space, residual transported to enhanced space",
          "pair":"top two from fixed score; antisymmetric local margin",
          "Y9":"six synthetic symmetric geometry samples; exactly five real supports",
          "X_integration":False,"parameter_counts":{n:sum(p.numel() for p in net.parameters()) for n,net in fronts.items()},
          "base_cache_bytes":pack.numel()*pack.element_size()+x_cpu.numel()*x_cpu.element_size()}
    (out/"Y_protocol.json").write_text(json.dumps(meta,indent=2))
    # Base pack is not used in incremental learning after summaries.
    del reps,x,y,pack,x_cpu,y_cpu,ds
    banks={}; history={}; covbank={}; rows=[]
    ts=[]; dslist=[]; dys=[]; qpacks=[]; qraw=[]; qlabels=[]
    qfeatures={n:[] for n in ("identity",)+MODES}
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
            for mode in MODES: sr[mode]=transform(fronts[mode],sp,sx,args,dev)
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        qp,qx,qy=encode(model,test_ds,testix,args)
        qpacks.append(qp); qraw.append(qx); qlabels.append(qy)
        qfeatures["identity"].append(qx.to(dev))
        for mode in MODES: qfeatures[mode].append(transform(fronts[mode],qp,qx,args,dev))
        q={n:torch.cat(a) for n,a in qfeatures.items()}; target=torch.cat(qlabels).to(dev)
        # Query feature cache is evaluation-only, never used for updates.
        ptest=torch.cat(qpacks); xtest=torch.cat(qraw)
        text_local=local_scores(fronts["Y3_text_patch"],ptest,xtest,unit(alltext),args,dev)
        uniform=torch.cat([(batch_pack(ptest,xtest,ix,dev)[:,LAYERS:]@unit(alltext).T).mean(1)
                           for ix in torch.arange(len(xtest)).split(args.train_batch)])
        for rep in range(args.repeats):
            if not session:
                supports={n:packs.pop((n,rep)) for n in ("identity",)+MODES}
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
            add("baseline_bimc_dagger",masked_ensemble(core,mgc,dscr,base,float(cfg.DATASET.ENSEMBLE_ALPHA)))
            for mode in MODES:
                a=standardized(sc[mode])
                add(mode+"_direct",sc[mode]); add(mode+"_mix",.5*ns+.5*a)
                pred=vp.grouped(ns,a,base,.75,.25,.25)
                add(mode+"_group",F.one_hot(pred,len(alltext)).float())
            # Untrained local cosine control: same pooled patch evidence,
            # without learned text attention.
            add("control_patch_uniform",ns+.25*standardized(uniform))
            add("Y3_text_patch",ns+.25*standardized(text_local))
            p=pair_prediction(fronts["Y5_pair_patch"],ptest,xtest,unit(alltext),ns,args,dev)
            add("Y5_pair_patch",F.one_hot(p,len(alltext)).float())
            # Y7 changes ONLY current novel support pooling; base head
            # is the exact identity control. C1 delta stays fixed.
            s0=supports["identity"]; r0=raw["identity"]
            ar=r0 if not session else fronts["Y7_set"](s0,t)
            c7=make_chunk(s0,ar,delta,t,mbs["identity"],anchors["whitened"])
            banks["Y7",rep]=hp.append_bank(banks.get(("Y7",rep)),c7)
            s7=score(q["identity"],banks["Y7",rep],mbs["identity"],args)
            add("Y7_set",s7)
            # Y9 alters only support subspace; fused prototype unchanged.
            aug=s0 if not session else variance_support(s0,r0,bv,bvar,seed+session*7919+rep)
            c9=make_chunk(aug,r0,delta,t,mbs["identity"],anchors["whitened"])
            banks["Y9",rep]=hp.append_bank(banks.get(("Y9",rep)),c9)
            s9=score(q["identity"],banks["Y9",rep],mbs["identity"],args)
            add("Y9_variance",s9)
            # Fixed joint: trained layer/global-local/expert features plus
            # original geometry, text attention and pair reranking.
            js=.5*standardized(sc["Y10_joint"])+.5*ns+.25*standardized(text_local)
            add("Y10_joint_text",js)
            pp=pair_prediction(fronts["Y5_pair_patch"],ptest,xtest,unit(alltext),js,args,dev)
            add("Y10_joint_text_pair",F.one_hot(pp,len(alltext)).float())
            gp=vp.grouped(ns,standardized(sc["Y10_joint"])+.25*standardized(text_local),base,.75,.25,.25)
            add("Y10_joint_competition",F.one_hot(gp,len(alltext)).float())
            if args.save_predictions:
                np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,rep)),y=target.cpu().numpy().astype(np.int16),
                                    names=np.array(list(predictions)),pred=torch.stack(list(predictions.values()),1).cpu().numpy().astype(np.int16))
        if session: del sp,sx,sy,sr
        print("Y session",session,"/",expected-1,flush=True)
        write_csv(out/"accuracy.csv",rows)
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(13)
    N,C,D=12,6,32
    p=unit(torch.randn(N,13,D)); t=unit(torch.randn(C,D))
    for mode in MODES:
        net=Front(D,mode,32); z=net(p)
        loss=F.cross_entropy(30*z@t.T,torch.arange(N)%C); loss.backward()
        assert z.shape==(N,D) and torch.isfinite(z).all()
        assert any(v.grad is not None and v.grad.abs().sum()>0 for v in net.parameters())
    patch=TextPatch(D); a=patch(p[:,LAYERS:],t)
    assert a.shape==(N,C); a.sum().backward()
    pair=PairPatch(D); i=t[torch.arange(N)%C]; j=t[(torch.arange(N)+1)%C]
    u=pair(p[:,LAYERS:],i,j); v=pair(p[:,LAYERS:],j,i)
    torch.testing.assert_close(u,-v,atol=1e-6,rtol=1e-5)
    u.sum().backward()
    ss=unit(torch.randn(C,5,D)); net=SetPool(D)
    z=net(ss,t); zz=net(ss[:,torch.tensor([4,1,0,3,2])],t)
    torch.testing.assert_close(z,zz,atol=1e-6,rtol=1e-5)
    z.sum().backward()
    aug=variance_support(ss,unit(ss.mean(1)),t,torch.rand(C,D)*.01,13)
    assert aug.shape==(C,11,D) and torch.equal(aug[:,:5],ss)
    from types import SimpleNamespace
    mb={"W":torch.eye(D)}; args=SimpleNamespace(query_chunk=64)
    raw=unit(ss.mean(1)); b=make_chunk(ss,raw,torch.zeros_like(raw),t,mb,.5)
    b9=make_chunk(aug,raw,torch.zeros_like(raw),t,mb,.5)
    torch.testing.assert_close(b["p_C1"],b9["p_C1"])
    assert score(p[:,0],b,mb,args).shape==(N,C)
    print("Y1-Y10 synthetic attention/gradient/geometry checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg",default="configs/trainers/bimc.yaml")
    p.add_argument("--seed",type=int,default=1); p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--epochs",type=int,default=15); p.add_argument("--enhance_lr",type=float,default=.001)
    p.add_argument("--adapter_width",type=int,default=256); p.add_argument("--train_batch",type=int,default=256)
    p.add_argument("--encode_batch",type=int,default=32); p.add_argument("--workers",type=int,default=-1)
    p.add_argument("--set_episodes",type=int,default=100)
    p.add_argument("--train_steps",type=int,default=600); p.add_argument("--episode_way",type=int,default=5)
    p.add_argument("--val_episodes",type=int,default=3); p.add_argument("--width",type=int,default=128)
    p.add_argument("--steps",type=int,default=4); p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--desc_limit",type=int,default=12); p.add_argument("--ridge",type=float,default=.5)
    p.add_argument("--random_dim",type=int,default=1024); p.add_argument("--query_chunk",type=int,default=512)
    p.add_argument("--output",default="output/solution_y1_y10"); p.add_argument("--save_predictions",action="store_true")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.dataset=="all" and args.data_cfg: p.error("--data_cfg requires a single dataset")
    if min(args.epochs,args.train_batch,args.encode_batch,args.repeats,args.set_episodes,args.adapter_width)<1 or args.adapter_width%4 or args.enhance_lr<=0: p.error("Invalid Y settings")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        print("Y dataset",dataset,flush=True)
        run_dataset(copy.copy(args),dataset)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__=="__main__":
    main()
