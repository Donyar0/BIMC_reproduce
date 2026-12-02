"""L visual: L2/L4/L5/L9/L10, frozen CLIP only.
L2 projected CLS from blocks 8/10, independent balanced ridge and mean heads.
L4 approximate entropic OT over 3x3 pooled patches and class spatial means.
L5 original and center-crop CLIP global features (one extra forward).
L9 salient patch weighted pooling, class-level means.
L10 pair-specific contrast of existing description tokens and patch evidence.
Adaptations, not exact reproductions of source papers. No extra unique novel
training images; crop is another view of the same support. Base validation
locks hyperparameters; independent pseudo audit and official test evaluate.
Persistent train state contains only aggregate class summaries and moments.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import eval_solution_k0_k4 as kprev
from scripts import eval_solution_l_global as lprev
from scripts.eval_solution_k0_k4 import (
    j,unit,write_csv,support_stats,combine_stats,pooled_within,support_indices,
    total_cov,shrink_cov,covariance_scores,description_scores,masked_ensemble,
    group_summary,calibrated_visual,repeat_summary,rates,fusion,weights,
    split_base,desc_pack,sample_support,eval_row,base_support,metric_bank,
    metrics,transfer,restore_base,transitions,standardized,ridge_scores,
    hprev,gprev,fprev,PRIMARY,choose_candidates,collect_scores,gate_features,
    apply_policy,error_counts,diagnostics,summarize_oracles,KState,
)
import argparse
import ast
import json
import math
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F

GRID=3
TOKENS=GRID*GRID
VIEWS=4+TOKENS
FAMILIES=("L2","L4","L5","L9","L10")
TOPS=(2,3)
STRENGTHS=(.25,.5,1.,2.)
CAPS=(.10,.25,.50,float("inf"))
RIDGES=(1.,10.)

def global_view(p):
    # Preserve the global embedding in fp32 and never normalize the
    # entire packed vector across views.
    if p.shape[-2]!=VIEWS: raise ValueError("Invalid visual pack")
    return p[...,0,:].contiguous()

@torch.no_grad()
def extract_visual(model,images):
    clip=model.clip_model; v=clip.visual
    if len(v.transformer.resblocks)!=12:
        raise ValueError("L visual currently requires a 12-block CLIP ViT")
    im=images.to(device=v.conv1.weight.device,dtype=v.conv1.weight.dtype)
    h=v.conv1(im); gh,gw=h.shape[-2:]
    h=h.flatten(2).transpose(1,2)
    cls=v.class_embedding.to(h.dtype)[None,None].expand(len(h),1,-1)
    h=v.ln_pre(torch.cat((cls,h),1)+v.positional_embedding.to(h.dtype)).permute(1,0,2)
    def project(a):
        a=v.ln_post(a)
        a=a@v.proj if v.proj is not None else a
        # Match repository normalization order, including native fp16.
        return unit(F.normalize(a,dim=-1).float())
    middle=[]
    for i,block in enumerate(v.transformer.resblocks):
        h=block(h)
        if i in (7,9): middle.append(project(h[0]))
    global_z=project(h[0])
    p=project(h[1:].permute(1,0,2))
    p=p.transpose(1,2).reshape(len(im),p.shape[-1],gh,gw)
    p=unit(F.adaptive_avg_pool2d(p,(GRID,GRID)).flatten(2).transpose(1,2))
    # A fixed center view of the already preprocessed image; not a second
    # training sample. All test queries receive the same deterministic view.
    H,W=im.shape[-2:]
    ch,cw=max(1,round(.75*H)),max(1,round(.75*W))
    crop=im[:,:, (H-ch)//2:(H-ch)//2+ch,(W-cw)//2:(W-cw)//2+cw]
    crop=F.interpolate(crop.float(),size=(H,W),mode="bilinear",align_corners=False).to(im.dtype)
    crop_z=unit(F.normalize(clip.encode_image(crop),dim=-1).float())
    return torch.cat((torch.stack((global_z,*middle,crop_z),1),p),1)

@torch.no_grad()
def encode_visual(model,dataset,indices,batch_size,workers):
    from torch.utils.data import DataLoader,Subset
    subset=dataset if indices is None else Subset(dataset,indices)
    # Cap batch to limit extra patch/crop activation memory. No extra
    # data-loader passes and identical index order as J/K.
    loader=DataLoader(subset,batch_size=min(32,batch_size),shuffle=False,
                      num_workers=workers,drop_last=False,pin_memory=True)
    xx=[]; yy=[]
    for bi,batch in enumerate(loader):
        images,y=model.parse_batch(batch)
        p=extract_visual(model,images)
        if bi==0:
            ref=unit(F.normalize(model.clip_model.encode_image(images),dim=-1).float())
            torch.testing.assert_close(p[:,0],ref,rtol=3e-3,atol=3e-4)
        xx.append(p); yy.append(y.long().reshape(-1))
        if (bi+1)%100==0: print("Visual encoding batches",bi+1,"/",len(loader),flush=True)
    if not xx: raise ValueError("Empty image subset")
    result=torch.cat(xx); labels=torch.cat(yy)
    print("Visual encoding complete",len(labels),"images; pack MiB",
          round(result.numel()*result.element_size()/1024**2,1),flush=True)
    return result,labels

def append(old,new):
    return new if old is None else torch.cat((old,new),0)

def salient(p):
    # Select object-like local responses by agreement with the original CLS.
    tok=p[...,4:,:]
    s=(tok*p[...,0:1,:]).sum(-1)
    a=(12*s).softmax(-1)
    return unit((tok*a[...,None]).sum(-2))

@torch.no_grad()
def sinkhorn_cost(cost,eps=.08,steps=16):
    """Uniform entropic OT in log space, returns transport cost, not
    regularized objective. Supports leading query/candidate dimensions."""
    n,m=cost.shape[-2:]
    K=-cost/eps
    u=torch.zeros_like(K[...,0]); v=torch.zeros_like(K[...,0,:])
    for _ in range(steps):
        u=-math.log(n)-torch.logsumexp(K+v[...,None,:],dim=-1)
        v=-math.log(m)-torch.logsumexp(K+u[...,None],dim=-2)
    transport=(K+u[...,None]+v[...,None,:]).exp()
    return (transport*cost).sum((-1,-2))

class VisualBank:
    def __init__(self):
        self.layers=[j.Moments(),j.Moments()]
        self.heads=[]
        self.crop=None; self.global_mean=None; self.patch=None; self.sal=None
    @torch.no_grad()
    def add(self,classes):
        for i,st in enumerate(self.layers):
            st.add([a[:,i+1,:] for a in classes])
        self.heads=[st.system(True) for st in self.layers]
        self.crop=append(self.crop,torch.stack([unit(a[:,3,:].mean(0,keepdim=True))[0] for a in classes]))
        self.global_mean=append(self.global_mean,torch.stack([unit(a[:,0,:].mean(0,keepdim=True))[0] for a in classes]))
        # Aggregate per spatial cell over all available current training
        # images. These are class spatial prototypes, not saved exemplars.
        self.patch=append(self.patch,torch.stack([unit(a[:,4:,:].mean(0)) for a in classes]))
        self.sal=append(self.sal,torch.stack([unit(salient(a).mean(0,keepdim=True))[0] for a in classes]))
    @torch.no_grad()
    def evidence(self,p,t,desc,mask,primary,args):
        z=global_view(p)
        global_scores={}
        mid_cos=[]; mid_ridge={r:[] for r in RIDGES}
        for i,st in enumerate(self.layers):
            q=p[:,i+1,:]; prior=unit(st.means)
            sc=standardized(q@prior.T)
            mid_cos.append(sc)
            global_scores["L2_block%d_mean"%(8+2*i)]=sc
            rr=ridge_scores(q,st,prior,True,False,False,RIDGES,self.heads[i])
            for r,score in rr.items():
                mid_ridge[r].append(standardized(score))
        global_scores["L2_mean_layers"]=sum(mid_cos)/len(mid_cos)
        for r,v in mid_ridge.items():
            global_scores["L2_ridge_r%g"%r]=sum(v)/len(v)
        # Global + center-crop responses, separate standalone controls.
        cs=standardized(p[:,3,:]@self.crop.T)
        cg=standardized(z@self.global_mean.T)
        global_scores["L5_crop"]=cs
        global_scores["L5_two_views"]=.5*(cs+cg)
        global_scores["L9_salient"]=standardized(salient(p)@self.sal.T)
        # Only compute expensive local matching for the primary top three.
        # Slice for top two later; the two share identical evidence.
        idx=primary.topk(min(3,primary.shape[1]),1).indices
        local={"L4_ot":[],"L10_attr":[],"L10_patch_text_control":[]}
        t=unit(t)
        desc=unit(desc)
        for st in range(0,len(p),min(128,args.query_chunk)):
            q=p[st:st+min(128,args.query_chunk),4:,:]
            ix=idx[st:st+len(q)]
            bank=self.patch[ix]
            cost=(1-torch.einsum("bpd,bkqd->bkpq",q,bank)).clamp(0,2)
            local["L4_ot"].append(-sinkhorn_cost(cost)/.10)
            # Same existing descriptions for all candidate classes. For
            # each candidate, weight descriptors by contrast to the
            # strongest other shortlisted class, not their absolute score.
            tt=t[ix]; dd=desc[ix]; valid=mask[ix]
            own=(dd*tt[:,:,None]).sum(-1)
            rivals=torch.einsum("bkld,bjd->bklj",dd,tt)
            eye=torch.eye(ix.shape[1],device=q.device,dtype=torch.bool)[None,:,None,:]
            other=rivals.masked_fill(eye,-float("inf")).amax(-1)
            weight=(8*(own-other)).masked_fill(~valid,-float("inf")).softmax(-1)
            # Smooth maximum local patch response per descriptor.
            response=torch.einsum("bpd,bkld->bklp",q,dd)
            response=(torch.logsumexp(12*response,-1)-math.log(q.shape[1]))/12
            attr=(weight*response).sum(-1)
            control=(response*valid.float()).sum(-1)/valid.sum(-1).clamp_min(1)
            local["L10_attr"].append(attr/.10)
            local["L10_patch_text_control"].append(control/.10)
        return {"global":global_scores,"local":{n:torch.cat(a) for n,a in local.items()},"idx":idx}

def tag(n,top,a,cap):
    return "%s_t%d_a%g_m%s"%(n,top,a,"inf" if math.isinf(cap) else "%g"%cap)

@torch.no_grad()
def visual_predictions(primary,ev,locked=None):
    s=standardized(primary); ref=s.argmax(1)
    out={"primary":ref}
    # During pseudo validation screen all; during official evaluation
    # compute only pre-locked family methods and primary.
    want=None if locked is None else set(locked.values())|{locked["L10"].replace("L10_attr","L10_patch_text_control")}
    for top in TOPS:
        idx=ev["idx"][:,:min(top,s.shape[1])]
        pri=s.gather(1,idx)
        margin=pri[:,0]-pri[:,1]
        signals={n:v.gather(1,idx) for n,v in ev["global"].items()}
        signals.update({n:v[:,:idx.shape[1]] for n,v in ev["local"].items()})
        for n,v in signals.items():
            delta=v-v[:,:1]
            for a in STRENGTHS:
                p=idx.gather(1,(pri+a*delta).argmax(1,keepdim=True)).flatten()
                for cap in CAPS:
                    name=tag(n,top,a,cap)
                    if want is None or name in want:
                        out[name]=torch.where(margin<=cap,p,ref)
    if locked is None: return out
    result={**{f+"_locked":out[locked[f]] for f in FAMILIES},
            "L_visual_selected":out[locked["selected"]]}
    control=locked["L10"].replace("L10_attr","L10_patch_text_control")
    result["L10_matched_control"]=out[control]
    return result

@torch.no_grad()
def pseudo_visual(pools,queries,fit,novel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed,episodes):
    rows=[]
    for ep in range(episodes):
        g=torch.Generator().manual_seed(seed+ep*1009)
        old=list(fit); scenario=("random","hard","reduced_history")[ep%3]
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        way=args.episode_way
        if scenario=="reduced_history":
            old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
            way=max(2,way//2)
        groups=fprev.semantic_groups(order,t,way) if scenario=="hard" else [order[i:i+way] for i in range(0,len(order),way)]
        gp={i:global_view(pools[i]) for i in old}
        bv=torch.stack([unit(gp[i].mean(0,keepdim=True))[0] for i in old])
        state=KState(mb["whitened"],anchors["whitened"],args,seed,"whitened")
        vb=VisualBank()
        qs=[]; ys=[]; seen=[]; offset=0; oldv=None; oldt=None
        for session,ids in enumerate([old]+groups):
            if not session:
                ss=base_support(gp,ids,seed+ep*1009+555)
                raw=bv; classes=[pools[i] for i in ids]
            else:
                # Identical support sampling across all views and methods.
                chosen=[]
                for i in ids:
                    a=pools[i]
                    ix=torch.randperm(len(a),generator=g)[:5].to(a.device)
                    chosen.append(a[ix])
                classes=chosen
                ss=torch.stack([global_view(a) for a in classes])
                raw=unit(ss.mean(1))
            proto,_=transfer(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets,oldv,oldt,not session,args)
            qq=[queries[i][1::2] for i in ids]
            qs.extend(qq)
            ys.extend(torch.full((len(a),),offset+h,device=t.device,dtype=torch.long) for h,a in enumerate(qq))
            seen.extend(ids)
            state.update(ss,raw,t[ids],proto,[global_view(a) for a in classes],len(old))
            vb.add(classes)
            pack=torch.cat(qs); y=torch.cat(ys)
            sc=state.scores(global_view(pack),["C1_D4"])["C1_D4"]
            ev=vb.evidence(pack,t[seen],desc[seen],mask[seen],sc,args)
            pp=visual_predictions(sc,ev)
            names=list(pp); pred=torch.stack(list(pp.values()),1)
            ok=pred==y[:,None]; a=y<len(old); b=~a
            acc=100*ok.float().mean(0)
            ba=100*ok[a].float().mean(0)
            na=100*ok[b].float().mean(0) if b.any() else torch.full_like(ba,float("nan"))
            hh=2*ba*na/(ba+na).clamp_min(1e-8)
            vals=torch.stack((acc,ba,na,hh),1).cpu().tolist()
            for n,v in zip(names,vals):
                rows.append({"method":n,"episode":ep,"session":session,"scenario":scenario,
                             "acc":v[0],"base_acc":v[1],"novel_acc":v[2],"H":v[3]})
            oldv=raw if oldv is None else torch.cat((oldv,raw))
            oldt=t[ids] if oldt is None else torch.cat((oldt,t[ids]))
            offset+=len(ids)
        print("L visual pseudo episode",ep+1,"/",episodes,flush=True)
    return rows

@torch.no_grad()
def fit_visual(xp,y,t,desc,mask,nets,anchors,args,seed,tau,out):
    fit,sel,audit,pools,queries=split_base(xp,y,seed)
    bx=torch.cat([global_view(pools[i]) for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,tr,_=metrics(bx,by,fit,t,args,seed)
    rr=pseudo_visual(pools,queries,fit,sel,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+2003,3)
    sr=lprev.aggregate_l(rr)
    ref=next(r for r in sr if r["method"]=="primary")
    chosen={}
    for f in FAMILIES:
        # Patch-text mean is an explicit control, not the proposed contrast arm.
        choices=[r for r in sr if r["method"].startswith(f+"_") and not r["method"].startswith("L10_patch_text_control")]
        win=max(choices,key=lambda r:(r["selection_score"],r["H_avg"]))
        chosen[f]=win["method"] if win["selection_score"]>ref["selection_score"] else "primary"
    best=max((r for r in sr if not r["method"].startswith("L10_patch_text_control")),key=lambda r:(r["selection_score"],r["H_avg"]))
    chosen["selected"]=best["method"] if best["selection_score"]>ref["selection_score"] else "primary"
    # Matched L10 control uses the same locked hyperparameters, not its
    # own best official result. If L10 abstains, matched control abstains.
    write_csv(out/"L_visual_selection.csv",sr)
    au=lprev.aggregate_l(pseudo_visual(pools,queries,fit,audit,t,desc,mask,nets,mb,anchors,tr,tau,args,seed+3007,3))
    write_csv(out/"L_visual_audit.csv",au)
    (out/"L_visual_selected.json").write_text(json.dumps(chosen,indent=2))
    print("L visual locked",chosen,flush=True)
    return chosen

def oracle_extra(pred,methods,y,base,start,session,rep):
    k=(pred==y[:,None]).any(1)
    visual=[v for n,v in methods.items() if n.startswith("L") or n.startswith("visual_only_")]
    vc=(torch.stack(visual,1)==y[:,None]).any(1)
    k3=methods["K3_risk_ridge"]==y
    groups={"all":torch.ones_like(k),"base":y<base,"novel":y>=base}
    if start: groups.update({"history":y<start,"current":y>=start})
    rows=[]
    for g,m in groups.items():
        if not m.any(): continue
        for n,ok in (("K_candidates",k),("K_plus_visual",k|vc),("K3_plus_visual",k3|vc),("visual_only_union",vc)):
            rows.append({"session":session,"repeat":rep,"experiment":n,"group":g,
                         "n":int(m.sum()),"correct":int((ok&m).sum()),
                         "acc":100*float(ok[m].float().mean())})
    return rows

@torch.no_grad()
def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg); seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1; dm.num_inc_shot=-1
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time(); beta=float(cfg.DATASET.BETA); tau=float(cfg.TRAINER.BiMC.TAU)
    ts=[]; ds=[]; dys=[]; test_cache=[]; label_cache=[]
    rows=[]; trans=[]; geo=[]; proxies=[]; oracle=[]; pairs=[]; gates=[]; vbanks={}; visual_oracle=[]
    states={}; histories={r:[] for r in range(args.repeats)}; cov_banks={}
    oldvs={}; oldts={}
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Noncontiguous class IDs")
        names=np.asarray(dm.class_names)[ids]
        tf,_=model.inference_text_feature(names,dm.template,start)
        desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        ts.append((1-lam)*tf.float()+lam*dp.float()); ds.append(desc.float()); dys.append(labels)
        t=torch.cat(ts); td,tm=desc_pack(torch.cat(ds),torch.cat(dys),range(len(t)),args.desc_limit)
        train_ds=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        if not session:
            xp,y=encode_visual(model,train_ds,None,args.encode_batch,dm.num_workers)
            x=global_view(xp); y=y.to(x.device)
            bst=support_stats(x,ids,y); mbs,tr,bv=metrics(x,y,ids,t,args,seed)
            # Enable gradients ONLY for the existing lightweight C1 fit.
            if args.resume_base:
                nets,anchors,jchosen=restore_base(args.resume_base,x,y,t,args,seed,cfg,out)
            else:
                raise ValueError("K requires completed J base checkpoint")
            candidates=choose_candidates(out)
            policy=lprev.fit_policy(x,y,t,td,tm,nets,anchors,args,seed,tau,candidates,out)
            chosen=fit_visual(xp,y,t,td,tm,nets,anchors,args,seed,tau,out)
            base_visual=[xp[y==int(i)] for i in ids]
            pool={int(i):x[y==int(i)] for i in ids}
            basepacks={r:base_support(pool,ids,seed+555+r*1009) for r in range(args.repeats)}
            base_classes=[pool[int(i)] for i in ids]
            del pool
        else:
            # Encode union of the matched support indices once, not all novel train data.
            selections={r:support_indices(train_ds,ids,5,seed,r) for r in range(args.repeats)}
            union=sorted(set(i for v in selections.values() for i in v)); lookup={i:j for j,i in enumerate(union)}
            up,uy=encode_visual(model,train_ds,union,args.encode_batch,dm.num_workers)
            ux=global_view(up); uy=uy.to(ux.device)
        # Only encode the new test classes; old test features are eval-only cache.
        test_ds=dm.get_dataset(session,source="test",mode="test")
        testix=np.flatnonzero(np.asarray(test_ds.labels)>=start).tolist()
        zp,zy=encode_visual(model,test_ds,testix,args.encode_batch,dm.num_workers)
        test_cache.append(zp); label_cache.append(zy.to(zp.device))
        packed=torch.cat(test_cache); z=global_view(packed); targets=torch.cat(label_cache)
        dscore=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
        for rep in range(args.repeats):
            if not session: ss=basepacks.pop(rep); st=bst; classes=base_classes; visual_classes=base_visual
            else:
                ix=torch.as_tensor([lookup[i] for i in selections[rep]],device=ux.device)
                xx,yy=ux[ix],uy[ix]; st=support_stats(xx,ids,yy)
                if not bool((st["count"]==5).all()): raise RuntimeError("Invalid novel shot")
                ss=torch.stack([xx[yy==int(i)] for i in ids]); classes=list(ss)
                vp=up[ix]; visual_classes=[vp[yy==int(i)] for i in ids]
            raw=unit(st["sum"]/st["count"][:,None])
            proto,gg=transfer(ss,raw,t[start:],td[start:],tm[start:],bv,t[:base],tr,tau,nets,
                              oldvs.get(rep),oldts.get(rep),not session,args)
            for g in gg: geo.append({"session":session,"repeat":rep,"class_id":int(ids[g["local_class"]]),**g})
            oldvs[rep]=raw if not session else torch.cat((oldvs[rep],raw))
            oldts[rep]=t[start:] if not session else torch.cat((oldts[rep],t[start:]))
            histories[rep].append(st); stat=combine_stats(histories[rep])
            allraw=unit(stat["sum"]/stat["count"][:,None])
            v=calibrated_visual(allraw,base,cfg,model)
            core=z@fusion(t,v,beta).T
            gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
            weighted=shrink_cov(total_cov(st),gamma)*len(ids)
            cov_banks[rep]=weighted if not session else cov_banks[rep]+weighted
            mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
            dagger=masked_ensemble(core,mgc,dscore,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
            rows.append(eval_row("baseline_bimc",core,targets,base,start,session,rep,"cosine"))
            rows.append(eval_row("baseline_bimc_dagger",dagger,targets,base,start,session,rep,"ensemble"))
            active={}
            for m,mb in mbs.items():
                k=rep,m
                if not session: states[k]=KState(mb,anchors[m],args,seed,m)
                state=states[k]
                proxy=state.update(ss,raw,t[start:],proto,classes,base)
                proxies.append({"session":session,"repeat":rep,"metric":m,**proxy})
                active[m]=state
            scores,extra=collect_scores(active,z,t,base,start,candidates)
            xxfeat,pred,valid=gate_features(scores,extra,base,start)
            predicted=apply_policy(scores,xxfeat,pred,valid,policy)
            if not session: vbanks[rep]=VisualBank()
            vbanks[rep].add(visual_classes)
            primary=scores[PRIMARY]
            ev=vbanks[rep].evidence(packed,t,td,tm,primary,args)
            lp=visual_predictions(primary,ev,chosen)
            predicted.update(lp)
            # Standalone all-class visual controls; no extra grid on test.
            for name,sc in ev["global"].items():
                predicted["visual_only_"+name]=sc.argmax(1)
            visual_oracle.extend(oracle_extra(pred,predicted,targets,base,start,session,rep))
            for name,sc in scores.items():
                rows.append(eval_row(name,sc,targets,base,start,session,rep,"candidate",k_method=name))
                trans.append({"experiment":name,"session":session,"repeat":rep,
                              **transitions(sc,scores[PRIMARY],targets,base,start)})
            for name,pp in predicted.items():
                sc=F.one_hot(pp,len(t)).float()
                rows.append(eval_row(name,sc,targets,base,start,session,rep,"selection",k_method=name))
                # Only error transitions here: one-hot scores are not calibrated margins.
                fixed,broken=error_counts(pp,pred[:,0],targets,base,start)
                trans.append({"experiment":name,"session":session,"repeat":rep,**fixed})
                gates.append({"experiment":name,"session":session,"repeat":rep,
                              "switch_n":int((pp!=pred[:,0]).sum()),
                              "fixed":fixed["all_fixed"],"broken":fixed["all_broken"],
                              "net_gain":fixed["all_fixed"]-fixed["all_broken"]})
            oo,pa=diagnostics(scores,pred,targets,base,start)
            oracle.extend({"session":session,"repeat":rep,**r} for r in oo)
            pairs.extend({"session":session,"repeat":rep,**r} for r in pa)
            # Save per-sample predictions only for offline diagnosis, never fit on these.
            np.savez_compressed(out/("pred_s%02d_r%d.npz"%(session,rep)),
                                y=targets.cpu().numpy(),names=np.array(list(scores)),
                                pred=pred.cpu().numpy(),
                                policy_names=np.array(list(predicted)),
                                policy_pred=torch.stack(list(predicted.values()),1).cpu().numpy())
            del scores,extra,xxfeat,pred,valid,predicted
            del ss,classes,proto,visual_classes,ev,lp
            print("L visual session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        if not session: del x,y,xp,base_visual,base_classes,basepacks
        else: del ux,uy,xx,yy,up,vp
        del z,packed,targets,dscore,train_ds,test_ds,zp,zy
        write_csv(out/"accuracy.csv",rows); write_csv(out/"error_transitions.csv",trans)
        if geo: write_csv(out/"class_geometry.csv",geo)
        write_csv(out/"proxy_constraints.csv",proxies)
        write_csv(out/"oracle_topk.csv",oracle); write_csv(out/"pairwise_oracle.csv",pairs)
        write_csv(out/"gate_switches.csv",gates)
        write_csv(out/"visual_oracle.csv",visual_oracle)
        write_csv(out/"visual_oracle_summary.csv",summarize_oracles(visual_oracle,expected))
        write_csv(out/"oracle_summary.csv",summarize_oracles(oracle,expected))
        sm,ag=repeat_summary(rows,expected); write_csv(out/"summary.csv",sm)
        write_csv(out/"summary_across_repeats.csv",ag); write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)





def self_test():
    torch.manual_seed(3)
    # Exercise all five evidence families, shape/bounds and no batch dependence.
    C,D,N=5,16,9
    classes=[unit(torch.randn(6,VIEWS,D)) for _ in range(C)]
    p=unit(torch.randn(N,VIEWS,D))
    bank=VisualBank(); bank.add(classes[:3]); bank.add(classes[3:])
    t=unit(torch.randn(C,D)); desc=unit(torch.randn(C,4,D))
    mask=torch.ones(C,4,dtype=torch.bool); mask[:,3]=False
    primary=global_view(p)@t.T
    args=argparse.Namespace(query_chunk=4)
    ev=bank.evidence(p,t,desc,mask,primary,args)
    assert all(torch.isfinite(v).all() for d in ("global","local") for v in ev[d].values())
    pp=visual_predictions(primary,ev)
    for n,v in pp.items():
        assert v.shape==(N,)
        assert (ev["idx"]==v[:,None]).any(1).all()
    chosen={f:next(n for n in pp if n.startswith(f+"_")) for f in FAMILIES}
    chosen["selected"]=chosen["L4"]
    locked=visual_predictions(primary,ev,chosen)
    assert torch.equal(locked["L4_locked"],pp[chosen["L4"]])
    e1=bank.evidence(p[:1],t,desc,mask,primary[:1],args)
    for d in ("global","local"):
        for n,v in ev[d].items(): torch.testing.assert_close(v[:1],e1[d][n],rtol=1e-4,atol=1e-5)
    cost=torch.zeros(2,3,3)
    torch.testing.assert_close(sinkhorn_cost(cost),torch.zeros(2))
    row=eval_row("L_visual_self_test",F.one_hot(locked["L4_locked"],C).float(),
                 torch.arange(N)%C,3,3,1,0,"selection",k_method="test")
    assert row["k_method"]=="test"
    print("L visual synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume_base",help="Completed J transfer_base.pt")
    p.add_argument("--k_run",help="Optional compatible K output directory")
    p.add_argument("--output",default="output/solution_l_visual")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.resume_base: p.error("--resume_base required")
    path=Path(args.resume_base).expanduser().resolve()
    if not path.is_file(): p.error("Checkpoint not found: "+str(path))
    lprev.K_RUN=Path(args.k_run).expanduser().resolve() if args.k_run else None
    saved=ast.literal_eval((path.parent/"config.txt").read_text().rsplit("\n",1)[1])
    saved.update({"resume_base":str(path),"output":args.output,"self_test":False})
    run(argparse.Namespace(**saved))

if __name__=="__main__":
    main()
