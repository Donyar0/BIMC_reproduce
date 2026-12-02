"""C1-C4 compositional screening: complementary techniques, matched ablations.

C1: precision prior + learned residual, trained from that exact prior.
C2: kernel correction, low-rank projection, coordinate reliability gate.
C3: description selection, attribute residual completion, graph propagation.
C4: statistical prior, discriminative objective, proximal ridge refinement.
C2/C3/C4 full 2^3 factorial arms at fixed strength .5, no B; all also
eligible for base-only strength selection and optional B5.
No novel reference, replay of old images, test-time fitting or ensemble in
our methods. Fit/selection/audit classes disjoint as in A18-A26.
"""
import argparse
import itertools
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,metric_transform,write_csv,support_stats,combine_stats,
    pooled_within,score_row,repeat_summary,rates,support_indices,encode_dataset,
    total_cov,shrink_cov,covariance_scores,description_scores,masked_ensemble,
    group_summary,calibrated_visual,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_solution_a11_a17_b1_b5 import (
    name,tangent,logmap,expmap,split_base,desc_pack,sample_support,context,
    heuristics,Transfer,eval_row,
)
from scripts import eval_solution_a18_a26 as prev
BITS=tuple("".join(str(v) for v in a) for a in itertools.product((0,1),repeat=3))
C1=("C1_raw_reg","C1_precision_reg","C1_raw_joint","C1_precision_joint")
FACTORIAL=tuple(f"C{i}_{b}" for i in (2,3,4) for b in BITS)+C1+("A22_precision","A6_mlp","A23_joint","A26_prox_ridge")
FAMILIES=("A2_multisource","A5_spherical","A6_mlp","A17_margin","A18_kernel",
          "A19_bayes_diag","A22_precision","A23_joint","A24_lowrank","A26_prox_ridge")+C1+tuple(f"C{i}_{b}" for i in (2,3,4) for b in BITS)
SCALES=(.25,.5,1.)
CANDIDATES=[("raw",0.)]+[(f,s) for f in FAMILIES for s in SCALES]
BGRID=prev.BGRID
BFAMILIES=prev.BFAMILIES

def precision(c,bank,text=None):
    p=c["raw"]
    if text is None:
        text=c["aligned"]
    pv=1/bank.noise_for(c); pt=.5/bank.text_risk; ph=.5/bank.visual_risk
    return unit((pv*p+pt*text+ph*c["visual"])/(pv+pt+ph))

class Residual(nn.Module):
    """Identical parameterization for all four C1 training arms.
    The input starting state is explicit; all other conditions unchanged.
    Learns a correction from that state, not an added old MLP prediction.
    """
    def __init__(self,d,width,steps,prior,joint):
        super().__init__()
        self.net=Transfer(d,width,"A6_mlp",steps)
        self.prior=prior
        self.joint=joint

    def forward(self,c,bank):
        p=precision(c,bank) if self.prior else c["raw"]
        return unit(p+self.net.velocity(p,0.,c))

def train_nets(pools,fit,t,desc,mask,tau,trace,args,seed):
    # Re-run exact A18-A26 analytic fitting and learned controls.
    nets,rows=prev.train_nets(pools,fit,t,desc,mask,tau,trace,args,seed)
    bank=nets["analytic"]
    # Four matched initializations and identical episode draws for C1.
    torch.manual_seed(seed+8101)
    d=t.shape[1]
    models={f:Residual(d,args.width,args.steps,"precision" in f,"joint" in f).to(t.device) for f in C1}
    init=models[C1[0]].state_dict()
    for net in models.values():
        net.load_state_dict(init)
    opts={f:torch.optim.AdamW(n.parameters(),lr=args.lr,weight_decay=1e-4) for f,n in models.items()}
    means={c:unit(pools[c].mean(0,keepdim=True))[0] for c in fit}
    g=torch.Generator().manual_seed(seed+137)
    for step in range(args.train_steps):
        order=torch.randperm(len(fit),generator=g).tolist()
        n=min(args.episode_way,len(fit)-2)
        ids=[fit[i] for i in order[:n]]
        old=[fit[i] for i in order[n:]]
        support,ref,qq=prev.train_sample(pools,ids,g)
        bv=torch.stack([means[i] for i in old])
        c=context(support,t[ids],desc[ids],mask[ids],bv,t[old],tau,trace,False)
        for f,net in models.items():
            opt=opts[f]; opt.zero_grad(set_to_none=True)
            p=net(c,bank)
            est=(p-ref).square().sum(1).mean()
            disc=prev.discrimination(p,qq,bv)
            loss=est+.5*disc if net.joint else est
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite C1 loss "+f)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%50==0 or step+1==args.train_steps:
                rows.append({"step":step+1,"method":f,"loss":float(loss.detach()),
                             "est":float(est.detach()),"disc":float(disc.detach())})
        if (step+1)%100==0:
            print("C1 matched residual training",step+1,"/",args.train_steps,flush=True)
    for net in models.values():
        net.eval()
    nets.update(models)
    return nets,rows

def c2(c,bank,bits):
    use_kernel,use_rank,use_gate=map(int,bits)
    p=c["raw"]
    # No-kernel direction is scalar reliability-weighted text prior.
    # Kernel-on uses learned residual direction. Gate is optional and
    # projection is last so the rank restriction is actually preserved.
    d=bank.correction(c) if use_kernel else c["rho"][:,None]*(c["aligned"]-p)
    d=tangent(p,d)
    if use_gate:
        noise=bank.noise_for(c)
        gate=noise/(noise+bank.text_risk)
        # Preserve average amplitude before applying coordinate gating;
        # isolates directional redistribution from global strength sweep.
        gate=(gate/gate.mean(1,keepdim=True).clamp_min(1e-6)).clamp(0,3.)
        d=d*gate
    if use_rank:
        d=(d@bank.basis)@bank.basis.T
    return unit(p+d)

def c3(c,bank,bits):
    select,attr,graph=map(int,bits)
    p=c["raw"]; bv=c["base_v"]; bt=c["base_t"]
    aligned=unit(bt+(bv-bt).mean(0,keepdim=True))
    desc=c["desc"]; valid=c["mask"]
    if attr:
        desc=unit(desc+(12*(desc@aligned.T)).softmax(-1)@(bv-aligned))
    if select:
        sim=(desc*p[:,None]).sum(-1).masked_fill(~valid,-float("inf"))
        keep=sim.topk(min(4,sim.shape[1]),dim=1).indices
        valid=torch.zeros_like(valid).scatter_(1,keep,True)&valid
        w=(12*sim.masked_fill(~valid,-float("inf"))).softmax(1)
    else:
        w=valid.float()/valid.sum(1,keepdim=True).clamp_min(1)
    text=unit(.5*c["aligned"]+.5*unit((w[...,None]*desc).sum(1)))
    if graph:
        v=torch.cat((bv,p)); ts=torch.cat((aligned,text))
        nb=len(bv)
        sim=.5*(v@v.T+ts@ts.T)
        sim.fill_diagonal_(-float("inf"))
        val,idx=sim[nb:].topk(min(8,len(v)-1),dim=1)
        a=(12*val).softmax(1)
        residual=v-ts
        fixed=residual[:nb]; initial=residual[nb:]; cur=initial
        for _ in range(3):
            cur=.5*initial+.5*(torch.cat((fixed,cur))[idx]*a[...,None]).sum(1)
        text=unit(text+cur)
    return precision(c,bank,text)

def c4(c,nets,bank,bits):
    prior,joint,ridge=map(int,bits)
    f="C1_"+("precision" if prior else "raw")+"_"+("joint" if joint else "reg")
    p=nets[f](c,bank)
    if ridge:
        # Closed-form proximal correction around the already calibrated
        # prototype, with the original five supports and base proxies.
        cc=dict(c); cc["raw"]=p
        p=prev.proximal_ridge(cc)
    return p

@torch.no_grad()
def all_candidates(c,nets,active=None):
    p=c["raw"]; bank=nets["analytic"]
    # Reuse the precise previous-round controls at full strength.
    old=prev.all_candidates(c,nets)
    h={f:old[(f,1.)] for f in FAMILIES if f.startswith("A")}
    h.update({f:nets[f](c,bank) for f in C1})
    for b in BITS:
        h["C2_"+b]=c2(c,bank,b)
        h["C3_"+b]=c3(c,bank,b)
        h["C4_"+b]=c4(c,nets,bank,b)
    out={("raw",0.):p}
    for f,s in CANDIDATES[1:]:
        if active is None or (f,s) in active:
            out[(f,s)]=expmap(p,s*logmap(p,h[f]))
    return out

def bname(b):
    return "%s_g%g_b%g"%b

def aff(p,p0,old,ob,c,qbar,b):
    mode,g,k=b
    zero=p.new_zeros(len(p))
    delta=(p-p0).mean(0,keepdim=True)
    if mode=="B0_none":
        return p,zero
    if mode=="B1_vector":
        return p-g*delta,zero
    if mode=="B2_scalar":
        return p,(-g*(delta@qbar)).expand_as(zero)
    if mode=="B3_reliability_scale":
        # Scale variation around base mean query score (not global offset).
        s=1+g*c["rho"]
        return p*s[:,None],(1-s)*(p@qbar)
    if mode=="B4_history_margin":
        # Use normalized old classifier weights as surrogate queries.
        # Only penalize increases in strongest current score vs raw anchor.
        probe=unit(old)
        oldmax=(probe@old.T+ob).max(1).values
        before=(probe@p0.T).max(1).values-oldmax
        after=(probe@p.T).max(1).values-oldmax
        # Protect near-boundary proxy probes more than easy old classes.
        weight=(before/.05).softmax(0)
        excess=((after-before).clamp_min(0)*weight).sum()
        return p,(-g*excess).expand_as(zero)
    if mode=="B5_affine":
        return p*g,((1-g)*(p@qbar)+k)
    raise ValueError(b)

def bkey(row):
    return row["b_family"],row["b_gamma"],row["b_bias"]

def akey(row):
    return row["family"],row["strength"]

def choose(rows):
    return max(rows,key=lambda r:(r["A_avg"],r["A_navg"],-abs(r["b_gamma"]),-abs(r["b_bias"]),-r["strength"]))

def aggregate2(rows):
    groups={}
    for r in rows:
        tag=(r["metric"],r["anchor"],akey(r),bkey(r))
        groups.setdefault(tag,[]).append(r)
    result=[]
    for (m,anchor,a,b),rr in groups.items():
        result.append({"metric":m,"anchor":anchor,"family":a[0],"strength":a[1],
            "b_family":b[0],"b_gamma":b[1],"b_bias":b[2],"episodes":len(rr),
            **{k:float(np.mean([r[k] for r in rr])) for k in ("A_base","A_navg","A_avg","Final_acc","H_avg","old_avg","current_avg")}})
    return result

@torch.no_grad()
def scan(pools,queries,fit,novel,t,desc,mask,nets,transforms,tau,tr,args,seed,configured,
         anchors=None,keys=None,details=False):
    """keys[m] is list of (A tuple,B tuple). No test queries enter selection."""
    g=torch.Generator().manual_seed(seed)
    nb=len(fit)
    bv=torch.stack([unit(pools[c].mean(0,keepdim=True))[0] for c in fit])
    bx=torch.cat([pools[c] for c in fit])
    qbars={m:unit(bx@W).mean(0) for m,W in transforms.items()}
    bq=torch.cat([queries[c] for c in fit])
    by=torch.cat([torch.full((len(queries[c]),),i,device=t.device,dtype=torch.long) for i,c in enumerate(fit)])
    rows,geo=[],[]
    grid=sorted(set((0.,.25,.5,.75,1.,configured)))
    for ep in range(args.val_episodes):
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        groups=[order[i:i+args.episode_way] for i in range(0,len(order),args.episode_way)]
        qs,ys=bq,by
        banks,traj,extras={},{},{}
        for m,W in transforms.items():
            bs=grid if anchors is None else (anchors[m],)
            ab=[(("raw",0.),BGRID[0])] if anchors is None else keys[m]
            for beta in bs:
                for a,b in ab:
                    p=weights(fusion(t[fit],bv,beta),W)
                    tag=(m,beta,a,b)
                    banks[tag]=(p,p.new_zeros(len(p)))
                    traj[tag]=[100*float(((unit(qs@W)@p.T).argmax(1)==ys).float().mean())]
                    extras[tag]=[]
        start=nb
        for session,ids in enumerate(groups,1):
            support,ref=sample_support(pools,ids,g)
            c=context(support,t[ids],desc[ids],mask[ids],bv,t[fit],tau,tr,anchors is not None)
            pp={("raw",0.):c["raw"]} if anchors is None else all_candidates(c,nets)
            qs=torch.cat((qs,*[queries[i] for i in ids]))
            ys=torch.cat((ys,*[torch.full((len(queries[i]),),start+j,device=t.device,dtype=torch.long) for j,i in enumerate(ids)]))
            cur=ys>=start
            for m,W in transforms.items():
                q=unit(qs@W)
                for tag,(old,ob) in list(banks.items()):
                    mm,beta,a,b=tag
                    if mm!=m:
                        continue
                    p=weights(fusion(t[ids],pp[a],beta),W)
                    p0=weights(fusion(t[ids],c["raw"],beta),W)
                    pc,bc=aff(p,p0,old,ob,c,qbars[m],b)
                    bank=torch.cat((old,pc)); bias=torch.cat((ob,bc))
                    banks[tag]=(bank,bias)
                    s=q@bank.T+bias
                    pred=s.argmax(1)
                    acc=100*float((pred==ys).float().mean())
                    traj[tag].append(acc)
                    if anchors is None:
                        continue
                    rr=rates(pred,ys,nb,start)
                    hist=100*float((pred[~cur]==ys[~cur]).float().mean())
                    within=100*float((s[cur,start:].argmax(1)+start==ys[cur]).float().mean())
                    extras[tag].append((rr["harmonic_acc"],hist,rr["current_acc"]))
                    if details:
                        move=pp[a]-c["raw"]; h=ref-c["raw"]
                        geo.append({"episode":ep,"session":session,"metric":m,"method":name(a),
                            "b_method":bname(b),"anchor":beta,"all_acc":acc,"within_current_acc":within,
                            "history_acc":hist,"error_before":float(h.square().sum(1).mean()),
                            "error_after":float((pp[a]-ref).square().sum(1).mean()),
                            "direction_cos":float((unit(move)*unit(h)).sum(1).mean()),
                            "bias_mean":float(bc.mean()),**rr})
            start+=len(ids)
        for (m,beta,a,b),acc in traj.items():
            e=extras[(m,beta,a,b)]
            h,o,curr=np.mean(e,axis=0).tolist() if e else (0.,0.,0.)
            rows.append({"episode":ep,"metric":m,"anchor":beta,"family":a[0],"strength":a[1],
                "b_family":b[0],"b_gamma":b[1],"b_bias":b[2],"A_base":acc[0],
                "A_navg":float(np.mean(acc[1:])),"A_avg":float(np.mean(acc)),"Final_acc":acc[-1],
                "H_avg":h,"old_avg":o,"current_avg":curr})
    return rows,geo

def fit_round(x,y,t,desc,mask,args,seed,tau,beta,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[c] for c in fit])
    by=torch.cat([torch.full((len(pools[c]),),i,device=x.device,dtype=torch.long) for i,c in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    W={m:metric_transform(cov,m,args.ridge) for m in METRICS}
    nets,train_rows=train_nets(pools,fit,t,desc,mask,tau,tr,args,seed)
    write_csv(out/"train_loss.csv",train_rows)
    def evaluate(ids,offset,anchors=None,keys=None,details=False):
        return scan(pools,queries,fit,ids,t,desc,mask,nets,W,tau,tr,args,seed+offset,beta,anchors,keys,details)
    u,_=evaluate(sel,1001)
    ua=aggregate2(u)
    anchors={m:choose([r for r in ua if r["metric"]==m])["anchor"] for m in METRICS}
    ak={m:[(a,BGRID[0]) for a in CANDIDATES] for m in METRICS}
    ar,ag=evaluate(sel,2003,anchors,ak,True)
    av=aggregate2(ar)
    ach={m:{f:choose([r for r in av if r["metric"]==m and r["family"]==f])
        for f in ("raw",)+FAMILIES} for m in METRICS}
    # B strengths fitted on independent support draws, same selection classes;
    # A strengths remain fixed. Includes raw+B for direct calibration control.
    bk={m:[(akey(a),b) for a in ach[m].values() for b in BGRID] for m in METRICS}
    br,_=evaluate(sel,4009,anchors,bk)
    bv=aggregate2(br)
    choices={}
    official={}
    for m in METRICS:
        rr=[r for r in bv if r["metric"]==m]
        choices[m]={}
        # report each A alone, each A+B selected, and each B family globally
        for f in ("raw",)+FAMILIES:
            ff=[r for r in rr if r["family"]==f]
            choices[m]["A_"+f]=next(r for r in ff if r["b_family"]=="B0_none")
            choices[m]["AB_"+f]=choose(ff)
        for bf in BFAMILIES:
            choices[m]["B_"+bf]=choose([r for r in rr if r["b_family"]==bf])
        choices[m]["best_A"]=choose([r for r in rr if r["b_family"]=="B0_none"])
        choices[m]["best_AB"]=choose(rr)
        official[m]=list(dict.fromkeys((akey(r),bkey(r)) for r in choices[m].values()))
        # Also evaluate exact no-B counterpart for every selected AB/B arm.
        official[m]=list(dict.fromkeys(official[m]+[(a,BGRID[0]) for a,b in official[m]]+[((f,.5),BGRID[0]) for f in FACTORIAL]))
    final=choose([choices[m]["best_AB"] for m in METRICS])
    final_a=choose([choices[m]["best_A"] for m in METRICS])
    audit_rows,audit_geo=evaluate(audit,3007,anchors,official,True)
    for fname,r in (("anchor_selection",ua),("a_selection_episodes",ar),("a_selection_summary",av),
                   ("a_selection_geometry",ag),("b_selection_episodes",br),("b_selection_summary",bv),
                   ("audit_episodes",audit_rows),("audit_summary",aggregate2(audit_rows)),("audit_geometry",audit_geo)):
        write_csv(out/(fname+".csv"),r)
    meta={"fit_classes":fit,"selection_classes":sel,"audit_classes":audit,"anchors":anchors,
          "choices":choices,"final":final,"final_a":final_a,"parameters":{f:sum(p.numel() for p in n.parameters()) for f,n in nets.items()},
          "selection":"base class-disjoint; A first then optional B5; audit not used",
          "analytical_memory_bytes":sum(b.numel()*b.element_size() for b in nets["analytic"].buffers()),
          "factorial_fixed_strength":.5,
          "factorial_families":FACTORIAL,
          "module_bits":{"C2":["kernel","subspace","diagonal_gate"],"C3":["selection","attribute","graph"],"C4":["precision_start","joint_loss","ridge"]},
          "base_retrain":False,"novel_shot":5,"historical_affine_weights_frozen":True,
          "official_candidates":official,"ensemble":False}
    (out/"selected.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    torch.save({"models":{f:n.state_dict() for f,n in nets.items()},"metadata":meta,
        "width":args.width,"steps":args.steps},out/"transfer_base.pt")
    return nets,anchors,choices,official,final,final_a

def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg)
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)),encoding="utf-8")
    dm.num_base_shot=-1; dm.num_inc_shot=-1
    beta=float(cfg.DATASET.BETA); tau=float(cfg.TRAINER.BiMC.TAU)
    ts,ds,dys=[],[],[]
    histories={r:[] for r in range(args.repeats)}
    cov_banks,banks={},{}
    rows,moves=[],[]
    clock=time.time()
    for session,ids in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids); start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Non-contiguous class IDs")
        names=np.asarray(dm.class_names)[ids]
        with torch.no_grad():
            tf,_=model.inference_text_feature(names,dm.template,start)
            desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
            lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
            ts.append((1-lam)*tf.float()+lam*dp.float()); ds.append(desc.float()); dys.append(labels)
            t=torch.cat(ts)
            td,tm=desc_pack(torch.cat(ds),torch.cat(dys),range(len(t)),args.desc_limit)
            dataset=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
            if not session:
                x,y=encode_dataset(model,dataset,None,dm.train_batchsize_base,dm.num_workers,start)
                x=unit(x); y=y.to(x.device)
                base_stats=support_stats(x,ids,y)
                cov=pooled_within(base_stats)
                transforms={m:metric_transform(cov,m,args.ridge) for m in METRICS}
                qbars={m:unit(x@W).mean(0) for m,W in transforms.items()}
                bv=unit(base_stats["sum"]/base_stats["count"][:,None])
        if not session:
            nets,anchors,choices,official,final,final_a=fit_round(x,y,t,td,tm,args,seed,tau,beta,out)
            del x,y
        with torch.no_grad():
            zz,yy=[],[]
            for batch in dm.get_dataloader(session,source="test",mode="test"):
                image,target=model.parse_batch(batch)
                zz.append(unit(model.extract_img_feature(image).float()))
                yy.append(target.long().reshape(-1))
            z,targets=torch.cat(zz),torch.cat(yy)
            desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
            for rep in range(args.repeats):
                if not session:
                    st=base_stats
                else:
                    idx=support_indices(dataset,ids,5,seed,rep)
                    x,y=encode_dataset(model,dataset,idx,dm.train_batchsize_inc,dm.num_workers,start)
                    x=unit(x); y=y.to(x.device)
                    st=support_stats(x,ids,y)
                    if not bool((st["count"]==5).all()):
                        raise RuntimeError("Unexpected novel support count")
                    support=torch.stack([x[y==int(c)] for c in ids])
                    c=context(support,t[start:],td[start:],tm[start:],bv,t[:base],tau,cov.trace())
                    pp=all_candidates(c,nets)
                    del x,y,support
                histories[rep].append(st)
                stat=combine_stats(histories[rep]); raw=unit(stat["sum"]/stat["count"][:,None])
                v=calibrated_visual(raw,base,cfg,model)
                gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
                weighted=shrink_cov(total_cov(st),gamma)*len(ids)
                cov_banks[rep]=weighted if not session else cov_banks[rep]+weighted
                core=z@fusion(t,v,beta).T
                mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
                dagger=masked_ensemble(core,mgc,desc_score,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
                def record(n,s,m,**extra):
                    rows.append(eval_row(n,s,targets,base,start,session,rep,m,**extra))
                record("baseline_bimc",core,"cosine")
                record("baseline_bimc_dagger",dagger,"ensemble")
                record("baseline_visual_raw",z@raw.T,"cosine")
                record("baseline_text",z@unit(t).T,"cosine")
                for m,W in transforms.items():
                    anchor=anchors[m]; q=unit(z@W)
                    record("uniform_bimc_"+m,q@weights(fusion(t,v,anchor),W).T,m)
                    for a,b in official[m]:
                        key=(rep,m,a,b)
                        if not session:
                            p=weights(fusion(t,bv,anchor),W)
                            banks[key]=(p,p.new_zeros(len(p)))
                        else:
                            p=weights(fusion(t[start:],pp[a],anchor),W)
                            p0=weights(fusion(t[start:],c["raw"],anchor),W)
                            old,ob=banks[key]
                            pc,bc=aff(p,p0,old,ob,c,qbars[m],b)
                            banks[key]=(torch.cat((old,pc)),torch.cat((ob,bc)))
                            torch.testing.assert_close(banks[key][0][:start],old,atol=0,rtol=0)
                            torch.testing.assert_close(banks[key][1][:start],ob,atol=0,rtol=0)
                            d=p-p0; g=d.mean(0,keepdim=True)
                            moves.append({"session":session,"repeat":rep,"metric":m,"a_method":name(a),
                                "b_method":bname(b),"anchor":anchor,"raw_move_norm":float((pp[a]-c["raw"]).norm(dim=1).mean()),
                                "shared_fraction":float(g.square().sum()/d.square().sum(1).mean().clamp_min(1e-12)),
                                "bias_mean":float(bc.mean()),"weight_norm":float(pc.norm(dim=1).mean())})
                        w,bias=banks[key]
                        record(m+"_"+name(a)+"__"+bname(b),q@w.T+bias,m,anchor=anchor)
                    for label,r in choices[m].items():
                        w,bias=banks[(rep,m,akey(r),bkey(r))]
                        record("selected_"+m+"_"+label,q@w.T+bias,m,anchor=anchor)
                    for label,r in (("selected_final",final),("selected_final_a_only",final_a)):
                        if r["metric"]==m:
                            w,bias=banks[(rep,m,akey(r),bkey(r))]
                            record(label,q@w.T+bias,m,anchor=anchor)
                    if final["metric"]==m:
                        w,bias=banks[(rep,m,akey(final),BGRID[0])]
                        record("selected_final_matched_a_only",q@w.T+bias,m,anchor=anchor)
                if session:
                    del c,pp
                print("C1-C4 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
            del z,targets,zz,yy,desc_score,dataset
        write_csv(out/"accuracy.csv",rows)
        summary,agg=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary); write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"group_summary.csv",group_summary(rows))
        write_csv(out/"movement.csv",moves)
    write_factorial(out,rows)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)



def write_factorial(out,rows):
    """Formal matched fixed-strength factorial results, no selection on
    official tests. Effects averaged over all levels of the other factors.
    For each repeat first average all sessions, then report repeat mean/std.
    """
    grouped={}
    for r in rows:
        ex=r["experiment"]
        if "_s0.5__B0_none_g0_b0" not in ex:
            continue
        prefix=ex.split("_s0.5__")[0]
        metric=r["classifier_metric"]
        fam=prefix[len(metric)+1:]
        if fam not in FACTORIAL:
            continue
        grouped.setdefault((metric,fam,r["repeat"]),[]).append(r)
    per={}
    for (m,f,rep),rr in grouped.items():
        inc=[r for r in rr if r["session"]>0]
        per[m,f,rep]={"A_avg":float(np.mean([r["all_acc"] for r in rr])),
            "Final_acc":max(rr,key=lambda r:r["session"])["all_acc"],
            "H_avg":float(np.mean([r["harmonic_acc"] for r in inc])),
            "history_avg":float(np.mean([r["history_acc"] for r in inc])),
            "current_avg":float(np.mean([r["current_acc"] for r in inc]))}
    arms=[]
    for m,f in sorted(set((m,f) for m,f,_ in per)):
        vals=[v for (mm,ff,_),v in per.items() if (mm,ff)==(m,f)]
        arms.append({"metric":m,"family":f,"strength":.5,"repeats":len(vals),
            **{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}})
    effects=[]
    for m in METRICS:
        for j in (2,3,4):
            for rep in sorted(set(r for mm,_,r in per if mm==m)):
                if not all((m,f"C{j}_{b}",rep) in per for b in BITS):
                    continue
                for subset in ((0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)):
                    # Standard factorial contrast: mean positive sign
                    # minus mean negative sign. Interaction is contrast,
                    # not a claim of statistically significant synergy.
                    sign=lambda b:math.prod(1 if b[k]=="1" else -1 for k in subset)
                    vv={b:per[m,f"C{j}_{b}",rep] for b in BITS}
                    effects.append({"metric":m,"module":f"C{j}","repeat":rep,
                        "effect":"x".join(str(k+1) for k in subset),
                        **{k:sum(sign(b)*vv[b][k] for b in BITS)/4 for k in vv["000"]}})
    write_csv(out/"factorial_fixed.csv",arms)
    write_csv(out/"factorial_effects_per_repeat.csv",effects)

def self_test():
    torch.manual_seed(9)
    d=16
    x=unit(torch.randn(20*25,d)); y=torch.arange(20).repeat_interleave(25)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    tx=unit(torch.randn(20,d)); dx=unit(torch.randn(20,4,d)); mx=torch.ones(20,4,dtype=torch.bool)
    args=argparse.Namespace(val_episodes=1,episode_way=3,train_steps=3,width=32,steps=2,lr=.0003)
    nets,logs=train_nets(pools,fit,tx,dx,mx,16.,torch.tensor(.5),args,9)
    support,ref=sample_support(pools,sel,torch.Generator().manual_seed(1))
    bv=torch.stack([unit(pools[c].mean(0,keepdim=True))[0] for c in fit])
    c=context(support,tx[sel],dx[sel],mx[sel],bv,tx[fit],16.,torch.tensor(.5))
    pp=all_candidates(c,nets)
    assert len(pp)==len(CANDIDATES)
    for k,p in pp.items():
        assert torch.isfinite(p).all(),k
        torch.testing.assert_close(p.norm(dim=1),torch.ones(len(p)),atol=1e-5,rtol=1e-5)
    for b in BITS:
        if b[-1]=="0":
            f="C1_"+("precision" if b[0]=="1" else "raw")+"_"+("joint" if b[1]=="1" else "reg")
            torch.testing.assert_close(pp[("C4_"+b,.5)],pp[(f,.5)])
    W={m:torch.eye(d) for m in METRICS}
    keys={m:[(("raw",0.),BGRID[0])]+[((f,.5),BGRID[0]) for f in FACTORIAL] for m in METRICS}
    r,g=scan(pools,queries,fit,sel,tx,dx,mx,nets,W,16.,torch.tensor(.5),args,9,.65,
        {m:.25 for m in METRICS},keys,True)
    assert len(r)==2*(1+len(FACTORIAL)) and len(g)>0
    print("C1-C4 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--output",default="output/solution_c1_c4")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.episode_way,args.val_episodes,args.steps,args.desc_limit,args.width)<1 or args.width%4 or not 0<args.ridge<=1:
        p.error("Invalid settings (width divisible by 4)")
    run(args)

if __name__=="__main__":
    main()
