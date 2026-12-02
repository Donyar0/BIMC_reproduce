"""H-series: trainable representation and incremental decision optimization.

Frozen CLIP encoder, cached global features. H3 is embedding-level adaptive
description aggregation, NOT token prompt learning. H7 is an additional
episodic-vs-supervised visual adapter comparison, NOT backbone LoRA.
Real token prompts and backbone LoRA require separate image/token runs.

Fit/selection/audit disjoint base classes. All methods see the same 5-shot
draws. No test labels or queries used for fitting/selection. Historical
storage is class means, subspace bases and learned classifier weights.
"""
import argparse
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
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,write_csv,support_stats,combine_stats,pooled_within,
    support_indices,encode_dataset,total_cov,shrink_cov,covariance_scores,
    description_scores,masked_ensemble,group_summary,calibrated_visual,
    repeat_summary,rates,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_solution_a11_a17_b1_b5 import split_base,desc_pack,sample_support,context,eval_row
from scripts.eval_solution_d1_d8 import base_support,metric_bank,mix
from scripts import eval_solution_c1_c4 as cprev
from scripts import eval_solution_e1_e8 as eprev
from scripts import eval_solution_f1_f8 as fprev
from scripts import eval_solution_g1_g8 as gprev

MODES=("H1_visual","H2_dual","H3_desc","H4_residual","H7_supervised","H8_joint")
# Each key = (representation, calibration, decision). Fixed strengths,
# identical metrics. H4/H8 native calibration is compared with its off arm.
KEYS=[("identity","raw","cos"),("identity","C1","cos"),
      ("identity","C1","D4"),("identity","C1","D2D4"),
      ("identity","C1","G8D4"),("identity","C1","F6"),
      ("identity","C1","H5_noreplay"),("identity","C1","H5_replay"),
      ("identity","C1","H6_joint_head")]
for mode in MODES:
    for cal in ("raw","C1"):
        for dec in ("cos","D4","G8D4"):
            KEYS.append((mode,cal,dec))
    if mode in ("H4_residual","H8_joint"):
        for dec in ("cos","D4","G8D4"):
            KEYS.append((mode,"native",dec))
        KEYS.append((mode,"native","H5_replay"))
        KEYS.append((mode,"native","H6_joint_head"))
KEYS=tuple(KEYS)
ANCHORS=(0.,.25,.5,.75,1.)

class ResidualAdapter(nn.Module):
    def __init__(self,d,width):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,width),nn.GELU(),nn.Linear(width,d))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        p=unit(x)
        # residual bounded in L2, not dependent on raw CLIP norm
        r=self.net(p)
        return unit(p+.25*r/(1+r.norm(dim=-1,keepdim=True)))

class AdaptModel(nn.Module):
    def __init__(self,d,width,mode):
        super().__init__()
        self.mode=mode
        self.visual=ResidualAdapter(d,width)
        self.text=ResidualAdapter(d,width) if mode in ("H2_dual","H3_desc","H4_residual","H8_joint") else None
        self.attn=nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Linear(width,1)) if mode=="H3_desc" else None
        if self.attn is not None:
            nn.init.zeros_(self.attn[-1].weight); nn.init.zeros_(self.attn[-1].bias)
        self.cal=nn.Sequential(nn.Linear(3*d,width),nn.GELU(),nn.Linear(width,d)) if mode in ("H4_residual","H8_joint") else None
        if self.cal is not None:
            nn.init.zeros_(self.cal[-1].weight); nn.init.zeros_(self.cal[-1].bias)
    def v(self,x):
        return self.visual(x)
    def t(self,t,desc,mask):
        if self.text is None: return t
        p=self.text(t)
        if self.attn is None: return p
        logits=self.attn(desc).squeeze(-1)+4*(unit(desc)*unit(t)[:,None]).sum(-1)
        a=logits.masked_fill(~mask,-float("inf")).softmax(1)
        return unit(.5*p+.5*self.text((a[...,None]*desc).sum(1)))
    def correction(self,p,t):
        if self.cal is None: return p
        t=unit(t)
        r=self.cal(torch.cat((p,t,t-p),-1))
        r=r-(r*p).sum(-1,keepdim=True)*p
        return unit(p+.20*r/(1+r.norm(dim=-1,keepdim=True)))

def adapt_v(model,x):
    return x if model is None else model.v(x)

def adapt_t(model,t,desc,mask):
    return t if model is None else model.t(t,desc,mask)

def draw_episode(pools,fit,g,way,step):
    # Same draw for every arm, no reuse of query images as support or refs.
    order=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()]
    nnv=min(max(2,way),len(fit)-2)
    novel=order[:nnv]; old=order[nnv:]
    ss=[]; refs=[]; qq=[]; yy=[]
    for j,c in enumerate(old+novel):
        a=pools[c]
        ix=torch.randperm(len(a),generator=g).to(a.device)
        nq=min(8,len(a)-5); nr=min(32,len(a)-nq)
        ss.append(a[ix[nq:nq+5]])
        refs.append(a[ix[nq:nq+nr]])
        qq.append(a[ix[:nq]])
        yy.append(torch.full((nq,),j,device=a.device,dtype=torch.long))
    return old,novel,torch.stack(ss),refs,torch.cat(qq),torch.cat(yy)

def balanced_mean(loss,y,nb):
    return .5*(loss[y<nb].mean()+loss[y>=nb].mean())

def train_adapters(pools,fit,t,desc,mask,anchor,args,seed):
    d=t.shape[1]; models={}
    for mode in MODES:
        torch.manual_seed(seed+715)
        models[mode]=AdaptModel(d,args.adapter_width,mode).to(t.device)
    opts={k:torch.optim.AdamW(v.parameters(),lr=args.adapter_lr,weight_decay=1e-4) for k,v in models.items()}
    g=torch.Generator().manual_seed(seed+6182)
    logs=[]
    for step in range(args.adapter_steps):
        old,novel,ss,refs,qq,y=draw_episode(pools,fit,g,args.episode_way,step)
        ids=old+novel; nb=len(old)
        raw=unit(ss.mean(1)); rt=t[ids]
        # Complete fit-only class reference means; no query overlap.
        ref0=torch.stack([unit(r.mean(0,keepdim=True))[0] for r in refs])
        for mode,net in models.items():
            opt=opts[mode]; opt.zero_grad(set_to_none=True)
            qs=net.v(qq)
            av=unit(net.v(ss).mean(1))
            # Batched reference transformation, variable class sample counts.
            sizes=[len(r) for r in refs]
            rflat=net.v(torch.cat(refs))
            ar=torch.stack([unit(r.mean(0,keepdim=True))[0] for r in rflat.split(sizes)])
            at=net.t(rt,desc[ids],mask[ids])
            if mode=="H7_supervised":
                p=fusion(at,ar,anchor)
            else:
                nov=net.correction(av[nb:],at[nb:])
                p=fusion(at,torch.cat((ar[:nb],nov)),anchor)
            logits=30*qs@p.T
            ce=balanced_mean(F.cross_entropy(logits,y,reduction="none"),y,nb)
            # Keep original CLIP geometry as an explicit regularizer.
            preserve=(1-(qs*qq).sum(-1)).mean()
            loss=ce+args.preserve*preserve
            est=qs.new_zeros(()); margin=qs.new_zeros(())
            if net.cal is not None:
                est=(nov-ar[nb:].detach()).square().sum(-1).mean()
                loss=loss+.25*est
            if mode=="H8_joint":
                sc=logits/30
                own=sc.gather(1,y[:,None]).squeeze(1)
                cross=torch.where(y[:,None]<nb,torch.arange(len(ids),device=y.device)[None]>=nb,
                                  torch.arange(len(ids),device=y.device)[None]<nb)
                rival=sc.masked_fill(~cross,-float("inf")).max(1).values
                margin=balanced_mean(F.relu(.05+rival-own),y,nb)
                # Keep historical intra-group ranking of original classifier.
                refscore=qq[y<nb]@fusion(rt[:nb],ref0[:nb],anchor).T
                kd=F.kl_div(F.log_softmax(logits[y<nb,:nb],dim=1),
                            F.softmax(30*refscore,dim=1),reduction="batchmean")
                loss=loss+4*margin+.2*kd
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite "+mode)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
            if step%50==0 or step+1==args.adapter_steps:
                logs.append({"step":step+1,"method":mode,"loss":float(loss.detach()),
                             "ce":float(ce.detach()),"preserve":float(preserve.detach()),
                             "est":float(est.detach()),"margin":float(margin.detach())})
        if (step+1)%100==0: print("H adapter training",step+1,"/",args.adapter_steps,flush=True)
    for net in models.values():
        net.eval()
        for p in net.parameters(): p.requires_grad_(False)
    return models,logs

@torch.no_grad()
def base_means(pools,ids,models):
    out={}
    for name,model in (("identity",None),*models.items()):
        out[name]=torch.stack([unit(adapt_v(model,pools[i]).mean(0,keepdim=True))[0] for i in ids])
    return out

@torch.no_grad()
def add_priors(mbs,base_v,t):
    for mb in mbs.values():
        mb["gap"]=unit((unit(base_v@mb["W"])-unit(t@mb["W"])).mean(0,keepdim=True))[0]

@torch.no_grad()
def c1_targets(ss,raw,t,desc,mask,bv,bt,trace,tau,nets,is_base):
    if is_base: return raw
    c=context(ss,t,desc,mask,bv,bt,tau,trace,False)
    return mix(raw,nets["C1_precision_reg"](c,nets["analytic"]),.5)

@torch.no_grad()
def new_rep(ss,raw,c1,t,desc,mask,models,means,is_base):
    out={}
    for name,net in (("identity",None),*models.items()):
        sv=adapt_v(net,ss)
        av=means[name] if is_base else unit(sv.mean(1))
        # C1 residual transported to adapted space; identity equals old C1.
        cv=av if is_base else (c1 if net is None else unit(av+net.v(c1)-net.v(raw)))
        at=adapt_t(net,t,desc,mask)
        rr={"raw":av,"C1":cv}
        if name in ("H4_residual","H8_joint"):
            rr["native"]=av if is_base else net.correction(av,at)
        out[name]={"raw":av,"support":sv,"text":at,"p":rr}
    return out

@torch.no_grad()
def chunk(rep,mb,beta):
    W=mb["W"]
    raw=unit(rep["raw"]@W); sv=unit(rep["support"]@W)
    centered=sv-sv.mean(1,keepdim=True)
    _,sing,vh=torch.linalg.svd(centered,full_matrices=False)
    U=vh[:,:3].contiguous()
    center=(U*raw[:,None]).sum(-1)
    eig=sing[:,:3].square()/max(1,sv.shape[1]-1)
    result={"raw":raw,"U":U,"center":center,"eig":eig,
            "loo":fprev.loo_reliability(sv)}
    for cal,p in rep["p"].items(): result["p_"+cal]=weights(fusion(rep["text"],p,beta),W)
    return result

def append_bank(old,new):
    if old is None: return new
    if old.keys()!=new.keys(): raise ValueError("Bank schema changed")
    return {k:torch.cat((old[k],v),0) for k,v in new.items()}

def reconstruction(q,b,args):
    U=b["U"]; n,r,d=U.shape
    return torch.cat([.5*((a@U.reshape(n*r,d).T).reshape(len(a),n,r)-b["center"]).square().sum(-1)
                      for a in q.split(args.query_chunk)])

@torch.no_grad()
def replay_points(b,old_count):
    # Symmetric aggregate subspace samples, never original historical images.
    raw=b["raw"][:old_count]
    radius=b["eig"][:old_count].sqrt().clamp(.015,.20)
    v=b["U"][:old_count]*radius[...,None]
    return unit(torch.cat((raw[:,None],raw[:,None]+v,raw[:,None]-v),1))

@torch.enable_grad()
def optimize_head(bank,cal,old_head,sv,nb,kind,args):
    init=bank["p_"+cal]
    if nb==0: return init.clone()
    if old_head is None or len(old_head)!=nb: raise ValueError("Historical head length mismatch")
    initial=torch.cat((old_head,init[nb:])).detach()
    old=initial[:nb].detach()
    new=initial[nb:].detach().clone().requires_grad_(True)
    full=kind=="H6_joint_head"
    prev=old.clone().requires_grad_(True) if full else old
    opt=torch.optim.SGD([new,prev] if full else [new],lr=args.head_lr,momentum=.9)
    # The current five supports are the only real novel training data.
    qn=sv.flatten(0,1).detach()
    yn=torch.arange(nb,len(init),device=init.device).repeat_interleave(sv.shape[1])
    if kind!="H5_noreplay":
        ro=replay_points(bank,nb); qo=ro.flatten(0,1).detach()
        yo=torch.arange(nb,device=init.device).repeat_interleave(ro.shape[1])
        teacher=(30*qo@old.T).detach()
    for _ in range(args.head_steps):
        opt.zero_grad(set_to_none=True)
        head=unit(torch.cat((prev,new)))
        ns=30*qn@head.T
        loss=F.cross_entropy(ns,yn)+2*(head[nb:]-initial[nb:]).square().sum(1).mean()
        if kind!="H5_noreplay":
            os=30*qo@head.T
            loss=.5*(F.cross_entropy(ns,yn)+F.cross_entropy(os,yo))+2*(head[nb:]-initial[nb:]).square().sum(1).mean()
            if full:
                loss=loss+F.kl_div(F.log_softmax(os[:,:nb],1),F.softmax(teacher,1),reduction="batchmean")
                loss=loss+5*(head[:nb]-old).square().sum(1).mean()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite incremental head")
        loss.backward(); opt.step()
    return (unit(torch.cat((prev,new))) if full else torch.cat((old,unit(new)))).detach()

@torch.no_grad()
def update_banks(banks,heads,rep,mbs,anchors,nb,args,keys):
    needed={(a,b,c) for a,b,c in keys if c.startswith("H5") or c.startswith("H6")}
    for m,mb in mbs.items():
        for name,r in rep.items():
            key=(m,name)
            old=banks.get(key)
            banks[key]=append_bank(old,chunk(r,mb,anchors[m]))
            if old is not None:
                for field,v in old.items():
                    torch.testing.assert_close(banks[key][field][:nb],v,atol=0,rtol=0)
            for nn,cal,dec in needed:
                if nn!=name: continue
                hkey=(m,nn,cal,dec)
                heads[hkey]=optimize_head(banks[key],cal,heads.get(hkey),
                                         unit(r["support"]@mb["W"]),nb,dec,args)

@torch.no_grad()
def scores_for(z,models,banks,heads,mbs,args,keys):
    out={}
    for m,mb in mbs.items():
        for name,net in (("identity",None),*models.items()):
            kk=[(a,b,c) for a,b,c in keys if a==name]
            if not kk: continue
            q=unit(adapt_v(net,z)@mb["W"])
            b=banks[m,name]; rec=reconstruction(q,b,args)
            gap=mb["gap"]; qg=gprev.gap_remove(q,gap)
            qch=unit(q*mb["channel"])
            for key in kk:
                _,cal,dec=key
                p=b["p_"+cal]
                score=q@p.T
                if dec=="D4": score=score+.5*rec
                elif dec=="D2D4": score=.5*(score+qch@unit(p*mb["channel"]).T)+.5*rec
                elif dec=="G8D4": score=.5*(score+qg@gprev.gap_remove(p,gap).T)+.5*rec
                elif dec=="F6": score=score+.5*(.5+2*b["loo"]).clamp(.5,1.5)[None]*rec
                elif dec.startswith("H5") or dec.startswith("H6"):
                    score=q@heads[(m,)+key].T+.5*rec
                elif dec!="cos": raise ValueError(dec)
                out[(m,)+key]=score
    return out

@torch.no_grad()
def choose_anchors(pools,queries,fit,sel,t,mbs,beta,args,seed):
    # Reproduce ordinary random pseudo-incremental anchor scan, same seeds.
    g=torch.Generator().manual_seed(seed+1001)
    bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in fit])
    bq=torch.cat([queries[i] for i in fit])
    by=torch.cat([torch.full((len(queries[i]),),j,device=t.device,dtype=torch.long) for j,i in enumerate(fit)])
    rows=[]
    for ep in range(args.val_episodes):
        order=[sel[i] for i in torch.randperm(len(sel),generator=g).tolist()]
        groups=[order[i:i+args.episode_way] for i in range(0,len(order),args.episode_way)]
        grid=sorted(set((*ANCHORS,beta)))
        bank={}; traj={(m,a):[] for m in METRICS for a in grid}
        q=bq; y=by; start=0
        for session,ids in enumerate([fit]+groups):
            if not session: raw=bv
            else:
                ss,_=sample_support(pools,ids,g); raw=unit(ss.mean(1))
                q=torch.cat((q,*[queries[i] for i in ids]))
                y=torch.cat((y,*[torch.full((len(queries[i]),),start+j,device=t.device,dtype=torch.long) for j,i in enumerate(ids)]))
            for m,mb in mbs.items():
                q0=unit(q@mb["W"])
                for a in grid:
                    p=weights(fusion(t[ids],raw,a),mb["W"])
                    k=m,a
                    bank[k]=p if k not in bank else torch.cat((bank[k],p))
                    traj[k].append(100*float(((q0@bank[k].T).argmax(1)==y).float().mean()))
            start+=len(ids)
        for (m,a),v in traj.items():
            rows.append({"episode":ep,"metric":m,"anchor":a,"A_avg":float(np.mean(v)),"A_navg":float(np.mean(v[1:]))})
    agg=[]
    for m in METRICS:
        for a in grid:
            rr=[r for r in rows if r["metric"]==m and r["anchor"]==a]
            agg.append({"metric":m,"anchor":a,"A_avg":float(np.mean([r["A_avg"] for r in rr])),
                        "A_navg":float(np.mean([r["A_navg"] for r in rr]))})
    anchors={m:max([r for r in agg if r["metric"]==m],key=lambda r:(r["A_avg"],r["A_navg"]))["anchor"] for m in METRICS}
    return anchors,agg

def val_round(pools,queries,fit,novel,t,desc,mask,models,nets,mbs,anchors,trace,tau,args,seed):
    rows=[]
    for ep in range(max(3,args.val_episodes)):
        g=torch.Generator().manual_seed(seed+ep*1009)
        old=list(fit)
        mode=("random","hard","reduced_history")[ep%3]
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        way=args.episode_way
        if mode=="reduced_history":
            old=[fit[j] for j in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
            way=max(2,way//2)
        groups=fprev.semantic_groups(order,t,way) if mode=="hard" else [order[i:i+way] for i in range(0,len(order),way)]
        means=base_means(pools,old,models); bv=means["identity"]
        banks={}; heads={}; acc={}; harm={}; qs=[]; ys=[]; offset=0
        for session,ids in enumerate([old]+groups):
            if session==0: ss=base_support(pools,ids,seed+ep*1009+555); raw=bv
            else: ss,_=sample_support(pools,ids,g); raw=unit(ss.mean(1))
            c1=c1_targets(ss,raw,t[ids],desc[ids],mask[ids],bv,t[old],trace,tau,nets,not session)
            r=new_rep(ss,raw,c1,t[ids],desc[ids],mask[ids],models,means,not session)
            update_banks(banks,heads,r,mbs,anchors,offset,args,KEYS)
            qs.extend(queries[i] for i in ids)
            ys.extend(torch.full((len(queries[i]),),offset+j,device=t.device,dtype=torch.long) for j,i in enumerate(ids))
            z=torch.cat(qs); y=torch.cat(ys)
            for k,sc in scores_for(z,models,banks,heads,mbs,args,KEYS).items():
                pred=sc.argmax(1); a=100*float((pred==y).float().mean())
                acc.setdefault(k,[]).append(a)
                if session: harm.setdefault(k,[]).append(rates(pred,y,len(old),offset)["harmonic_acc"])
            offset+=len(ids)
        for k,a in acc.items():
            rows.append({"episode":ep,"scenario":mode,"metric":k[0],"adapter":k[1],"calibration":k[2],"decision":k[3],
                         "A_avg":float(np.mean(a)),"A_base":a[0],"Final_acc":a[-1],
                         "H_avg":float(np.mean(harm[k]))})
    return rows

def rowkey(r): return r["metric"],r["adapter"],r["calibration"],r["decision"]

def aggregate(rows):
    groups={}
    for r in rows: groups.setdefault(rowkey(r),[]).append(r)
    ref={(r["metric"],r["episode"]):r["A_avg"] for r in rows if rowkey(r)[1:]==("identity","C1","D4")}
    out=[]
    for k,rr in groups.items():
        gain=[r["A_avg"]-ref[k[0],r["episode"]] for r in rr]
        avg=float(np.mean([r["A_avg"] for r in rr]))
        out.append({"metric":k[0],"adapter":k[1],"calibration":k[2],"decision":k[3],
                    "A_avg":avg,"gain_std":float(np.std(gain)),"selection_score":avg-.5*float(np.std(gain)),
                    "A_base":float(np.mean([r["A_base"] for r in rr])),
                    "Final_acc":float(np.mean([r["Final_acc"] for r in rr])),
                    "H_avg":float(np.mean([r["H_avg"] for r in rr]))})
    return out

def fit_round(x,y,t,desc,mask,args,seed,tau,beta,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),j,device=x.device,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); trace=cov.trace()
    mbs=metric_bank(bx,by,range(len(fit)),cov,args,seed)
    bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in fit])
    add_priors(mbs,bv,t[fit])
    anchors,ar=choose_anchors(pools,queries,fit,sel,t,mbs,beta,args,seed)
    nets,clog=cprev.train_nets(pools,fit,t,desc,mask,tau,trace,args,seed)
    models,alog=train_adapters(pools,fit,t,desc,mask,anchors["whitened"],args,seed)
    val=val_round(pools,queries,fit,sel,t,desc,mask,models,nets,mbs,anchors,trace,tau,args,seed+2003)
    va=aggregate(val)
    chosen=max(va,key=lambda r:(r["selection_score"],r["H_avg"]))
    au=val_round(pools,queries,fit,audit,t,desc,mask,models,nets,mbs,anchors,trace,tau,args,seed+3007)
    for name,rr in (("anchor_selection",ar),("c1_train_loss",clog),("adapter_train_loss",alog),
                    ("selection_episodes",val),("selection_summary",va),("audit_episodes",au),("audit_summary",aggregate(au))):
        write_csv(out/(name+".csv"),rr)
    meta={"fit":fit,"selection":sel,"audit":audit,"anchors":anchors,"final":chosen,
          "candidate_keys":KEYS,"selection_rule":"mean pseudo A_avg - .5 paired gain std; audit untouched",
          "adapter_fit_classes_only":True,"old_head_updates_only_H6":True,
          "adapter_trainable_parameters":{k:sum(p.numel() for p in v.parameters()) for k,v in models.items()},
          "no_true_prompt_or_lora":True,"args":vars(args)}
    (out/"selected.json").write_text(json.dumps(meta,indent=2))
    torch.save({"adapters":{k:v.state_dict() for k,v in models.items()},
                "c1_models":{k:v.state_dict() for k,v in nets.items()},"meta":meta},out/"transfer_base.pt")
    return models,nets,anchors,rowkey(chosen)

def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    dm.num_base_shot=-1; dm.num_inc_shot=-1
    beta=float(cfg.DATASET.BETA); tau=float(cfg.TRAINER.BiMC.TAU)
    ts,ds,dys=[],[],[]; rows=[]
    histories={r:[] for r in range(args.repeats)}
    banks={r:{} for r in range(args.repeats)}; heads={r:{} for r in range(args.repeats)}
    cov_banks={}; clock=time.time()
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        if not np.array_equal(ids,np.arange(sum(len(a) for a in ts),sum(len(a) for a in ts)+len(ids))):
            raise RuntimeError("Noncontiguous IDs")
        names=np.asarray(dm.class_names)[ids]
        with torch.no_grad():
            tf,_=model.inference_text_feature(names,dm.template,start)
            desc,labels,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
            lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
            ts.append((1-lam)*tf.float()+lam*dp.float()); ds.append(desc.float()); dys.append(labels)
            t=torch.cat(ts); td,tm=desc_pack(torch.cat(ds),torch.cat(dys),range(len(t)),args.desc_limit)
            dataset=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
            if not session:
                x,y=encode_dataset(model,dataset,None,dm.train_batchsize_base,dm.num_workers,start)
                x=unit(x.float()); y=y.to(x.device)
                base_stats=support_stats(x,ids,y); cov=pooled_within(base_stats); trace=cov.trace()
                mbs=metric_bank(x,y,ids,cov,args,seed)
                bv=unit(base_stats["sum"]/base_stats["count"][:,None]); add_priors(mbs,bv,t)
                pool={int(i):x[y==int(i)] for i in ids}
                packs={r:base_support(pool,ids,seed+555+r*1009) for r in range(args.repeats)}
        if not session:
            models,nets,anchors,chosen=fit_round(x,y,t,td,tm,args,seed,tau,beta,out)
            means=base_means(pool,ids,models)
            # Refit is deliberately not done: adapter and C1 share fit split.
            del x,y,pool
        with torch.no_grad():
            zz=[]; yy=[]
            for batch in dm.get_dataloader(session,source="test",mode="test"):
                im,target=model.parse_batch(batch)
                zz.append(unit(model.extract_img_feature(im).float())); yy.append(target.long().reshape(-1))
            z=torch.cat(zz); targets=torch.cat(yy)
            dscore=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
            for rep in range(args.repeats):
                if not session: ss=packs.pop(rep); st=base_stats
                else:
                    ix=support_indices(dataset,ids,5,seed,rep)
                    x,y=encode_dataset(model,dataset,ix,dm.train_batchsize_inc,dm.num_workers,start)
                    x=unit(x.float()); y=y.to(x.device)
                    st=support_stats(x,ids,y)
                    if not bool((st["count"]==5).all()): raise RuntimeError("Invalid support count")
                    ss=torch.stack([x[y==int(i)] for i in ids]); del x,y
                raw=unit(st["sum"]/st["count"][:,None])
                c1=c1_targets(ss,raw,t[start:],td[start:],tm[start:],bv,t[:base],trace,tau,nets,not session)
                r=new_rep(ss,raw,c1,t[start:],td[start:],tm[start:],models,means,not session)
                update_banks(banks[rep],heads[rep],r,mbs,anchors,start,args,KEYS)
                del ss,r
                histories[rep].append(st)
                stat=combine_stats(histories[rep]); allraw=unit(stat["sum"]/stat["count"][:,None])
                v=calibrated_visual(allraw,base,cfg,model)
                core=z@fusion(t,v,beta).T
                gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
                weighted=shrink_cov(total_cov(st),gamma)*len(ids)
                cov_banks[rep]=weighted if not session else cov_banks[rep]+weighted
                mgc=covariance_scores(z,v,cov_banks[rep]/len(t))
                dagger=masked_ensemble(core,mgc,dscore,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
                def record(name,sc,m,**extra):
                    rows.append(eval_row(name,sc,targets,base,start,session,rep,m,**extra))
                record("baseline_bimc",core,"cosine"); record("baseline_bimc_dagger",dagger,"ensemble")
                for k,sc in scores_for(z,models,banks[rep],heads[rep],mbs,args,KEYS).items():
                    metric,adapter,cal,decision=k
                    record("_".join(k),sc,metric,adapter=adapter,calibration=cal,decision=decision)
                    if k==chosen: record("selected_final",sc,metric,adapter=adapter,calibration=cal,decision=decision)
                print("H session",session,"repeat",rep+1,"/",args.repeats,flush=True)
            del z,targets,zz,yy,dscore,dataset
        write_csv(out/"accuracy.csv",rows)
        sm,ag=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",sm); write_csv(out/"summary_across_repeats.csv",ag)
        write_csv(out/"group_summary.csv",group_summary(rows))
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(9); d=16
    x=unit(torch.randn(20*25,d)); y=torch.arange(20).repeat_interleave(25)
    t=unit(torch.randn(20,d)); desc=unit(torch.randn(20,4,d)); mask=torch.ones(20,4,dtype=torch.bool)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    args=argparse.Namespace(train_steps=3,adapter_steps=3,adapter_width=16,adapter_lr=.001,preserve=1.,
                           episode_way=3,val_episodes=3,width=32,steps=2,lr=.0003,ridge=.5,random_dim=32,
                           query_chunk=16,head_steps=2,head_lr=.02)
    bx=torch.cat([pools[i] for i in fit]); by=torch.cat([torch.full((len(pools[i]),),j,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    mb=metric_bank(bx,by,range(len(fit)),cov,args,9)
    bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in fit]); add_priors(mb,bv,t[fit])
    anchors,_=choose_anchors(pools,queries,fit,sel,t,mb,.65,args,9)
    nets,_=cprev.train_nets(pools,fit,t,desc,mask,16.,tr,args,9)
    models,_=train_adapters(pools,fit,t,desc,mask,anchors["whitened"],args,9)
    rr=val_round(pools,queries,fit,sel,t,desc,mask,models,nets,mb,anchors,tr,16.,args,9)
    assert len(rr)==3*2*len(KEYS)
    assert all(np.isfinite(r["A_avg"]) for r in rr)
    means=base_means(pools,fit,models)
    ss=base_support(pools,fit,9)
    r=new_rep(ss,bv,bv,t[fit],desc[fit],mask[fit],models,means,True)
    banks={}; heads={}; update_banks(banks,heads,r,mb,anchors,0,args,KEYS)
    old=heads["whitened","identity","C1","H5_replay"].clone()
    ss,_=sample_support(pools,sel,torch.Generator().manual_seed(2)); raw=unit(ss.mean(1))
    c1=c1_targets(ss,raw,t[sel],desc[sel],mask[sel],bv,t[fit],tr,16.,nets,False)
    r=new_rep(ss,raw,c1,t[sel],desc[sel],mask[sel],models,means,False)
    update_banks(banks,heads,r,mb,anchors,len(fit),args,KEYS)
    torch.testing.assert_close(heads["whitened","identity","C1","H5_replay"][:len(fit)],old,atol=1e-6,rtol=1e-6)
    q=unit(torch.randn(8,d))
    a=scores_for(q,models,banks,heads,mb,args,KEYS)
    b=scores_for(q[:1],models,banks,heads,mb,args,KEYS)
    for k in a:
        assert torch.isfinite(a[k]).all()
        torch.testing.assert_close(a[k][:1],b[k],atol=1e-5,rtol=1e-5)
    print("H1-H8 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--adapter_steps",type=int,default=600); p.add_argument("--adapter_width",type=int,default=128)
    p.add_argument("--adapter_lr",type=float,default=.001); p.add_argument("--preserve",type=float,default=1.)
    p.add_argument("--head_steps",type=int,default=20); p.add_argument("--head_lr",type=float,default=.02)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=6)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=.0003); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--random_dim",type=int,default=1024)
    p.add_argument("--query_chunk",type=int,default=512); p.add_argument("--output",default="output/solution_h1_h8")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.data_cfg or not args.train_cfg: p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.adapter_steps,args.adapter_width,args.head_steps,args.episode_way,args.val_episodes,args.width,args.steps,args.desc_limit,args.random_dim,args.query_chunk)<1 or args.width%4 or not 0<args.ridge<=1: p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
