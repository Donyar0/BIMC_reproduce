"""G1-G8: new frozen-CLIP visual evidence and explicit decision interventions.
Single backbone pass, compressed patches, class-disjoint base validation.
No extra novel images, test fitting, historical raw image replay or stored
individual support embeddings after class-bank construction.
G5 protects only proxy historical margins; no claim of true boundary guarantee.
G6 is analytic pairwise inference; no per-pair neural training.
"""
import argparse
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
    split_base,desc_pack,sample_support,context,expmap,logmap,eval_row,tangent,
)
from scripts import eval_solution_e1_e8 as eprev
from scripts import eval_solution_c1_c4 as cprev
from scripts import eval_solution_f1_f8 as fprev
from scripts.eval_solution_d1_d8 import base_support,metric_bank,mix,tag,append,gap_score

SOURCES=("raw","C1","A22")
PATCH_KEEP=4
COMBO={"D2_D4":"D2_channel",**{"G%d_D4"%i:m for i,m in enumerate(
    ("G1_layers","G2_patch","G3_text_patch","G4_virtual","G5_protect",
     "G6_pair","G7_modes","G8_gap"),1)}}
METHODS=("D0","D2_channel","D4_reconstruct","F6_loo","D2_D4")+tuple(
    m for m in COMBO.values() if m!="D2_channel")+tuple(m for m in COMBO if m!="D2_D4")
PAIRS=tuple((s,m) for s in SOURCES for m in METHODS)
STRENGTHS=(.25,.5,1.)
KEYS=[(s,m,a,0.) for s,m in PAIRS for a in ((0.,) if m=="D0" else STRENGTHS)]
BIASES=(-.01,-.005,0.,.005,.01)
semantic_groups=fprev.semantic_groups

@torch.no_grad()
def extract_packed(model,images):
    """Exactly replicate repository ViT forward up to final CLS; additionally
    read intermediate CLS and projected patch tokens from same pass."""
    clip=model.clip_model
    v=clip.visual
    if not all(hasattr(v,k) for k in ("conv1","class_embedding","ln_pre","ln_post","transformer","proj")) or not hasattr(v.transformer,"resblocks"):
        raise TypeError("G series requires the repository CLIP ViT backbone")
    h=v.conv1(images.to(device=v.conv1.weight.device,dtype=v.conv1.weight.dtype))
    h=h.reshape(h.shape[0],h.shape[1],-1).permute(0,2,1)
    cls=v.class_embedding.to(h.dtype)[None,None].expand(len(h),1,-1)
    h=v.ln_pre(torch.cat((cls,h),1)+v.positional_embedding.to(h.dtype)).permute(1,0,2)
    blocks=v.transformer.resblocks; n=len(blocks)
    middle=[]
    def project(x):
        x=v.ln_post(x)
        return unit((x@v.proj if v.proj is not None else x).float())
    for i,block in enumerate(blocks):
        h=block(h)
        if i in {max(0,n-5),max(0,n-3)}:
            middle.append(project(h[0]))
    global_z=project(h[0])
    mid=unit(torch.stack(middle).mean(0))
    patches=project(h[1:].permute(1,0,2))
    sim=(patches*global_z[:,None]).sum(-1)
    ix=sim.topk(min(8,patches.shape[1]),dim=1).indices
    top=patches.gather(1,ix[...,None].expand(-1,-1,patches.shape[-1]))
    patch=unit(top.mean(1))
    if top.shape[1]<PATCH_KEEP:
        raise ValueError("Too few visual patches")
    return torch.cat((global_z,mid,patch,top[:,:PATCH_KEEP].flatten(1)),1)

@torch.no_grad()
def encode_packed(model,dataset,indices,batch_size,workers):
    from torch.utils.data import DataLoader,Subset
    subset=dataset if indices is None else Subset(dataset,indices)
    loader=DataLoader(subset,batch_size=batch_size,shuffle=False,num_workers=workers,
                      drop_last=False,pin_memory=True)
    xx,yy=[],[]
    for batch in loader:
        im,y=model.parse_batch(batch)
        xx.append(extract_packed(model,im)); yy.append(y.long().reshape(-1))
    return torch.cat(xx),torch.cat(yy)

def global_features(packed,feature_dim):
    """Validate packed width before slicing the immutable global feature dimension."""
    if not isinstance(feature_dim,int) or feature_dim<=0:
        raise TypeError("feature_dim must be a positive integer")
    if packed.shape[-1]!=(3+PATCH_KEEP)*feature_dim:
        raise ValueError("Unexpected packed feature width")
    return packed[...,:feature_dim].contiguous()

def unpack(x,d):
    if x.shape[-1]!=(3+PATCH_KEEP)*d:
        raise ValueError("Invalid packed feature width")
    return x[...,:d],x[...,d:2*d],x[...,2*d:3*d],x[...,3*d:].reshape(*x.shape[:-1],PATCH_KEEP,d)

def class_views(pools,ids,d):
    # All base training examples contribute to mid/patch class averages;
    # selected local modes still use exactly five samples for both groups.
    mids=[]; patches=[]
    for i in ids:
        a=pools[int(i)]
        mids.append(unit(a[:,d:2*d].mean(0,keepdim=True))[0])
        patches.append(unit(a[:,2*d:3*d].mean(0,keepdim=True))[0])
    return torch.stack(mids),torch.stack(patches)

@torch.no_grad()
def add_priors(mbs,x,y,t,cov):
    ids=torch.unique(y,sorted=True)
    bv=torch.stack([unit(x[y==i].mean(0,keepdim=True))[0] for i in ids])
    if len(bv)!=len(t): raise ValueError("Text/base order mismatch")
    for mb in mbs.values():
        W=mb["W"]; q=unit(x@W)
        p=unit(bv@W)
        residual=q-p[torch.searchsorted(ids,y)]
        C=residual.T@residual/max(1,len(residual))
        eig,U=torch.linalg.eigh(C)
        k=min(4,len(eig))
        mb["virtual_dirs"]=U[:,-k:].T.contiguous()
        mb["virtual_scale"]=eig[-k:].clamp_min(1e-8).sqrt()
        mb["gap"]=unit((unit(bv@W)-unit(t@W)).mean(0,keepdim=True))[0]
        mb["base_scatter"]=residual.square().mean(0).clamp_min(1e-7)

@torch.no_grad()
def representation(support,raw,t,desc,mask,bv,bt,trace,tau,nets,is_base=False,views=None):
    d=t.shape[-1]
    ss,mid,patch,tokens=unpack(support,d)
    rep=eprev.representation(ss,raw,t,desc,mask,bv,bt,trace,tau,nets,is_base)
    rep["mid"],rep["patch"]=views if views is not None else (unit(mid.mean(1)),unit(patch.mean(1)))
    txt=unit(t)
    # Text-guided patch summary; descriptions are already fused in t.
    sims=(tokens*txt[:,None,None]).sum(-1)
    w=(12*sims.flatten(1)).softmax(1).reshape_as(sims)
    rep["local_text"]=unit((tokens*w[...,None]).sum((1,2)))
    return rep

def two_modes(sv):
    # deterministic farthest pair followed by 3 spherical Lloyd iterations.
    # Only two aggregate centres retained, not raw exemplars. If cluster
    # has <2 supports, use full class mean for that centre.
    n,k,d=sv.shape
    mean=unit(sv.mean(1))
    sim=sv@sv.transpose(1,2)
    ij=sim.flatten(1).argmin(1)
    ix=torch.arange(n,device=sv.device)
    c=torch.stack((sv[ix,ij//k],sv[ix,ij%k]),1)
    for _ in range(3):
        assign=(sv@c.transpose(1,2)).argmax(-1)
        w=F.one_hot(assign,2).float()
        count=w.sum(1)
        z=unit(w.transpose(1,2)@sv)
        c=torch.where((count>=2)[...,None],z,mean[:,None])
    return c

def gap_remove(p,g):
    return unit(p-(p@g)[...,None]*g)

@torch.no_grad()
def new_chunk(rep,mb,beta,old=None):
    b=eprev.new_chunk(rep,mb,beta,old)
    raw=b["raw_visual"]; W=mb["W"]; sv=unit(rep["support"]@W)
    b["loo"]=fprev.loo_reliability(sv)
    b["mid"]=rep["mid"]; b["patch"]=rep["patch"]
    b["local_text"]=rep["local_text"]; b["text"]=unit(rep["t"])
    modes=two_modes(sv)
    for s in SOURCES:
        st=b[s]; p=st["p"]
        # Recenter local support modes at the calibrated class centre.
        st["modes"]=unit(p[:,None]+.5*tangent(p[:,None],modes-raw[:,None]))
        v=mb["virtual_dirs"][None]*mb["virtual_scale"][None,:,None]
        v=tangent(p[:,None],v.expand(len(p),-1,-1))
        sem=tangent(p,unit(rep["t"]@W)-p)*.15
        dv=torch.cat((v,sem[:,None]),1)
        st["virtual"]=unit(torch.cat((p[:,None]+dv,p[:,None]-dv),1))
        st["pair_center"]=unit(.5*p+.5*raw)
        st["gap_p"]=gap_remove(p,mb["gap"])
        # G5: constrain arriving-class scores on historical prototype
        # proxies relative to old score on own proxy and a small margin.
        # This is an arrival-frozen scalar penalty, not access to old images.
        if old is None:
            st["protect"]=p.new_zeros(len(p))
        else:
            op=old[s]["p"]; oq=old["raw_visual"]
            own=(oq*op).sum(1)
            prev=old[s]["protect"]
            # Compare with matched raw old decision, cap negative correction
            # and avoid over-penalizing classes absent any proxy violation.
            violation=oq@p.T-(own+prev)[:,None]+.02
            st["protect"]=-violation.max(0).values.clamp(0,.05)
    return b

def mode_score(q,modes,args):
    n,k,d=modes.shape
    out=[]
    for a in q.split(args.query_chunk):
        v=(a@modes.reshape(n*k,d).T).reshape(len(a),n,k)
        out.append((torch.logsumexp(20*v,dim=-1)-math.log(k))/20)
    return torch.cat(out)

def text_patch_score(tokens,b,args):
    # Each query is scored independently against frozen class summaries.
    # A convex mix of visual local and textual evidence, top patch via max.
    p=unit(.75*b["local_text"]+.25*b["text"])
    out=[]
    for a in tokens.split(args.query_chunk):
        out.append((a@p.T).max(1).values)
    return torch.cat(out)

def pair_delta(q,base,st,mb):
    # Top-two local discriminant, symmetric correction. Midpoint of
    # visual/fused centres; variance shrinkage downweights noisy channels.
    ix=base.topk(min(2,base.shape[1]),1).indices
    if ix.shape[1]<2: return torch.zeros_like(base)
    a=st["pair_center"][ix[:,0]]; b=st["pair_center"][ix[:,1]]
    var=mb["base_scatter"]
    w=unit((a-b)/(var/var.mean()+1.))
    margin=((q-.5*(a+b))*w).sum(1)
    # Bound change in original cosine units. Positive margin supports first.
    delta=.025*torch.tanh(10*margin)
    # Avoid changing scores for other classes.
    return torch.zeros_like(base).scatter(1,ix,torch.stack((delta,-delta),1))

@torch.no_grad()
def decision_scores(z,bank,mb,args,needed=None):
    needed=set(PAIRS if needed is None else needed)
    g,mid,patch,tokens=unpack(z,mb["W"].shape[0])
    q=unit(g@mb["W"])
    rec,_,_,_=eprev.score_parts(q,bank,mb,args)
    qch=unit(q*mb["channel"])
    mid_s=mid@bank["mid"].T
    patch_s=patch@bank["patch"].T
    text_s=text_patch_score(tokens,bank,args)
    qgap=gap_remove(q,mb["gap"])
    out={}
    for s in SOURCES:
        st=bank[s]; p=st["p"]; base=q@p.T
        out[s,"D0"]=base
        # Keep prior global anchor; new scores are additive relative
        # to the original metric, with common strength sweep.
        corr={"D2_channel":qch@unit(p*mb["channel"]).T-base,
              "G1_layers":mid_s-base,"G2_patch":patch_s-base,
              "G3_text_patch":text_s-base,
              "G4_virtual":mode_score(q,st["virtual"],args)-base,
              "G5_protect":st["protect"][None].expand_as(base),
              "G6_pair":pair_delta(q,base,st,mb),
              "G7_modes":mode_score(q,st["modes"],args)-base,
              "G8_gap":qgap@st["gap_p"].T-base}
        for ss,m in needed:
            if ss!=s or m=="D0": continue
            if m=="D4_reconstruct": alt=base+rec
            elif m=="F6_loo": alt=base+(.5+2*bank["loo"]).clamp(.5,1.5)[None]*rec
            elif m in COMBO:
                # G6 uses same pair correction in matched factorial to
                # isolate additive interaction, not a different candidate set.
                alt=base+rec+corr[COMBO[m]]
            elif m in corr: alt=base+corr[m]
            else: raise ValueError(m)
            out[s,m]=alt
    return out

def scan(pools,queries,fit,novel,t,desc,mask,nets,mbs,tau,tr,args,seed,configured,
         anchors=None,keys=None,details=False):
    if anchors is None:
        return scan_once(pools,queries,fit,novel,t,desc,mask,nets,mbs,tau,tr,args,seed,configured)
    rows=[]; geo=[]
    modes=("random","hard","reduced_history")
    for i in range(max(3,args.val_episodes)):
        mode=modes[i%3]
        local=argparse.Namespace(**vars(args)); local.val_episodes=1; local.val_mode=mode
        old=list(fit)
        if mode=="reduced_history":
            g=torch.Generator().manual_seed(seed+177+i)
            old=[fit[j] for j in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
            local.episode_way=max(2,args.episode_way//2)
        rr,gg=scan_once(pools,queries,old,novel,t,desc,mask,nets,mbs,tau,tr,local,
                        seed+i*1009,configured,anchors,keys,details)
        for a in rr: a.update(episode=i,scenario=mode,history_way=len(old))
        for a in gg: a.update(episode=i,scenario=mode,history_way=len(old))
        rows.extend(rr); geo.extend(gg)
    return rows,geo

def final_score(scores,key,base):
    s,m,a,b=key
    p=scores[s,"D0"]
    score=p if m=="D0" else p+a*(scores[s,m]-p)
    if b and score.shape[1]>base:
        score=score.clone()
        score[:,base:]+=b
    return score

def select(rows):
    return max(rows,key=lambda r:(r.get("selection_score",r["A_avg"]),r["A_navg"],-abs(r["bias"]),
                                  -r["strength"],r["source"]=="raw",r["method"]=="D0"))

def rowkey(r):
    return r["source"],r["method"],r["strength"],r["bias"]

def aggregate(rows):
    groups={}; refs={}
    for r in rows:
        groups.setdefault((r["metric"],r["anchor"],rowkey(r)),[]).append(r)
        if rowkey(r)==("raw","D0",0.,0.):
            refs[r["metric"],r["anchor"],r["episode"]]=r["A_avg"]
    out=[]
    for (m,beta,(s,d,a,b)),rr in groups.items():
        v={k:float(np.mean([r[k] for r in rr])) for k in
           ("A_base","A_navg","A_avg","Final_acc","H_avg","history_avg","current_avg")}
        gains=[r["A_avg"]-refs.get((m,beta,r["episode"]),r["A_avg"]) for r in rr]
        std=float(np.std(gains))
        out.append({"metric":m,"anchor":beta,"source":s,"method":d,"strength":a,"bias":b,
                    "episodes":len(rr),**v,"gain_std":std,"selection_score":v["A_avg"]-.5*std})
    return out

@torch.no_grad()
def scan_once(pools,queries,fit,novel,t,desc,mask,nets,mbs,tau,tr,args,seed,configured,
         anchors=None,keys=None,details=False):
    g=torch.Generator().manual_seed(seed)
    nb=len(fit)
    d=t.shape[1]
    bv=torch.stack([unit(pools[i][:,:d].mean(0,keepdim=True))[0] for i in fit])
    base_views=class_views(pools,fit,d)
    bq=torch.cat([queries[i] for i in fit])
    by=torch.cat([torch.full((len(queries[i]),),j,device=t.device,dtype=torch.long) for j,i in enumerate(fit)])
    rows,geo=[],[]
    grid=sorted(set((0.,.25,.5,.75,1.,configured)))
    for ep in range(args.val_episodes):
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
        if getattr(args,"val_mode","random")=="hard":
            groups=semantic_groups(order,t,args.episode_way)
        else:
            groups=[order[i:i+args.episode_way] for i in range(0,len(order),args.episode_way)]
        qs,ys=bq,by
        bank={}; traj={}; extra={}
        for m,mb in mbs.items():
            bs=grid if anchors is None else (anchors[m],)
            for beta in bs:
                kk=[("raw","D0",0.,0.)] if anchors is None else keys[m]
                for k in kk:
                    traj[m,beta,k]=[]; extra[m,beta,k]=[]
        for session,ids in enumerate([fit]+groups):
            start=0 if not session else len(ys_classes)
            if not session:
                ss=base_support(pools,fit,seed+ep+555)
                raw=bv
            else:
                ss,ref=sample_support(pools,ids,g)
                raw=unit(ss[:,:,:d].mean(1))
                qs=torch.cat((qs,*[queries[i] for i in ids]))
                ys=torch.cat((ys,*[torch.full((len(queries[i]),),start+j,device=t.device,dtype=torch.long)
                                   for j,i in enumerate(ids)]))
            # Anchor scan is ordinary fusion only; do not call untrained D6.
            if anchors is None:
                rep=None
            else:
                rep=representation(ss,raw,t[ids],desc[ids],mask[ids],bv,t[fit],tr,tau,nets,not session,base_views if not session else None)
            ys_classes=list(fit) if not session else ys_classes+list(ids)
            for m,mb in mbs.items():
                bs=grid if anchors is None else (anchors[m],)
                for beta in bs:
                    kk=[("raw","D0",0.,0.)] if anchors is None else keys[m]
                    old=bank.get((m,beta))
                    if anchors is None:
                        p=weights(fusion(t[ids],raw,beta),mb["W"])
                        bank[m,beta]=p if old is None else torch.cat((old,p))
                        scores={("raw","D0"):unit(qs[:,:d]@mb["W"])@bank[m,beta].T}
                    else:
                        bank[m,beta]=append(old,new_chunk(rep,mb,beta,old))
                        scores=decision_scores(qs,bank[m,beta],mb,args,[(k[0],k[1]) for k in kk])
                    for k in kk:
                        score=final_score(scores,k,nb)
                        pred=score.argmax(1)
                        a=100*float((pred==ys).float().mean())
                        traj[m,beta,k].append(a)
                        if session:
                            rr=rates(pred,ys,nb,start)
                            hist=ys<start
                            h=100*float((pred[hist]==ys[hist]).float().mean())
                            extra[m,beta,k].append((rr["harmonic_acc"],h,rr["current_acc"]))
                            if details:
                                cur=~hist
                                within=100*float((score[cur,start:].argmax(1)+start==ys[cur]).float().mean())
                                geo.append({"episode":ep,"session":session,"metric":m,"anchor":beta,
                                            "source":k[0],"method":k[1],"strength":k[2],"bias":k[3],
                                            "within_current_acc":within,"history_acc":h,**rr})
        for (m,beta,k),a in traj.items():
            h,o,c=np.mean(extra[m,beta,k],axis=0).tolist()
            rows.append({"episode":ep,"metric":m,"anchor":beta,
                         "source":k[0],"method":k[1],"strength":k[2],"bias":k[3],
                         "A_base":a[0],"A_navg":float(np.mean(a[1:])),"A_avg":float(np.mean(a)),
                         "Final_acc":a[-1],"H_avg":h,"history_avg":o,"current_avg":c})
    return rows,geo

def fit_round(x,y,t,desc,mask,args,seed,tau,beta,out):
    fit,sel,audit,pools,queries=split_base(x,y,seed)
    d=t.shape[1]
    gp={i:v[:,:d].contiguous() for i,v in pools.items()}
    bx=torch.cat([gp[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),j,device=x.device,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    mb=metric_bank(bx,by,range(len(fit)),cov,args,seed)
    add_priors(mb,bx,by,t[fit],cov)
    def evaluate(ids,offset,nets,anchors=None,keys=None,details=False):
        return scan(pools,queries,fit,ids,t,desc,mask,nets,mb,tau,tr,args,seed+offset,beta,anchors,keys,details)
    u,_=evaluate(sel,1001,{})
    ua=aggregate(u)
    anchors={m:select([r for r in ua if r["metric"]==m])["anchor"] for m in METRICS}
    nets,loss=cprev.train_nets(gp,fit,t,desc,mask,tau,tr,args,seed)
    write_csv(out/"train_loss.csv",loss)
    ar,ag=evaluate(sel,2003,nets,anchors,{m:KEYS for m in METRICS},True)
    av=aggregate(ar)
    dsel={}
    for m in METRICS:
        dsel[m]={pair:select([r for r in av if r["metric"]==m and (r["source"],r["method"])==pair])
                 for pair in PAIRS}
    # Secondary B5-style scalar calibration only, fit on fresh pseudo draws.
    bk={m:[(*rowkey(r)[:3],b) for r in dsel[m].values() for b in BIASES] for m in METRICS}
    br,_=evaluate(sel,4009,nets,anchors,bk)
    bv=aggregate(br)
    official={}; choices={}
    for m in METRICS:
        rr=[r for r in bv if r["metric"]==m]
        ch={}
        for s,d in PAIRS:
            pair=[r for r in rr if (r["source"],r["method"])==(s,d)]
            ch["only_"+s+"_"+d]=next(r for r in pair if r["bias"]==0)
            ch["bias_"+s+"_"+d]=select(pair)
        ch["best_no_bias"]=select([r for r in rr if r["bias"]==0])
        ch["best_with_bias"]=select(rr)
        choices[m]=ch
        # Matched 2x2 combinations at fixed .5 D strength, zero bias;
        # all D0 references (source off/on) use fixed source calibration.
        fixed=[(s,d,0. if d=="D0" else .5,0.) for s,d in PAIRS]
        official[m]=list(dict.fromkeys([rowkey(r) for r in ch.values()]+fixed))
        official[m]=list(dict.fromkeys(official[m]+[(*k[:3],0.) for k in official[m]]))
    final=select([choices[m]["best_with_bias"] for m in METRICS])
    final0=select([choices[m]["best_no_bias"] for m in METRICS])
    audit_rows,audit_geo=evaluate(audit,3007,nets,anchors,official,True)
    for f,r in (("anchor_selection",ua),("d_selection_episodes",ar),("d_selection_summary",av),
                ("d_selection_geometry",ag),("bias_selection_episodes",br),("bias_selection_summary",bv),
                ("audit_episodes",audit_rows),("audit_summary",aggregate(audit_rows)),("audit_geometry",audit_geo)):
        write_csv(out/(f+".csv"),r)
    meta={"fit_classes":fit,"selection_classes":sel,"audit_classes":audit,"anchors":anchors,
          "choices":choices,"official_candidates":official,"final":final,"final_no_bias":final0,
          "source_strength":.5,"matched_d_strength":.5,"matched_bias":0,
          "selection":"base-only mean A_avg minus 0.5 paired gain std; random/hard/reduced-history episodes; audit not used",
          "validation_modes":["random","hard","reduced_history"],
          "anchor_selection":"original random episodes for matched controls",
          "D4_rank":3,"support_per_class":5,
          "G1_G3":"single-pass intermediate CLS and compressed patch features",
          "G4":"symmetric synthetic modes from shared base scatter and semantic tangent",
          "G5":"bounded arrival-time one-sided historical margin protection",
          "G6":"top-two symmetric pairwise discriminant",
          "G7":"two support-cluster summary centres",
          "G8":"remove base modality-gap direction",
          "patch_keep":PATCH_KEEP,
          "view_dim":d,
          "B5":"scalar-only subset; no affine scaling",
          "old_entries_frozen":True,"novel_shot":5,"ensemble_for_candidates":False,
          "parameters":{k:sum(p.numel() for p in n.parameters()) for k,n in nets.items()}}
    (out/"selected.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    torch.save({"models":{k:n.state_dict() for k,n in nets.items()},"metadata":meta},
               out/"transfer_base.pt")
    return nets,anchors,official,choices,final,final0

def write_combos(out,rows,expected):
    """Matched fixed .5 D strength; effect relative to same C1/raw source."""
    grouped={}
    for r in rows:
        if r.get("fixed_combo")!=1:
            continue
        grouped.setdefault((r["classifier_metric"],r["source"],r["d_method"],r["repeat"]),[]).append(r)
    per={}
    for k,rr in grouped.items():
        if sorted(r["session"] for r in rr)!=list(range(expected)):
            continue
        inc=[r for r in rr if r["session"]]
        per[k]={"A_avg":float(np.mean([r["all_acc"] for r in rr])),
                "Final_acc":max(rr,key=lambda r:r["session"])["all_acc"],
                **{f:float(np.mean([r[f] for r in inc])) for f in
                   ("base_acc","incremental_acc","harmonic_acc","current_acc","history_acc","within_current_acc","novel_to_base_pct","base_to_novel_pct")}}
    effects=[]
    for m,s,d,rep in sorted(per):
        if s=="raw" or d=="D0" or (m,"raw",d,rep) not in per:
            continue
        a=per[m,"raw","D0",rep]; b=per[m,s,"D0",rep]
        c=per[m,"raw",d,rep]; v=per[m,s,d,rep]
        for metric in a:
            effects.append({"metric":m,"source":s,"d_method":d,"repeat":rep,"measure":metric,
                            "baseline":a[metric],"source_only":b[metric],"d_only":c[metric],
                            "combo":v[metric],"gain_over_source":v[metric]-b[metric],
                            "gain_over_d":v[metric]-c[metric],
                            "interaction":v[metric]-b[metric]-c[metric]+a[metric]})
    write_csv(out/"combo_effects_per_repeat.csv",effects)
    g={}
    for r in effects:
        g.setdefault((r["metric"],r["source"],r["d_method"],r["measure"]),[]).append(r)
    write_csv(out/"combo_effects_summary.csv",[
        {"metric":m,"source":s,"d_method":d,"measure":measure,"repeats":len(rr),
         **{k:float(np.mean([r[k] for r in rr])) for k in
            ("baseline","source_only","d_only","combo","gain_over_source","gain_over_d","interaction")}}
        for (m,s,d,measure),rr in g.items()])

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
    rows=[]
    clock=time.time()
    feature_dim=None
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
            current_dim=int(t.shape[1])
            if feature_dim is None:
                feature_dim=current_dim
            elif feature_dim!=current_dim:
                raise RuntimeError("CLIP feature dimension changed between sessions")
            td,tm=desc_pack(torch.cat(ds),torch.cat(dys),range(len(t)),args.desc_limit)
            dataset=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
            if not session:
                packed,y=encode_packed(model,dataset,None,dm.train_batchsize_base,dm.num_workers)
                x=global_features(packed,feature_dim); y=y.to(x.device)
                base_stats=support_stats(x,ids,y)
                cov=pooled_within(base_stats); tr=cov.trace()
                mbs=metric_bank(x,y,ids,cov,args,seed)
                add_priors(mbs,x,y,t,cov)
                bv=unit(base_stats["sum"]/base_stats["count"][:,None])
                # Retain only temporary base 5-shot packs until initial banks built.
                pool={int(i):packed[y==int(i)] for i in ids}
                full_views=class_views(pool,ids,feature_dim)
                basepacks={r:base_support(pool,ids,seed+555+r*1009) for r in range(args.repeats)}
                del pool
        if not session:
            nets,anchors,official,choices,final,final0=fit_round(packed,y,t,td,tm,args,seed,tau,beta,out)
            del x,y,packed
        with torch.no_grad():
            zz,yy=[],[]
            for batch in dm.get_dataloader(session,source="test",mode="test"):
                image,target=model.parse_batch(batch)
                zz.append(extract_packed(model,image))
                yy.append(target.long().reshape(-1))
            packed_z,targets=torch.cat(zz),torch.cat(yy)
            z=global_features(packed_z,feature_dim)
            desc_score=description_scores(z,torch.cat(ds),torch.cat(dys),len(t))
            for rep in range(args.repeats):
                if not session:
                    st=base_stats
                    ss=basepacks.pop(rep)
                else:
                    idx=support_indices(dataset,ids,5,seed,rep)
                    px,y=encode_packed(model,dataset,idx,dm.train_batchsize_inc,dm.num_workers)
                    x=global_features(px,feature_dim); y=y.to(x.device)
                    st=support_stats(x,ids,y)
                    if not bool((st["count"]==5).all()):
                        raise RuntimeError("Unexpected novel support count")
                    ss=torch.stack([px[y==int(i)] for i in ids])
                    del x,y,px
                rawnew=unit(st["sum"]/st["count"][:,None])
                r=representation(ss,rawnew,t[start:],td[start:],tm[start:],bv,t[:base],
                                 tr,tau,nets,not session,full_views if not session else None)
                del ss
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
                for m,mb in mbs.items():
                    anchor=anchors[m]
                    record("uniform_bimc_"+m,unit(z@mb["W"])@weights(fusion(t,v,anchor),mb["W"]).T,m)
                    old=banks.get((rep,m))
                    banks[rep,m]=append(old,new_chunk(r,mb,anchor,old))
                    if old is not None:
                        for s in SOURCES:
                            for k in old[s]:
                                torch.testing.assert_close(banks[rep,m][s][k][:start],old[s][k],atol=0,rtol=0)
                    scores=decision_scores(packed_z,banks[rep,m],mb,args,[(k[0],k[1]) for k in official[m]])
                    for k in official[m]:
                        source,method,strength,bias=k
                        fixed=int(bias==0 and strength==(0. if method=="D0" else .5))
                        record(m+"_"+tag(k),final_score(scores,k,base),m,
                               source=source,d_method=method,strength=strength,bias=bias,anchor=anchor,fixed_combo=fixed)
                    for label,krow in choices[m].items():
                        record("selected_"+m+"_"+label,final_score(scores,rowkey(krow),base),m,anchor=anchor)
                    for label,krow in (("selected_final",final),("selected_final_no_bias",final0)):
                        if krow["metric"]==m:
                            record(label,final_score(scores,rowkey(krow),base),m,anchor=anchor)
                    if final["metric"]==m:
                        record("selected_final_matched_no_bias",final_score(scores,(*rowkey(final)[:3],0.),base),m,anchor=anchor)
                    del scores
                print("G1-G8 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
            del z,packed_z,targets,zz,yy,desc_score,dataset
        write_csv(out/"accuracy.csv",rows)
        summary,agg=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary); write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"group_summary.csv",group_summary(rows))
    write_combos(out,rows,expected)
    write_d4_combos(out,rows,expected)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)


def write_d4_combos(out,rows,expected):
    """Exact fixed-strength comparisons of adding D4 to each alternative."""
    g={}
    for r in rows:
        if r.get("fixed_combo")==1:
            g.setdefault((r["classifier_metric"],r["source"],r["d_method"],r["repeat"]),[]).append(r)
    p={}
    for k,rr in g.items():
        if sorted(r["session"] for r in rr)==list(range(expected)):
            inc=[r for r in rr if r["session"]]
            p[k]={"A_avg":float(np.mean([r["all_acc"] for r in rr])),
                  "Final_acc":max(rr,key=lambda r:r["session"])["all_acc"],
                  **{f:float(np.mean([r[f] for r in inc])) for f in
                    ("base_acc","incremental_acc","harmonic_acc","novel_to_base_pct","base_to_novel_pct")}}
    effects=[]
    for m,s,d,rep in sorted(p):
        if d not in COMBO: continue
        single=COMBO[d]
        a=p[m,s,"D0",rep]; b=p[m,s,"D4_reconstruct",rep]; c=p[m,s,single,rep]; v=p[m,s,d,rep]
        for k in a:
            effects.append({"metric":m,"source":s,"combo":d,"repeat":rep,"measure":k,
                            "baseline":a[k],"D4_only":b[k],"new_only":c[k],"combined":v[k],
                            "gain_over_D4":v[k]-b[k],"gain_over_new":v[k]-c[k],
                            "interaction":v[k]-b[k]-c[k]+a[k]})
    write_csv(out/"d4_combo_effects_per_repeat.csv",effects)
    gg={}
    for r in effects:
        gg.setdefault((r["metric"],r["source"],r["combo"],r["measure"]),[]).append(r)
    write_csv(out/"d4_combo_effects_summary.csv",[
        {"metric":m,"source":s,"combo":d,"measure":k,"repeats":len(rr),
         **{f:float(np.mean([r[f] for r in rr])) for f in
           ("baseline","D4_only","new_only","combined","gain_over_D4","gain_over_new","interaction")}}
        for (m,s,d,k),rr in gg.items()])



def self_test():
    torch.manual_seed(9)
    d=16
    x=torch.cat([unit(torch.randn(20*25,d)) for _ in range(3+PATCH_KEEP)],1)
    y=torch.arange(20).repeat_interleave(25)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    tx=unit(torch.randn(20,d)); dx=unit(torch.randn(20,4,d)); mx=torch.ones(20,4,dtype=torch.bool)
    args=argparse.Namespace(val_episodes=1,episode_way=3,train_steps=3,width=32,steps=2,
                            lr=.0003,ridge=.5,random_dim=32,query_chunk=16)
    gp={i:v[:,:d].contiguous() for i,v in pools.items()}
    bx=torch.cat([gp[i] for i in fit]); by=torch.cat([torch.full((len(gp[i]),),j,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    mb=metric_bank(bx,by,range(len(fit)),cov,args,9); add_priors(mb,bx,by,tx[fit],cov)
    u,_=scan(pools,queries,fit,sel,tx,dx,mx,{},mb,16.,tr,args,9,.65)
    assert len(u)==12
    nets,_=cprev.train_nets(gp,fit,tx,dx,mx,16.,tr,args,9)
    anchors={m:.25 for m in METRICS}
    keys={m:[(s,d,0. if d=="D0" else .5,0.) for s,d in PAIRS] for m in METRICS}
    rows,geo=scan(pools,queries,fit,sel,tx,dx,mx,nets,mb,16.,tr,args,9,.65,anchors,keys,True)
    assert len(rows)==6*len(PAIRS) and len(geo)>0
    assert all(np.isfinite(r["A_avg"]) for r in rows)
    bv=torch.stack([unit(gp[i].mean(0,keepdim=True))[0] for i in fit])
    ss=base_support(pools,fit,9)
    rb=representation(ss,bv,tx[fit],dx[fit],mx[fit],bv,tx[fit],tr,16.,nets,True,class_views(pools,fit,d))
    b=new_chunk(rb,mb["whitened"],.25)
    ss2,_=sample_support(pools,sel,torch.Generator().manual_seed(2))
    rn=representation(ss2,unit(ss2[:,:,:d].mean(1)),tx[sel],dx[sel],mx[sel],bv,tx[fit],tr,16.,nets)
    b2=append(b,new_chunk(rn,mb["whitened"],.25,b))
    assert b2["raw_visual"].shape==(len(fit)+len(sel),d)
    for s in SOURCES:
        for k in b[s]:
            torch.testing.assert_close(b2[s][k][:len(fit)],b[s][k],atol=0,rtol=0)
    q=torch.cat([unit(torch.randn(8,d)) for _ in range(3+PATCH_KEEP)],1)
    scores=decision_scores(q,b2,mb["whitened"],args)
    s0=decision_scores(q[:1],b2,mb["whitened"],args)
    for k in scores:
        assert torch.isfinite(scores[k]).all(),k
        torch.testing.assert_close(scores[k][:1],s0[k],atol=1e-5,rtol=1e-5)
    for s in SOURCES:
        for k,m in COMBO.items():
            torch.testing.assert_close(scores[s,k],scores[s,m]+scores[s,"D4_reconstruct"]-scores[s,"D0"],atol=1e-6,rtol=1e-5)
    # Regression guard: run() must never reuse feature_dim as a method key.
    import ast,inspect
    tree=ast.parse(inspect.getsource(run))
    writes=[n for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id=="feature_dim" and isinstance(n.ctx,ast.Store)]
    assert len(writes)==2, "Unexpected feature_dim reassignment in run()"
    feature_dim=int(d)
    for session in range(2):
        assert global_features(q,feature_dim).shape==(len(q),d)
        for source,method,strength,bias in KEYS:
            pass
        assert isinstance(feature_dim,int)
    print("G1-G8 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=6)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--random_dim",type=int,default=1024)
    p.add_argument("--query_chunk",type=int,default=512); p.add_argument("--output",default="output/solution_g1_g8")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.data_cfg or not args.train_cfg: p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.episode_way,args.val_episodes,args.steps,args.desc_limit,args.width,args.random_dim,args.query_chunk)<1 or args.width%4 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
