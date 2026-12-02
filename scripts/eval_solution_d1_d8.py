"""D1-D8: feature/decision interventions and matched E1/E2 combinations.

Adaptations, NOT reproductions of RanPAC, APE, TapNet, FRN, DeepEMD/PLOT,
SLCA, or RCLIP. No old raw-image replay, extra novel examples, test fitting
or test-set selection. Base FIT / selection / audit classes disjoint.
Each class bank entry is appended once. Query-dependent scores are
inductive (per query). D7 uses analytic class-balanced moment ridge,
not synthetic replay or SLCA's original classifier training.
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
    split_base,desc_pack,sample_support,context,expmap,logmap,eval_row,
)
from scripts import eval_solution_c1_c4 as cprev
from scripts import eval_solution_a18_a26 as aprev

SOURCES=("raw","C1","A22")
METHODS=("D0","D1_linear","D1_relu","D2_channel","D3_local",
         "D4_reconstruct","D5_attention","D5_ot","D6_dual",
         "D7_moment_ridge","D8_query_gate")
# D6_raw uses learned raw-start; D6_C1 uses precision-start. No duplicate
# A22+D6 arm, since its starting point would duplicate C1 precision-start.
PAIRS=tuple((s,m) for s in SOURCES for m in METHODS
            if not(s=="A22" and m=="D6_dual"))
STRENGTHS=(.25,.5,1.)
KEYS=[(s,m,a,0.) for s,m in PAIRS for a in ((0.,) if m=="D0" else STRENGTHS)]
BIASES=(-.01,-.005,0.,.005,.01)

def tag(k):
    s,m,a,b=k
    return "%s__%s_s%g_b%g"%(s,m,a,b)

def mix(p,target,a):
    return expmap(p,float(a)*logmap(p,target))

def base_support(pools,ids,seed):
    g=torch.Generator().manual_seed(seed)
    out=[]
    for c in ids:
        a=pools[c]
        if len(a)<5:
            raise ValueError("Need five support examples per class")
        idx=torch.randperm(len(a),generator=g)[:5].to(a.device)
        out.append(a[idx])
    return torch.stack(out)

@torch.no_grad()
def metric_bank(x,y,ids,cov,args,seed):
    """Frozen base-only metric / Fisher channels / moment statistics."""
    out={}
    for m in METRICS:
        W=metric_transform(cov,m,args.ridge)
        q=unit(x@W)
        mu=torch.stack([q[y==int(c)].mean(0) for c in ids])
        within=torch.stack([(q[y==int(c)]-mu[i]).square().mean(0)
                            for i,c in enumerate(ids)]).mean(0)
        between=(mu-mu.mean(0)).square().mean(0)
        fisher=between/(within+.1*within.mean().clamp_min(1e-8))
        k=max(1,len(fisher)//2)
        keep=fisher.topk(k).indices
        channel=torch.full_like(fisher,.25)
        channel[keep]=1.
        g=torch.Generator().manual_seed(seed+7601)
        R=torch.randn((len(fisher),args.random_dim),generator=g).to(x.device)/math.sqrt(len(fisher))
        out[m]={"W":W,"channel":channel,"R":R,
                "within":within.clamp_min(1e-7)}
    return out

def dual_loss(p,ref,qq,oq,oy,bt,bv,tt,mb,beta):
    W=mb["W"]
    bank=weights(fusion(torch.cat((bt,tt)),torch.cat((bv,p)),beta),W)
    x=torch.cat((oq,*qq))
    ny=torch.cat([torch.full((len(q),),len(bv)+i,device=x.device,dtype=torch.long)
                  for i,q in enumerate(qq)])
    logits=20.*(unit(x@W)@bank.T)
    # Equal total importance to old/new groups, independent of class count.
    ce=.5*(F.cross_entropy(logits[:len(oq)],oy)+F.cross_entropy(logits[len(oq):],ny))
    est=(p-ref).square().sum(1).mean()
    return est,ce

def train_dual(pools,fit,t,desc,mask,tau,trace,nets,mb,beta,args,seed):
    """D6: estimator + actual joint fused-classifier CE on fit-only
    pseudo query images. Same raw/precision-start architecture as C1.
    Old query examples excluded from their episode prototype.
    """
    torch.manual_seed(seed+8101)
    d=t.shape[1]
    raw=cprev.Residual(d,args.width,args.steps,False,False).to(t.device)
    prior=cprev.Residual(d,args.width,args.steps,True,False).to(t.device)
    prior.load_state_dict(raw.state_dict())
    models={"D6_raw":raw,"D6_C1":prior}
    opts={f:torch.optim.AdamW(n.parameters(),lr=args.lr,weight_decay=1e-4)
          for f,n in models.items()}
    g=torch.Generator().manual_seed(seed+137)
    og=torch.Generator().manual_seed(seed+1967)
    sums={i:pools[i].sum(0) for i in fit}
    rows=[]
    for step in range(args.train_steps):
        order=torch.randperm(len(fit),generator=g).tolist()
        n=min(args.episode_way,len(fit)-2)
        ids=[fit[i] for i in order[:n]]
        old=[fit[i] for i in order[n:]]
        support,ref,qq=aprev.train_sample(pools,ids,g)
        bv,oq,oy=[],[],[]
        for j,i in enumerate(old):
            a=pools[i]
            ix=torch.randperm(len(a),generator=og)[:2].to(a.device)
            query=a[ix]
            bv.append(unit((sums[i]-query.sum(0))[None])[0])
            oq.append(query)
            oy.append(torch.full((len(query),),j,device=t.device,dtype=torch.long))
        bv=torch.stack(bv); oq=torch.cat(oq); oy=torch.cat(oy)
        c=context(support,t[ids],desc[ids],mask[ids],bv,t[old],tau,trace,False)
        for f,net in models.items():
            opt=opts[f]; opt.zero_grad(set_to_none=True)
            p=net(c,nets["analytic"])
            est,ce=dual_loss(p,ref,qq,oq,oy,t[old],bv,t[ids],mb,beta)
            loss=est+.1*ce
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite D6 loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%50==0 or step+1==args.train_steps:
                rows.append({"step":step+1,"method":f,"loss":float(loss.detach()),
                             "est":float(est.detach()),"ce":float(ce.detach())})
        if (step+1)%100==0:
            print("D6 dual supervision",step+1,"/",args.train_steps,flush=True)
    for n in models.values():
        n.eval()
    nets.update(models)
    return rows

@torch.no_grad()
def ot_text(support,t,desc,mask,gap):
    """Balanced entropic transport with uniform valid token marginals.
    Compatibility-weighted barycenters avoid the constant uniform-marginal
    mean degeneracy. Matched row-softmax attention uses same weighting.
    Text directions brought toward visual space for matching only;
    aggregate original description embeddings for classification.
    """
    aligned=unit(desc+gap[:,None,:])
    sim=(support@aligned.transpose(1,2)).clamp(-1,1)
    valid=mask[:,None,:]
    logK=(sim/.08).masked_fill(~valid,-1e4)
    K=torch.exp(logK-logK.amax((1,2),keepdim=True))*valid
    a=torch.full_like(sim[:,:,0],1/support.shape[1])
    b=mask.float()/mask.sum(1,keepdim=True).clamp_min(1)
    v=b.clone()
    for _ in range(20):
        u=a/(K@v[:,:,None]).squeeze(-1).clamp_min(1e-12)
        v=b/(K.transpose(1,2)@u[:,:,None]).squeeze(-1).clamp_min(1e-12)
    plan=u[:,:,None]*K*v[:,None,:]
    attn=logK.softmax(-1)*a[:,:,None]
    # Same score-dependent weighting for OT and attention controls.
    quality=torch.exp((sim-1)*4)*valid
    def aggregate(plan):
        w=(plan*quality).sum(1)
        w=w/w.sum(1,keepdim=True).clamp_min(1e-12)
        return unit(.5*unit(t)+.5*unit((w[...,None]*desc).sum(1)))
    return aggregate(attn),aggregate(plan)

@torch.no_grad()
def representation(support,raw,t,desc,mask,bv,bt,trace,tau,nets,is_base=False):
    if is_base:
        p={s:raw for s in SOURCES}
        dual={"raw":raw,"C1":raw}
    else:
        c=context(support,t,desc,mask,bv,bt,tau,trace,False)
        bank=nets["analytic"]
        p={"raw":raw,
           "C1":mix(raw,nets["C1_precision_reg"](c,bank),.5),
           "A22":mix(raw,cprev.precision(c,bank),.5)}
        dual={"raw":mix(raw,nets["D6_raw"](c,bank),.5),
              "C1":mix(raw,nets["D6_C1"](c,bank),.5)}
    gap=(bv-unit(bt)).mean(0,keepdim=True)
    attn,ot=ot_text(support,t,desc,mask,gap)
    return {"p":p,"dual":dual,"raw":raw,"t":t,"attn":attn,"ot":ot,
            "support":support}

def local_weights(p,old):
    """Arrival-frozen local rival contrast. Old prototype bank unchanged."""
    bank=torch.cat((old,p)) if old is not None else p
    n=len(p); offset=len(bank)-n
    sim=p@bank.T
    i=torch.arange(n,device=p.device)
    sim[i,offset+i]=-float("inf")
    k=min(3,len(bank)-1)
    if k==0:
        return p
    rival=bank[sim.topk(k,dim=1).indices]
    axes=unit(p[:,None]-rival)
    return unit(p+.5*axes.mean(1))

def moment_weights(mu,old,within):
    """Class-balanced Gaussian-moment ridge with shared base diagonal
    within-class variance; no synthetic samples, no old weight update."""
    allmu=torch.cat((old,mu)) if old is not None else mu
    G=allmu.T@allmu
    G.diagonal().add_(len(allmu)*within+.5)
    return unit(torch.linalg.solve(G,mu.T).T)

@torch.no_grad()
def new_chunk(rep,mb,beta,old=None):
    W=mb["W"]
    raw=unit(rep["raw"]@W)
    sv=unit(rep["support"]@W)
    # Equal rank and support count in both stages. Store only bases and
    # projected centre; never retain actual support feature vectors.
    centered=sv-sv.mean(1,keepdim=True)
    _,_,vh=torch.linalg.svd(centered,full_matrices=False)
    U=vh[:,:min(3,vh.shape[1]-1)].contiguous()
    center=(U*raw[:,None]).sum(-1)
    result={"raw_visual":raw,"U":U,"center":center}
    for s in SOURCES:
        p=weights(fusion(rep["t"],rep["p"][s],beta),W)
        ov=old[s]["p"] if old is not None else None
        state={"p":p,"vis":unit(rep["p"][s]@W),"txt":unit(rep["t"]@W),
               "local":local_weights(p,ov),
               "attn":weights(fusion(rep["attn"],rep["p"][s],beta),W),
               "ot":weights(fusion(rep["ot"],rep["p"][s],beta),W),
               "moment":moment_weights(raw,old["raw_visual"] if old is not None else None,mb["within"])}
        if s in rep["dual"]:
            state["dual"]=weights(fusion(rep["t"],rep["dual"][s],beta),W)
        result[s]=state
    return result

def append(old,new):
    if not torch.is_tensor(new["raw_visual"]) or not isinstance(new["raw"],dict):
        raise TypeError("Invalid bank schema: raw_visual must be a tensor and raw a source dictionary")
    if old is None:
        return new
    if old.keys()!=new.keys():
        raise ValueError("Bank schema changed between sessions")
    out={}
    for k,v in new.items():
        if isinstance(v,dict):
            out[k]={kk:torch.cat((old[k][kk],vv)) for kk,vv in v.items()}
        else:
            out[k]=torch.cat((old[k],v))
    # Appended storage is immutable in later sessions.
    return out

def gap_score(s):
    if s.shape[1]<2:
        return torch.zeros_like(s[:,0])
    top=s.topk(2,dim=1).values
    return top[:,0]-top[:,1]

@torch.no_grad()
def decision_scores(z,bank,mb,args,needed=None):
    """Generate score alternatives per source, with common query cache.
    D4 and D8 are per-query decisions; no query-to-query communication."""
    needed=set(PAIRS if needed is None else needed)
    q=unit(z@mb["W"])
    R=mb["R"]
    linear=any(m=="D1_linear" for _,m in needed)
    relu=any(m=="D1_relu" for _,m in needed)
    h=q@R if linear or relu else None
    qlin=unit(h) if linear else None
    qrelu=unit(h.relu()) if relu else None
    channel=mb["channel"]
    qch=unit(q*channel) if any(m=="D2_channel" for _,m in needed) else None
    recon=None
    if any(m=="D4_reconstruct" for _,m in needed):
        U=bank["U"]
        n,r,d=U.shape
        chunks=[]
        for part in q.split(args.query_chunk):
            projected=(part@U.reshape(n*r,d).T).reshape(len(part),n,r)
            # Reduction of squared centred reconstruction error explained
            # by each equal-rank local subspace; .5 converts to cosine units.
            chunks.append(.5*(projected-bank["center"]).square().sum(-1))
        recon=torch.cat(chunks)
    out={}
    for s in SOURCES:
        st=bank[s]
        p=st["p"]
        base=q@p.T
        out[s,"D0"]=base
        for ss,m in needed:
            if ss!=s or m=="D0":
                continue
            if m=="D1_linear":
                alt=qlin@unit(p@R).T
            elif m=="D1_relu":
                alt=qrelu@unit((p@R).relu()).T
            elif m=="D2_channel":
                alt=qch@unit(p*channel).T
            elif m=="D3_local":
                alt=q@st["local"].T
            elif m=="D4_reconstruct":
                alt=base+recon
            elif m=="D5_attention":
                alt=q@st["attn"].T
            elif m=="D5_ot":
                alt=q@st["ot"].T
            elif m=="D6_dual":
                alt=q@st["dual"].T
            elif m=="D7_moment_ridge":
                alt=q@st["moment"].T
            elif m=="D8_query_gate":
                v=q@st["vis"].T; t=q@st["txt"].T
                alpha=((gap_score(v)-gap_score(t))/.05).sigmoid()[:,None]
                alt=alpha*v+(1-alpha)*t
            else:
                raise ValueError(m)
            out[s,m]=alt
    return out

def final_score(scores,key,base):
    s,m,a,b=key
    p=scores[s,"D0"]
    score=p if m=="D0" else p+a*(scores[s,m]-p)
    if b and score.shape[1]>base:
        score=score.clone()
        score[:,base:]+=b
    return score

def select(rows):
    return max(rows,key=lambda r:(r["A_avg"],r["A_navg"],-abs(r["bias"]),
                                  -r["strength"],r["source"]=="raw",r["method"]=="D0"))

def rowkey(r):
    return r["source"],r["method"],r["strength"],r["bias"]

def aggregate(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["metric"],r["anchor"],rowkey(r)),[]).append(r)
    return [{"metric":m,"anchor":beta,"source":s,"method":d,"strength":a,"bias":b,
             "episodes":len(rr),**{k:float(np.mean([r[k] for r in rr]))
              for k in ("A_base","A_navg","A_avg","Final_acc","H_avg","history_avg","current_avg")}}
            for (m,beta,(s,d,a,b)),rr in groups.items()]

@torch.no_grad()
def scan(pools,queries,fit,novel,t,desc,mask,nets,mbs,tau,tr,args,seed,configured,
         anchors=None,keys=None,details=False):
    g=torch.Generator().manual_seed(seed)
    nb=len(fit)
    bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in fit])
    bq=torch.cat([queries[i] for i in fit])
    by=torch.cat([torch.full((len(queries[i]),),j,device=t.device,dtype=torch.long) for j,i in enumerate(fit)])
    rows,geo=[],[]
    grid=sorted(set((0.,.25,.5,.75,1.,configured)))
    for ep in range(args.val_episodes):
        order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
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
                raw=unit(ss.mean(1))
                qs=torch.cat((qs,*[queries[i] for i in ids]))
                ys=torch.cat((ys,*[torch.full((len(queries[i]),),start+j,device=t.device,dtype=torch.long)
                                   for j,i in enumerate(ids)]))
            # Anchor scan is ordinary fusion only; do not call untrained D6.
            if anchors is None:
                rep=None
            else:
                rep=representation(ss,raw,t[ids],desc[ids],mask[ids],bv,t[fit],tr,tau,nets,not session)
            ys_classes=list(fit) if not session else ys_classes+list(ids)
            for m,mb in mbs.items():
                bs=grid if anchors is None else (anchors[m],)
                for beta in bs:
                    kk=[("raw","D0",0.,0.)] if anchors is None else keys[m]
                    old=bank.get((m,beta))
                    if anchors is None:
                        p=weights(fusion(t[ids],raw,beta),mb["W"])
                        bank[m,beta]=p if old is None else torch.cat((old,p))
                        scores={("raw","D0"):unit(qs@mb["W"])@bank[m,beta].T}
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
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),j,device=x.device,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    mb=metric_bank(bx,by,range(len(fit)),cov,args,seed)
    def evaluate(ids,offset,nets,anchors=None,keys=None,details=False):
        return scan(pools,queries,fit,ids,t,desc,mask,nets,mb,tau,tr,args,seed+offset,beta,anchors,keys,details)
    u,_=evaluate(sel,1001,{})
    ua=aggregate(u)
    anchors={m:select([r for r in ua if r["metric"]==m])["anchor"] for m in METRICS}
    nets,loss=cprev.train_nets(pools,fit,t,desc,mask,tau,tr,args,seed)
    loss+=train_dual(pools,fit,t,desc,mask,tau,tr,nets,mb["whitened"],anchors["whitened"],args,seed)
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
          "selection":"base class-disjoint A_avg; audit not used",
          "D6_training_metric":"whitened","D6_training_anchor":anchors["whitened"],
          "D6_loss":"reference MSE + 0.1 class-balanced joint CE",
          "D4_rank":3,"D4_D5_support_per_class":5,"random_dim":args.random_dim,
          "D7":"class-balanced moment ridge; no synthetic replay",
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
                cov=pooled_within(base_stats); tr=cov.trace()
                mbs=metric_bank(x,y,ids,cov,args,seed)
                bv=unit(base_stats["sum"]/base_stats["count"][:,None])
                # Retain only temporary base 5-shot packs until initial banks built.
                pool={int(i):x[y==int(i)] for i in ids}
                basepacks={r:base_support(pool,ids,seed+555+r*1009) for r in range(args.repeats)}
                del pool
        if not session:
            nets,anchors,official,choices,final,final0=fit_round(x,y,t,td,tm,args,seed,tau,beta,out)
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
                    ss=basepacks.pop(rep)
                else:
                    idx=support_indices(dataset,ids,5,seed,rep)
                    x,y=encode_dataset(model,dataset,idx,dm.train_batchsize_inc,dm.num_workers,start)
                    x=unit(x); y=y.to(x.device)
                    st=support_stats(x,ids,y)
                    if not bool((st["count"]==5).all()):
                        raise RuntimeError("Unexpected novel support count")
                    ss=torch.stack([x[y==int(i)] for i in ids])
                    del x,y
                rawnew=unit(st["sum"]/st["count"][:,None])
                r=representation(ss,rawnew,t[start:],td[start:],tm[start:],bv,t[:base],
                                 tr,tau,nets,not session)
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
                    scores=decision_scores(z,banks[rep,m],mb,args,[(k[0],k[1]) for k in official[m]])
                    for k in official[m]:
                        s,d,a,b=k
                        fixed=int(b==0 and a==(0. if d=="D0" else .5))
                        record(m+"_"+tag(k),final_score(scores,k,base),m,
                               source=s,d_method=d,strength=a,bias=b,anchor=anchor,fixed_combo=fixed)
                    for label,krow in choices[m].items():
                        record("selected_"+m+"_"+label,final_score(scores,rowkey(krow),base),m,anchor=anchor)
                    for label,krow in (("selected_final",final),("selected_final_no_bias",final0)):
                        if krow["metric"]==m:
                            record(label,final_score(scores,rowkey(krow),base),m,anchor=anchor)
                    if final["metric"]==m:
                        record("selected_final_matched_no_bias",final_score(scores,(*rowkey(final)[:3],0.),base),m,anchor=anchor)
                    del scores
                print("D1-D8 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
            del z,targets,zz,yy,desc_score,dataset
        write_csv(out/"accuracy.csv",rows)
        summary,agg=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",summary); write_csv(out/"summary_across_repeats.csv",agg)
        write_csv(out/"group_summary.csv",group_summary(rows))
    write_combos(out,rows,expected)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    torch.manual_seed(9)
    d=16
    x=unit(torch.randn(20*25,d)); y=torch.arange(20).repeat_interleave(25)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    tx=unit(torch.randn(20,d)); dx=unit(torch.randn(20,4,d)); mx=torch.ones(20,4,dtype=torch.bool)
    mx[:,-1]=False
    args=argparse.Namespace(val_episodes=1,episode_way=3,train_steps=3,width=32,steps=2,lr=.0003,
                            ridge=.5,random_dim=32,query_chunk=16)
    bx=torch.cat([pools[i] for i in fit]); by=torch.cat([torch.full((len(pools[i]),),j,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by))
    mb=metric_bank(bx,by,range(len(fit)),cov,args,9)
    u,_=scan(pools,queries,fit,sel,tx,dx,mx,{},mb,16.,cov.trace(),args,9,.65)
    assert len(u)==12
    nets,_=cprev.train_nets(pools,fit,tx,dx,mx,16.,cov.trace(),args,9)
    train_dual(pools,fit,tx,dx,mx,16.,cov.trace(),nets,mb["whitened"],.25,args,9)
    keys={m:[(s,d,0. if d=="D0" else .5,0.) for s,d in PAIRS] for m in METRICS}
    rows,geo=scan(pools,queries,fit,sel,tx,dx,mx,nets,mb,16.,cov.trace(),args,9,.65,
                  {m:.25 for m in METRICS},keys,True)
    assert len(rows)==2*len(PAIRS) and len(geo)>0
    assert all(np.isfinite(r["A_avg"]) for r in rows)
    bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in fit])
    ss=base_support(pools,fit,9)
    r=representation(ss,bv,tx[fit],dx[fit],mx[fit],bv,tx[fit],cov.trace(),16.,nets,True)
    b=new_chunk(r,mb["whitened"],.25)
    assert torch.is_tensor(b["raw_visual"]) and isinstance(b["raw"],dict)
    ss2,_=sample_support(pools,sel,torch.Generator().manual_seed(2))
    r2=representation(ss2,unit(ss2.mean(1)),tx[sel],dx[sel],mx[sel],bv,tx[fit],cov.trace(),16.,nets)
    b2=append(b,new_chunk(r2,mb["whitened"],.25,b))
    assert b2["raw_visual"].shape==(len(fit)+len(sel),d)
    torch.testing.assert_close(b2["raw_visual"][:len(fit)],b["raw_visual"],atol=0,rtol=0)
    for source in SOURCES:
        for field in b[source]:
            torch.testing.assert_close(b2[source][field][:len(fit)],b[source][field],atol=0,rtol=0)
    q=unit(torch.randn(8,d))
    b=b2
    s=decision_scores(q,b,mb["whitened"],args)
    s0=decision_scores(q[:1],b,mb["whitened"],args)
    for k in s:
        assert torch.isfinite(s[k]).all(),k
        torch.testing.assert_close(s[k][:1],s0[k],atol=1e-5,rtol=1e-5)
    print("D1-D8 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--random_dim",type=int,default=1024)
    p.add_argument("--query_chunk",type=int,default=512); p.add_argument("--output",default="output/solution_d1_d8")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.episode_way,args.val_episodes,args.steps,args.desc_limit,args.width,args.random_dim,args.query_chunk)<1 or args.width%4 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
