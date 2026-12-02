"""E1-E8: retain C1/D2/D4 and explore complementary local-geometry
and cross-stage decision methods. Imports previous D runner utilities,
but does not train D6 or reuse its scores. No old images after base,
no extra novel samples, no test-set fitting, no test-based selection.
E1/E2 continuous spectral weights, not hard adaptive rank/full Mahalanobis.
E7/E8 lightweight matched score-residual training on base FIT episodes.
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
from scripts import eval_solution_d1_d8 as dprev
from scripts import eval_solution_c1_c4 as cprev
from scripts import eval_solution_a18_a26 as aprev
from scripts.eval_solution_d1_d8 import base_support,metric_bank,mix,tag,append,gap_score

SOURCES=("raw","C1","A22")
# D2/D4 are exact previous-round controls; combined alternatives use
# additive corrections at the same fixed .5 strength for matched ablation.
METHODS=("D0","D2_channel","D4_reconstruct","D2_D4",
         "E1_spectral","E2_shrink","E3_competitive","E3_D4",
         "E4_manifold","E4_D4","E5_gate","E6_cohort","E6_D4",
         "E7_plain","E7_hard","E8_robust")
PAIRS=tuple((s,m) for s in SOURCES for m in METHODS)
STRENGTHS=(.25,.5,1.)
KEYS=[(s,m,a,0.) for s,m in PAIRS for a in ((0.,) if m=="D0" else STRENGTHS)]
BIASES=(-.01,-.005,0.,.005,.01)
RANKERS=("E7_plain","E7_hard","E8_robust")

@torch.no_grad()
def representation(support,raw,t,desc,mask,bv,bt,trace,tau,nets,is_base=False):
    if is_base:
        p={s:raw for s in SOURCES}
    else:
        c=context(support,t,desc,mask,bv,bt,tau,trace,False)
        bank=nets["analytic"]
        p={"raw":raw,
           "C1":mix(raw,nets["C1_precision_reg"](c,bank),.5),
           "A22":mix(raw,cprev.precision(c,bank),.5)}
    return {"p":p,"raw":raw,"t":t,"support":support}

def competitive_channels(p,old,within,support,global_channel):
    allp=torch.cat((old,p)) if old is not None else p
    n=len(p); off=len(allp)-n
    sim=p@allp.T
    i=torch.arange(n,device=p.device)
    sim[i,off+i]=-float("inf")
    k=min(3,len(allp)-1)
    if k<1:
        return global_channel.expand_as(p)
    rival=allp[sim.topk(k,dim=1).indices]
    between=(p[:,None]-rival).square().mean(1)
    # 5-shot per-class variance, shrunk toward shared base variance.
    var=support.var(1,unbiased=False)
    den=.25*var+.75*within
    rel=between/(den+.1*within.mean().clamp_min(1e-8))
    rel=rel/rel.mean(1,keepdim=True).clamp_min(1e-8)
    local=(rel.clamp(0,4)+.25).sqrt()
    local=local/local.mean(1,keepdim=True)
    # Conservative interpolation with global metric; never suppress fully.
    g=global_channel/global_channel.mean()
    return (.5*local+.5*g).clamp(.2,3.)

def cohort(p,old):
    # Frozen class-specific background similarity, same construction rule
    # in base/novel. Other arriving/previous class weights are proxies.
    allp=torch.cat((old,p)) if old is not None else p
    n=len(p); off=len(allp)-n
    sim=p@allp.T
    i=torch.arange(n,device=p.device)
    sim[i,off+i]=-float("inf")
    k=min(5,len(allp)-1)
    if k<1:
        return p.new_zeros(n)
    return sim.topk(k,dim=1).values.mean(1)

@torch.no_grad()
def new_chunk(rep,mb,beta,old=None):
    W=mb["W"]
    raw=unit(rep["raw"]@W)
    sv=unit(rep["support"]@W)
    centered=sv-sv.mean(1,keepdim=True)
    _,sing,vh=torch.linalg.svd(centered,full_matrices=False)
    # Use only identifiable centred support directions: <= K-1.
    r=min(4,vh.shape[1]-1)
    U=vh[:,:r].contiguous()
    eig=sing[:,:r].square()/max(1,sv.shape[1]-1)
    center=(U*raw[:,None]).sum(-1)
    prior=(U.square()*mb["within"][None,None]).sum(-1).clamp_min(1e-8)
    # Participation ratio soft rank. Effective energy normalized to rank 3
    # to avoid changing D4's total correction merely by increasing rank.
    spec=eig/(eig.mean(1,keepdim=True)+1e-8)
    spec=spec.sqrt()
    spec=3*spec/spec.sum(1,keepdim=True).clamp_min(1e-8)
    shrunk=.5*eig+.5*prior
    reliability=(shrunk/(shrunk+prior)).clamp(0,1)
    shrink=3*reliability/reliability.sum(1,keepdim=True).clamp_min(1e-8)
    result={"raw_visual":raw,"U":U,"center":center,"eig":eig,
            "spec":spec,"shrink":shrink}
    for s in SOURCES:
        p=weights(fusion(rep["t"],rep["p"][s],beta),W)
        ov=old[s]["p"] if old is not None else None
        result[s]={"p":p,"channel":competitive_channels(p,ov,mb["within"],sv,mb["channel"]),
                   "cohort":cohort(p,ov)}
    return result

def score_parts(q,bank,mb,args):
    U=bank["U"]; n,r,d=U.shape
    parts=[]
    for part in q.split(args.query_chunk):
        proj=(part@U.reshape(n*r,d).T).reshape(len(part),n,r)
        delta=proj-bank["center"]
        sq=.5*delta.square()
        # D4 exactly uses the leading 3 support directions.
        rec=sq[:,:,:min(3,r)].sum(-1)
        spectral=(sq*bank["spec"]).sum(-1)
        shrink=(sq*bank["shrink"]).sum(-1)
        # Local mixture of symmetric modes around class center: log-mean-exp
        # rewards compatibility with a few local directions, not total energy.
        scale=bank["eig"].sqrt().clamp(.01,.5)
        v=delta*scale
        modes=torch.cat((v,-v),-1)*10.
        manifold=(torch.logsumexp(modes,dim=-1)-math.log(2*r))/10.
        parts.append(torch.stack((rec,spectral,shrink,manifold),-1))
    return torch.cat(parts,0).unbind(-1)

def local_cosine(q,p,ch):
    w=ch.square()
    numerator=q@(p*w).T
    qnorm=(q.square()@w.T).clamp_min(1e-8).sqrt()
    pnorm=(p.square()*w).sum(1).clamp_min(1e-8).sqrt()
    return numerator/(qnorm*pnorm[None])

def feature_scores(base,rec,local,co):
    # All features computed independently for each query, across candidates.
    return torch.stack((base,rec,local-base,co.expand_as(base),
                        base-base.max(1,keepdim=True).values),-1)

class ScoreResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,f):
        # Starts exactly at D4 (strength .5); residual capped at .1.
        return f[...,0]+.5*f[...,1]+.1*torch.tanh(self.net(f*5).squeeze(-1))

def attach_rankers(mb,nets,m):
    mb["rankers"]={k:nets[m+"_"+k] for k in RANKERS}

@torch.no_grad()
def decision_scores(z,bank,mb,args,needed=None):
    needed=set(PAIRS if needed is None else needed)
    q=unit(z@mb["W"])
    rec,spec,shr,man=score_parts(q,bank,mb,args)
    qch=unit(q*mb["channel"])
    out={}
    for s in SOURCES:
        st=bank[s]; p=st["p"]
        base=q@p.T
        out[s,"D0"]=base
        global_alt=qch@unit(p*mb["channel"]).T
        local=local_cosine(q,p,st["channel"])
        # Bounded background correction: difficult crowded classes have
        # high background similarity, subtract half its relative offset.
        co=-.5*(st["cohort"]-.5).clamp(-.1,.1)[None]
        # Query-only uncertainty gate with bounded strength and no batch fit.
        gate=(.5+(1-gap_score(base)/.08).clamp(0,1))[:,None]
        features=feature_scores(base,rec,local,co)
        for ss,m in needed:
            if ss!=s or m=="D0":
                continue
            if m=="D2_channel": alt=global_alt
            elif m=="D4_reconstruct": alt=base+rec
            elif m=="D2_D4": alt=global_alt+rec
            elif m=="E1_spectral": alt=base+spec
            elif m=="E2_shrink": alt=base+shr
            elif m=="E3_competitive": alt=local
            elif m=="E3_D4": alt=local+rec
            elif m=="E4_manifold": alt=base+man
            elif m=="E4_D4": alt=base+rec+man
            elif m=="E5_gate": alt=base+gate*rec
            elif m=="E6_cohort": alt=base+co
            elif m=="E6_D4": alt=base+rec+co
            elif m in RANKERS:
                # At alpha .5, initial ranker score is exactly D4.
                alt=base+2*(mb["rankers"][m](features)-base)
            else: raise ValueError(m)
            out[s,m]=alt
    return out

def ranker_loss(logits,y,nb,kind):
    if kind=="E7_hard":
        # top 5 wrong candidates + true class, detached mining indices.
        neg=logits.detach().masked_fill(F.one_hot(y,logits.shape[1]).bool(),-float("inf"))
        idx=neg.topk(min(5,logits.shape[1]-1),dim=1).indices
        sub=torch.cat((logits.gather(1,y[:,None]),logits.gather(1,idx)),1)
        losses=F.cross_entropy(sub,torch.zeros_like(y),reduction="none")
    else:
        losses=F.cross_entropy(logits,y,reduction="none")
    old=losses[y<nb].mean(); new=losses[y>=nb].mean()
    if kind=="E8_robust":
        # Smooth worst-group objective; no tuned test thresholds.
        return torch.logsumexp(torch.stack((old,new))*3.,dim=0)/3.-math.log(2)/3.
    return .5*(old+new)

def train_rankers(pools,fit,t,desc,mask,tau,tr,nets,mbs,anchors,args,seed):
    models={}
    for m,mb in mbs.items():
        torch.manual_seed(seed+9321)
        ref=ScoreResidual().to(t.device)
        for k in RANKERS:
            net=ScoreResidual().to(t.device)
            net.load_state_dict(ref.state_dict())
            models[m+"_"+k]=net
    opts={k:torch.optim.AdamW(n.parameters(),lr=.001,weight_decay=.01) for k,n in models.items()}
    g=torch.Generator().manual_seed(seed+9322)
    rows=[]
    for step in range(args.ranker_steps):
        order=torch.randperm(len(fit),generator=g).tolist()
        n=min(args.episode_way,len(fit)-2)
        ids=[fit[i] for i in order[:n]]
        old=[fit[i] for i in order[n:]]
        ss,_,qq=aprev.train_sample(pools,ids,g)
        bss,bv,bq,by=[],[],[],[]
        for j,i in enumerate(old):
            a=pools[i]
            ix=torch.randperm(len(a),generator=g).to(a.device)
            # at least 6 fit-pool items: one or two independent old queries
            nq=min(2,len(a)-5)
            bq.append(a[ix[:nq]])
            by.append(torch.full((nq,),j,device=t.device,dtype=torch.long))
            bss.append(a[ix[nq:nq+5]])
            bv.append(unit(a[ix[nq:]].mean(0,keepdim=True))[0])
        bv=torch.stack(bv)
        bss=torch.stack(bss)
        q=torch.cat((*bq,*qq))
        y=torch.cat((*by,*[torch.full((len(v),),len(old)+j,device=t.device,dtype=torch.long)
                           for j,v in enumerate(qq)]))
        rb=representation(bss,bv,t[old],desc[old],mask[old],bv,t[old],tr,tau,nets,True)
        rn=representation(ss,unit(ss.mean(1)),t[ids],desc[ids],mask[ids],bv,t[old],tr,tau,nets)
        for m,mb in mbs.items():
            with torch.no_grad():
                b=new_chunk(rb,mb,anchors[m])
                b=append(b,new_chunk(rn,mb,anchors[m],b))
                q0=unit(q@mb["W"]); st=b["C1"]
                base=q0@st["p"].T
                rec,_,_,_=score_parts(q0,b,mb,args)
                local=local_cosine(q0,st["p"],st["channel"])
                co=-.5*(st["cohort"]-.5).clamp(-.1,.1)[None]
                f=feature_scores(base,rec,local,co)
            for k in RANKERS:
                key=m+"_"+k; net=models[key]; opt=opts[key]
                opt.zero_grad(set_to_none=True)
                logits=20*net(f)
                loss=ranker_loss(logits,y,len(old),k)
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite E ranker "+key)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                if step%50==0 or step+1==args.ranker_steps:
                    rows.append({"step":step+1,"method":key,"loss":float(loss.detach())})
        if (step+1)%100==0:
            print("E7/E8 score training",step+1,"/",args.ranker_steps,flush=True)
    for net in models.values(): net.eval()
    nets.update(models)
    for m,mb in mbs.items(): attach_rankers(mb,nets,m)
    return rows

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
    loss+=train_rankers(pools,fit,t,desc,mask,tau,tr,nets,mb,anchors,args,seed)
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
          "D4_rank":3,"support_per_class":5,
          "E1":"continuous effective-rank spectral weighting",
          "E2":"directional shared-variance shrinkage",
          "E7_E8":"matched small score residual models: CE, hard negatives, group robust",
          "ranker_steps":args.ranker_steps,
          "E6":"frozen class cohort centering; not probability calibration",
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
            for m,mb in mbs.items():
                attach_rankers(mb,nets,m)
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
                print("E1-E8 session",session,"repeat",rep+1,"/",args.repeats,flush=True)
            del z,targets,zz,yy,desc_score,dataset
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
        if d not in ("D2_D4","E3_D4","E4_D4","E6_D4"): continue
        single={"D2_D4":"D2_channel","E3_D4":"E3_competitive","E4_D4":"E4_manifold","E6_D4":"E6_cohort"}[d]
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
    x=unit(torch.randn(20*25,d)); y=torch.arange(20).repeat_interleave(25)
    fit,sel,audit,pools,queries=split_base(x,y,9)
    tx=unit(torch.randn(20,d)); dx=unit(torch.randn(20,4,d)); mx=torch.ones(20,4,dtype=torch.bool)
    args=argparse.Namespace(val_episodes=1,episode_way=3,train_steps=3,ranker_steps=3,width=32,steps=2,
                            lr=.0003,ridge=.5,random_dim=32,query_chunk=16)
    bx=torch.cat([pools[i] for i in fit]); by=torch.cat([torch.full((len(pools[i]),),j,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    mb=metric_bank(bx,by,range(len(fit)),cov,args,9)
    u,_=scan(pools,queries,fit,sel,tx,dx,mx,{},mb,16.,tr,args,9,.65)
    assert len(u)==12
    nets,_=cprev.train_nets(pools,fit,tx,dx,mx,16.,tr,args,9)
    anchors={m:.25 for m in METRICS}
    train_rankers(pools,fit,tx,dx,mx,16.,tr,nets,mb,anchors,args,9)
    keys={m:[(s,d,0. if d=="D0" else .5,0.) for s,d in PAIRS] for m in METRICS}
    rows,geo=scan(pools,queries,fit,sel,tx,dx,mx,nets,mb,16.,tr,args,9,.65,anchors,keys,True)
    assert len(rows)==2*len(PAIRS) and len(geo)>0
    assert all(np.isfinite(r["A_avg"]) for r in rows)
    bv=torch.stack([unit(pools[i].mean(0,keepdim=True))[0] for i in fit])
    ss=base_support(pools,fit,9)
    rb=representation(ss,bv,tx[fit],dx[fit],mx[fit],bv,tx[fit],tr,16.,nets,True)
    b=new_chunk(rb,mb["whitened"],.25)
    q=unit(torch.randn(8,d))
    scores=decision_scores(q,b,mb["whitened"],args)
    s0=decision_scores(q[:1],b,mb["whitened"],args)
    for k in scores:
        assert torch.isfinite(scores[k]).all(),k
        torch.testing.assert_close(scores[k][:1],s0[k],atol=1e-5,rtol=1e-5)
    for s in SOURCES:
        base=scores[s,"D0"]
        torch.testing.assert_close(scores[s,"D2_D4"],scores[s,"D2_channel"]+scores[s,"D4_reconstruct"]-base)
    print("E1-E8 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--ranker_steps",type=int,default=200)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--random_dim",type=int,default=1024)
    p.add_argument("--query_chunk",type=int,default=512); p.add_argument("--output",default="output/solution_e1_e8")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.data_cfg or not args.train_cfg: p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.ranker_steps,args.episode_way,args.val_episodes,args.steps,args.desc_limit,args.width,args.random_dim,args.query_chunk)<1 or args.width%4 or not 0<args.ridge<=1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
