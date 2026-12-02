"""I1-I8: actual CLIP token prompts and Q/V LoRA; matched FSCIL screening.
I1 deep visual prompt, I2 text context, I3 joint prompts, I4 Q/V LoRA,
I5 original/adapted feature blending, I6 feature-specific whitening plus
output Adapter control, I7 bounded incremental classifier, I8 full-base
refit of the trainable arm selected exclusively on base pseudo episodes.

All CLIP pretrained parameters frozen. FIT images only for screening
training; SELECT classes choose configurations; AUDIT never selects.
Full-base refit occurs only after selection is locked. No novel images
outside five supports, no historical image replay, no test-label fitting.
Base cache is retained by the experiment harness for independent arm runs,
not accessed by incremental updates. Each official arm only uses base inputs at session 0.
C1 trained in original CLIP space; adapted arms transport its residual
to blended space (not claimed to be a separately trained C1).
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
from torch.utils.data import DataLoader,Subset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_margin_calibration import (
    METRICS,unit,write_csv,support_stats,combine_stats,pooled_within,
    support_indices,total_cov,shrink_cov,covariance_scores,description_scores,
    masked_ensemble,group_summary,calibrated_visual,repeat_summary,rates,
)
from scripts.eval_mechanism_m44_m46 import fusion,weights
from scripts.eval_solution_a11_a17_b1_b5 import split_base,desc_pack,sample_support,context,eval_row
from scripts.eval_solution_d1_d8 import base_support,metric_bank,mix
from scripts import eval_solution_c1_c4 as cprev
from scripts import eval_solution_h1_h8 as hprev
from scripts import eval_solution_g1_g8 as gprev
from scripts import eval_solution_f1_f8 as fprev

ARMS=("identity","I1_visual_prompt","I2_text_prompt","I3_joint_prompt","I4_lora","I6_adapter")
DECS=("raw","C1","C1_D4","C1_D2D4","C1_G8D4","C1_F6","C1_I7")
# (mix strength, metric, decision), same grid for all nonidentity arms.
def candidates(arm):
    return [(a,m,k) for a in ((0.,) if arm=="identity" else (.25,.5,1.))
            for m in METRICS for k in DECS]

class QVDelta(nn.Module):
    def __init__(self,width,rank):
        super().__init__()
        self.aq=nn.Parameter(torch.empty(rank,width))
        self.av=nn.Parameter(torch.empty(rank,width))
        self.bq=nn.Parameter(torch.zeros(width,rank))
        self.bv=nn.Parameter(torch.zeros(width,rank))
        nn.init.kaiming_uniform_(self.aq,a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.av,a=math.sqrt(5))
        self.scale=2.
    def forward(self,x,attn):
        dq=(self.bq@self.aq)*self.scale
        dv=(self.bv@self.av)*self.scale
        delta=torch.cat((dq,torch.zeros_like(dq),dv),0)
        w=attn.in_proj_weight+delta.to(attn.in_proj_weight.dtype)
        # Repository CLIP uses combined Q/K/V projections; K unchanged.
        return F.multi_head_attention_forward(
            x,x,x,attn.embed_dim,attn.num_heads,w,attn.in_proj_bias,
            attn.bias_k,attn.bias_v,attn.add_zero_attn,0.,
            attn.out_proj.weight,attn.out_proj.bias,
            training=False,need_weights=False)[0]

class PEFT(nn.Module):
    def __init__(self,clip,arm,args):
        super().__init__()
        # Do not register shared frozen CLIP as a child module.
        object.__setattr__(self,"clip",clip)
        self.arm=arm
        v=clip.visual
        self.depth=min(args.depth,len(v.transformer.resblocks))
        self.start=len(v.transformer.resblocks)-self.depth
        self.nctx=args.prompt_tokens
        width=v.conv1.out_channels
        self.vp=None; self.tp=None; self.lora=None; self.adapter=None
        if arm in ("I1_visual_prompt","I3_joint_prompt"):
            self.vp=nn.Parameter(torch.empty(self.depth,self.nctx,width))
            nn.init.normal_(self.vp,std=.02)
        if arm in ("I2_text_prompt","I3_joint_prompt"):
            self.tp=nn.Parameter(torch.empty(self.nctx,clip.token_embedding.embedding_dim))
            nn.init.normal_(self.tp,std=.02)
        if arm=="I4_lora":
            self.lora=nn.ModuleList([QVDelta(width,args.rank) for _ in range(self.depth)])
        if arm=="I6_adapter":
            self.adapter=hprev.ResidualAdapter(clip.text_projection.shape[1],args.adapter_width)

    def visual(self,image,original=None):
        clip=self.clip
        if self.vp is None and self.lora is None:
            if original is None:
                with torch.no_grad(): original=unit(clip.encode_image(image).float())
            return original if self.adapter is None else self.adapter(original)
        v=clip.visual
        # Frozen prefix; train only last blocks plus inserted prompts/LoRA.
        with torch.no_grad():
            x=v.conv1(image.to(dtype=clip.dtype))
            x=x.reshape(x.shape[0],x.shape[1],-1).permute(0,2,1)
            cls=v.class_embedding.to(x.dtype)[None,None].expand(len(x),1,-1)
            x=v.ln_pre(torch.cat((cls,x),1)+v.positional_embedding.to(x.dtype)).permute(1,0,2)
            for b in v.transformer.resblocks[:self.start]: x=b(x)
        for k,b in enumerate(v.transformer.resblocks[self.start:]):
            if self.vp is not None:
                prompt=self.vp[k].to(x.dtype)[:,None].expand(-1,x.shape[1],-1)
                # New prompt tokens in each adapted block; strip after block.
                x=b(torch.cat((x[:1],prompt,x[1:]),0))
                x=torch.cat((x[:1],x[1+self.nctx:]),0)
            else:
                x=x+self.lora[k](b.ln_1(x),b.attn)
                x=x+b.mlp(b.ln_2(x))
        x=v.ln_post(x[0])
        return unit((x@v.proj if v.proj is not None else x).float())

    def text(self,tokens,base_text):
        if self.tp is None: return base_text
        clip=self.clip
        # Insert learned shared context after SOS, shift class-name tokens.
        # Keep original 77-token causal mask and explicit shifted EOT index.
        L=tokens.shape[1]; n=self.nctx
        eot=tokens.argmax(-1)
        if bool((eot+n>=L).any()): raise ValueError("Prompt exceeds CLIP context length")
        x=clip.token_embedding(tokens).to(clip.dtype)
        ctx=self.tp.to(x.dtype)[None].expand(len(x),-1,-1)
        x=torch.cat((x[:,:1],ctx,x[:,1:L-n]),1)
        x=x+clip.positional_embedding.to(x.dtype)
        x=clip.transformer(x.permute(1,0,2)).permute(1,0,2)
        x=clip.ln_final(x).to(clip.dtype)
        return unit((x[torch.arange(len(x),device=x.device),eot+n]@clip.text_projection).float())

def tokenize_names(names,device):
    from models.clip import clip
    # Preserve full class name. Original text branch separately uses BiMC descriptions.
    return clip.tokenize(["a photo of a "+str(n).replace("_"," ").replace("-"," ")+ "." for n in names]).to(device)

@torch.no_grad()
def encode_original(model,dataset,indices,args):
    loader=DataLoader(Subset(dataset,indices),batch_size=args.encode_batch,
                      shuffle=False,num_workers=args.workers,pin_memory=True)
    xx=[]; yy=[]
    for batch in loader:
        im,y=model.parse_batch(batch)
        xx.append(unit(model.clip_model.encode_image(im).float())); yy.append(y.long().reshape(-1))
    return torch.cat(xx),torch.cat(yy)

@torch.no_grad()
def encode_adapted(model,net,dataset,indices,args,orig=None):
    if net.arm in ("identity","I2_text_prompt"):
        if orig is not None: return orig
        return encode_original(model,dataset,indices,args)[0]
    if net.adapter is not None and orig is not None:
        return torch.cat([net.adapter(a) for a in orig.split(args.encode_batch)])
    loader=DataLoader(Subset(dataset,indices),batch_size=args.encode_batch,
                      shuffle=False,num_workers=args.workers,pin_memory=True)
    xx=[]
    for batch in loader:
        im,_=model.parse_batch(batch); xx.append(net.visual(im))
    return torch.cat(xx)

def split_indices(labels,seed):
    # Mirror split_base exactly, including per-class generator draws.
    y=np.asarray(labels); n=int(y.max())+1
    g=torch.Generator().manual_seed(seed+53019)
    order=torch.randperm(n,generator=g).tolist(); nv=max(3,int(.2*n))
    fit,sel,audit=order[:-2*nv],order[-2*nv:-nv],order[-nv:]
    train={}; query={}
    for c in range(n):
        ix=np.flatnonzero(y==c)
        if len(ix)<7: raise ValueError("Need >=7 base training examples")
        p=torch.randperm(len(ix),generator=g).numpy()
        nq=min(30,max(1,len(ix)//5),len(ix)-6)
        train[c]=ix[p[nq:]].tolist(); query[c]=ix[p[:nq]].tolist()
    return fit,sel,audit,train,query

def mix_features(x,z,a):
    return x if a==0 else unit((1-a)*x+a*z)

def mix_text(t,p,a):
    return t if a==0 else unit((1-a)*unit(t)+a*unit(p))

def train_peft(model,net,dataset,indices,ids,t,tokens,original,args,seed,steps):
    if net.arm=="identity": return []
    # Identical image-index shuffle per arm; deterministic test transforms.
    dev=t.device
    ids=list(map(int,ids))
    lut=torch.full((len(t),),-1,device=dev,dtype=torch.long)
    lut[ids]=torch.arange(len(ids),device=dev)
    teacher=unit(t[ids])
    head=nn.Parameter(teacher.detach().clone())
    opt=torch.optim.AdamW([*net.parameters(),head],lr=args.peft_lr,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(seed+473)
    loader=DataLoader(Subset(dataset,indices),batch_size=args.train_batch,
                      shuffle=True,generator=gen,num_workers=args.workers,pin_memory=True)
    it=iter(loader); logs=[]
    net.train()
    for step in range(steps):
        try: batch=next(it)
        except StopIteration: it=iter(loader); batch=next(it)
        im,y=model.parse_batch(batch); y=lut[y.long().reshape(-1)]
        if bool((y<0).any()): raise RuntimeError("Held-out class in PEFT training")
        idx=batch["idx"].long().to(dev)
        z0=original[idx]
        z=net.visual(im,z0)
        p=net.text(tokens[ids],teacher)
        s=30*z@unit(head).T
        st=30*z@unit(p).T
        ce=F.cross_entropy(s,y); align=F.cross_entropy(st,y)
        distill=(1-(z*z0).sum(1)).mean()+(1-(unit(p)*teacher).sum(1)).mean()
        # Keep zero-shot geometry and learn class supervision jointly.
        loss=.5*(ce+align)+args.preserve*distill
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite PEFT loss "+net.arm)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([*net.parameters(),head],1.); opt.step()
        if step%50==0 or step+1==steps:
            logs.append({"arm":net.arm,"step":step+1,"loss":float(loss.detach()),"ce":float(ce.detach()),
                         "align":float(align.detach()),"preserve":float(distill.detach())})
        if (step+1)%100==0: print(net.arm,step+1,"/",steps,flush=True)
    net.eval()
    return logs

def pools_from(x,indices):
    return {c:x[torch.as_tensor(ix,device=x.device)] for c,ix in indices.items()}

@torch.no_grad()
def build_metrics(x,labels,ids,t,args,seed):
    ids=list(map(int,ids))
    cov=pooled_within(support_stats(x,ids,labels))
    mb=metric_bank(x,labels,ids,cov,args,seed)
    bv=torch.stack([unit(x[labels==i].mean(0,keepdim=True))[0] for i in ids])
    for b in mb.values():
        b["gap"]=unit((unit(bv@b["W"])-unit(t[ids]@b["W"])).mean(0,keepdim=True))[0]
    return mb,cov.trace(),bv

def train_c1(original,t,desc,mask,fit,indices,args,seed,tau):
    pools=pools_from(original,indices)
    bx=torch.cat([pools[i] for i in fit])
    by=torch.cat([torch.full((len(pools[i]),),j,device=bx.device,dtype=torch.long) for j,i in enumerate(fit)])
    cov=pooled_within(support_stats(bx,range(len(fit)),by)); tr=cov.trace()
    nets,logs=cprev.train_nets(pools,fit,t,desc,mask,tau,tr,args,seed)
    return nets,tr,logs

@torch.no_grad()
def get_c1(ss,raw,t,desc,mask,bv,bt,tr,tau,nets,base):
    return hprev.c1_targets(ss,raw,t,desc,mask,bv,bt,tr,tau,nets,base)

@torch.no_grad()
def make_chunk(ss,raw,delta,t,mb,beta):
    p=unit(raw+delta)
    rep={"raw":raw,"support":ss,"text":t,"p":{"raw":raw,"C1":p}}
    return hprev.chunk(rep,mb,beta)

@torch.enable_grad()
def safe_head(bank,old_head,sv,nb,args):
    init=bank["p_C1"].detach()
    if nb==0: return init.clone()
    if old_head is None or len(old_head)!=nb: raise ValueError("Missing previous head")
    old=old_head.detach()
    p=init[nb:].detach()
    r=torch.zeros_like(p,requires_grad=True)
    opt=torch.optim.SGD([r],lr=args.head_lr)
    replay=hprev.replay_points(bank,nb)
    qo=replay.flatten(0,1).detach()
    yo=torch.arange(nb,device=p.device).repeat_interleave(replay.shape[1])
    qn=sv.flatten(0,1).detach()
    yn=torch.arange(nb,len(init),device=p.device).repeat_interleave(sv.shape[1])
    for _ in range(args.head_steps):
        opt.zero_grad(set_to_none=True)
        # Bound the actual displacement, and keep historical rows immutable.
        new=unit(p+args.head_cap*r/(1+r.norm(dim=1,keepdim=True)))
        w=torch.cat((old,new))
        so=30*qo@w.T; sn=30*qn@w.T
        hist=so.gather(1,yo[:,None]).squeeze(1)
        nov=sn.gather(1,yn[:,None]).squeeze(1)
        margin=.5*(F.relu(1+so[:,nb:].max(1).values-hist).mean()+
                   F.relu(1+sn[:,:nb].max(1).values-nov).mean())
        loss=.5*(F.cross_entropy(so,yo)+F.cross_entropy(sn,yn))+margin+5*(new-p).square().sum(1).mean()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite I7 loss")
        loss.backward(); opt.step()
    new=unit(p+args.head_cap*r/(1+r.norm(dim=1,keepdim=True))).detach()
    return torch.cat((old,new))

@torch.no_grad()
def all_scores(z,bank,head,mb,args):
    q=unit(z@mb["W"]); p=bank["p_C1"]
    s=q@p.T; rec=hprev.reconstruction(q,bank,args)
    gap=mb["gap"]; qg=gprev.gap_remove(q,gap); pg=gprev.gap_remove(p,gap)
    d2=unit(q*mb["channel"])@unit(p*mb["channel"]).T
    return {"raw":q@bank["p_raw"].T,"C1":s,"C1_D4":s+.5*rec,
            "C1_D2D4":.5*(s+d2)+.5*rec,
            "C1_G8D4":.5*(s+qg@pg.T)+.5*rec,
            "C1_F6":s+.5*(.5+2*bank["loo"]).clamp(.5,1.5)[None]*rec,
            "C1_I7":q@head.T+.5*rec}

def aligned_samples(op,ap,ids,g):
    s0=[]; s1=[]
    for i in ids:
        ix=torch.randperm(len(op[i]),generator=g)[:5].to(op[i].device)
        s0.append(op[i][ix]); s1.append(ap[i][ix])
    return torch.stack(s0),torch.stack(s1)

@torch.no_grad()
def validate(arm,orig,adapted,t0,t1,desc,mask,fit,novel,train,query,nets,tr,tau,beta,args,seed,anchors=None):
    op=pools_from(orig,train)
    oq=pools_from(orig,query)
    rows=[]
    allfit=torch.cat([torch.as_tensor(train[i],device=orig.device) for i in fit])
    fitlabels=torch.cat([torch.full((len(train[i]),),i,device=orig.device,dtype=torch.long) for i in fit])
    for a in ((0.,) if arm=="identity" else (.25,.5,1.)):
        z=mix_features(orig,adapted,a); t=mix_text(t0,t1,a)
        ap=pools_from(z,train); aq=pools_from(z,query)
        mb,_,_=build_metrics(z[allfit],fitlabels,fit,t,args,seed)
        for ep in range(max(3,args.val_episodes)):
            g=torch.Generator().manual_seed(seed+ep*1009)
            old=list(fit); scenario=("random","hard","reduced_history")[ep%3]
            order=[novel[i] for i in torch.randperm(len(novel),generator=g).tolist()]
            way=args.episode_way
            if scenario=="reduced_history":
                old=[fit[i] for i in torch.randperm(len(fit),generator=g).tolist()[:max(4,int(.65*len(fit)))]]
                way=max(2,way//2)
            groups=fprev.semantic_groups(order,t0,way) if scenario=="hard" else [order[i:i+way] for i in range(0,len(order),way)]
            bv0=torch.stack([unit(op[i].mean(0,keepdim=True))[0] for i in old])
            bv1=torch.stack([unit(ap[i].mean(0,keepdim=True))[0] for i in old])
            bank={}; heads={}; trajectory={}; harmonic={}; qs=[]; ys=[]; offset=0
            for session,ids in enumerate([old]+groups):
                s0,s1=aligned_samples(op,ap,ids,g)
                raw0=bv0 if not session else unit(s0.mean(1))
                raw1=bv1 if not session else unit(s1.mean(1))
                c1=get_c1(s0,raw0,t0[ids],desc[ids],mask[ids],bv0,t0[old],tr,tau,nets,not session)
                delta=c1-raw0
                qs.extend(aq[i] for i in ids)
                ys.extend(torch.full((len(aq[i]),),offset+j,device=orig.device,dtype=torch.long) for j,i in enumerate(ids))
                q=torch.cat(qs); y=torch.cat(ys)
                for m,b in mb.items():
                    anchor=beta if anchors is None else anchors[m]
                    new=make_chunk(s1,raw1,delta,t[ids],b,anchor)
                    bank[m]=hprev.append_bank(bank.get(m),new)
                    heads[m]=safe_head(bank[m],heads.get(m),unit(s1@b["W"]),offset,args)
                    for dec,score in all_scores(q,bank[m],heads[m],b,args).items():
                        pred=score.argmax(1)
                        trajectory.setdefault((m,dec),[]).append(100*float((pred==y).float().mean()))
                        if session: harmonic.setdefault((m,dec),[]).append(rates(pred,y,len(old),offset)["harmonic_acc"])
                offset+=len(ids)
            for (m,dec),v in trajectory.items():
                rows.append({"arm":arm,"mix":a,"metric":m,"decision":dec,"episode":ep,"scenario":scenario,
                             "A_avg":float(np.mean(v)),"A_base":v[0],"Final_acc":v[-1],
                             "H_avg":float(np.mean(harmonic[m,dec]))})
    return rows

def key(r): return (r["arm"],float(r["mix"]),r["metric"],r["decision"])
def aggregate(rows,refs):
    groups={}
    for r in rows: groups.setdefault(key(r),[]).append(r)
    out=[]
    for k,rr in groups.items():
        gains=[r["A_avg"]-refs[r["metric"],r["episode"]] for r in rr]
        avg=float(np.mean([r["A_avg"] for r in rr]))
        out.append({"arm":k[0],"mix":k[1],"metric":k[2],"decision":k[3],
                    "A_avg":avg,"gain_std":float(np.std(gains)),
                    "selection_score":avg-.5*float(np.std(gains)),
                    "A_base":float(np.mean([r["A_base"] for r in rr])),
                    "Final_acc":float(np.mean([r["Final_acc"] for r in rr])),
                    "H_avg":float(np.mean([r["H_avg"] for r in rr]))})
    return out

def refs_of(rows):
    return {(r["metric"],r["episode"]):r["A_avg"] for r in rows
            if r["arm"]=="identity" and r["decision"]=="C1_D4"}

@torch.no_grad()
def text_pack(model,dm,ids,cfg,args):
    names=np.asarray(dm.class_names)[ids]; start=int(ids[0])
    tf,_=model.inference_text_feature(names,dm.template,start)
    ds,dy,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
    lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
    return (1-lam)*tf.float()+lam*dp.float(),ds.float(),dy

def official(model,net,arm,configs,dm,cfg,args,seed,nets,tr,tau,anchors,base_ds,orig_base,adapt_base,base_labels,out,rows):
    """Evaluate one frozen encoder arm. All choices fixed before any test."""
    base=len(dm.class_index_in_task[0]); expected=len(dm.class_index_in_task)
    device=orig_base.device
    mixlist=sorted(set(k[0] for k in configs))
    banks={}; heads={}; mbs={}; bv1={}; packs={}; history={}; covbank={}
    texts=[]; descriptions=[]; dyl=[]; tlearn=[]
    bv0=torch.stack([unit(orig_base[base_labels==i].mean(0,keepdim=True))[0] for i in range(base)])
    pools0={i:orig_base[base_labels==i] for i in range(base)}
    basepacks0={r:base_support(pools0,range(base),seed+555+r*1009) for r in range(args.repeats)}
    # base statistics use every available base TRAIN sample, no query/test.
    for session,ids0 in enumerate(dm.class_index_in_task):
        ids=np.asarray(ids0); start=int(ids[0])
        tcur,ds,dy=text_pack(model,dm,ids,cfg,args)
        texts.append(tcur); descriptions.append(ds); dyl.append(dy)
        t0=torch.cat(texts); desc,mask=desc_pack(torch.cat(descriptions),torch.cat(dyl),range(len(t0)),args.desc_limit)
        with torch.no_grad():
            tlearn.append(net.text(tokenize_names(np.asarray(dm.class_names)[ids],device),tcur))
            t1=torch.cat(tlearn)
        if not session:
            for a in mixlist:
                z=mix_features(orig_base,adapt_base,a); t=mix_text(t0,t1,a)
                mbs[a],_,bv1[a]=build_metrics(z,base_labels,range(base),t,args,seed)
                pool={i:z[base_labels==i] for i in range(base)}
                for r in range(args.repeats): packs[a,r]=base_support(pool,range(base),seed+555+r*1009)
                del pool,z
            if arm=="identity":
                bstats=support_stats(orig_base,range(base),base_labels)
            del pools0
        train_ds=dm.get_dataset(session,source="train",mode="test",accumulated_past=False)
        test_ds=dm.get_dataset(session,source="test",mode="test")
        z0,targets=encode_original(model,test_ds,list(range(len(test_ds))),args)
        z1=encode_adapted(model,net,test_ds,list(range(len(test_ds))),args,z0)
        for rep in range(args.repeats):
            if not session:
                s0=basepacks0.pop(rep); raw0=bv0
                if arm=="identity": st=bstats
            else:
                ix=support_indices(train_ds,ids,5,seed,rep)
                x0,y=encode_original(model,train_ds,ix,args)
                x1=encode_adapted(model,net,train_ds,ix,args,x0)
                s0=torch.stack([x0[y==i] for i in ids]); raw0=unit(s0.mean(1))
                if s0.shape[1]!=5: raise RuntimeError("Expected 5-shot")
                if arm=="identity": st=support_stats(x0,ids,y)
            delta=get_c1(s0,raw0,tcur,desc[start:],mask[start:],bv0,t0[:base],tr,tau,nets,not session)-raw0
            if arm=="identity":
                history.setdefault(rep,[]).append(st)
                stat=combine_stats(history[rep]); raw=unit(stat["sum"]/stat["count"][:,None])
                v=calibrated_visual(raw,base,cfg,model); core=z0@fusion(t0,v,float(cfg.DATASET.BETA)).T
                gamma=cfg.TRAINER.BiMC.GAMMA_BASE if not session else cfg.TRAINER.BiMC.GAMMA_INC
                weighted=shrink_cov(total_cov(st),gamma)*len(ids)
                covbank[rep]=weighted if not session else covbank[rep]+weighted
                mgc=covariance_scores(z0,v,covbank[rep]/len(t0))
                dscr=description_scores(z0,torch.cat(descriptions),torch.cat(dyl),len(t0))
                dagger=masked_ensemble(core,mgc,dscr,base,float(cfg.DATASET.ENSEMBLE_ALPHA))
                for name,sc,metric in (("baseline_bimc",core,"cosine"),("baseline_bimc_dagger",dagger,"ensemble")):
                    rows.append(eval_row(name,sc,targets,base,start,session,rep,metric))
            for a in mixlist:
                t=mix_text(t0,t1,a); z=mix_features(z0,z1,a)
                if not session: ss=packs.pop((a,rep)); raw=bv1[a]
                else:
                    xx=mix_features(x0,x1,a)
                    ss=torch.stack([xx[y==i] for i in ids]); raw=unit(ss.mean(1))
                for metric,b in mbs[a].items():
                    kk=[k for k in configs if k[0]==a and k[1]==metric]
                    if not kk: continue
                    bk=(rep,a,metric); old=banks.get(bk)
                    banks[bk]=hprev.append_bank(old,make_chunk(ss,raw,delta,t[start:],b,anchors[metric]))
                    if old is not None:
                        for field,v in old.items():
                            torch.testing.assert_close(banks[bk][field][:start],v,atol=0,rtol=0)
                    heads[bk]=safe_head(banks[bk],heads.get(bk),unit(ss@b["W"]),start,args)
                    sc=all_scores(z,banks[bk],heads[bk],b,args)
                    for _,_,dec in kk:
                        name="%s_mix%g_%s_%s"%(arm,a,metric,dec)
                        rows.append(eval_row(name,sc[dec],targets,base,start,session,rep,metric,arm=arm,mix=a,decision=dec))
                        if getattr(args,"locked_key",None)==(arm,a,metric,dec):
                            rows.append(eval_row("selected_final",sc[dec],targets,base,start,session,rep,metric,arm=arm,mix=a,decision=dec))
                        if getattr(args,"refit_key",None)==(arm,a,metric,dec):
                            rows.append(eval_row("selected_full_refit",sc[dec],targets,base,start,session,rep,metric,arm=arm,mix=a,decision=dec))
            if session: del x0,x1,y
            print("I",arm,"session",session,"repeat",rep+1,"/",args.repeats,flush=True)
        del z0,z1,targets,train_ds,test_ds
        write_csv(out/"accuracy.csv",rows)
        sm,ag=repeat_summary(rows,expected)
        write_csv(out/"summary.csv",sm); write_csv(out/"summary_across_repeats.csv",ag)
        write_csv(out/"group_summary.csv",group_summary(rows))

def run(args):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    seed=cfg.SEED if args.seed is None else args.seed
    set_seed(seed); set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1; dm.num_inc_shot=-1
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    # Float32 frozen CLIP to keep prompt/LoRA gradients numerically stable.
    model.clip_model.float().eval()
    for p in model.parameters(): p.requires_grad_(False)
    if args.workers<0: args.workers=dm.num_workers
    base=len(dm.class_index_in_task[0]); ids=list(range(base))
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)))
    clock=time.time()
    tau=float(cfg.TRAINER.BiMC.TAU); beta=float(cfg.DATASET.BETA)
    base_ds=dm.get_dataset(0,source="train",mode="test",accumulated_past=False)
    original,y=encode_original(model,base_ds,list(range(len(base_ds))),args)
    t,ds,dy=text_pack(model,dm,np.arange(base),cfg,args)
    desc,mask=desc_pack(ds,dy,ids,args.desc_limit)
    tokens=tokenize_names(np.asarray(dm.class_names)[:base],t.device)
    fit,sel,audit,train,query=split_indices(base_ds.labels,seed)
    trainix=[j for i in fit for j in train[i]]
    nets,tr,clog=train_c1(original,t,desc,mask,fit,train,args,seed,tau)
    # Same identity-only anchor search as H, no test information.
    op=pools_from(original,train); oq=pools_from(original,query)
    bx=torch.cat([op[i] for i in fit])
    by=torch.cat([torch.full((len(op[i]),),i,device=t.device,dtype=torch.long) for i in fit])
    mb,_,_=build_metrics(bx,by,fit,t,args,seed)
    anchors,ar=hprev.choose_anchors(op,oq,fit,sel,t,mb,beta,args,seed)
    del op,oq,bx,by,mb
    write_csv(out/"anchor_selection.csv",ar); write_csv(out/"c1_train_loss.csv",clog)
    state={}; val=[]; aud=[]; logs=[]
    arms=["identity"]+[a for a in args.arms.split(",") if a!="identity"]
    if len(set(arms))!=len(arms) or any(a not in ARMS for a in arms): raise ValueError("Invalid arms")
    for arm in arms:
        torch.manual_seed(seed+901)
        net=PEFT(model.clip_model,arm,args).to(t.device)
        logs+=train_peft(model,net,base_ds,trainix,fit,t,tokens,original,args,seed,args.peft_steps)
        net.eval()
        with torch.no_grad():
            ad=encode_adapted(model,net,base_ds,list(range(len(base_ds))),args,original)
            tt=net.text(tokens,t)
        val+=validate(arm,original,ad,t,tt,desc,mask,fit,sel,train,query,nets,tr,tau,beta,args,seed+2003,anchors)
        aud+=validate(arm,original,ad,t,tt,desc,mask,fit,audit,train,query,nets,tr,tau,beta,args,seed+3007,anchors)
        state[arm]={k:v.detach().cpu() for k,v in net.state_dict().items()}
        torch.save(state[arm],out/(arm+".pt"))
        write_csv(out/"peft_train_loss.csv",logs); write_csv(out/"selection_episodes.csv",val); write_csv(out/"audit_episodes.csv",aud)
        del net,ad,tt
    va=aggregate(val,refs_of(val)); au=aggregate(aud,refs_of(aud))
    select=lambda rr:max(rr,key=lambda r:(r["selection_score"],r["H_avg"]))
    chosen=select(va); learned=select([r for r in va if r["arm"]!="identity"]) if len(arms)>1 else chosen
    args.locked_key=key(chosen)
    choices={arm:select([r for r in va if r["arm"]==arm]) for arm in arms}
    meta={"fit":fit,"selection":sel,"audit":audit,"anchors":anchors,"selected":chosen,
          "best_trainable":learned,"per_arm":choices,"selection":"base-only mean Avg - .5 paired gain std",
          "refit":"best trainable locked mix/metric/decision; full base only; no test fitting",
          "C1":"original-space residual transported, not retrained in each adapted arm",
          "args":vars(args)}
    (out/"selected.json").write_text(json.dumps(meta,indent=2))
    write_csv(out/"selection_summary.csv",va); write_csv(out/"audit_summary.csv",au)
    torch.save({"models":{k:v.state_dict() for k,v in nets.items()},"meta":meta},out/"c1_base.pt")
    # Refit selected trainable arm BEFORE any official test is evaluated.
    refit=None
    if args.full_refit and learned["arm"]!="identity":
        arm=learned["arm"]; torch.manual_seed(seed+901)
        refit=PEFT(model.clip_model,arm,args).to(t.device)
        fullix=list(range(len(base_ds)))
        rl=train_peft(model,refit,base_ds,fullix,ids,t,tokens,original,args,seed,args.refit_steps)
        write_csv(out/"refit_train_loss.csv",rl)
        fulltrain={i:np.flatnonzero(np.asarray(base_ds.labels)==i).tolist() for i in ids}
        rn,rtr,rr=train_c1(original,t,desc,mask,ids,fulltrain,args,seed+700,tau)
        write_csv(out/"refit_c1_train_loss.csv",rr)
        torch.save({"peft":refit.state_dict(),"c1":{k:v.state_dict() for k,v in rn.items()}},out/"full_refit.pt")
        args.refit_key=(arm+"_full_refit",*key(learned)[1:])
    # Official fixed controls plus per-arm selected and matched C1/D4.
    rows=[]
    for arm in arms:
        net=PEFT(model.clip_model,arm,args).to(t.device); net.load_state_dict(state[arm]); net.eval()
        ad=encode_adapted(model,net,base_ds,list(range(len(base_ds))),args,original)
        if arm=="identity": configs=candidates(arm)
        else:
            a=key(choices[arm])[1]
            configs=[(a,m,k) for m in METRICS for k in DECS]
            # Fixed I5 ablation across blend strengths, not test selection.
            configs+= [(v,m,"C1_D4") for v in (.25,.5,1.) for m in METRICS]
            configs=list(dict.fromkeys(configs))
        official(model,net,arm,configs,dm,cfg,args,seed,nets,tr,tau,anchors,base_ds,original,ad,y,out,rows)
        del net,ad
    if refit is not None:
        arm=learned["arm"]+"_full_refit"; refit.eval()
        ad=encode_adapted(model,refit,base_ds,list(range(len(base_ds))),args,original)
        a=key(learned)[1]
        configs=[(a,m,k) for m in METRICS for k in DECS]
        official(model,refit,arm,configs,dm,cfg,args,seed,rn,rtr,tau,anchors,base_ds,original,ad,y,out,rows)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

def self_test():
    # Tiny real repository CLIP with prompt and combined Q/V gradient checks.
    from models.clip.model import CLIP
    torch.manual_seed(7)
    clip=CLIP(16,32,2,64,16,12,128,64,1,2).float().eval()
    for p in clip.parameters(): p.requires_grad_(False)
    args=argparse.Namespace(depth=2,prompt_tokens=2,rank=2,adapter_width=8,
                           head_lr=.1,head_steps=3,head_cap=.03,query_chunk=16)
    im=torch.randn(4,3,32,32)
    tokens=torch.tensor([[126,2,3,127,0,0,0,0,0,0,0,0]]*3)
    with torch.no_grad():
        orig=unit(clip.encode_image(im).float()); t=unit(clip.encode_text(tokens).float())
    for arm in ARMS:
        net=PEFT(clip,arm,args)
        q=net.visual(im,orig); p=net.text(tokens,t)
        assert q.shape==orig.shape and p.shape==t.shape
        if arm in ("identity","I4_lora","I6_adapter"):
            torch.testing.assert_close(q,orig,atol=1e-5,rtol=1e-5)
        if arm!="identity":
            loss=(q*torch.randn_like(q)).sum()+(p*torch.randn_like(p)).sum()
            loss.backward()
            assert any(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in net.parameters()),arm
        assert all(v.grad is None for v in clip.parameters())
    # Actual incremental head path across three stages.
    bank=None; head=None
    for start in (0,3,6):
        ss=unit(torch.randn(3,5,16)); raw=unit(ss.mean(1))
        mb={"W":torch.eye(16),"gap":unit(torch.randn(1,16))[0],"channel":torch.ones(16)}
        b=make_chunk(ss,raw,torch.zeros_like(raw),raw,mb,.25)
        bank=hprev.append_bank(bank,b); previous=head
        head=safe_head(bank,head,ss,start,args)
        if previous is not None:
            torch.testing.assert_close(head[:start],previous,atol=0,rtol=0)
            assert float((head[start:]-bank["p_C1"][start:]).norm(dim=1).max())<=args.head_cap+1e-5
        sc=all_scores(orig,bank,head,mb,args)
        assert all(v.shape==(4,start+3) and torch.isfinite(v).all() for v in sc.values())
    print("I1-I8 synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg"); p.add_argument("--train_cfg"); p.add_argument("--seed",type=int,default=None)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--train_steps",type=int,default=600)
    p.add_argument("--peft_steps",type=int,default=300); p.add_argument("--refit_steps",type=int,default=500)
    p.add_argument("--peft_lr",type=float,default=.0005); p.add_argument("--preserve",type=float,default=2.)
    p.add_argument("--prompt_tokens",type=int,default=4); p.add_argument("--depth",type=int,default=4)
    p.add_argument("--rank",type=int,default=4); p.add_argument("--adapter_width",type=int,default=128)
    p.add_argument("--train_batch",type=int,default=16); p.add_argument("--encode_batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=-1)
    p.add_argument("--arms",default="I1_visual_prompt,I2_text_prompt,I3_joint_prompt,I4_lora,I6_adapter")
    p.add_argument("--full_refit",action="store_true")
    p.add_argument("--head_steps",type=int,default=10); p.add_argument("--head_lr",type=float,default=.1)
    p.add_argument("--head_cap",type=float,default=.03)
    p.add_argument("--episode_way",type=int,default=5); p.add_argument("--val_episodes",type=int,default=3)
    p.add_argument("--width",type=int,default=128); p.add_argument("--steps",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--desc_limit",type=int,default=12)
    p.add_argument("--ridge",type=float,default=.5); p.add_argument("--random_dim",type=int,default=1024)
    p.add_argument("--query_chunk",type=int,default=512); p.add_argument("--output",default="output/solution_i1_i8")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.data_cfg or not args.train_cfg: p.error("--data_cfg and --train_cfg required")
    if min(args.repeats,args.train_steps,args.peft_steps,args.refit_steps,args.prompt_tokens,args.depth,args.rank,args.train_batch,args.encode_batch,args.head_steps,args.episode_way,args.val_episodes,args.steps,args.width,args.desc_limit,args.random_dim,args.query_chunk)<1 or args.width%4 or not 0<args.ridge<=1 or not 0<args.head_cap<=.1:
        p.error("Invalid settings")
    run(args)

if __name__=="__main__":
    main()
