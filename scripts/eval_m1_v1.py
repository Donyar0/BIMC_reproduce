"""M1-V1: fixed-reference semantic response adaptation on real FSCIL sessions.
E0 raw text; E1 K5+raw text; E1_FIXED K5+fixed attributes;
E2 direct attribute differences; E3 generic concepts; E4 mixed concepts;
E4_H same as E4 with historical robust penalty; E5 session context tuning.
REF_K2_FUSED is the previous K2 fused reference, not our proposed classifier.
No M2, no simulated increments, no historical image replay, no test tuning.
"""
import argparse,hashlib,json,sys,time,subprocess,csv
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eval_k5_v1 import unit,fixed,means,split_ids,text_for,read_knowledge
from eval_k5_classifier_ablation import uniform
from eval_splice_fscil_llm_dict import load_atoms,canon
from eval_attribute_foundation import get_asset

METHODS=("E0","E1","E1_FIXED","E2","E3","E4","E4_H","E5","REF_K2_FUSED")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@torch.no_grad()
def visual_cache(cache,tag,ids,labels,args):
    key=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:20]
    path=cache/(tag+"_"+key+".npz")
    if not path.exists():
        raise FileNotFoundError("Missing K5 cache; first build exact split/seed with K5-V1: "+str(path))
    with np.load(path,allow_pickle=False) as f:
        y=f["y"]
        if not np.array_equal(f["ids"],ids) or not np.array_equal(y,np.asarray(labels)[ids]):
            raise ValueError("K5 cache identity mismatch: "+str(path))
        raw=f["g"];c=f["c"]
    if raw.ndim!=2 or c.shape!=(len(raw),49,raw.shape[-1]):
        raise ValueError("Unexpected K5 contribution shape")
    native=[];enhanced=[]
    for i in range(0,len(raw),args.train_batch):
        v=torch.as_tensor(raw[i:i+args.train_batch],device=args.device,dtype=torch.float32)
        q=torch.as_tensor(c[i:i+args.train_batch],device=args.device,dtype=torch.float32)
        native.append(v)
        enhanced.append(uniform(v,q,args.k5_radius)[0])
    return torch.cat(native),torch.cat(enhanced),y

def unique_words(words):
    seen=set();out=[]
    for w in words:
        k=canon(w)
        if k and k not in seen:
            seen.add(k);out.append(w)
    return out

@torch.no_grad()
def encode_words(model,words,args):
    import models.clip.clip as clip
    key=hashlib.sha256((args.backbone+"\nraw-bare-fp32-v1\n"+"\n".join(words)).encode()).hexdigest()
    folder=Path(args.dictionary_cache);folder.mkdir(parents=True,exist_ok=True)
    path=folder/(key+".npy")
    if path.exists():
        raw=torch.from_numpy(np.load(path,allow_pickle=False)).to(args.device)
    else:
        chunks=[]
        for i in range(0,len(words),args.batch):
            tokens=clip.tokenize(words[i:i+args.batch]).to(args.device)
            chunks.append(unit(model.encode_text(tokens).float()).cpu())
        raw=torch.cat(chunks).to(args.device)
        tmp=path.with_suffix(".tmp.npy")
        np.save(tmp,raw.cpu().numpy());tmp.replace(path)
    if raw.shape!=(len(words),model.text_projection.shape[-1]) or not torch.isfinite(raw).all():
        raise ValueError("Bad dictionary cache")
    return unit(raw)

@torch.no_grad()
def select_words(V,relevance,n,initial=None,threshold=.98):
    # Greedy relevance times angular novelty. Same rule for all candidate pools.
    # Does not orthogonalize semantic directions or use future/query images.
    sim=torch.zeros(len(V),device=V.device)
    if initial is not None and len(initial):
        for z in initial.split(128):
            sim=torch.maximum(sim,(V@z.T).abs().amax(1))
    score=relevance/relevance.max().clamp_min(1e-12)
    used=torch.zeros(len(V),device=V.device,dtype=torch.bool)
    picks=[]
    for _ in range(n):
        value=(score*(1-sim.square()).clamp_min(0)).masked_fill(used|(sim>=threshold),-1)
        j=int(value.argmax())
        if float(value[j])<0:raise RuntimeError("Insufficient diverse atoms; adjust declared dictionary size/threshold")
        used[j]=True;picks.append(j)
        sim=torch.maximum(sim,(V@V[j]).abs().clamp(max=1))
    return picks

@torch.no_grad()
def make_dictionaries(model,ds,dm,base,base_visual,base_text,args,out):
    vocab=Path(args.vocab) if args.vocab else get_asset(Path(args.attribute_cache),"vocab/laion.txt")
    generic=unique_words([x.strip() for x in vocab.read_text(encoding="utf-8").splitlines() if x.strip()][-args.generic_pool:])
    llm,_,prov=load_atoms(ds,list(dm.class_names[:base]),Path(args.llm_vocab))
    generic_keys=set(map(canon,generic))
    # Keep common concept identity intact. LLM-only replacements are disjoint lexically.
    llm=[w for w in unique_words(llm) if canon(w) not in generic_keys]
    vg=encode_words(model,generic,args);vl=encode_words(model,llm,args)
    ref=torch.cat([unit(base_visual),base_text])
    def relevance(v):return (v@ref.T).square().mean(1)
    rg,rl=relevance(vg),relevance(vl)
    common=select_words(vg,rg,args.atoms-args.llm_atoms,threshold=args.dedup)
    common_v=vg[common]
    # select_words excludes common entries by angular novelty
    ga=select_words(vg,rg,args.llm_atoms,common_v,args.dedup)
    la=select_words(vl,rl,args.llm_atoms,common_v,args.dedup)
    words={"A":[generic[i] for i in common+ga],"B":[generic[i] for i in common]+[llm[i] for i in la]}
    D={"A":torch.cat([common_v,vg[ga]]),"B":torch.cat([common_v,vl[la]])}
    info={"words":words,"llm_provenance":prov,"generic_sha256":digest(vocab),
          "llm_sha256":digest(args.llm_vocab),"generic_pool":len(generic),"llm_pool_after_lexical_dedup":len(llm),
          "note":"V2 was authored using base class names/domain but in a research-context conversation; not independently future-blind. All directions selected using base support and base texts only. Same K and shared common subset; raw uncentered CLIP embeddings."}
    (out/"dictionaries.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    torch.save({k:v.cpu() for k,v in D.items()},out/"directions.pt")
    for k,v in D.items():
        s=torch.linalg.svdvals(v)
        print("DICTIONARY",k,v.shape,"sigma_min/max",float(s[-1]),float(s[0]),flush=True)
    return D

class Encoder:
    """Rows of D are unit directions; code @ D reconstructs features."""
    def __init__(self,D,args):
        self.D=D;self.l1=args.l1;self.l2=args.l2;self.steps=args.code_steps
        self.tol=args.code_tol;self.batch=args.code_batch
        self.L=float(torch.linalg.eigvalsh(D.T@D)[-1])+self.l2+1e-6
        # Strongly convex accelerated proximal gradient; L2 gives mu=l2.
        self.beta=(self.L**.5-self.l2**.5)/(self.L**.5+self.l2**.5)
    @torch.no_grad()
    def __call__(self,x):
        all_h=[];all_err=[];all_kkt=[];iterations=[]
        for z in x.split(self.batch):
            h=z.new_zeros(len(z),len(self.D));y=h.clone()
            target=z@self.D.T
            for step in range(1,self.steps+1):
                grad=(y@self.D)@self.D.T-target+self.l2*y
                u=y-grad/self.L
                new=u.sign()*(u.abs()-self.l1/self.L).clamp_min(0)
                y=new+self.beta*(new-h);h=new
                if step%25==0 or step==self.steps:
                    g=(h@self.D)@self.D.T-target+self.l2*h
                    kkt=torch.where(h.abs()>1e-7,(g+self.l1*h.sign()).abs(),(g.abs()-self.l1).clamp_min(0)).amax(1)
                    if float(kkt.max())<=self.tol:break
            all_h.append(h);all_kkt.append(kkt);iterations.append(step)
            all_err.append((z-h@self.D).norm(dim=-1))
        h=torch.cat(all_h);err=torch.cat(all_err);kkt=torch.cat(all_kkt)
        stats=dict(error_mean=float(err.mean()),error_max=float(err.max()),
            kkt_mean=float(kkt.mean()),kkt_max=float(kkt.max()),
            converged_pct=float((kkt<=self.tol).float().mean()*100),
            active_mean=float((h.abs()>1e-7).sum(1).float().mean()),iterations_max=max(iterations))
        if not torch.isfinite(h).all() or not torch.isfinite(kkt).all() or stats["kkt_max"]>self.tol:
            raise RuntimeError("Elastic Net inadequate convergence: "+str(stats))
        return h,stats

def compose(t,delta,radius,b0=None,dh=None):
    # Tangent correction with common tan(angle) trust radius.
    dot=(delta*t).sum(-1,keepdim=True)
    tang=delta-dot*t
    alpha=(radius/tang.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
    raw=t+alpha*tang
    norm=raw.norm(dim=-1,keepdim=True)
    code=None if b0 is None else (b0+alpha*(dh-dot*b0))/norm
    return raw/norm,code

class Explicit(nn.Module):
    def __init__(self,t,delta,radius,b0=None,H=None):
        super().__init__()
        self.t=t;self.delta=delta;self.radius=radius;self.b0=b0;self.H=H
        self.w=nn.Parameter(t.new_zeros(delta.shape[:2]))
    def forward(self):
        d=(self.delta*self.w[:,:,None]).sum(1)
        dh=None if self.H is None else (self.H*self.w[:,:,None]).sum(1)
        return compose(self.t,d,self.radius,self.b0,dh)

class Prompt(nn.Module):
    def __init__(self,model,names,t,radius):
        super().__init__()
        import models.clip.clip as clip
        from eval_clip_failure import PROMPT
        self.model=model;self.t=t;self.radius=radius
        self.tokens=clip.tokenize([PROMPT.format(c.replace("_"," ").replace("-"," ")) for c in names]).to(t.device)
        ctx=clip.tokenize(["a photo of a"]).to(t.device)
        n=int(ctx[0].argmax())-1
        if n!=4 or not torch.equal(self.tokens[:,1:1+n],ctx[:,1:1+n].expand(len(t),-1)):
            raise ValueError("Prompt prefix tokenization mismatch")
        with torch.no_grad():self.emb=model.token_embedding(self.tokens).detach()
        self.n=n;self.ctx=nn.Parameter(self.emb[0,1:1+n].clone())
        with torch.no_grad():
            check=self.raw()
            torch.testing.assert_close(check,t,atol=2e-5,rtol=2e-5)
    def raw(self):
        m=self.model
        x=torch.cat([self.emb[:,:1],self.ctx[None].expand(len(self.t),-1,-1),self.emb[:,1+self.n:]],1)
        x=(x+m.positional_embedding.to(x.dtype)).permute(1,0,2)
        x=m.transformer(x).permute(1,0,2)
        x=m.ln_final(x).to(m.text_projection.dtype)
        return unit((x[torch.arange(len(x),device=x.device),self.tokens.argmax(-1)]@m.text_projection).float())
    def forward(self):
        p=self.raw()
        dot=(p*self.t).sum(-1,keepdim=True)
        # Same tangent radius as explicit adaptation; near/behind hemisphere is capped.
        delta=(p-dot*self.t)/dot.clamp_min(.1)
        return compose(self.t,delta,self.radius)

def old_penalty(t,t0,mu,radii,args):
    if mu is None or not len(mu):return t.new_zeros(())
    d=t-t0
    worst=mu@d.T+radii[:,None]*d.norm(dim=-1)[None,:]
    return (args.scale*(worst-args.history_eps).relu()).square().mean()

def fit(net,x,y,old,t0,mu,radii,history,args,session,method):
    # Full current-session real support objective. No historical support features.
    # Sum CE + fixed prior is divided by N for numerical scaling.
    par=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.Adam(par,lr=args.prompt_lr if isinstance(net,Prompt) else args.lr)
    steps=args.base_steps if session==0 else args.inc_steps
    logs=[];start=time.monotonic()
    for step in range(steps+1):
        t,b=net()
        bank=t if old is None else torch.cat([old,t])
        ce=F.cross_entropy(args.scale*(x@bank.T),y)
        prior=(t-t0).square().sum()/2
        hist=old_penalty(t,t0,mu,radii,args) if history else t.new_zeros(())
        loss=ce+args.prior*prior/len(x)+args.history_weight*hist
        if not torch.isfinite(loss):raise RuntimeError("Nonfinite objective: "+method)
        if step==0 or step==steps or step%20==0:
            with torch.no_grad():
                logs.append(dict(method=method,session=session,step=step,loss=float(loss),
                    ce=float(ce),prior=float(prior),history=float(hist),
                    support_acc=float(((x@bank.T).argmax(1)==y).float().mean()*100),
                    drift=float((t-t0).norm(dim=-1).mean())))
            print(method,session,step,round(float(loss),5),flush=True)
        if step==steps:break
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(par,5.)
        opt.step()
    with torch.no_grad():t,b=net()
    return t.detach(),None if b is None else b.detach(),logs,sum(p.numel() for p in par),time.monotonic()-start

@torch.no_grad()
def history_stats(v,y,lo,end):
    yy=torch.as_tensor(y-lo,device=v.device,dtype=torch.long)
    mu=means(v,yy,end-lo)
    r=torch.stack([(v[yy==i]-mu[i]).norm(dim=-1).quantile(.9) for i in range(end-lo)])
    return mu,r

def append(bank,key,x):
    bank[key]=x.detach() if key not in bank else torch.cat([bank[key],x.detach()])

def run(ds,args):
    from eval_clip_failure import config,fingerprint,write_csv
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    start=time.monotonic();cfg=config(ds,args);dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task];base=ends[0]
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):
        raise ValueError("Noncontiguous class IDs")
    if ds=="miniimagenet":
        def order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                r=csv.reader(f);next(r);return list(dict.fromkeys(x[1] for x in r))
        if order("train")!=order("test"):raise ValueError("MiniImageNet label order mismatch")
    knowledge,khash=read_knowledge(Path(args.knowledge_root)/(ds+".json"),dm.class_names)
    indices=split_ids(dm,cfg,args)
    cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+"_k5_last_contrib_sum2_v1")
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    # Git metadata is optional: worktrees, copied scripts and exported repos
    # may not expose a usable .git directory. Never abort training for this.
    git=None
    for directory in (Path.cwd(),Path(__file__).resolve().parents[1]):
        try:
            git=subprocess.check_output(
                ["git","rev-parse","HEAD"],cwd=directory,text=True,
                stderr=subprocess.DEVNULL).strip()
            break
        except (OSError,subprocess.CalledProcessError):
            continue
    if git is None:
        print("WARNING: Git commit unavailable; continuing with script SHA256",flush=True)
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,knowledge_sha256=khash,script_sha256=digest(Path(__file__).resolve()),encoder_solver="strongly_convex_apg_v2",complete=False,
        note="Real FSCIL; V2 LLM vocabulary base-name checked but non-blind generation provenance; six descriptions preauthored using known class names and used only at arrival. M1 TEXT classifiers except REF. No M2. Visual K5 fixed; visual codes are on-demand interface, sampled support diagnostics only. E5 ordinary knowledge-preserving prompt baseline, not explicit concept optimization.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    banks={};codes={};rows=[];train=[];timings=[];solver=[];preds={}
    qraw=[];qk=[];qy=[];qids=[]
    mu_old=None;r_old=None;enc=None;D=None
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        ids=np.concatenate([indices[f"support_{i}"] for i in range(lo,end)])
        raw,v,y=visual_cache(cache,f"support_s{session}",ids,dm.train_targets,args)
        yy=torch.as_tensor(y,device=args.device,dtype=torch.long)
        t,desc=text_for(model,dm,knowledge,lo,end,args)
        mu,radii=history_stats(v,y,lo,end)
        if session==0:
            D=make_dictionaries(model,ds,dm,base,mu,t,args,out)
            enc={k:Encoder(z,args) for k,z in D.items()}
        # Only current class texts and current support samples are used.
        # K5 visual response is not trained in this version.
        code_data={}
        for k in ("A","B"):
            h,stat=enc[k](torch.cat([t,desc.flatten(0,1)]))
            solver.append(dict(session=session,dictionary=k,kind="text",**stat))
            b0=h[:len(t)]
            H=h[len(t):].reshape(len(t),desc.shape[1],-1)-b0[:,None]
            code_data[k]=(b0,H)
            # Bounded diagnostic sample: <=5 actual support images per class.
            ix=np.concatenate([np.flatnonzero(y==j)[:5] for j in range(lo,end)])
            _,stat=enc[k](v[ix])
            solver.append(dict(session=session,dictionary=k,kind="support_visual_sample",**stat))
        append(banks,"E0",t);append(banks,"E1",t)
        te=fixed(t,desc,args.k5_radius)
        append(banks,"E1_FIXED",te)
        append(banks,"REF_K2_FUSED",unit(te+unit(mu)))
        new_text={};new_code={}
        for method in ("E2","E3","E4","E4_H","E5"):
            if method=="E4_H" and session==0:
                p,b=new_text["E4"],new_code["E4"]
                append(banks,method,p);append(codes,method,b)
                continue
            if method=="E2":
                net=Explicit(t,desc-t[:,None],args.response_radius)
            elif method=="E5":
                net=Prompt(model,dm.class_names[lo:end],t,args.response_radius)
            else:
                k="A" if method=="E3" else "B"
                b0,H=code_data[k]
                net=Explicit(t,H@D[k],args.response_radius,b0,H)
            p,b,ls,npar,seconds=fit(net,v,yy,banks.get(method),t,mu_old,r_old,method=="E4_H",args,session,method)
            if method=="E5":
                b,stat=enc["B"](p)
                solver.append(dict(session=session,dictionary="B",kind="prompt_output",**stat))
            new_text[method]=p;new_code[method]=b
            append(banks,method,p)
            if b is not None:
                append(codes,method,b)
                k="A" if method=="E3" else "B"
                err=(p-b@D[k]).norm(dim=-1)
                solver.append(dict(session=session,dictionary=k,kind=method+"_adapted",
                    error_mean=float(err.mean()),error_max=float(err.max())))
            train.extend(ls);timings.append(dict(method=method,session=session,parameters=npar,seconds=seconds))
            # Save only trainable state, not frozen CLIP or historical image features.
            torch.save({name:p.detach().cpu() for name,p in net.named_parameters() if p.requires_grad},
                out/f"{method}_s{session}.pt")
            del net
        mu_old=mu if mu_old is None else torch.cat([mu_old,mu])
        r_old=radii if r_old is None else torch.cat([r_old,radii])
        del raw,v,yy
        # New cohort evaluation only. Old evaluation features never used by fit.
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{i}"] for i in range(lo,end)])
            labels=dm.train_targets
        else:
            labels=np.asarray(dm.test_targets);ids=np.flatnonzero((labels>=lo)&(labels<end))
        raw,v,y=visual_cache(cache,f"{args.split}_query_s{session}",ids,labels,args)
        qraw.append(raw.cpu());qk.append(v.cpu());qy.append(y);qids.append(ids)
        del raw,v
        yall=torch.as_tensor(np.concatenate(qy),device=args.device,dtype=torch.long)
        with torch.no_grad():
            raw=torch.cat(qraw).to(args.device);v=torch.cat(qk).to(args.device)
            for method in METHODS:
                q=raw if method=="E0" else v
                r,pred=metrics(q@banks[method].T,yall,base,lo,method,session)
                rows.append(r);preds[f"{method}_s{session}"]=pred.cpu().numpy()
            preds[f"y_s{session}"]=yall.cpu().numpy();preds[f"index_s{session}"]=np.concatenate(qids)
        del raw,v
        write_csv(out/"session.csv",rows);write_csv(out/"training.csv",train)
        write_csv(out/"encoding.csv",solver);write_csv(out/"timing.csv",timings)
        print(ds,session,{r["method"]:round(r["acc"],3) for r in rows if r["session"]==session},flush=True)
        torch.save(dict(text={k:v.cpu() for k,v in banks.items()},responses={k:v.cpu() for k,v in codes.items()},
            historical_mean=mu_old.cpu(),historical_radius=r_old.cpu(),
            encoder=dict(l1=args.l1,l2=args.l2,steps=args.code_steps,tol=args.code_tol,solver="strongly_convex_apg_v2"),
            note="D stored as rows. Responses normalized consistently with M1 explicit text features. Only class statistics and text responses; no individual historical image responses."),
            out/"m2_interface.pt")
    summary=[]
    for method in METHODS:
        rr=[r for r in rows if r["method"]==method];last=rr[-1]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=method,
            avg=float(np.mean([r["acc"] for r in rr])),final=last["acc"],
            final_base=last["base_acc"],final_novel=last["novel_acc"],
            final_novel_within=last["novel_within"],final_novel_to_base=last["novel_to_base_pct"],
            final_base_to_novel=last["base_to_novel_pct"],session_acc=json.dumps([r["acc"] for r in rr])))
    write_csv(out/"summary.csv",summary)
    np.savez_compressed(out/"predictions.npz",**preds);np.savez_compressed(out/"indices.npz",**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True);return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(9)
    args=SimpleNamespace(l1=.025,l2=.1,code_steps=400,code_tol=.001,code_batch=8,
        scale=20.,prior=20.,history_eps=.02,history_weight=1.,lr=.03,prompt_lr=.002,base_steps=3,inc_steps=3)
    D=unit(torch.randn(24,8));x=unit(torch.randn(12,8));t=unit(torch.randn(3,8))
    desc=unit(torch.randn(3,6,8));enc=Encoder(D,args)
    h,stat=enc(torch.cat([t,desc.flatten(0,1)]))
    assert stat["kkt_max"]<=args.code_tol
    # Ill-conditioned correlated atoms: test solver, not incremental training.
    Dc=unit(torch.randn(1,64)+.04*torch.randn(1024,64))
    xc=unit(torch.randn(8,64))
    correlated_args=SimpleNamespace(l1=args.l1,l2=args.l2,code_steps=4000,code_tol=args.code_tol,code_batch=8)
    _,cs=Encoder(Dc,correlated_args)(xc)
    assert cs["converged_pct"]==100.0
    print("PASS: correlated dictionary strict KKT",cs["kkt_max"],flush=True)
    b0=h[:3];H=h[3:].reshape(3,6,-1)-b0[:,None]
    net=Explicit(t,H@D,.5,b0,H)
    p,b=net();torch.testing.assert_close(p,t);torch.testing.assert_close(b,b0)
    with torch.no_grad():net.w.normal_(0,.2)
    p,b=net()
    residual=t-b0@D
    # The unrepresented original component is retained (scaled only by normalization).
    proj=(p*t).sum(-1,keepdim=True)
    dot=(p-b@D)
    expected=residual*proj
    # Tangent projection also scales the original residual by (1-alpha*dot_raw).
    delta=((H@D)*net.w[:,:,None]).sum(1);dp=(delta*t).sum(-1,keepdim=True)
    tang=delta-dp*t;alpha=(.5/tang.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
    torch.testing.assert_close(dot,expected*(1-alpha*dp),atol=3e-6,rtol=3e-6)
    y=torch.arange(3).repeat_interleave(4)
    p,b,ls,n,elapsed=fit(net,x,y,None,t,None,None,False,args,0,"test")
    assert torch.isfinite(p).all() and n==18
    assert float(old_penalty(t,t,unit(torch.randn(2,8)),torch.ones(2),args))==0
    sel=select_words(D,torch.ones(len(D)),5)
    assert len(set(sel))==5
    print("PASS: Elastic Net KKT, response identity and residual algebra, explicit fit, history zero, dictionary selection")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--train-batch",type=int,default=128);p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--cache-dir",default="output/k5_cache");p.add_argument("--output",default="output/m1_v1")
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--attribute-cache",default="output/attribute_foundation_cache")
    p.add_argument("--dictionary-cache",default="output/m1_dictionary_cache")
    p.add_argument("--vocab");p.add_argument("--llm-vocab",default=str(ROOT/"description"/"fscil_llm_visual_atoms_v2.json"))
    p.add_argument("--generic-pool",type=int,default=10000);p.add_argument("--atoms",type=int,default=1024)
    p.add_argument("--llm-atoms",type=int,default=256);p.add_argument("--dedup",type=float,default=.98)
    p.add_argument("--l1",type=float,default=.025);p.add_argument("--l2",type=float,default=.1)
    p.add_argument("--code-steps",type=int,default=4000);p.add_argument("--code-tol",type=float,default=.001)
    p.add_argument("--code-batch",type=int,default=128)
    p.add_argument("--k5-radius",type=float,default=.25);p.add_argument("--response-radius",type=float,default=.5)
    p.add_argument("--scale",type=float,default=20.);p.add_argument("--prior",type=float,default=20.)
    p.add_argument("--history-weight",type=float,default=1.);p.add_argument("--history-eps",type=float,default=.02)
    p.add_argument("--lr",type=float,default=.03);p.add_argument("--prompt-lr",type=float,default=.002)
    p.add_argument("--base-steps",type=int,default=80);p.add_argument("--inc-steps",type=int,default=60)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.dataset=="all" and args.data_root:p.error("Single dataset required for data-root")
    if not (0<args.llm_atoms<args.atoms<=args.generic_pool and 0<args.dedup<1 and args.l1>=0 and args.l2>0
            and 0<args.k5_radius<1 and args.response_radius>0 and args.prior>=0 and args.history_weight>=0
            and min(args.batch,args.train_batch,args.code_batch,args.code_steps,args.code_tol,args.lr,args.prompt_lr,args.base_steps,args.inc_steps,args.scale)>0):
        p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        torch.manual_seed(args.seed)
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
