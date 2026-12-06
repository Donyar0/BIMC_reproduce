"""Class-conditioned concept selection and interaction on fixed Mini-FSCIL.
Frozen CLIP and original SpLiCE atoms; no future class statistics in fitting.
All learned rules trained only on base support episodes, then frozen.
No official test, no new dictionary, no historical image replay.
"""
import argparse, hashlib, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_clip_failure import config, DATASETS, write_csv
from eval_mini_fscil import BASE, ENDS, load_problem, evaluate_session, unit
from eval_attribute_foundation import dictionary

FIXED=("NATIVE_FIXED","GLOBAL","LOCAL_V","LOCAL_T","LOCAL_VT","LOCAL_PGA","LOCAL_GRAM")
LEARNED=("LEARN_DIAG","LEARN_ADAPT","LEARN_GRAM","LEARN_JOINT")
METHODS=FIXED+LEARNED

def aff(x,D,mu):
    return (unit(x-mu)@D.T).clamp_min(0)

def scale(a):
    return a/a.amax(-1,keepdim=True).clamp_min(1e-8)

def weighted_norm(x):
    return F.normalize(x,dim=-1,eps=1e-8)

def native_proto(v,t):
    return unit(unit(v)+unit(t))

def original_global(q,qa,S,A,T,TA):
    # Exact construction of preceding CONCEPT_FIXED: each sample has two
    # unit blocks, then average visual representations and fuse with text.
    vp=torch.stack([unit(torch.cat((x,weighted_norm(a)),1)).mean(0) for x,a in zip(S,A)])
    tp=unit(torch.cat((T,weighted_norm(TA)),1))
    return unit(torch.cat((q,weighted_norm(qa)),1))@unit(unit(vp)+tp).T

@torch.no_grad()
def stats(S,A,T,TA,D):
    # Padding permits a genuinely heterogeneous support episode. Masked
    # rows are zero and never contribute to means, variance or PGA.
    n=torch.tensor([len(x) for x in S],device=D.device,dtype=D.dtype)
    c=len(S);l=int(n.max().item());d=D.shape[1];k=len(D)
    X=D.new_zeros(c,l,d);Y=D.new_zeros(c,l,k)
    mask=torch.arange(l,device=D.device)[None,:]<n[:,None]
    for i,(x,a) in enumerate(zip(S,A)):
        X[i,:len(x)]=x;Y[i,:len(x)]=a
    v=X.sum(1)/n[:,None]
    a=Y.sum(1)/n[:,None]
    var=((Y-a[:,None]).square()*mask[:,:,None]).sum(1)/(n[:,None]-1).clamp_min(1)
    mu=unit(v)
    co=(X*mu[:,None]).sum(-1,keepdim=True).clamp(-1,1)
    tangent=X-co*mu[:,None]
    sn=tangent.norm(dim=-1,keepdim=True)
    U=tangent*(torch.atan2(sn,co)/sn.clamp_min(1e-8))*mask[:,:,None]
    # Nonzero right-singular space from the small support Gram matrix.
    # Subspace projection is invariant to arbitrary SVD basis signs.
    # Float64 eigendecomposition of the small matrix avoids rank noise.
    eig,V=torch.linalg.eigh((U@U.transpose(1,2)).double())
    rank=min(4,l);e=eig[:,-rank:].float();V=V[:,:,-rank:].float()
    keep=(e>e[:,-1:].clamp_min(1e-8)*1e-5)&(e>1e-8)
    B=(U.transpose(1,2)@V)/e.clamp_min(1e-8).sqrt()[:,None,:]
    B=B*keep[:,None,:]
    energy=(B.transpose(1,2)@D.T).square().sum(1).clamp(0,1)
    # Separately normalized affinities avoid privileging a modality merely
    # because its feature-to-dictionary similarity scale is larger.
    av=scale(a);at=scale(TA);pg=scale(energy.sqrt())
    return dict(v=v,t=T,a=av,b=at,pga=pg,se=scale(var.sqrt())/n[:,None].sqrt(),
                n=n,rank=keep.sum(1),native=native_proto(v,T))

def pick(st,D,kind,k):
    a,b,g=st["a"],st["b"],st["pga"]
    if kind=="LOCAL_V":r=a
    elif kind=="LOCAL_T":r=b
    elif kind=="LOCAL_VT":r=(a+b)/2
    else:r=(a+b+g)/3
    ix=r.topk(k,dim=1,sorted=True).indices
    def take(x):return x.gather(1,ix)
    a,b,g,se=map(take,(a,b,g,st["se"]))
    n=st["n"][:,None].rsqrt().expand_as(a)
    # Same class-independent six features for all atoms and all episodes.
    feats=torch.stack((a,b,g,se,(a-b).abs(),n),-1)
    proto=weighted_norm(weighted_norm(a)+weighted_norm(b))
    return dict(ix=ix,D=D[ix],proto=proto,feats=feats,n=st["n"],
                rank=st["rank"],native=st["native"])

class Rule(nn.Module):
    def __init__(self,adaptive=False,joint=False):
        super().__init__()
        self.atom=nn.Sequential(nn.Linear(6,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.atom[-1].weight);nn.init.zeros_(self.atom[-1].bias)
        self.conf=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,1)) if adaptive else None
        if self.conf is not None:
            nn.init.zeros_(self.conf[-1].weight);nn.init.zeros_(self.conf[-1].bias)
        self.mix=nn.Parameter(torch.zeros(())) if joint else None
    def forward(self,f):
        w=2*torch.sigmoid(self.atom(f).squeeze(-1))
        alpha=f.new_full((len(f),),.5)
        if self.conf is not None:
            summary=torch.cat((f.mean(1),f[:,:,0].amax(1,keepdim=True)),dim=1)
            alpha=torch.sigmoid(self.conf(summary).squeeze(1))
        beta=torch.sigmoid(self.mix) if self.mix is not None else None
        return w,alpha,beta

def scores(q,qa,bank,kind,net=None,detail=False):
    native=q@bank["native"].T
    # Shape C x B x K; each class uses its own selected semantic atoms.
    ql=qa[:,bank["ix"]].permute(1,0,2).contiguous()
    p=bank["proto"]
    if net is None:
        w=torch.ones_like(p);alpha=p.new_full((len(p),),.5);beta=None
    else:w,alpha,beta=net(bank["feats"])
    qw=ql*w[:,None];pw=p*w
    diag=(weighted_norm(qw)*weighted_norm(pw)[:,None]).sum(-1).T
    gram=None
    if kind in ("LOCAL_GRAM","LEARN_GRAM","LEARN_JOINT") or detail:
        # Gram numerator contains diagonal and off-diagonal atom pairs.
        # D is not orthogonal: this is geometric interaction, not proof
        # of compositional semantics. No free CxC or KxK learned matrix.
        x=qw@bank["D"]
        t=(pw[:,None]@bank["D"]).squeeze(1)
        gram=(weighted_norm(x)*weighted_norm(t)[:,None]).sum(-1).T
    if kind in ("LOCAL_GRAM","LEARN_GRAM"):concept=gram
    elif kind=="LEARN_JOINT":concept=(1-beta)*diag+beta*gram
    else:concept=diag
    score=(1-alpha[None])*native+alpha[None]*concept
    if detail:
        return score,dict(alpha=float(alpha.mean()),weight_mean=float(w.mean()),
            weight_std=float(w.std(unbiased=False)),beta=float(beta) if beta is not None else None,
            diag_mean=float(diag.mean()),gram_mean=float(gram.mean()) if gram is not None else None)
    return score

def train(S,A,T,TA,D,args):
    torch.manual_seed(args.seed)
    nets={m:Rule(m!="LEARN_DIAG",m=="LEARN_JOINT").to(D.device) for m in LEARNED}
    # Same atom network initialization across all arms.
    for m in LEARNED[1:]:nets[m].atom.load_state_dict(nets[LEARNED[0]].atom.state_dict())
    opts={m:torch.optim.AdamW(n.parameters(),lr=args.lr,weight_decay=.01) for m,n in nets.items()}
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,7310]))
    logs=[]
    for step in range(1,args.steps+1):
        cs=rng.choice(BASE,10,replace=False)
        # Half old-like abundant and half novel-like 5-shot, disjoint query.
        ns=[5 if j<5 else min(25,len(S[c])-5) for j,c in enumerate(cs)]
        order=[rng.choice(len(S[c]),n+5,replace=False) for c,n in zip(cs,ns)]
        ss=[S[c][i[:n]] for c,n,i in zip(cs,ns,order)]
        aa=[A[c][i[:n]] for c,n,i in zip(cs,ns,order)]
        q=torch.cat([S[c][i[n:]] for c,n,i in zip(cs,ns,order)])
        qa=torch.cat([A[c][i[n:]] for c,n,i in zip(cs,ns,order)])
        y=torch.arange(len(cs),device=D.device).repeat_interleave(5)
        bank=pick(stats(ss,aa,T[cs],TA[cs],D),D,"LOCAL_PGA",args.k)
        for m,net in nets.items():
            s=scores(q,qa,bank,m,net)
            ce=F.cross_entropy(20*s,y)
            # Same weak prior against arbitrary concept reweighting.
            w,alpha,beta=net(bank["feats"])
            reg=(w-1).square().mean()
            loss=ce+.01*reg
            opts[m].zero_grad(set_to_none=True);loss.backward();opts[m].step()
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss: "+m)
            if step==1 or step%100==0 or step==args.steps:
                logs.append(dict(method=m,step=step,loss=float(loss.detach()),ce=float(ce.detach()),
                    weight_reg=float(reg.detach()),alpha=float(alpha.detach().mean()),
                    beta=float(beta.detach()) if beta is not None else None,
                    accuracy=float(100*(s.argmax(1)==y).float().mean())))
        if step%100==0 or step==args.steps:print("training",step,args.steps,flush=True)
    return nets,logs

@torch.no_grad()
def run(ds,args):
    start=time.monotonic();p=load_problem(ds,args);cfg=config(ds,args)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dh=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+json.dumps(words).encode()).hexdigest()
    D,mi,mt=[torch.as_tensor(v,device=args.device,dtype=torch.float32) for v in (D,mi,mt)]
    S,Q,T=p["S"],p["Q"],p["T"]
    A=[aff(x,D,mi) for x in S[:BASE]];TA=aff(T[:BASE],D,mt)
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,args=vars(args),complete=False,split_hash=p["split_hash"],fingerprint=p["fingerprint"],
        classes=p["classes"].tolist(),dictionary_hash=dh,
        note="Fixed native fusion and exact preceding global concept control. Local selection uses class visual mean, name-text, or 4-dimensional spherical tangent subspace. Fixed top-k and raw dictionary. All learned arms use identical selected atoms and mixed base-only disjoint support/query episodes. Adaptive alpha mixes native and concept scores inside one classifier; no external ensemble. Gram interaction is geometric, not proven semantic composition. No exact J1/BiMC reproduction, no M3, no official test. Only arrived supports encoded at each session.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    with torch.enable_grad():nets,logs=train(S[:BASE],A,T[:BASE],TA,D,args)
    torch.save({m:n.state_dict() for m,n in nets.items()},out/"models.pt")
    write_csv(out/"training.csv",logs)
    rows=[];preds={};diags=[];selections=[]
    st=None;global_bank=None
    for session,end in enumerate(ENDS):
        lo=ENDS[session-1] if session else 0
        ss=S[lo:end];aa=A if session==0 else [aff(x,D,mi) for x in ss]
        tt=T[lo:end];ta=TA if session==0 else aff(tt,D,mt)
        new=stats(ss,aa,tt,ta,D)
        st=new if st is None else {key:torch.cat((st[key],new[key]),0) for key in new}
        vp=torch.stack([unit(torch.cat((x,weighted_norm(a)),1)).mean(0) for x,a in zip(ss,aa)])
        gp=unit(unit(vp)+unit(torch.cat((tt,weighted_norm(ta)),1)))
        global_bank=gp if global_bank is None else torch.cat((global_bank,gp),0)
        q=torch.cat(Q[:end]);qa=aff(q,D,mi)
        y=np.repeat(np.arange(end),[len(x) for x in Q[:end]])
        banks={k:pick(st,D,k,args.k) for k in ("LOCAL_V","LOCAL_T","LOCAL_VT","LOCAL_PGA")}
        for k,b in banks.items():
            for c in range(end):
                selections.append(dict(session=session,method=k,class_id=c,n_support=int(st["n"][c]),
                    pga_rank=int(st["rank"][c]),atoms=json.dumps(b["ix"][c].cpu().tolist())))
        for m in METHODS:
            if m=="NATIVE_FIXED":s=q@st["native"].T;detail={}
            elif m=="GLOBAL":s=unit(torch.cat((q,weighted_norm(qa)),1))@global_bank.T;detail={}
            else:
                b=banks[m] if m in banks else banks["LOCAL_PGA"]
                chunks=[];dd=[]
                for x,a in zip(q.split(args.chunk),qa.split(args.chunk)):
                    z,d=scores(x,a,b,m,nets.get(m),True);chunks.append(z);dd.append(d)
                s=torch.cat(chunks);detail={k:float(np.mean([v[k] for v in dd])) if dd[0][k] is not None else None for k in dd[0]}
            rr,pr=evaluate_session(s.cpu().numpy(),y,end,m,session)
            rows.extend(rr);preds[f"{m}_s{session}"]=pr
            diags.append(dict(method=m,session=session,**detail))
        preds[f"y_s{session}"]=y
        print(ds,"session",session,{r["method"]:round(r["accuracy"],3) for r in rows if r["session"]==session and r["group"]=="all"},flush=True)
        write_csv(out/"session.csv",rows)
    summary=[]
    for m in METHODS:
        a=[r["accuracy"] for r in rows if r["method"]==m and r["group"]=="all"]
        summary.append(dict(dataset=ds,method=m,seed=args.seed,avg=float(np.mean(a)),final=a[-1],session_acc=json.dumps(a),split_hash=p["split_hash"]))
    write_csv(out/"summary.csv",summary);write_csv(out/"diagnostics.csv",diags);write_csv(out/"selections.csv",selections)
    np.savez_compressed(out/"predictions.npz",**preds)
    (out/"words.json").write_text(json.dumps(words,ensure_ascii=False))
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True)
    return summary

def self_test():
    torch.manual_seed(1)
    d=12;D=unit(torch.randn(80,d));mu=torch.zeros(d)
    T=unit(torch.randn(BASE,d));S=[unit(T[c]+.4*torch.randn(30,d)) for c in range(BASE)]
    A=[aff(x,D,mu) for x in S];TA=aff(T,D,mu)
    st=stats([x[:5] for x in S],[x[:5] for x in A],T,TA,D)
    assert (st["rank"]<=4).all()
    b=pick(st,D,"LOCAL_PGA",16)
    q=S[0][:3];qa=A[0][:3]
    torch.testing.assert_close(scores(q,qa,b,"LOCAL_PGA"),scores(q,qa,b,"LEARN_DIAG",Rule()),atol=1e-6,rtol=1e-6)
    # Verify Gram numerator independently on one query/class.
    u=qa[0,b["ix"][0]];v=b["proto"][0];atoms=b["D"][0]
    torch.testing.assert_close((u@atoms)@(v@atoms),u@(atoms@atoms.T)@v,atol=2e-5,rtol=2e-5)
    from types import SimpleNamespace
    nets,logs=train(S,A,T,TA,D,SimpleNamespace(seed=1,steps=2,lr=.001,k=16))
    assert len(logs)==8
    for m,n in nets.items():assert torch.isfinite(scores(q,qa,b,m,n)).all()
    print("Five-shot rank / initialization parity / Gram identity / mixed episode gradients PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--vocab-size",type=int,default=10000)
    p.add_argument("--k",type=int,default=128);p.add_argument("--chunk",type=int,default=64)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--attribute-cache",default="output/attribute_foundation_cache")
    p.add_argument("--output",default="output/mini_fscil_concept_suite")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if min(a.steps,a.lr,a.k,a.chunk,a.batch)<=0 or a.k>a.vocab_size:p.error("Invalid settings")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if a.dataset=="all" else [a.dataset]:rows.extend(run(ds,a))
        write_csv(Path(a.output)/f"summary_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv",rows)
