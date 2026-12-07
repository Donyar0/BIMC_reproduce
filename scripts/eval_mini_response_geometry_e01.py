"""E01: native response/geometry factorial; train-only Mini-FSCIL.
No explicit concept dictionary. Geometry is a proxy intervention, not
identified B-only adaptation. Fixed base-text span and bounded symmetric
non-isometric transform; matched frozen and current-only update controls.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import DATASETS,write_csv
from eval_mini_fscil import BASE,ENDS,load_problem,evaluate_session,unit

METHODS=("TEXT","A","B","AB","B_INC","AB_INC")

def fusion(p,t):
    return unit(unit(p)+t)

def basis(t):
    _,s,v=torch.linalg.svd(t-t.mean(0),full_matrices=False)
    return v[s>s[0]*1e-5].T.contiguous()

def transform(x,U,w):
    # Positive eigenvalues in [exp(-.5), exp(.5)], identity elsewhere.
    return unit(x+((x@U)*torch.expm1(.5*torch.tanh(w)))@U.T)

def score(q,p,U,w):
    return transform(q,U,w)@transform(p,U,w).T

def fit_base(S,T,U,args):
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,9811]))
    w=T.new_zeros(U.shape[1],requires_grad=True)
    opt=torch.optim.Adam([w],lr=args.lr)
    logs=[]
    for step in range(args.steps):
        ids=[rng.choice(len(x),10,replace=False) for x in S]
        p=fusion(torch.stack([x[ix[:5]].mean(0) for x,ix in zip(S,ids)]),T)
        q=torch.cat([x[ix[5:]] for x,ix in zip(S,ids)])
        y=torch.arange(len(S),device=T.device).repeat_interleave(5)
        ce=(F.cross_entropy(20*score(q,T,U,w),y)+F.cross_entropy(20*score(q,p,U,w),y))/2
        loss=ce+args.reg*(.5*torch.tanh(w)).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if not torch.isfinite(w).all():raise ValueError("Nonfinite geometry")
        if step==0 or (step+1)%20==0 or step+1==args.steps:
            logs.append(dict(session=0,step=step+1,loss=float(loss.detach()),ce=float(ce.detach())))
    return w.detach(),logs

def update(S,T,P,U,prior,args,session):
    # Only current support images; stored class text/fused vectors are allowed.
    # Leave one current image out of its own fused classifier vector.
    w=prior.clone().requires_grad_(True)
    opt=torch.optim.Adam([w],lr=args.lr)
    lo=len(T)-len(S)
    q=torch.cat(S)
    y=torch.arange(lo,len(T),device=T.device).repeat_interleave(5)
    own=torch.cat([fusion((x.sum(0)-x)/4,T[lo+j].expand_as(x)) for j,x in enumerate(S)])
    logs=[]
    for step in range(args.inc_steps):
        z=score(q,P,U,w)
        own_s=(transform(q,U,w)*transform(own,U,w)).sum(1)
        z=z.scatter(1,y[:,None],own_s[:,None])
        ce=(F.cross_entropy(20*score(q,T,U,w),y)+F.cross_entropy(20*z,y))/2
        loss=ce+args.reg*(.5*(torch.tanh(w)-torch.tanh(prior))).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if not torch.isfinite(w).all():raise ValueError("Nonfinite geometry")
        if step==0 or step+1==args.inc_steps:
            logs.append(dict(session=session,step=step+1,loss=float(loss.detach()),ce=float(ce.detach())))
    return w.detach(),logs

def run(ds,args):
    start=time.monotonic();p=load_problem(ds,args)
    S,Q,T=p["S"],p["Q"],p["T"]
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,args=vars(args),complete=False,split_hash=p["split_hash"],
        fingerprint=p["fingerprint"],classes=p["classes"].tolist(),ends=ENDS,
        note="Train-only development. Fixed text span from mini base only. A is native text/support fusion proxy, B is bounded shared geometry proxy, not isolated concept response or bridge. Same B for B/AB. INC updates only current support and stored seen class vectors; no old image replay. No official test. No covariance or dictionary.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    U=basis(T[:BASE])
    if U.shape[1]==0:raise ValueError("Empty text span")
    w,logs=fit_base(S[:BASE],T[:BASE],U,args);wi=w.clone()
    bank=[];rows=[];preds={};diag=[];states={"U":U.cpu(),"base_w":w.cpu()}
    for session,end in enumerate(ENDS):
        lo=ENDS[session-1] if session else 0
        bank.extend([x.mean(0) for x in S[lo:end]])
        t=T[:end];P=fusion(torch.stack(bank),t)
        if session:
            wi,ls=update(S[lo:end],t,P,U,wi,args,session);logs.extend(ls)
        states[f"inc_w_{session}"]=wi.cpu()
        q=torch.cat(Q[:end]);y=np.repeat(np.arange(end),[len(x) for x in Q[:end]])
        with torch.no_grad():
            scores=dict(TEXT=q@t.T,A=q@P.T,B=score(q,t,U,w),AB=score(q,P,U,w),
                        B_INC=score(q,t,U,wi),AB_INC=score(q,P,U,wi))
            for m,s in scores.items():
                a=s.cpu().numpy();rr,pr=evaluate_session(a,y,end,m,session)
                rows.extend(rr);preds[f"{m}_s{session}"]=pr
                true=a[np.arange(len(y)),y];other=a.copy();other[np.arange(len(y)),y]=-np.inf
                margin=true-other.max(1)
                preds[f"{m}_margin_s{session}"]=margin
                for g,mask in (("all",np.ones(len(y),bool)),("base",y<BASE),("novel",y>=BASE)):
                    if mask.any():diag.append(dict(method=m,session=session,group=g,margin=float(margin[mask].mean())))
            preds[f"y_s{session}"]=y
        print(ds,session,{r["method"]:round(r["accuracy"],3) for r in rows if r["session"]==session and r["group"]=="all"},flush=True)
    summary=[]
    for m in METHODS:
        a=[r["accuracy"] for r in rows if r["method"]==m and r["group"]=="all"]
        summary.append(dict(dataset=ds,seed=args.seed,method=m,avg=float(np.mean(a)),final=a[-1],session_acc=json.dumps(a),split_hash=p["split_hash"]))
    effects=[]
    for j in range(len(ENDS)):
        for g in ("all","base","novel"):
            z={r["method"]:r["accuracy"] for r in rows if r["session"]==j and r["group"]==g}
            if not z:continue
            effects.append(dict(session=j,group=g,A_minus_TEXT=z["A"]-z["TEXT"],B_minus_TEXT=z["B"]-z["TEXT"],
                AB_minus_A=z["AB"]-z["A"],interaction=z["AB"]-z["A"]-z["B"]+z["TEXT"],
                B_INC_minus_B=z["B_INC"]-z["B"],AB_INC_minus_AB=z["AB_INC"]-z["AB"]))
    write_csv(out/"session.csv",rows);write_csv(out/"summary.csv",summary)
    write_csv(out/"effects.csv",effects);write_csv(out/"margins.csv",diag);write_csv(out/"training.csv",logs)
    torch.save(states,out/"geometry.pt");np.savez_compressed(out/"predictions.npz",**preds)
    np.savez_compressed(out/"split_indices.npz",classes=p["classes"],**{f"support_{i}":v for i,v in enumerate(p["support"])},**{f"query_{i}":v for i,v in enumerate(p["query"])})
    meta.update(complete=True,rank=U.shape[1],elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True);return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(1)
    t=unit(torch.randn(6,12));S=[unit(x+.2*torch.randn(15,12)) for x in t]
    U=basis(t[:4]);w=t.new_zeros(U.shape[1]);q=S[0]
    torch.testing.assert_close(score(q,t,U,w),q@t.T,atol=1e-6,rtol=1e-6)
    a=SimpleNamespace(seed=1,steps=2,inc_steps=2,lr=.03,reg=.1)
    w,logs=fit_base(S[:4],t[:4],U,a)
    ss=[x[:5] for x in S[4:]];P=fusion(torch.stack([x.mean(0) for x in S[:4]+ss]),t)
    wi,ls=update(ss,t,P,U,w,a,1)
    assert torch.isfinite(wi).all() and len(logs)==2 and len(ls)==2
    assert torch.linalg.vector_norm(w)>0
    print("Identity / base fit / current-only leave-one-out update PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--workers",type=int,default=4);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--steps",type=int,default=120)
    p.add_argument("--inc-steps",type=int,default=20);p.add_argument("--lr",type=float,default=.03)
    p.add_argument("--reg",type=float,default=.1);p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--output",default="output/mini_response_geometry_e01");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if min(a.steps,a.inc_steps,a.lr)<=0 or a.reg<0:p.error("Invalid settings")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if a.dataset=="all" else [a.dataset]:rows.extend(run(ds,a))
        write_csv(Path(a.output)/f"summary_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv",rows)
