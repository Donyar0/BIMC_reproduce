"""Fixed train-only Mini-FSCIL protocol and native baselines.
20 base + 4x5 novel; no official test or official incremental examples.
Reusable split and session scoring interface for later concept methods.
"""
import argparse,json,hashlib,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager

BASE=20
ENDS=(20,25,30,35,40)

def split(y,base_count,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,7201]))
    classes=rng.permutation(base_count)[:40]
    support=[];query=[]
    for j,c in enumerate(classes):
        ids=np.random.default_rng(np.random.SeedSequence([seed,7202,int(c)])).permutation(np.flatnonzero(y==c))
        if len(ids)<15:raise ValueError("Insufficient class samples")
        nq=min(30,len(ids)//3)
        query.append(ids[:nq])
        support.append(ids[nq:nq+(100 if j<BASE else 5)])
    validate(y,classes,support,query,base_count)
    return classes,support,query

def validate(y,classes,support,query,base_count):
    assert len(classes)==len(set(classes))==40 and max(classes)<base_count
    allids=np.concatenate(support+query)
    assert len(allids)==len(np.unique(allids))
    for j,c in enumerate(classes):
        assert np.all(y[support[j]]==c) and np.all(y[query[j]]==c)
        assert 5<=len(support[j])<=100 and len(query[j])>0
        if j>=BASE:assert len(support[j])==5

def split_hash(classes,support,query):
    h=hashlib.sha256()
    for a in [classes]+support+query:
        h.update(np.asarray([len(a)],dtype="<i8").tobytes())
        h.update(np.asarray(a,dtype="<i8").tobytes())
    return h.hexdigest()

def unit(x):
    if not torch.isfinite(x).all() or (x.norm(dim=-1)<1e-12).any():raise ValueError("Bad features")
    return F.normalize(x,dim=-1)

def load_problem(ds,args):
    cfg=config(ds,args);dm=DatasetManager(cfg)
    base_count=len(dm.class_index_in_task[0])
    assert base_count==(100 if ds=="cub200" else 60)
    fp=fingerprint(dm,cfg)
    path=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+".npz")
    with np.load(path,allow_pickle=False) as z:
        y=z["train_y"]
        if not np.array_equal(y,dm.train_targets):raise ValueError("Cache label mismatch")
        classes,support,query=split(y,base_count,args.seed)
        X=z["train"];T=z["text"][classes]
        # Return only permitted supports and evaluation queries, never other rows.
        S=[unit(torch.as_tensor(X[ix],device=args.device,dtype=torch.float32)) for ix in support]
        Q=[unit(torch.as_tensor(X[ix],device=args.device,dtype=torch.float32)) for ix in query]
        T=unit(torch.as_tensor(T,device=args.device,dtype=torch.float32))
    return dict(classes=classes,support=support,query=query,S=S,Q=Q,T=T,
                fingerprint=fp,split_hash=split_hash(classes,support,query),
                names=[str(dm.class_names[c]) for c in classes])

def evaluate_session(scores,y,end,method,session):
    assert scores.shape==(len(y),end) and np.isfinite(scores).all()
    pred=scores.argmax(1);ok=pred==y
    rows=[]
    start=ENDS[session-1] if session else 0
    masks={"all":np.ones(len(y),bool),"base":y<BASE,"novel":y>=BASE,
           "current":y>=start,"previous":y<start}
    for group,mask in masks.items():
        if not mask.any():continue
        row=dict(method=method,session=session,group=group,n=int(mask.sum()),accuracy=float(100*ok[mask].mean()),
                 macro_accuracy=float(np.mean([100*ok[y==c].mean() for c in np.unique(y[mask])])))
        if group in ("base","novel"):
            lo,hi=(0,BASE) if group=="base" else (BASE,end)
            row["within_accuracy"]=float(100*(scores[mask,lo:hi].argmax(1)+lo==y[mask]).mean())
            row["cross_group_error"]=float(100*((pred[mask]>=BASE) if group=="base" else (pred[mask]<BASE)).mean())
        rows.append(row)
    for j in range(session+1):
        lo=ENDS[j-1] if j else 0
        mask=(y>=lo)&(y<ENDS[j])
        rows.append(dict(method=method,session=session,group=f"task{j}",n=int(mask.sum()),accuracy=float(100*ok[mask].mean())))
    return rows,pred

def fit_a1(S,args):
    # Same native residual objective as earlier A1; fit base only.
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,7203]))
    B=torch.zeros(S[0].shape[1],S[0].shape[1],device=S[0].device,requires_grad=True)
    opt=torch.optim.AdamW([B],lr=.001,weight_decay=.01)
    sums=torch.stack([x.sum(0) for x in S])
    counts=torch.tensor([len(x) for x in S],device=B.device)
    k=min(8,int(counts.min())-1)
    labels=torch.arange(BASE,device=B.device).repeat_interleave(k)
    logs=[]
    for step in range(1,args.steps+1):
        q=torch.stack([x[rng.choice(len(x),k,replace=False)] for x in S])
        p=(sums-q.sum(1))/(counts[:,None]-k)
        q=q.flatten(0,1);z=q+q@B
        s=unit(z)@unit(p+p@B).T
        loss=F.cross_entropy(20*s,labels)+.1*(z-q).square().sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if not torch.isfinite(loss):raise ValueError("Nonfinite training")
        if step==1 or step%20==0 or step==args.steps:
            logs.append(dict(step=step,loss=float(loss.detach()),accuracy=float(100*(s.argmax(1)==labels).float().mean())))
    return B.detach(),logs

def run(ds,args):
    start=time.monotonic();p=load_problem(ds,args)
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,seed=args.seed,args=vars(args),complete=False,classes=p["classes"].tolist(),names=p["names"],
              fingerprint=p["fingerprint"],split_hash=p["split_hash"],ends=ENDS,
              support_counts=list(map(len,p["S"])),query_counts=list(map(len,p["Q"])),
              note="Train-only development protocol. Actual official base classes only. Selected 40 classes in fixed random order, capped base support, independent query rows. Future support not used before arrival. A1 is native residual control re-fit on mini base, not archived formal checkpoint. No J1/BiMC reproduction in this initial scaffold.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    np.savez_compressed(out/"split_indices.npz",classes=p["classes"],
                        **{f"support_{i}":v for i,v in enumerate(p["support"])},
                        **{f"query_{i}":v for i,v in enumerate(p["query"])})
    B,logs=fit_a1(p["S"][:BASE],args);torch.save(B.cpu(),out/"a1.pt")
    write_csv(out/"training.csv",logs)
    rows=[];preds={};summary=[]
    bank=[]
    for session,end in enumerate(ENDS):
        lo=ENDS[session-1] if session else 0
        # Only current supports used to append new class prototypes.
        bank.extend([x.mean(0) for x in p["S"][lo:end]])
        P=torch.stack(bank);q=torch.cat(p["Q"][:end])
        y=np.repeat(np.arange(end),[len(x) for x in p["Q"][:end]])
        scores={"TEXT":q@p["T"][:end].T,"VISUAL":q@unit(P).T,
                "A1":unit(q+q@B)@unit(P+P@B).T}
        for m,s in scores.items():
            rr,pr=evaluate_session(s.cpu().numpy(),y,end,m,session)
            rows.extend(rr);preds[f"{m}_s{session}"]=pr
        preds[f"y_s{session}"]=y
        print(ds,session,{r["method"]:round(r["accuracy"],3) for r in rows if r["session"]==session and r["group"]=="all"},flush=True)
    for m in ("TEXT","VISUAL","A1"):
        a=[r["accuracy"] for r in rows if r["method"]==m and r["group"]=="all"]
        summary.append(dict(dataset=ds,method=m,seed=args.seed,avg=float(np.mean(a)),final=a[-1],session_acc=json.dumps(a),split_hash=p["split_hash"]))
    write_csv(out/"session.csv",rows);write_csv(out/"summary.csv",summary)
    np.savez_compressed(out/"predictions.npz",**preds)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    return summary

def self_test():
    y=np.repeat(np.arange(60),45)
    c,s,q=split(y,60,1);c2,s2,q2=split(y,60,1)
    assert split_hash(c,s,q)==split_hash(c2,s2,q2)
    assert all(len(x)==5 for x in s[20:])
    for i,end in enumerate(ENDS):
        yy=np.repeat(np.arange(end),2)
        rows,p=evaluate_session(np.eye(end)[yy],yy,end,"test",i)
        assert all(r["accuracy"]==100 for r in rows)
    print("Deterministic split / disjoint support-query / session masking PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--steps",type=int,default=120)
    p.add_argument("--cache-dir",default="output/clip_failure_cache");p.add_argument("--output",default="output/mini_fscil")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.steps<1:p.error("Positive steps required")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if a.dataset=="all" else [a.dataset]:rows.extend(run(ds,a))
        write_csv(Path(a.output)/f"summary_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv",rows)
