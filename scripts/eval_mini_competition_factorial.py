"""Train-only factorial diagnostic: support uncertainty x growing competition.
Fixed query cohorts, nested supports, fixed class order, no official test.
Dictionary ridge coordinates are a diagnostic, not identified semantic factors.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from eval_mini_fscil import BASE,ENDS,split,unit
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary

def margins(s,y,end):
    s=s[:,:end]; true=s[np.arange(len(y)),y]
    other=s.copy();other[np.arange(len(y)),y]=-np.inf
    rival=other.argmax(1)
    return true-other[np.arange(len(y)),rival],rival,s.argmax(1)

def decomposition(q,p,D,L):
    a=q@L;b=p@L;G=D@D.T
    diag=a@b.T;cross=a@(G-torch.eye(len(D),device=D.device))@b.T
    total=q@p.T;res=total-diag-cross
    return torch.stack((diag,cross,res,total)).cpu().numpy()

def run(ds,args):
    start=time.monotonic();cfg=config(ds,args);dm=DatasetManager(cfg)
    fp=fingerprint(dm,cfg)
    path=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+".npz")
    with np.load(path,allow_pickle=False) as z:
        X=z["train"];Y=z["train_y"];T=z["text"]
    assert np.array_equal(Y,dm.train_targets)
    classes,S,Q=split(Y,len(dm.class_index_in_task[0]),args.seed)
    # All reference pools exclude fixed query rows; base support remains capped as before.
    pools=[np.setdiff1d(np.flatnonzero(Y==c),Q[i]) if i>=BASE else S[i] for i,c in enumerate(classes)]
    assert all(len(p)>=5 for p in pools)
    dev=args.device
    Xs=[unit(torch.as_tensor(X[p],device=dev,dtype=torch.float32)) for p in pools]
    q=unit(torch.as_tensor(X[np.concatenate(Q)],device=dev,dtype=torch.float32))
    t=unit(torch.as_tensor(T[classes],device=dev,dtype=torch.float32))
    y=np.repeat(np.arange(len(classes)),[len(i) for i in Q])
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    D=unit(torch.as_tensor(D,device=dev,dtype=torch.float32))
    base=torch.stack([x.mean(0) for x in Xs[:BASE]])
    # Fixed base-only atom selection; signed ridge coordinates on raw features.
    relevance=torch.cat((unit(base),t[:BASE]))@D.T
    ix=relevance.abs().mean(0).topk(min(args.atoms,len(D))).indices
    D=D[ix];G=D@D.T
    L=D.T@torch.linalg.inv(G+args.ridge*torch.eye(len(D),device=dev))
    ref=torch.stack([x.mean(0) for x in Xs])
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,seed=args.seed,complete=False,args=vars(args),classes=classes.tolist(),
        reference_counts=list(map(len,pools)),query_counts=list(map(len,Q)),fingerprint=fp,
        words=[words[i] for i in ix.cpu().tolist()],
        note="Reference uses all non-query novel training samples, diagnostic only. Base fixed. No official test. Signed ridge coordinates are not SpLiCE sparse coefficients. Residual includes all omitted/cross residual terms. Fixed query cohorts; no claim of causal semantic factors.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    np.savez_compressed(out/"split.npz",classes=classes,**{f"pool_{i}":v for i,v in enumerate(pools)},**{f"query_{i}":v for i,v in enumerate(Q)})
    rows=[];effects=[];error_rows=[];saved={}
    for method in ("VISUAL","FUSED","TEXT"):
        def proto(v):
            return unit(v) if method=="VISUAL" else unit(unit(v)+t) if method=="FUSED" else t
        pref=proto(ref);fr=decomposition(q,pref,D,L)
        for rep in range(args.repeats):
            v=ref.clone()
            for c in range(BASE,len(classes)):
                rng=np.random.default_rng(np.random.SeedSequence([args.seed,rep,int(classes[c]),831]))
                v[c]=Xs[c][rng.choice(len(Xs[c]),5,replace=False)].mean(0)
            p=proto(v);fs=decomposition(q,p,D,L)
            if not np.allclose(fs[:3].sum(0),fs[3],atol=2e-6):raise RuntimeError("Decomposition mismatch")
            ep=p-pref
            for c in range(BASE,len(classes)):
                error_rows.append(dict(method=method,rep=rep,cls=c,n_ref=len(pools[c]),prototype_error=float(ep[c].norm()),
                    coordinate_error=float((ep[c]@L).norm())))
            for cohort,lo,hi in (("base",0,BASE),("first_novel",BASE,ENDS[1])):
                # Base cohort starts at first novel arrival too: all four cells
                # contain the same 5 novel classes at the fixed comparison point.
                mask=(y>=lo)&(y<hi);yy=y[mask];R=fr[:,mask];F=fs[:,mask]
                anchor=ENDS[1]
                mr0,jr0,pr0=margins(R[3],yy,anchor)
                mf0,jf0,pf0=margins(F[3],yy,anchor)
                for end in ENDS[1:]:
                    mr,jr,pr=margins(R[3],yy,end);mf,jf,pf=margins(F[3],yy,end)
                    acc=lambda pp:100*np.mean(pp==yy)
                    delta=(mr-mf)-(mr0-mf0)
                    effects.append(dict(method=method,rep=rep,cohort=cohort,end=end,
                        D1=acc(pr0),D2=acc(pf0),D3=acc(pr),D4=acc(pf),
                        interaction_acc=(acc(pr)-acc(pf))-(acc(pr0)-acc(pf0)),
                        interaction_margin=float(delta.mean()),
                        reference_rival_switch=float(np.mean(jr!=jr0)),few_rival_switch=float(np.mean(jf!=jf0)),
                        excess_wrong=float(np.mean((pr==yy)&(pf!=yy))),rescued=float(np.mean((pr!=yy)&(pf==yy)))))
                    for setting,H,m,j,pred in (("full",R,mr,jr,pr),("five",F,mf,jf,pf)):
                        ii=np.arange(len(yy))
                        comp=H[:3,ii,yy]-H[:3,ii,j]
                        # Matched reference rival isolates score error from rival selection.
                        matched=H[:3,ii,yy]-H[:3,ii,jr]
                        rows.append(dict(method=method,rep=rep,cohort=cohort,end=end,setting=setting,n=len(yy),
                            accuracy=acc(pred),margin=float(m.mean()),diag=float(comp[0].mean()),cross=float(comp[1].mean()),residual=float(comp[2].mean()),
                            matched_diag=float(matched[0].mean()),matched_cross=float(matched[1].mean()),matched_residual=float(matched[2].mean()),
                            cross_group_error=float(np.mean((pred>=BASE)!=(yy>=BASE)))))
                    saved[f"{method}_{rep}_{cohort}_{end}"]=np.stack((yy,jr,jf,pr,pf,mr,mf,delta))
            if method=="TEXT" and not np.array_equal(fr,fs):raise RuntimeError("Text negative control changed")
        print(ds,method,"completed",flush=True)
    write_csv(out/"cells.csv",rows);write_csv(out/"effects.csv",effects);write_csv(out/"prototype_errors.csv",error_rows)
    np.savez_compressed(out/"paired_samples.npz",**saved)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))

def self_test():
    s=np.array([[.8,.7,.95],[.2,.9,.1]])
    y=np.array([0,1]);m,j,p=margins(s,y,2)
    assert np.allclose(m,[.1,.7]) and np.array_equal(j,[1,0])
    m,j,p=margins(s,y,3)
    assert np.allclose(m,[-.15,.7]) and np.array_equal(p,[2,1])
    q=unit(torch.randn(10,8));p=unit(torch.randn(4,8));D=unit(torch.randn(5,8))
    L=D.T@torch.linalg.inv(D@D.T+.1*torch.eye(5))
    f=decomposition(q,p,D,L)
    assert np.allclose(f[:3].sum(0),f[3],atol=2e-6)
    print("Margin / candidate growth / exact residual accounting PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--workers",type=int,default=4);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--repeats",type=int,default=30)
    p.add_argument("--atoms",type=int,default=128);p.add_argument("--ridge",type=float,default=.1)
    p.add_argument("--vocab-size",type=int,default=10000)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--attribute-cache",default="output/attribute_foundation_cache")
    p.add_argument("--output",default="output/mini_competition_factorial")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if min(a.repeats,a.atoms,a.ridge,a.vocab_size)<=0:p.error("Positive settings required")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        with torch.no_grad():
            for ds in DATASETS if a.dataset=="all" else [a.dataset]:run(ds,a)
