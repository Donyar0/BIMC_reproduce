"""Paired FSCIL audit: template-only P0/Pt x SHRINK, single cosine classifier.

Run from BIMC_reproduce root. No descriptions, score fusion, replay, future
classes in fitting, or evaluation-based hyperparameter selection.
Two separate matched representation strata: frozen CLIP and original A1.
All class prototypes are estimated once at arrival; only Pt's readout changes.
"""
import argparse
import csv
import json
import time
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np

DATASETS = ("cifar100", "cub200", "miniimagenet")
REPS = ("native", "A1")
METHODS = ("BASE", "SHRINK", "P0", "P0_SHRINK", "Pt", "Pt_SHRINK")
SEEDS = (1, 2, 3, 4, 5)
EPS = 1e-12
# Paired contrasts (no cross-representation or split-classifier comparisons).
CONTRASTS = {
    "SHRINK-B": {"SHRINK": 1, "BASE": -1},
    "P0-B": {"P0": 1, "BASE": -1},
    "Pt-B": {"Pt": 1, "BASE": -1},
    "P0+S-S": {"P0_SHRINK": 1, "SHRINK": -1},
    "Pt+S-S": {"Pt_SHRINK": 1, "SHRINK": -1},
    "P0+S-P0": {"P0_SHRINK": 1, "P0": -1},
    "Pt+S-Pt": {"Pt_SHRINK": 1, "Pt": -1},
    "P0+S-B": {"P0_SHRINK": 1, "BASE": -1},
    "Pt+S-B": {"Pt_SHRINK": 1, "BASE": -1},
    "Pt-P0": {"Pt": 1, "P0": -1},
    "Pt+S-P0+S": {"Pt_SHRINK": 1, "P0_SHRINK": -1},
    "P0_interaction": {"P0_SHRINK": 1, "P0": -1, "SHRINK": -1, "BASE": 1},
    "Pt_interaction": {"Pt_SHRINK": 1, "Pt": -1, "SHRINK": -1, "BASE": 1},
}
METRICS = ("acc", "base_acc", "novel_acc", "hm", "n_to_b", "b_to_n",
           "base_within", "novel_within", "margin")

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def unit_np(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), EPS)

def span(t):
    # Same SVD rank rule as page-8 experiment.
    _, s, vt = np.linalg.svd(t, full_matrices=False)
    if not len(s) or not np.isfinite(s).all() or s[0] <= EPS:
        raise ValueError("Degenerate text span")
    rank = int(np.sum(s > s[0] * 1e-6))
    return vt[:rank].T.copy()

def readouts(q, raw, shr, u0, ut, norm):
    # Native/A1 query and bank row-normalized before projection.
    # Normalized coordinates in U are exactly cosine in UU^T projected space.
    # No text scores, score calibration, or split classifier.
    out = {"BASE": q @ raw.T, "SHRINK": q @ shr.T}
    for name, u in (("P0", u0), ("Pt", ut)):
        qp = norm(q @ u)
        out[name] = qp @ norm(raw @ u).T
        out[name + "_SHRINK"] = qp @ norm(shr @ u).T
    return out

def metrics(s, y, base):
    pred = s.argmax(1)
    ok = pred == y
    b, n = y < base, y >= base
    def pct(v):
        return float(100 * v.mean()) if len(v) else None
    ba, na = pct(ok[b]), pct(ok[n])
    other = s.copy()
    other[np.arange(len(y)), y] = -np.inf
    margin = s[np.arange(len(y)), y] - other.max(1)
    row = dict(acc=pct(ok), base_acc=ba, novel_acc=na,
               hm=(2*ba*na/(ba+na) if ba+na else 0.) if na is not None else None,
               n_to_b=pct(pred[n] < base), b_to_n=pct(pred[b] >= base),
               base_within=pct(s[b,:base].argmax(1) == y[b]),
               novel_within=pct(s[n,base:].argmax(1)+base == y[n]) if n.any() else None,
               margin=float(margin.mean()))
    return row, pred, margin

def scatter_parts(z, y, u):
    """Class-balanced trace scatter; raw orthogonal decomposition, no re-normalization.
    V_between = mean_c ||mu_c - mean_c(mu)||^2.
    V_within = mean_c mean_i ||z_ci-mu_c||^2. Exact trace additivity.
    Evaluation labels are diagnostic only (never inputs to the learner).
    """
    ids = np.unique(y)
    if len(ids) < 2:
        return []
    z, u = np.asarray(z, np.float64), np.asarray(u, np.float64)
    # Work in reduced coordinates. Orthogonal complement trace = total - parallel.
    p = z @ u
    means = np.stack([z[y == c].mean(0) for c in ids])
    pm = means @ u
    b = float(np.square(means - means.mean(0)).sum(1).mean())
    bp = float(np.square(pm - pm.mean(0)).sum(1).mean())
    w = float(np.mean([np.square(z[y == c]-means[j]).sum(1).mean()
                      for j,c in enumerate(ids)]))
    wp = float(np.mean([np.square(p[y == c]-pm[j]).sum(1).mean()
                       for j,c in enumerate(ids)]))
    en = float(np.mean([np.square(z[y == c]).sum(1).mean() for c in ids]))
    ep = float(np.mean([np.square(p[y == c]).sum(1).mean() for c in ids]))
    assert bp <= b+1e-6 and wp <= w+1e-6 and ep <= en+1e-6
    out = []
    for name, vb, vw, energy in (("full", b,w,en), ("parallel",bp,wp,ep),
                                ("perp",max(0.,b-bp),max(0.,w-wp),max(0.,en-ep))):
        out.append(dict(component=name, n_classes=len(ids), n_samples=len(y),
                        var_between=vb, var_within=vw,
                        between_within=vb/vw if vw>EPS else None,
                        energy=energy, energy_fraction=energy/en if en>EPS else None))
    return out

def arrival(torch, X, T, B, groups, prior, is_base, apply, normalized, visual_stats, shrink):
    raw = normalized(apply(torch.stack([X[ix].mean(0) for ix in groups]), B))
    if is_base:
        return raw, raw.clone(), []
    assert all(len(ix) == 5 for ix in groups)
    beta, shift, risk = prior
    m, v = visual_stats(apply(X,B),groups)
    prior_mean = beta * apply(T,B).double()+shift
    est, alpha = shrink(m,v,prior_mean,risk)
    shr = normalized(est.to(X.dtype))
    diag = [dict(n=len(ix), visual_noise=float(v[i]), prior_risk=float(risk),
                 alpha=float(alpha[i]), cosine_raw_shrink=float((raw[i]*shr[i]).sum()))
            for i, ix in enumerate(groups)]
    return raw, shr, diag

def seed_summary(rows):
    out = []
    for rep in REPS:
        for method in METHODS:
            rs = sorted([r for r in rows if r["representation"]==rep and r["method"]==method],
                        key=lambda r:r["session"])
            d = {k:rs[0][k] for k in ("dataset","seed","representation","method")}
            for k in METRICS:
                v = [r[k] for r in rs if r[k] is not None]
                d["avg_"+k] = float(np.mean(v)) if v else None
                d["final_"+k] = rs[-1][k]
            d["session_acc"] = json.dumps([r["acc"] for r in rs])
            out.append(d)
    return out

def aggregate(rows, keys, value_keys, expected_seeds):
    """Mean/SD plus seed-level paired contrasts and sign counts."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    means, paired, contrasts = [], [], []
    for key, rs in groups.items():
        meta = dict(zip(keys,key))
        by = {(r["seed"],r["method"]):r for r in rs}
        if set(by) != {(s,m) for s in expected_seeds for m in METHODS} or len(rs)!=len(by):
            raise ValueError("Missing/duplicated paired rows: "+str(meta))
        for m in METHODS:
            d = dict(meta,method=m,n_seeds=len(expected_seeds))
            for k in value_keys:
                v = [by[s,m][k] for s in expected_seeds if by[s,m][k] is not None]
                d[k+"_mean"] = float(np.mean(v)) if v else None
                d[k+"_sd"] = float(np.std(v,ddof=1)) if len(v)>1 else None
            means.append(d)
        for name, weights in CONTRASTS.items():
            for k in value_keys:
                delta = []
                for s in expected_seeds:
                    if any(by[s,m][k] is None for m in weights):
                        continue
                    v = float(sum(w * by[s,m][k] for m,w in weights.items()))
                    delta.append(v)
                    paired.append(dict(meta,seed=s,contrast=name,metric=k,delta=v))
                if delta:
                    d = np.asarray(delta)
                    contrasts.append(dict(meta,contrast=name,metric=k,n_seeds=len(d),
                                          delta_mean=float(d.mean()),
                                          delta_sd=float(d.std(ddof=1)) if len(d)>1 else None,
                                          positive=int((d>1e-9).sum()), tied=int((abs(d)<=1e-9).sum()),
                                          negative=int((d < -1e-9).sum())))
    return means, paired, contrasts

def variance_aggregate(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("dataset","representation","session","projection","group","component"))
        groups.setdefault(key,[]).append(r)
    out = []
    for key,rs in groups.items():
        d = dict(zip(("dataset","representation","session","projection","group","component"),key),
                 n_seeds=len(rs))
        for k in ("var_between","var_within","between_within","energy","energy_fraction"):
            v = [r[k] for r in rs if r[k] is not None]
            d[k+"_mean"] = float(np.mean(v)) if v else None
            d[k+"_sd"] = float(np.std(v,ddof=1)) if len(v)>1 else None
        out.append(d)
    return out

def run_seed(dataset, args, dm, z, fp, out):
    import torch
    import torch.nn.functional as F
    from eval_splice_fscil_v0 import support_indices
    from eval_native_fscil_support_training import normalized, apply
    from eval_native_fscil_prior_shrinkage import visual_stats, shrink
    from eval_native_fscil_formal_shrinkage import fit_a1, fit_base_prior
    start = time.monotonic()
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    tasks = [np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    ends = np.cumsum([len(t) for t in tasks])
    base, C = int(ends[0]), int(ends[-1])
    expected = [100]+[10]*10 if dataset=="cub200" else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError("Unexpected FSCIL protocol")
    ty,y = np.asarray(z["train_y"]),np.asarray(z["test_y"])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError("Feature label mismatch")
    if z["text"].shape!=(C,512) or z["train"].shape[1]!=512 or z["test"].shape[1]!=512:
        raise ValueError("Expected aligned CLIP ViT-B/16 features")
    picked = support_indices(dm,args.seed)
    for c,ix in enumerate(picked):
        if (len(ix)!=(int((ty==c).sum()) if c<base else 5)
                or len(np.unique(ix))!=len(ix) or not np.all(ty[ix]==c)):
            raise ValueError("Support mismatch")
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"support_indices.npz", **{f"class_{c}":p for c,p in enumerate(picked)})
    info = dict(dataset=dataset,seed=args.seed,feature_fingerprint=fp,
                task_classes=[t.tolist() for t in tasks],complete=False)
    dump(out/"metadata.json",info)
    def tensor(a): return torch.as_tensor(a,device=dev,dtype=torch.float32)
    def get_arrival(lo,hi):
        pp = picked[lo:hi]
        cuts=np.r_[0,np.cumsum([len(ix) for ix in pp])]
        groups=[np.arange(cuts[j],cuts[j+1]) for j in range(hi-lo)]
        return (normalized(tensor(z["train"][np.concatenate(pp)])),
                normalized(tensor(z["text"][lo:hi])),groups)
    xb,tb,gb = get_arrival(0,base)
    B,logs = fit_a1(xb,gb,args)
    write_csv(out/"training_a1.csv",logs)
    rows,vr,diagnostics,priors,rankrows,predictions,params = [],[],[],[],[],{},{}
    for rep in REPS:
        A = None if rep=="native" else B
        with torch.no_grad():
            beta,shift,risk,stat=fit_base_prior(apply(tb,A),apply(xb,A),gb)
            prior=(beta,shift,risk)
            priors.append(dict(representation=rep,**stat))
            params[rep]=dict(beta=beta.cpu(),shift=shift.cpu(),risk=risk.cpu())
            if A is not None: params[rep]["A1"]=A.cpu()
            raw,shr,_=arrival(torch,xb,tb,A,gb,prior,True,apply,normalized,visual_stats,shrink)
            assert torch.equal(raw,shr)
            text = normalized(apply(tb,A))
            u0_np=span(text.cpu().numpy())
            # Fitting has ended. Evaluation reads only seen query rows.
            for t, end in enumerate(ends):
                end = int(end)
                if t:
                    lo = int(ends[t-1])
                    xn,tn,gn = get_arrival(lo,end)
                    rn,sn,dd=arrival(torch,xn,tn,A,gn,prior,False,apply,normalized,visual_stats,shrink)
                    raw,shr=torch.cat((raw,rn)),torch.cat((shr,sn))
                    text=torch.cat((text,normalized(apply(tn,A))))
                    for i,d in enumerate(dd):
                        diagnostics.append(dict(dataset=dataset,seed=args.seed,representation=rep,
                                                session=t,class_id=lo+i,**d))
                    del xn,tn,gn
                ut_np = u0_np if t==0 else span(text.cpu().numpy())
                u0,ut=tensor(u0_np),tensor(ut_np)
                ix=np.flatnonzero(y<end); yy=y[ix]
                q=normalized(apply(normalized(tensor(z["test"][ix])),A))
                # Same single cosine classifier for every cell.
                ss=readouts(q,raw,shr,u0,ut,lambda x:F.normalize(x,dim=-1,eps=EPS))
                if t==0:
                    torch.testing.assert_close(ss["BASE"],ss["SHRINK"])
                    torch.testing.assert_close(ss["P0"],ss["P0_SHRINK"])
                    torch.testing.assert_close(ss["P0"],ss["Pt"])
                    torch.testing.assert_close(ss["Pt"],ss["Pt_SHRINK"])
                for name in METHODS:
                    s=ss[name].cpu().numpy()
                    if not np.isfinite(s).all():raise ValueError("Nonfinite score")
                    m,pred,margin=metrics(s,yy,base)
                    rows.append(dict(dataset=dataset,seed=args.seed,representation=rep,
                                     session=t,classes=end,method=name,**m))
                    predictions[f"{rep}_{name}_s{t}"]=pred.astype(np.int16)
                    predictions[f"{rep}_{name}_s{t}_margin"]=margin.astype(np.float32)
                for pn,u in (("P0",u0),("Pt",ut)):
                    rankrows.append(dict(dataset=dataset,seed=args.seed,representation=rep,session=t,
                                         projection=pn,rank=u.shape[1],
                                         query_projection_energy=float((q@u).square().sum(1).mean()),
                                         raw_bank_projection_energy=float((raw@u).square().sum(1).mean()),
                                         shrink_bank_projection_energy=float((shr@u).square().sum(1).mean()),
                                         query_nearzero=int(((q@u).norm(dim=1)<=EPS).sum()),
                                         raw_bank_nearzero=int(((raw@u).norm(dim=1)<=EPS).sum()),
                                         shrink_bank_nearzero=int(((shr@u).norm(dim=1)<=EPS).sum())))
                if dataset in ("cub200","miniimagenet"):
                    q_np=q.cpu().numpy()
                    for pn,u in (("P0",u0_np),("Pt",ut_np)):
                        for g,mask in (("all",np.ones(len(yy),bool)),("base",yy<base),("novel",yy>=base)):
                            for d in scatter_parts(q_np[mask],yy[mask],u):
                                vr.append(dict(dataset=dataset,seed=args.seed,representation=rep,
                                               session=t,projection=pn,group=g,**d))
                print(dataset,"seed",args.seed,rep,"session",t,
                      {r["method"]:round(r["acc"],3) for r in rows[-len(METHODS):]},flush=True)
            del raw,shr,text,q,ss
    torch.save(params,out/"base_parameters.pt")
    write_csv(out/"prior_fit.csv",priors)
    write_csv(out/"shrink_diagnostics.csv",diagnostics)
    write_csv(out/"projection_diagnostics.csv",rankrows)
    write_csv(out/"session_metrics.csv",rows)
    write_csv(out/"variance.csv",vr)
    summary=seed_summary(rows)
    write_csv(out/"seed_summary.csv",summary)
    np.savez_compressed(out/"predictions.npz",test_y=y,**predictions)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start)
    dump(out/"metadata.json",info)
    return rows,summary,vr,rankrows

def run(args):
    from eval_clip_failure import config,features,fingerprint,PROMPT
    from datasets.data_manager import DatasetManager
    if PROMPT!="a photo of a {}.":raise ValueError("Expected single template")
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    # Exact old A1 settings; no tunable projection or shrink knobs.
    args.steps,args.queries_per_class,args.lr,args.reg,args.temperature=120,8,.001,.1,20.
    import subprocess
    def git(*cmd):
        return subprocess.check_output(["git",*cmd],text=True).strip()
    try: commit=git("rev-parse","HEAD");dirty=git("status","--porcelain")
    except Exception: commit=dirty=None
    meta=dict(args=vars(args).copy(),complete=False,git_commit=commit,git_dirty=dirty,
              prompt=PROMPT,representations=REPS,methods=METHODS,
              classifier="single cosine; no score split/fusion or LLM descriptions",
              projection="P0 uses base-only template span; Pt uses all arrived templates; no future classes",
              shrink="original base-only scalar affine prior, empirical LOO risk; no base shrink",
              variance="evaluation diagnostics only; class-balanced trace scatter, raw orthogonal decomposition before projection renormalization",
              note="Native SHRINK transfers the same recipe to frozen CLIP; A1 SHRINK preserves page-7 representation. A1 fit on base classes, prior LOO is not end-to-end cross-fitting. Previously explored benchmark; not independent confirmatory test.")
    dump(out/"run_metadata.json",meta)
    rows,summary,var,rank=[],[],[],[]
    for ds in DATASETS if args.dataset=="all" else (args.dataset,):
        args.seed=args.seeds[0]
        cfg=config(ds,args);dm=DatasetManager(cfg)
        if ds=="miniimagenet":
            def order(split):
                with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                    r=csv.reader(f);next(r)
                    return list(dict.fromkeys(x[1] for x in r))
            if order("train")!=order("test"):raise ValueError("MiniImageNet class mapping mismatch")
        fp=fingerprint(dm,cfg)
        z=features(dm,cfg,args)   # frozen offline cache, read only arrived supports during learning
        for seed in args.seeds:
            args.seed=seed
            a,b,c,d=run_seed(ds,args,dm,z,fp,out/ds/f"seed_{seed}")
            rows.extend(a);summary.extend(b);var.extend(c);rank.extend(d)
            write_csv(out/"session_metrics.csv",rows)
            write_csv(out/"seed_summary.csv",summary)
            write_csv(out/"variance_per_seed.csv",var)
            write_csv(out/"projection_diagnostics.csv",rank)
        del z,dm
    means,paired,contrast=aggregate(summary,("dataset","representation"),
        tuple(p+k for p in ("avg_","final_") for k in METRICS),args.seeds)
    curves,curve_paired,curve_contrasts=aggregate(rows,("dataset","representation","session"),
        METRICS,args.seeds)
    for name,data in (("summary_mean_sd",means),("paired_seed_deltas",paired),
                      ("paired_contrasts",contrast),("session_curves",curves),
                      ("session_paired_seed_deltas",curve_paired),
                      ("session_paired_contrasts",curve_contrasts),
                      ("variance_mean_sd",variance_aggregate(var))):
        write_csv(out/(name+".csv"),data)
    meta.update(complete=True);dump(out/"run_metadata.json",meta)
    print("COMPLETE",out,flush=True)

def self_test():
    rng=np.random.default_rng(5)
    q=unit_np(rng.normal(size=(50,12)))
    raw=unit_np(rng.normal(size=(8,12))); shr=unit_np(raw+0.1*rng.normal(size=raw.shape))
    t=unit_np(rng.normal(size=(8,12)))
    u0,ut=span(t[:4]),span(t)
    for u in (u0,ut):
        p=u@u.T
        np.testing.assert_allclose(p@p,p,atol=1e-10)
        np.testing.assert_allclose(p,p.T,atol=1e-10)
    np.testing.assert_allclose(t@ut@ut.T,t,atol=1e-10)
    np.testing.assert_allclose(u0@u0.T@ut@ut.T,u0@u0.T,atol=1e-10)
    s=readouts(q,raw,shr,u0,ut,unit_np)
    for name,u in (("P0",u0),("Pt",ut)):
        p=u@u.T
        np.testing.assert_allclose(s[name],unit_np(q@p)@unit_np(raw@p).T,atol=1e-10)
        np.testing.assert_allclose(s[name+"_SHRINK"],unit_np(q@p)@unit_np(shr@p).T,atol=1e-10)
    s0=readouts(q,raw[:4],raw[:4],u0,u0,unit_np)
    for a,b in (("BASE","SHRINK"),("P0","P0_SHRINK"),("P0","Pt"),("Pt","Pt_SHRINK")):
        np.testing.assert_array_equal(s0[a],s0[b])
    rows=scatter_parts(q,np.repeat(np.arange(5),10),ut)
    for k in ("var_between","var_within","energy"):
        np.testing.assert_allclose(rows[0][k],rows[1][k]+rows[2][k],atol=1e-10)
    a=np.eye(8)*3
    r,_,_=metrics(a,np.arange(8),4)
    assert r["acc"]==r["base_acc"]==r["novel_acc"]==r["hm"]==100 and r["n_to_b"]==0
    vals={m:i for i,m in enumerate(METHODS)}
    rs=[dict(dataset="mock",seed=k,method=m,acc=10*k+vals[m]) for k in (1,2) for m in METHODS]
    _,_,c=aggregate(rs,("dataset",),("acc",),(1,2))
    assert next(d for d in c if d["contrast"]=="Pt_interaction")["delta_mean"]==0
    print("PASS: orthogonal projection equivalence, nested basis, session-0 controls, scatter additivity, metrics, paired contrasts")

def integration_test():
    # Requires the project's actual dependencies (torch, etc.).
    import torch
    from eval_native_fscil_formal_shrinkage import self_test as old_test, fit_base_prior
    from eval_native_fscil_support_training import normalized, apply
    from eval_native_fscil_prior_shrinkage import visual_stats, shrink
    old_test()
    rng=np.random.default_rng(123)
    x=normalized(torch.from_numpy(rng.normal(size=(120,12)).astype(np.float32)))
    t=normalized(torch.from_numpy(rng.normal(size=(6,12)).astype(np.float32)))
    groups=[np.arange(j*20,(j+1)*20) for j in range(6)]
    for B in (None,torch.eye(12)*.02):
        beta,shift,risk,_=fit_base_prior(apply(t,B),apply(x,B),groups)
        a,b,_=arrival(torch,x,t,B,groups,(beta,shift,risk),True,apply,normalized,visual_stats,shrink)
        assert torch.equal(a,b)
        r,s,d=arrival(torch,x[:5],t[:1],B,[np.arange(5)],(beta,shift,risk),False,apply,normalized,visual_stats,shrink)
        assert 0<=d[0]["alpha"]<=1
        torch.testing.assert_close(torch.linalg.norm(s,dim=1),torch.ones(1))
    print("PASS: original A1 equivalence and native/A1 SHRINK integration")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--data-root",default=None)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default=None)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--self-test-integration",action="store_true")
    args=p.parse_args()
    if args.self_test or args.self_test_integration:
        self_test()
        if args.self_test_integration: integration_test()
        return
    if args.dataset=="all" and args.data_root:p.error("--data-root requires one dataset")
    if (len(args.seeds)<2 or len(set(args.seeds))!=len(args.seeds)
        or min(args.seeds)<0 or args.batch<=0 or args.workers<0):
        p.error("Require at least two distinct nonnegative seeds and valid loader settings")
    if not args.output:
        args.output="output/template_span_shrink_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run(args)

if __name__=="__main__":
    main()
