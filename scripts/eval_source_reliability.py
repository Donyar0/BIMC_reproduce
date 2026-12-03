"""Fast base-train-only diagnostics of A22 source reliability.
Not a new method or official FSCIL benchmark. No novel/test images,
no optimization, no test-based tuning. Pseudo-novel classes excluded
from the historical prototype bank. Fixed independent references and
query splits; repeats change only support draws.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SOURCES = ("support", "text_prior", "base_prior")
DATASETS = ("cifar100", "cub200", "miniimagenet")
ALPHAS = (0., .25, .5, .75, 1.)

def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-12)

def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def rank(x):
    x = np.asarray(x, dtype=float)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt-1)/2)[inv]

def rho(x, y):
    x, y = np.asarray(x), np.asarray(y)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    a, b = rank(x[ok]), rank(y[ok])
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a,b)[0,1])

def describe(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), std=float(x.std()),
                p10=float(np.quantile(x,.1)), median=float(np.median(x)),
                p90=float(np.quantile(x,.9)))

def priors(support, text, history_v, history_t, tau):
    # Exactly the three source constructions used in A22's context().
    raw = unit(support.mean(1))
    t = unit(text)
    g = (history_v - unit(history_t)).mean(0, keepdim=True)
    aligned = unit(t + g)
    sim = raw @ history_v.T
    weights = (tau * sim).softmax(1)
    prior = unit(weights @ history_v)
    return torch.stack((raw, aligned, prior), dim=1), sim, weights

@torch.no_grad()
def diagnose(x, y, t, args, tau, names, out):
    """Class-disjoint folds, paired draws, independent reference halves.
    Historical prototypes use all selected TRAIN images of other classes.
    Audit refs/queries from pseudo-novel classes only, never used in priors.
    """
    x, t = unit(x), unit(t)
    n, d = t.shape
    gen = torch.Generator().manual_seed(args.seed+491)
    order = torch.randperm(n, generator=gen).tolist()
    folds = [order[i::args.folds] for i in range(args.folds)]
    if min(map(len, folds)) < 2:
        raise ValueError("Too many folds for number of classes")
    pools = {c:x[y==c] for c in range(n)}
    means = torch.stack([unit(pools[c].mean(0)) for c in range(n)])
    rows, accrows, dimrows, classdim, meta = [], [], [], [], []
    for fi, ids in enumerate(folds):
        old = [c for c in range(n) if c not in ids]
        bv, bt = means[old], t[old]
        slots, refs1, refs2, refs, queries = [], [], [], [], []
        for c in ids:
            pool = pools[c]
            perm = torch.randperm(len(pool), generator=gen).to(x.device)
            # Reserve max shot, then two disjoint reference halves and
            # query pool. All are fixed for all repeated support draws.
            maxshot = max(args.shots)
            if len(pool) < maxshot+6:
                raise ValueError(f"Class {c}: need at least {maxshot+6} images")
            nr = min(args.ref_size, (len(pool)-maxshot-2)//3)
            nq = min(args.query_size, len(pool)-maxshot-2*nr)
            if nr<2 or nq<2:
                raise ValueError("Insufficient reference/query data")
            refs1.append(unit(pool[perm[:nr]].mean(0)))
            refs2.append(unit(pool[perm[nr:2*nr]].mean(0)))
            refs.append(unit(pool[perm[:2*nr]].mean(0)))
            queries.append(pool[perm[2*nr:2*nr+nq]])
            slots.append(pool[perm[2*nr+nq:]])
            meta.append(dict(fold=fi,class_id=c,class_name=str(names[c]),
                             ref_half_n=nr,query_n=nq,support_pool_n=len(slots[-1])))
        r1,r2 = torch.stack(refs1),torch.stack(refs2)
        # Reference formed from two independent equal-sized subsets.
        # Use actual image means, not a mean of normalized half-centroids.
        # Both half-centroids also retained for noise/stability diagnostics.
        ref = torch.stack(refs)
        q = torch.cat(queries)
        qy = torch.cat([torch.full((len(v),),len(old)+i,device=x.device,
                                  dtype=torch.long) for i,v in enumerate(queries)])
        err_by_shot={k:[] for k in args.shots}
        for rep in range(args.repeats):
            ix=[torch.randperm(len(v),generator=gen).to(x.device) for v in slots]
            for k in args.shots:
                support=torch.stack([v[j[:k]] for v,j in zip(slots,ix)])
                p,sim,w=priors(support,t[ids],bv,bt,tau)
                err=(p-ref[:,None]).square()
                # Cross-product against independent reference halves:
                # supplementary robustness check; may be negative in finite samples.
                cross=(p-r1[:,None])*(p-r2[:,None])
                err_by_shot[k].append(err.cpu().numpy())
                base_score=q@bv.T
                raw=p[:,0]
                raw_score=torch.cat((base_score,q@raw.T),1)
                raw_correct=raw_score.argmax(1)==qy
                for i,c in enumerate(ids):
                    e=err[i].sum(-1)
                    rows.append(dict(fold=fi,repeat=rep,shot=k,class_id=c,
                        class_name=str(names[c]), support_risk=float(e[0]),
                        text_prior_risk=float(e[1]),base_prior_risk=float(e[2]),
                        support_cross_risk=float(cross[i,0].sum()),
                        text_cross_risk=float(cross[i,1].sum()),
                        base_cross_risk=float(cross[i,2].sum()),
                        ref_half_disagreement=float((r1[i]-r2[i]).square().sum()),
                        max_base_similarity=float(sim[i].max()),
                        weighted_base_similarity=float((sim[i]*w[i]).sum()),
                        base_prior_gain=float(e[0]-e[2]),text_prior_gain=float(e[0]-e[1]),
                        best_source=SOURCES[int(e.argmin())]))
                # Same fixed candidate bank and query labels for each source/alpha.
                # Query labels only report accuracy, never choose any weights.
                for si,src in enumerate(SOURCES[1:],1):
                    for a in ALPHAS:
                        cand=unit((1-a)*raw+a*p[:,si])
                        s=torch.cat((base_score,q@cand.T),1)
                        ok=s.argmax(1)==qy
                        err_a=(cand-ref).square().sum(1)
                        for i,c in enumerate(ids):
                            mask=qy==len(old)+i
                            accrows.append(dict(fold=fi,repeat=rep,shot=k,class_id=c,
                                source=src,alpha=a,query_n=int(mask.sum()),
                                acc=100*float(ok[mask].float().mean()),
                                raw_acc=100*float(raw_correct[mask].float().mean()),
                                corrected=100*float((ok[mask]&~raw_correct[mask]).float().mean()),
                                broken=100*float((~ok[mask]&raw_correct[mask]).float().mean()),
                                risk=float(err_a[i]),raw_risk=float(err[i,0].sum())))
        for k,es in err_by_shot.items():
            ce=np.stack(es).mean(0) # [classes, sources, dimensions], class-balanced
            for i,c in enumerate(ids):
                classdim.append((k,c,ce[i]))
            for s,src in enumerate(SOURCES):
                v=ce[:,s,:].mean(0)
                dimrows.extend(dict(fold=fi,shot=k,source=src,dimension=j,mse=float(z))
                               for j,z in enumerate(v))
        print(f"fold {fi+1}/{len(folds)} complete, {len(ids)} pseudo-novel classes",flush=True)
    write_csv(out/"paired_risks.csv",rows)
    write_csv(out/"fusion_sweep.csv",accrows)
    write_csv(out/"dimension_by_fold.csv",dimrows)
    write_csv(out/"splits.csv",meta)
    summary, classes, dims, dim_summary, correlations, fusion = [], [], [], [], [], []
    for k in args.shots:
        rr=[r for r in rows if r["shot"]==k]
        by={c:[r for r in rr if r["class_id"]==c] for c in range(n)}
        for c,cr in by.items():
            row=dict(shot=k,class_id=c,class_name=str(names[c]))
            for key in ("support_risk","text_prior_risk","base_prior_risk",
                        "max_base_similarity","weighted_base_similarity",
                        "text_prior_gain","base_prior_gain","ref_half_disagreement"):
                row[key]=float(np.mean([r[key] for r in cr]))
            row["best_source"]=min(SOURCES,key=lambda s:row[s+"_risk"])
            classes.append(row)
        cc=[r for r in classes if r["shot"]==k]
        for src in SOURCES:
            e=np.asarray([r[src+"_risk"] for r in cc])
            v=np.asarray([r["support_risk"] for r in cc])
            summary.append(dict(shot=k,source=src,n_classes=n,
                **describe(e),best_class_fraction=float(np.mean([r["best_source"]==src for r in cc])),
                better_than_support_fraction=float(np.mean(e<v)),
                mean_gain_over_support=float((v-e).mean())))
        correlations.append(dict(shot=k,level="class_mean",n=n,
            max_similarity_vs_base_risk=rho([r["max_base_similarity"] for r in cc],[r["base_prior_risk"] for r in cc]),
            weighted_similarity_vs_base_gain=rho([r["weighted_base_similarity"] for r in cc],[r["base_prior_gain"] for r in cc]),
            text_vs_base_risk=rho([r["text_prior_risk"] for r in cc],[r["base_prior_risk"] for r in cc])))
        mat=np.stack([e for kk,c,e in sorted(classdim,key=lambda a:a[1]) if kk==k])
        # Compare channel-wise risk across disjoint class cohorts, rather
        # than interpreting noisy individual squared errors as uncertainty.
        a_ids=[c for fi,ids in enumerate(folds) if fi%2==0 for c in ids]
        b_ids=[c for fi,ids in enumerate(folds) if fi%2==1 for c in ids]
        a,b=mat[a_ids].mean(0),mat[b_ids].mean(0)
        m=mat.mean(0)
        rel=m/(m.mean(1,keepdims=True)+1e-12)
        for j in range(d):
            dims.append(dict(shot=k,dimension=j,**{s+"_mse":float(m[i,j]) for i,s in enumerate(SOURCES)},
                             best_source=SOURCES[int(m[:,j].argmin())]))
        for i,src in enumerate(SOURCES):
            others=[j for j in range(3) if j!=i]
            dim_summary.append(dict(shot=k,source=src,dimensions=d,
                **describe(rel[i]),cohort_rank_stability=rho(a[i],b[i]),
                best_dimension_fraction=float(np.mean(m.argmin(0)==i)),
                **{f"risk_pattern_rho_{SOURCES[j]}":rho(m[i],m[j]) for j in others}))
        # Compare fixed coefficients: all values reported, no test oracle selection.
        for src in SOURCES[1:]:
            for a0 in ALPHAS:
                ar=[r for r in accrows if r["shot"]==k and r["source"]==src and r["alpha"]==a0]
                fusion.append(dict(shot=k,source=src,alpha=a0,
                    acc=float(np.mean([r["acc"] for r in ar])),
                    acc_delta_pp=float(np.mean([r["acc"]-r["raw_acc"] for r in ar])),
                    corrected_pp=float(np.mean([r["corrected"] for r in ar])),
                    broken_pp=float(np.mean([r["broken"] for r in ar])),
                    risk_delta=float(np.mean([r["risk"]-r["raw_risk"] for r in ar])),
                    risk_down_acc_down_fraction=float(np.mean([r["risk"]<r["raw_risk"] and r["acc"]<r["raw_acc"] for r in ar]))))
    write_csv(out/"source_summary.csv",summary)
    write_csv(out/"class_risks.csv",classes)
    write_csv(out/"dimension_risks.csv",dims)
    write_csv(out/"dimension_summary.csv",dim_summary)
    write_csv(out/"correlations.csv",correlations)
    write_csv(out/"fusion_summary.csv",fusion)
    print(json.dumps({"source_summary":summary,"correlations":correlations,
                      "dimension_summary":dim_summary},indent=2),flush=True)

def run(args, dataset):
    from main import setup_cfg
    from utils.util import set_gpu,set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    from torch.utils.data import DataLoader,Subset
    cfg=setup_cfg(args.data_cfg or f"configs/datasets/{dataset}.yaml",args.train_cfg)
    set_seed(args.seed);set_gpu(cfg.DEVICE.GPU_ID)
    dm=DatasetManager(cfg); dm.num_base_shot=-1
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)
    ids=np.asarray(dm.class_index_in_task[0])
    if not np.array_equal(ids,np.arange(len(ids))):
        raise ValueError("Expected contiguous base IDs")
    names=np.asarray(dm.class_names)[ids]
    ds=dm.get_dataset(0,source="train",mode="test",accumulated_past=False)
    gen=np.random.default_rng(args.seed+17)
    selected=[]
    for c in ids:
        ix=np.where(np.asarray(ds.labels)==c)[0]
        if len(ix)>args.cap_per_class:
            ix=np.sort(gen.choice(ix,args.cap_per_class,replace=False))
        selected.extend(ix.tolist())
    loader=DataLoader(Subset(ds,selected),batch_size=args.encode_batch,shuffle=False,
                      num_workers=dm.num_workers if args.workers<0 else args.workers,
                      pin_memory=True)
    out=Path(args.output)/cfg.DATASET.NAME/("seed_%s_%s"%(args.seed,datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)),encoding="utf-8")
    with torch.no_grad():
        x,y,_=model.inference_all_img_feature(loader,0)
        tf,_=model.inference_text_feature(names,dm.template,0)
        lam=float(cfg.TRAINER.BiMC.LAMBDA_T) if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        if lam:
            _,_,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,0)
            tf=(1-lam)*tf.float()+lam*dp.float()
        diagnose(x.float(),y.long().reshape(-1).to(x.device),tf.float(),args,
                 float(cfg.TRAINER.BiMC.TAU),names,out)
    print("RESULT:",out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg",default="configs/trainers/bimc.yaml")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--shots",default="1,5,10")
    p.add_argument("--cap_per_class",type=int,default=128)
    p.add_argument("--ref_size",type=int,default=32)
    p.add_argument("--query_size",type=int,default=16)
    p.add_argument("--encode_batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=-1)
    p.add_argument("--output",default="output/source_reliability")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    args.shots=sorted(set(map(int,args.shots.split(","))))
    if min(args.shots)<1 or args.repeats<1 or args.folds<2 or min(args.ref_size,args.query_size)<2 or args.cap_per_class<max(args.shots)+6:
        p.error("Invalid diagnostic parameters")
    if args.self_test:
        import tempfile
        g=torch.Generator().manual_seed(8)
        t=unit(torch.randn(12,24,generator=g))
        x=unit(t.repeat_interleave(40,0)+.2*torch.randn(480,24,generator=g))
        y=torch.arange(12).repeat_interleave(40)
        args.folds=3;args.repeats=2;args.shots=[1,5]
        with tempfile.TemporaryDirectory() as tmp:
            diagnose(x,y,t,args,10.,[str(i) for i in range(12)],Path(tmp))
            assert (Path(tmp)/"source_summary.csv").exists()
            assert (Path(tmp)/"dimension_summary.csv").exists()
        print("SELF TEST PASSED")
        return
    if args.dataset=="all" and args.data_cfg:
        p.error("--data_cfg requires a single dataset")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        run(args,dataset)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__=="__main__":
    main()
