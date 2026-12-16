"""RACG motivation probe: matched prototype rotations, no adapter training.

At each real FSCIL session, compare original / attraction / repulsion for
one arriving class at a time. Risk preferences are computed before looking
at test labels. All classes are reported. This is not the full RACG method.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

DATASETS = ("cifar100", "cub200", "miniimagenet")
MODES = ("original", "attraction", "repulsion")
EPS = 1e-8


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < EPS):
        raise ValueError("zero-norm feature/prototype")
    return x / n


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def stats_from_support(x):
    if not len(x):
        raise ValueError("empty support")
    return x.mean(0), (x.var(0, ddof=1) if len(x) > 1 else np.zeros(x.shape[1]))


def semantic_prior(t, base_t, base_means, tau, exclude=None):
    logits = base_t @ t / tau
    if exclude is not None:
        logits[exclude] = -np.inf
    weights = np.exp(logits - np.max(logits))
    weights /= weights.sum()
    return weights @ base_means


def build_base(train, ty, text, base, base_shot, args):
    ids, raw_m, raw_v, counts = [], [], [], []
    for c in range(base):
        ix = support_ids(ty, c, base_shot, args.seed)
        m, v = stats_from_support(train[ix])
        ids.append(ix); raw_m.append(m); raw_v.append(v); counts.append(len(ix))
    raw_m, raw_v = np.stack(raw_m), np.stack(raw_v)
    counts = np.asarray(counts)
    pool = np.average(raw_v, axis=0, weights=np.maximum(counts-1, 1))
    pool = np.maximum(pool, args.eps)
    v = ((counts[:, None]-1)*raw_v + args.nu*pool)/(counts[:, None]-1+args.nu)
    v = np.maximum(v, args.eps)
    loo = np.stack([semantic_prior(text[c], text[:base], raw_m, args.tau, c)
                    for c in range(base)])
    # Diagonal empirical-Bayes working prior; residual second moment includes
    # systematic residuals and finite base mean error (not an exact covariance).
    prior_var = np.maximum(np.mean((loo-raw_m)**2, axis=0), args.eps)
    return raw_m, v, v/counts[:, None], pool, prior_var, ids


def support_ids(labels, c, shot, seed):
    ix = np.flatnonzero(labels == c)
    if not len(ix) or (shot not in (-1, None) and len(ix) < shot):
        raise ValueError(f"class {c}: not enough training samples")
    rng = np.random.default_rng(np.random.SeedSequence([seed, c]))
    ix = rng.permutation(ix)
    return ix if shot in (-1, None) else ix[:shot]


def new_stats(x, t, base_t, base_means, pool, prior_var, args):
    p, sample_var = stats_from_support(x)
    k = len(x)
    sigma = ((k-1)*sample_var + args.nu*pool)/(k-1+args.nu)
    sigma = np.maximum(sigma, args.eps)
    prior = semantic_prior(t, base_t, base_means, args.tau)
    u = 1/(1/prior_var + k/sigma)
    m = u*(prior/prior_var + k*p/sigma)
    return m, sigma, u


def rotate(q, old_q, max_angle_deg):
    """Use nearest historical prototype; rotate by equal spherical angles.

    Cap the angle for both signs to avoid passing the reference or antipode.
    Reference and step depend only on training-derived prototypes.
    """
    ref = int(np.argmax(old_q @ q))
    c = float(np.clip(old_q[ref] @ q, -1., 1.))
    theta = float(np.arccos(c))
    tangent = old_q[ref] - c*q
    length = np.linalg.norm(tangent)
    step = min(np.deg2rad(max_angle_deg), theta/2, (np.pi-theta)/2)
    if length < EPS or step < 1e-7:
        return ref, 0., theta, None
    v = tangent/length
    a = unit(np.cos(step)*q + np.sin(step)*v)
    r = unit(np.cos(step)*q - np.sin(step)*v)
    assert np.allclose([a @ q, r @ q], np.cos(step), atol=1e-9)
    assert a @ old_q[ref] > q @ old_q[ref] > r @ old_q[ref]
    return ref, step, theta, np.stack([q, a, r])


def cantelli(d, mean, omega):
    signal = np.sum(d*mean, axis=-1)
    var = np.maximum(np.sum(d*d*omega, axis=-1), 0.)
    out = np.ones_like(signal)
    mask = signal > 0
    out[mask] = var[mask]/(signal[mask]**2+var[mask])
    return out


def affected_bound(i, candidate, q, m, omega):
    """Mean of all 2(C-1) affected directed class-pair bounds.

    Equal class weights: ranking by this local objective is identical to
    ranking by the change in the full mean pairwise bound with other
    prototypes fixed. It is NOT a multiclass error probability.
    """
    idx = np.arange(len(q)) != i
    d = candidate[None, :] - q[idx]
    outgoing = cantelli(d, m[i], omega[i])
    incoming = cantelli(-d, m[idx], omega[idx])
    return float((outgoing.sum()+incoming.sum())/(2*idx.sum()))


def macro_average(values, y, counts, classes):
    per = np.bincount(y, weights=np.asarray(values, dtype=np.float64),
                      minlength=len(counts))/np.maximum(counts, 1)
    return float(per[classes].mean())


def empirical(i, candidate_scores, scores, y, old_end, counts):
    """Compute true affected pairwise errors and whole seen-set decisions."""
    c = scores.shape[1]
    other = np.arange(c) != i
    own = y == i
    own_true = scores[np.arange(len(y)), y]
    # For examples of class i: score_i <= score_j for every competing j.
    out_error = (candidate_scores[own, None] <= scores[own][:, other]).mean()
    # For examples of other classes: their true score <= adjusted score_i.
    in_errors = (own_true[~own] <= candidate_scores[~own])
    in_per = np.bincount(y[~own], weights=in_errors.astype(float),
                         minlength=c)/np.maximum(counts, 1)
    in_error = in_per[other].mean()
    pair_error = float((out_error+in_error)/2)
    modified = scores.copy()
    modified[:, i] = candidate_scores
    correct = modified.argmax(1) == y
    return dict(pair_error=pair_error,
                new_class_acc=float(correct[own].mean()),
                old_macro_acc=macro_average(correct, y, counts, np.arange(old_end)),
                seen_macro_acc=macro_average(correct, y, counts, np.arange(c)),
                seen_micro_acc=float(correct.mean()))


def make_scorer(x, device, batch):
    x = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    @torch.no_grad()
    def score(p):
        pp = torch.as_tensor(np.asarray(p, dtype=np.float32), device=device)
        return torch.cat([(z @ pp.T).cpu() for z in x.split(batch)]).numpy()
    return score


def summarize(rows):
    # Every evaluable arriving class is included, without label-based filtering.
    groups = []
    for name in ("all", "attraction", "repulsion", "tie"):
        g = rows if name == "all" else [r for r in rows if r["risk_preference"] == name]
        if not g:
            continue
        out = dict(group=name, n=len(g))
        for mode in ("attraction", "repulsion"):
            for metric in ("pair_gain_pp", "new_gain_pp", "old_gain_pp", "seen_gain_pp", "risk_gain"):
                key = mode+"_"+metric
                out[key+"_mean"] = float(np.mean([r[key] for r in g]))
        for metric in ("pair_gain_pp", "new_gain_pp", "old_gain_pp", "seen_gain_pp"):
            out["risk_selected_"+metric+"_mean"] = float(np.mean([r["risk_selected_"+metric] for r in g]))
        out["attraction_pair_better_n"] = sum(r["attraction_pair_gain_pp"] > r["repulsion_pair_gain_pp"]+1e-7 for r in g)
        out["repulsion_pair_better_n"] = sum(r["repulsion_pair_gain_pp"] > r["attraction_pair_gain_pp"]+1e-7 for r in g)
        if name != "tie":
            evaluable = [r for r in g if r["risk_preference"] != "tie" and
                         abs(r["attraction_pair_gain_pp"]-r["repulsion_pair_gain_pp"])>1e-7]
            out["direction_agreement_n"] = sum(
                (r["risk_preference"]=="attraction") ==
                (r["attraction_pair_gain_pp"]>r["repulsion_pair_gain_pp"]) for r in evaluable)
            out["direction_agreement_denominator"] = len(evaluable)
        groups.append(out)
    return groups


def plot(out, rows, name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable: CSV results still complete", flush=True)
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    x = np.array([r["attraction_new_gain_pp"] for r in rows])
    y = np.array([r["repulsion_new_gain_pp"] for r in rows])
    ax.scatter(x, y, alpha=.65, s=23)
    lo, hi = min(x.min(), y.min(), 0), max(x.max(), y.max(), 0)
    ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=.8)
    ax.axhline(0, color="gray", linewidth=.6); ax.axvline(0, color="gray", linewidth=.6)
    ax.set(xlabel="Attraction: class accuracy gain (pp)",
           ylabel="Repulsion: class accuracy gain (pp)", title="(a) All arriving classes")
    ax = axes[1]
    names = ["attraction", "repulsion", "tie"]
    width = .32
    for k, mode in enumerate(("attraction", "repulsion")):
        positions, values = [], []
        for j, g in enumerate(names):
            rr = [r for r in rows if r["risk_preference"] == g]
            if rr:
                positions.append(j + (k-.5)*width)
                values.append(np.mean([r[mode+"_pair_gain_pp"] for r in rr]))
        ax.bar(positions, values, width, label=mode.capitalize())
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{g}\n(n={sum(r['risk_preference']==g for r in rows)})" for g in names])
    ax.axhline(0, color="gray", linewidth=.6)
    ax.set(ylabel="Affected pairwise error reduction (pp)", xlabel="Training-only risk preference",
           title="(b) Does risk predict the better direction?")
    ax.legend()
    fig.suptitle(name + " | matched prototype intervention")
    fig.tight_layout()
    fig.savefig(out/"motivation.png", dpi=220, bbox_inches="tight")
    fig.savefig(out/"motivation.pdf", bbox_inches="tight")
    plt.close(fig)


def experiment(name, z, ends, base_shot, args, out):
    tr, ty, te, y, text = [z[k] for k in ("train","train_y","test","test_y","text")]
    base, total = ends[0], ends[-1]
    if base < 2 or total <= base or len(text) != total:
        raise ValueError("invalid class layout")
    if not np.array_equal(np.unique(ty), np.arange(total)) or not np.array_equal(np.unique(y), np.arange(total)):
        raise ValueError("expected contiguous class IDs")
    if not all(np.isfinite(a).all() for a in (tr,te,text)):
        raise ValueError("nonfinite cached feature")
    text = unit(text)
    # Cache contains normalized image features. Keep the original space, and
    # compute means from exactly the allowed support samples.
    for a in (tr, te):
        if not np.allclose(np.linalg.norm(a,axis=1),1.,atol=1e-3):
            raise ValueError("expected normalized cached CLIP image features")
    out.mkdir(parents=True, exist_ok=True)
    m0, v0, u0, pool, prior_var, ids = build_base(tr, ty, text, base, base_shot, args)
    means, variances, uncertainties = list(m0), list(v0), list(u0)
    rows, all_modes, skipped = [], [], []
    for session, end in enumerate(ends[1:], 1):
        old_end = ends[session-1]
        for i in range(old_end, end):
            ix = support_ids(ty, i, args.shot, args.seed)
            ids.append(ix)
            mi, vi, ui = new_stats(tr[ix], text[i], text[:base], m0, pool, prior_var, args)
            means.append(mi); variances.append(vi); uncertainties.append(ui)
        m = np.stack(means)
        omega = np.stack(variances)+np.stack(uncertainties)
        q = unit(m)
        # Phase 1: choose reference, matched candidate rotations and risk
        # preference for EVERY arriving class, using training inputs only.
        plans = []
        for i in range(old_end, end):
            ref, step, theta, candidates = rotate(q[i], q[:old_end], args.angle)
            if candidates is None:
                skipped.append(dict(session=session,class_id=i,reason="degenerate reference direction"))
                continue
            risks = np.array([affected_bound(i, p, q, m, omega) for p in candidates])
            diff = risks[1]-risks[2]
            pref = "tie" if abs(diff)<=args.tie_tol else ("attraction" if diff<0 else "repulsion")
            # Original is a valid option. A tie/no improvement stays original.
            best = int(np.argmin(risks))
            selected = best if risks[0]-risks[best]>args.tie_tol else 0
            if pref=="tie":
                selected=0
            plans.append((i,ref,step,theta,candidates,risks,pref,selected))
        # Phase 2: independent evaluation. No statistic or decision above
        # is refitted after test labels are accessed.
        mask = y < end
        yy = y[mask].astype(np.int64)
        counts = np.bincount(yy,minlength=end)
        if np.any(counts==0):
            raise ValueError("missing test class")
        score = make_scorer(te[mask], args.device, args.eval_batch)
        s = score(q)
        for i,ref,step,theta,candidates,risks,pref,selected in plans:
            cs = score(candidates)
            cs[:,0] = s[:,i]  # numerically identical original score
            results = [empirical(i,cs[:,j],s,yy,old_end,counts) for j in range(3)]
            row = dict(dataset=name, seed=args.seed, session=session, class_id=i,
                       reference_class=ref, step_deg=float(np.rad2deg(step)),
                       reference_angle_deg=float(np.rad2deg(theta)),
                       risk_preference=pref, risk_selected=MODES[selected])
            for j, mode in enumerate(MODES):
                rr = results[j]
                gains = dict(pair_gain_pp=100*(results[0]["pair_error"]-rr["pair_error"]),
                             new_gain_pp=100*(rr["new_class_acc"]-results[0]["new_class_acc"]),
                             old_gain_pp=100*(rr["old_macro_acc"]-results[0]["old_macro_acc"]),
                             seen_gain_pp=100*(rr["seen_macro_acc"]-results[0]["seen_macro_acc"]),
                             risk_gain=float(risks[0]-risks[j]))
                row.update({mode+"_"+k:v for k,v in gains.items()})
                all_modes.append(dict(dataset=name,seed=args.seed,session=session,
                    class_id=i,reference_class=ref,mode=mode,
                    risk_bound=float(risks[j]),
                    reference_cos=float(candidates[j]@q[ref]),**rr,**gains))
            for metric in ("pair_gain_pp","new_gain_pp","old_gain_pp","seen_gain_pp"):
                row["risk_selected_"+metric] = row[MODES[selected]+"_"+metric]
            rows.append(row)
        del score, s
        print(f"{name}: session {session}, tested {len(plans)}/{end-old_end} arriving classes",flush=True)
    if not rows:
        raise RuntimeError("no evaluable arriving class")
    save_csv(out/"per_class.csv",rows)
    save_csv(out/"candidate_metrics.csv",all_modes)
    summary = summarize(rows)
    save_csv(out/"summary.csv",summary)
    np.savez_compressed(out/"support_indices.npz",**{f"class_{i}":v for i,v in enumerate(ids)})
    (out/"metadata.json").write_text(json.dumps(dict(
        dataset=name, args=vars(args), session_ends=ends, base_shot=base_shot,
        total_arriving_classes=total-base, tested_classes=len(rows), skipped=skipped,
        protocol="M1 posterior-mean prototypes; fixed seen-class bank; independently rotate one arriving class toward/away from nearest historical prototype; equal angle; no test-based selection; affected pairwise risk is the primary aligned endpoint; full seen-class and old-class accuracy are secondary endpoints. Offline cache extraction does not train on future classes.",
        warning="Different per-class interventions are independent counterfactuals; their gains cannot be added to claim an end-to-end FSCIL classifier improvement."
    ),indent=2,default=int),encoding="utf-8")
    plot(out,rows,name)
    print(json.dumps(summary[0],indent=2),flush=True)
    return [dict(dataset=name,**r) for r in summary]


def run(dataset,args,out):
    from eval_clip_failure import config, features
    from datasets.data_manager import DatasetManager
    cfg = config(dataset,args)
    dm = DatasetManager(cfg)
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):
        raise ValueError("expected contiguous FSCIL class IDs")
    if dataset=="miniimagenet":
        def csv_order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                rd=csv.reader(f); next(rd)
                return list(dict.fromkeys(r[1] for r in rd))
        if csv_order("train")!=csv_order("test"):
            raise ValueError("MiniImageNet train/test label order mismatch")
    z=features(dm,cfg,args)
    if not np.array_equal(z["train_y"],dm.train_targets) or not np.array_equal(z["test_y"],dm.test_targets):
        raise ValueError("cache labels mismatch")
    ends=[int(np.max(t))+1 for t in dm.class_index_in_task]
    return experiment(dataset,z,ends,cfg.DATASET.NUM_BASE_SHOT,args,out)


def self_test(args,out):
    # Smoke test only, not evidence for the scientific claim.
    args.device="cpu"
    rng=np.random.default_rng(42)
    centers=unit(rng.normal(size=(8,16)))
    def sample(n):
        y=np.repeat(np.arange(8),n)
        return unit(centers[y]+.25*rng.normal(size=(len(y),16))).astype("float32"),y
    tr,ty=sample(25); te,y=sample(15)
    z=dict(train=tr,train_y=ty,test=te,test_y=y,
           text=unit(centers+.1*rng.normal(size=centers.shape)))
    # Check local-risk differences against the exact full-pair objective.
    q=centers.copy(); m=centers.copy(); omega=np.full_like(m,.05)
    _,_,_,candidates=rotate(q[4],q[:4],args.angle)
    assert candidates is not None
    def full(q):
        vals=[float(cantelli((q[i]-q[j])[None],m[i],omega[i])[0])
              for i in range(len(q)) for j in range(len(q)) if i!=j]
        return np.mean(vals)
    q2=q.copy(); q2[4]=candidates[1]
    diff=affected_bound(4,q2[4],q,m,omega)-affected_bound(4,q[4],q,m,omega)
    assert np.isclose(full(q2)-full(q),2*diff/len(q),atol=1e-10)
    experiment("synthetic",z,[4,6,8],-1,args,out)
    print("Synthetic smoke test passed; not benchmark evidence.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root",default=None)
    p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--shot",type=int,default=5)
    p.add_argument("--angle",type=float,default=5.)
    p.add_argument("--tau",type=float,default=.05)
    p.add_argument("--nu",type=float,default=10.)
    p.add_argument("--eps",type=float,default=1e-6)
    p.add_argument("--tie-tol",type=float,default=1e-7)
    p.add_argument("--eval-batch",type=int,default=1024)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--output",default="output/geometry_motivation")
    p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.shot<1 or not 0<args.angle<90 or min(args.tau,args.nu,args.eps,args.tie_tol)<=0 or args.seed<0 or min(args.batch,args.eval_batch)<1:
        p.error("invalid arguments")
    if args.dataset=="all" and args.data_root:
        p.error("--data-root requires one dataset")
    out=Path(args.output)/datetime.now().strftime(f"seed_{args.seed}_%Y%m%d_%H%M%S_%f")
    if args.self_test:
        self_test(args,out/"synthetic")
        return
    summaries=[]
    for ds in DATASETS if args.dataset=="all" else (args.dataset,):
        summaries.extend(run(ds,args,out/ds))
    save_csv(out/"summary_all.csv",summaries)
    print("Results directory:",out,flush=True)


if __name__=="__main__":
    main()
