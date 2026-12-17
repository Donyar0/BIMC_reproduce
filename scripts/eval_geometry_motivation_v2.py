"""Two controlled RACG motivation probes, using frozen CLIP feature caches.

E1: signed semantic-prior shrinkage, independent mean-estimation error and
    directed class-pair / multiclass classification risks.
E2: signed local prototype rotations, matched support and direction at
    arrival vs final session; conditional predictive risk vs empirical risk.

All candidate banks and deployable selections use only permitted support.
Diagnostic optima use labels OFFLINE and are never deployed. Two disjoint
stratified test folds cross-check empirical optima to reduce selection optimism.
This is a motivation study, not an implementation or benchmark of full RACG.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

DATASETS = ("cifar100", "cub200", "miniimagenet")
EPS = 1e-12
TOL = 1e-10


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < EPS):
        raise ValueError("zero-norm vector")
    return x / norm


def csv_save(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def group(rows, keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def best(values, grid, tol=TOL):
    """Minimize score; in ties prefer no movement, then smaller magnitude."""
    values = np.asarray(values)
    ids = np.flatnonzero(values <= values.min()+tol)
    return int(min(ids, key=lambda j: (abs(grid[j]), j)))


def direction(a):
    return "attract" if a > TOL else ("repel" if a < -TOL else "stay")


def split_folds(y, total, seed):
    """Fixed stratified evaluation-only folds, the same across shots/support seeds."""
    folds = np.zeros(len(y), dtype=np.int8)
    for c in range(total):
        ix = np.flatnonzero(y == c)
        if len(ix) < 2:
            raise ValueError(f"class {c} needs at least two test samples")
        ix = np.random.default_rng(np.random.SeedSequence([seed, c])).permutation(ix)
        folds[ix[len(ix)//2:]] = 1
    return folds


def class_orders(y, total, seed):
    return [np.random.default_rng(np.random.SeedSequence([seed, c])).permutation(
        np.flatnonzero(y == c)) for c in range(total)]


def support_stats(x, floor, nu, pool):
    p = x.mean(0, dtype=np.float64)
    k = len(x)
    var = x.var(0, ddof=1, dtype=np.float64) if k > 1 else np.zeros(x.shape[1])
    sigma = np.maximum(((k-1)*var+nu*pool)/(k-1+nu), floor)
    return p, sigma


def semantic_prior(t, base_t, base_m, tau, exclude=None):
    a = base_t @ t / tau
    if exclude is not None:
        a[exclude] = -np.inf
    w = np.exp(a - a.max())
    w /= w.sum()
    return w @ base_m


def fit_base(train, text, orders, base, base_shot, args):
    ids = [ix if base_shot == -1 else ix[:base_shot] for ix in orders[:base]]
    if any(len(ix) < 2 for ix in ids):
        raise ValueError("base classes must have at least two support samples")
    m = np.stack([train[ix].mean(0, dtype=np.float64) for ix in ids])
    v = np.stack([train[ix].var(0, ddof=1, dtype=np.float64) for ix in ids])
    n = np.asarray([len(ix) for ix in ids])
    pool = np.maximum(np.average(v, axis=0, weights=n-1), args.eps)
    sigma = np.maximum(((n[:, None]-1)*v+args.nu*pool)/(n[:, None]-1+args.nu), args.eps)
    loo = np.stack([semantic_prior(text[c], text[:base], m, args.tau, c)
                    for c in range(base)])
    # Diagonal empirical-Bayes working residual second moment, not an exact
    # population prior covariance. Only base supports contribute.
    prior_var = np.maximum(np.mean((loo-m)**2, axis=0), args.eps)
    return m, sigma, sigma/n[:, None], pool, prior_var, ids


def fit_novel(x, prior, pool, prior_var, args):
    p, sigma = support_stats(x, args.eps, args.nu, pool)
    u = 1/(1/prior_var + len(x)/sigma)
    m = u*(prior/prior_var + len(x)*p/sigma)
    return p, m, sigma, u


def cantelli(d, m, omega):
    signal = np.sum(d*m, axis=-1)
    var = np.maximum(np.sum(d*d*omega, axis=-1), 0.)
    out = np.ones_like(signal)
    ok = signal > 0
    out[ok] = var[ok]/(signal[ok]**2+var[ok])
    return out, signal, var


def risk_stats(i, p, q, m, omega, ref):
    """Equal-weight directed affected-pair conditional Cantelli bounds."""
    idx = np.arange(len(q)) != i
    d = p[None, :] - q[idx]
    out, signal, var = cantelli(d, m[i], omega[i])
    inc, _, _ = cantelli(-d, m[idx], omega[idx])
    jj = int(np.flatnonzero(np.flatnonzero(idx) == ref)[0])
    return dict(bound=float((out.mean()+inc.mean())/2),
                outgoing_bound=float(out.mean()),
                incoming_bound=float(inc.mean()),
                worst_outgoing_bound=float(out.max()),
                ref_margin_mean=float(signal[jj]),
                ref_margin_var=float(var[jj]),
                ref_margin_snr=float(signal[jj]/np.sqrt(max(var[jj], EPS))),
                ref_cos=float(p @ q[ref]))


def rotation_grid(qi, qref, grid):
    """Same fixed tangent at both evaluation stages; symmetric angle cap."""
    c = float(np.clip(qi @ qref, -1., 1.))
    theta = float(np.arccos(c))
    v = qref - c*qi
    n = np.linalg.norm(v)
    if n < EPS:
        # Degenerate direction: explicitly report zero perturbation, not omit.
        return np.repeat(qi[None, :], len(grid), axis=0), np.zeros(len(grid)), True
    cap = min(theta/2, (np.pi-theta)/2)
    requested = np.deg2rad(np.asarray(grid))
    actual = np.clip(requested, -cap, cap)
    cand = unit(np.cos(actual)[:, None]*qi + np.sin(actual)[:, None]*v/n)
    return cand, np.rad2deg(actual), False


class Scorer:
    def __init__(self, x, device, batch):
        self.batch = batch
        self.torch = None
        if device != "cpu":
            import torch
            self.torch = torch
            self.x = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
        else:
            self.x = np.asarray(x, dtype=np.float32)

    def __call__(self, p):
        p = np.asarray(p, dtype=np.float32)
        if self.torch is None:
            return self.x @ p.T
        t = self.torch
        with t.no_grad():
            v = t.as_tensor(p, device=self.x.device)
            return t.cat([(x @ v.T).cpu() for x in self.x.split(self.batch)]).numpy()


class Evaluator:
    """Score independent one-class counterfactuals, holding opponents fixed."""
    def __init__(self, features, labels, folds, bank, args):
        self.y = np.asarray(labels, dtype=np.int64)
        self.folds = folds
        self.n = len(bank)
        self.score = Scorer(features, args.device, args.eval_batch)
        self.s = self.score(bank)
        self.own = self.s[np.arange(len(self.y)), self.y]
        self.top = self.s.argmax(1)
        # Top rival after excluding the focal class, with deterministic tie break.
        scratch = self.s.copy()
        scratch[np.arange(len(self.y)), self.top] = -np.inf
        self.second = scratch.argmax(1)
        del scratch

    def prepare(self, i, candidates, ref, old_end):
        y = self.y
        own = y == i
        other = np.arange(self.n) != i
        rival = np.where(self.top == i, self.second, self.top)
        rival_score = self.s[np.arange(len(y)), rival]
        cs = self.score(candidates)
        # Reuse exact baseline scores if a candidate is the bank prototype.
        # Callers need not rely on bitwise equality across GEMM shapes.
        return cs, own, other, rival, rival_score

    def evaluate(self, i, candidates, ref, old_end, baseline_idx=None, split=False):
        cs, own, other, rival, rival_score = self.prepare(i, candidates, ref, old_end)
        if baseline_idx is not None:
            cs[:, baseline_idx] = self.s[:, i]
        y = self.y
        masks = [np.ones(len(y), dtype=bool)]
        if split:
            masks += [self.folds == 0, self.folds == 1]
        out = []
        for j in range(len(candidates)):
            z = cs[:, j]
            # Pairwise errors use <= (including ties), as in the risk bound.
            outbound = (z[own, None] <= self.s[own][:, other]).mean(axis=1)
            inbound = (self.own[~own] <= z[~own]).astype(float)
            pred = np.where((z > rival_score) | ((z == rival_score) & (i < rival)), i, rival)
            correct = (pred == y).astype(float)
            ref_out = z[own] <= self.s[own, ref]
            ref_in = self.own[y == ref] <= z[y == ref]
            metrics = []
            for mask in masks:
                n = np.bincount(y[mask], minlength=self.n)
                if np.any(n == 0):
                    raise ValueError("missing class in evaluation fold")
                in_per = np.bincount(y[~own][mask[~own]],
                                     weights=inbound[mask[~own]], minlength=self.n)/n
                out_err = float(outbound[mask[own]].mean())
                in_err = float(in_per[other].mean())
                acc = np.bincount(y[mask], weights=correct[mask], minlength=self.n)/n
                metrics.append(dict(pair_error=(out_err+in_err)/2,
                    outgoing_error=out_err, incoming_error=in_err,
                    reference_pair_error=float((ref_out[mask[own]].mean()+
                                                ref_in[mask[y==ref]].mean())/2),
                    focal_acc=float(acc[i]), historical_macro_acc=float(acc[:old_end].mean()),
                    seen_macro_acc=float(acc.mean())))
            out.append(metrics)
        return out


def validate_cache(z, ends):
    tr, ty, te, y, text = [np.asarray(z[k]) for k in ("train","train_y","test","test_y","text")]
    if len(ends) < 2 or ends[0] < 2 or any(a >= b for a,b in zip(ends,ends[1:])):
        raise ValueError("invalid FSCIL class layout")
    total = ends[-1]
    if text.ndim != 2 or len(text) != total or any(
        a.ndim != 2 or a.shape[1] != text.shape[1] or len(a) != len(b)
        for a,b in [(tr,ty),(te,y)]):
        raise ValueError("inconsistent feature shapes")
    if any(not np.array_equal(np.unique(v), np.arange(total)) for v in (ty,y)):
        raise ValueError("expected contiguous train/test labels")
    for a in (tr,te,text):
        if not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=1), 1., atol=1e-3):
            raise ValueError("expected finite normalized CLIP embeddings")
    return tr, ty.astype(np.int64), te, y.astype(np.int64), unit(text)


def changes(row, base):
    return dict(pair_gain_pp=100*(base["pair_error"]-row["pair_error"]),
                focal_gain_pp=100*(row["focal_acc"]-base["focal_acc"]),
                historical_gain_pp=100*(row["historical_macro_acc"]-base["historical_macro_acc"]),
                seen_gain_pp=100*(row["seen_macro_acc"]-base["seen_macro_acc"]))


def e1_one(i, info, env, evaluator, args):
    """Signed shrinkage p + alpha(r-p). Same posterior opponents for all alpha."""
    p, prior, heldout = info["raw"], info["prior"], info["heldout"]
    grid = np.asarray(args.alphas)
    means = p + grid[:, None]*(prior-p)
    cand = unit(means)
    q, m, omega, ref = env
    # This is the posterior EXPECTED squared mean-estimation loss. It selects
    # without the held-out data (the posterior trace is constant across alpha).
    exp_mse = np.sum((means-m[i])**2, axis=1)
    risks = [risk_stats(i,c,q,m,omega,ref) for c in cand]
    pick_transfer = best(exp_mse, grid)
    pick_risk = best([r["bound"] for r in risks], grid)
    zero = int(np.where(grid == 0)[0][0])
    # Independent remaining training examples are OFFLINE reference only.
    # Differences of squared errors against the held-out sample mean estimate
    # differences of squared errors against the population mean in expectation.
    # Absolute errors still include reference sampling noise.
    err = np.sum((means-heldout)**2, axis=1)
    angular = cand @ unit(heldout)
    metrics = evaluator.evaluate(i,cand,ref,info["old_end"])
    results = []
    for j,g in enumerate(grid):
        e = metrics[j][0]
        results.append(dict(alpha=float(g), prior_cos=float(cand[j]@unit(prior)),
            mean_mse=float(err[j]), mean_mse_gain=float(err[zero]-err[j]),
            mean_mse_gain_pct=100*float(err[zero]-err[j])/max(float(err[zero]),EPS),
            reference_direction_cos=float(angular[j]),
            posterior_estimation_loss_without_constant=float(exp_mse[j]),
            transfer_selected=int(j==pick_transfer), risk_selected=int(j==pick_risk),
            **risks[j], **e, **changes(e, metrics[zero][0])))
    return results


def e2_one(i, info, env, evaluator, args):
    """Signed rotations after M1; angle/reference fixed across expansion."""
    q,m,omega,ref = env
    grid = np.asarray(args.angles)
    cand, actual, degenerate = rotation_grid(q[i], q[ref], grid)
    zero = int(np.where(grid == 0)[0][0])
    risks = [risk_stats(i,c,q,m,omega,ref) for c in cand]
    pick_risk = best([r["bound"] for r in risks], grid)
    # No test labels have been used for the risk decision.
    metrics = evaluator.evaluate(i,cand,ref,info["old_end"],baseline_idx=zero,split=True)
    vals = np.array([[e["pair_error"] for e in mm] for mm in metrics])
    full, fold0, fold1 = [best(vals[:,j],grid) for j in range(3)]
    rows = []
    for j,g in enumerate(grid):
        e = metrics[j][0]
        rows.append(dict(angle_deg=float(g), actual_angle_deg=float(actual[j]),
            degenerate_direction=int(degenerate), risk_selected=int(j==pick_risk),
            empirical_oracle=int(j==full),
            fold0_pair_error=float(vals[j,1]), fold1_pair_error=float(vals[j,2]),
            **risks[j], **e, **changes(e, metrics[zero][0])))
    # Honest diagnostic validation: choose on one evaluation fold, report on
    # its independent complement; repeat in reverse. It is still an OFFLINE
    # supervised oracle, never an admissible FSCIL method.
    crossfit_gain = 50*((vals[zero,2]-vals[fold0,2])+
                        (vals[zero,1]-vals[fold1,1]))
    risk_cf_gain = 50*((vals[zero,2]-vals[pick_risk,2])+
                       (vals[zero,1]-vals[pick_risk,1]))
    selection = dict(oracle_angle_deg=float(grid[full]),
        oracle_direction=direction(grid[full]),
        fold0_oracle_angle_deg=float(grid[fold0]), fold1_oracle_angle_deg=float(grid[fold1]),
        fold_direction_agreement=int(direction(grid[fold0])==direction(grid[fold1])),
        risk_angle_deg=float(grid[pick_risk]), risk_direction=direction(grid[pick_risk]),
        risk_direction_agrees_oracle=int(direction(grid[pick_risk])==direction(grid[full])),
        baseline_competition=float(risks[zero]["worst_outgoing_bound"]),
        baseline_ref_snr=float(risks[zero]["ref_margin_snr"]),
        oracle_pair_gain_pp=rows[full]["pair_gain_pp"],
        crossfit_oracle_gain_pp=float(crossfit_gain),
        risk_crossfit_gain_pp=float(risk_cf_gain),
        risk_pair_gain_pp=rows[pick_risk]["pair_gain_pp"],
        risk_seen_gain_pp=rows[pick_risk]["seen_gain_pp"],
        oracle_seen_gain_pp=rows[full]["seen_gain_pp"],
        risk_bound_gain=risks[zero]["bound"]-risks[pick_risk]["bound"])
    return rows, selection


def experiment(name, z, ends, base_shot, args, out):
    train, ty, test, y, text = validate_cache(z, ends)
    base, total = ends[0], ends[-1]
    folds = split_folds(y,total,args.fold_seed)
    out.mkdir(parents=True, exist_ok=True)
    e1, e2, sel = [], [], []
    support_archive = {"test_fold":folds}
    appearances = {i:s for s,end in enumerate(ends[1:],1)
                   for i in range(ends[s-1],end)}
    for seed in args.seeds:
        orders = class_orders(ty,total,seed)
        b_m,b_v,b_u,pool,prior_var,ids = fit_base(train,text,orders,base,base_shot,args)
        for i,ix in enumerate(ids):
            support_archive[f"seed{seed}_base{i}"] = ix
        for shot in args.shots:
            # All shot conditions use the SAME held-out reference (exclude all
            # supports in the largest nested shot condition).
            means, variances, uncertainties = list(b_m),list(b_v),list(b_u)
            info = {}
            for i in range(base,total):
                ix = orders[i]
                if len(ix) <= max(args.shots):
                    raise ValueError(f"class {i}: need heldout samples after max shot")
                chosen = ix[:shot]
                holdout = ix[max(args.shots):]
                prior = semantic_prior(text[i],text[:base],b_m,args.tau)
                p,m,sigma,u = fit_novel(train[chosen],prior,pool,prior_var,args)
                means.append(m); variances.append(sigma); uncertainties.append(u)
                support_archive[f"seed{seed}_shot{shot}_class{i}"] = chosen
                # The held-out reference cannot affect fitting or selection.
                info[i] = dict(raw=p,prior=prior,
                    heldout=train[holdout].mean(0,dtype=np.float64),heldout_n=len(holdout),
                    old_end=ends[appearances[i]-1])
            m, v, u = map(np.stack,(means,variances,uncertainties))
            q, omega = unit(m), v+u
            # Choose the geometric reference using only the bank available at
            # arrival. That choice and all prototypes stay fixed at final.
            for i,a in info.items():
                a["ref"] = int(np.argmax(q[:a["old_end"]]@q[i]))
            for s,end in enumerate(ends[1:],1):
                # At arrival evaluate that session's novel classes. At the
                # final session also re-evaluate earlier arrivals on exactly
                # the same candidates while adding only seen competitors.
                arrival_classes = list(range(ends[s-1],end))
                audit = [(i,"arrival") for i in arrival_classes]
                if s==len(ends)-1:
                    audit += [(i,"final") for i in range(base,end)]
                mask = y < end
                evaluator = Evaluator(test[mask],y[mask],folds[mask],q[:end],args)
                for i,stage in audit:
                    a = info[i]
                    common = dict(dataset=name,seed=seed,shot=shot,class_id=i,
                        arrival_session=appearances[i],session=s,stage=stage,
                        arrival_classes=ends[appearances[i]],seen_classes=end,
                        reference_class=a["ref"],heldout_n=a["heldout_n"],
                        posterior_uncertainty=float(u[i].sum()),
                        sampling_uncertainty=float(v[i].sum()/shot),
                        prior_distance=float(np.linalg.norm(a["raw"]-a["prior"])))
                    env = (q[:end],m[:end],omega[:end],a["ref"])
                    if stage=="arrival":
                        e1.extend(dict(**common,**r) for r in e1_one(i,a,env,evaluator,args))
                    rr, selected = e2_one(i,a,env,evaluator,args)
                    e2.extend(dict(**common,**r) for r in rr)
                    sel.append(dict(**common,**selected))
                del evaluator
                print(f"{name} seed={seed} K={shot} session={s}: {len(audit)} E2, {len(arrival_classes)} E1",flush=True)
    # Stratify with support-only proxies. Quantiles computed separately for
    # each dataset / support seed / shot / stage (not selected by outcomes).
    for _,rr in group(sel,("dataset","seed","shot","stage")).items():
        for key in ("posterior_uncertainty","baseline_competition"):
            med = float(np.median([r[key] for r in rr]))
            for r in rr:
                r[key+"_group"]="high" if r[key]>med else "low"
    paired = []
    sweep_by_class = group(e2,("dataset","seed","shot","class_id"))
    for class_key,rr in group(sel,("dataset","seed","shot","class_id")).items():
        a = next(r for r in rr if r["stage"]=="arrival")
        f = next(r for r in rr if r["stage"]=="final")
        if a["session"]==f["session"]:
            # No expansion; exclude only from the paired expansion statistic.
            continue
        final_by_angle = {r["angle_deg"]:r for r in sweep_by_class[class_key] if r["stage"]=="final"}
        # Does re-selecting at the enlarged class set actually help on an
        # independent fold, versus keeping the arrival-selected intervention?
        # Both diagnostic choices use the SAME selection fold: compare on its
        # complement, so selection noise is not mistaken for adaptation gain.
        def heldout_difference(selection_fold):
            k=f"fold{selection_fold}_oracle_angle_deg"
            metric=f"fold{1-selection_fold}_pair_error"
            return final_by_angle[a[k]][metric]-final_by_angle[f[k]][metric]
        adaptation_gain=50*(heldout_difference(0)+heldout_difference(1))
        risk_adaptation_gain=100*(final_by_angle[a["risk_angle_deg"]]["pair_error"]-
                                  final_by_angle[f["risk_angle_deg"]]["pair_error"])
        paired.append(dict(dataset=name,seed=a["seed"],shot=a["shot"],class_id=a["class_id"],
            arrival_session=a["session"],extra_classes=f["seen_classes"]-a["seen_classes"],
            arrival_oracle_angle=a["oracle_angle_deg"],final_oracle_angle=f["oracle_angle_deg"],
            oracle_direction_changed=int(a["oracle_direction"]!=f["oracle_direction"]),
            fold0_direction_changed=int(direction(a["fold0_oracle_angle_deg"])!=direction(f["fold0_oracle_angle_deg"])),
            fold1_direction_changed=int(direction(a["fold1_oracle_angle_deg"])!=direction(f["fold1_oracle_angle_deg"])),
            arrival_risk_angle=a["risk_angle_deg"],final_risk_angle=f["risk_angle_deg"],
            risk_direction_changed=int(a["risk_direction"]!=f["risk_direction"]),
            arrival_fold_direction_disagreement=1-a["fold_direction_agreement"],
            final_fold_direction_disagreement=1-f["fold_direction_agreement"],
            crossfit_readaptation_gain_pp=float(adaptation_gain),
            risk_readaptation_gain_pp=float(risk_adaptation_gain),
            arrival_competition=a["baseline_competition"],final_competition=f["baseline_competition"]))
    csv_save(out/"e1_transfer_sweep.csv",e1)
    csv_save(out/"e2_geometry_sweep.csv",e2)
    csv_save(out/"e2_selections.csv",sel)
    csv_save(out/"e2_paired_expansion.csv",paired)
    np.savez_compressed(out/"support_indices.npz",**support_archive)
    (out/"metadata.json").write_text(json.dumps(dict(dataset=name,session_ends=ends,
        args=vars(args),base_shot=base_shot,
        e1="Signed linear shrinkage toward text-weighted BASE visual mean. Positive alpha moves toward an aggregate prior, not necessarily closer to every class. Mean error is measured against independent remaining novel train samples excluded from every shot condition. Only diagnostic.",
        e2="Signed spherical rotations around one posterior prototype toward nearest historical prototype at arrival. Same support, reference, tangent, and other bank parameters across arrival/final. Future classes are only used as competitors once seen.",
        risk="Conditional posterior predictive Cantelli bound averaged over 2(C-1) affected directed class pairs, NOT a multiclass or finite-sample PAC guarantee.",
        oracle="Test-label empirical optima are descriptive, not usable FSCIL decisions. Cross-fit oracle gains choose on one stratified test fold and evaluate the other; this does not eliminate shared-dataset dependence or make it a deployable method.",
        note="Independent single-class counterfactuals, not simultaneous update gains. All arriving classes included; degenerate directions explicitly flagged. Seeds vary support sampling, not independent datasets/class orders."
    ),indent=2),encoding="utf-8")
    return e1,e2,sel,paired


def means_by_seed(rows, keys, metrics):
    """Report mean and SD of support-seed means, not sample-level confidence."""
    intermediate = []
    for labels,rr in group(rows,(*keys,"seed")).items():
        intermediate.append(dict(zip((*keys,"seed"),labels),n=len(rr),
            **{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
    final = []
    for labels,rr in group(intermediate,keys).items():
        final.append(dict(zip(keys,labels),n_support_seeds=len(rr),n_class_seed=sum(r["n"] for r in rr),
            **{k+suff:float(fn([r[k] for r in rr])) for k in metrics for suff,fn in
               [("_mean",np.mean),("_seed_sd",lambda a:np.std(a,ddof=1) if len(a)>1 else 0.)]}))
    return final


def summarize(out,e1,e2,sel,paired):
    # E1 fixed alpha and E2 fixed angle policies are ALL reported.
    a = means_by_seed(e1,("dataset","shot","alpha"),
        ("mean_mse_gain","mean_mse_gain_pct","pair_gain_pp","focal_gain_pp","historical_gain_pp",
         "seen_gain_pp","prior_cos","bound"))
    b = means_by_seed(e2,("dataset","shot","stage","angle_deg"),
        ("pair_gain_pp","seen_gain_pp","focal_gain_pp","historical_gain_pp",
         "bound","outgoing_error","incoming_error","ref_margin_snr","ref_cos"))
    c = means_by_seed(sel,("dataset","shot","stage"),
        ("risk_pair_gain_pp","risk_crossfit_gain_pp","oracle_pair_gain_pp",
         "crossfit_oracle_gain_pp","risk_seen_gain_pp","fold_direction_agreement",
         "risk_direction_agrees_oracle","risk_bound_gain"))
    for r in sel:
        for d in ("repel","stay","attract"):
            r[d+"_oracle"] = int(r["oracle_direction"]==d)
            r[d+"_risk"] = int(r["risk_direction"]==d)
    d = means_by_seed(sel,("dataset","shot","stage","posterior_uncertainty_group","baseline_competition_group"),
        tuple(k+s for k in ("repel","stay","attract") for s in ("_oracle","_risk"))+
        ("crossfit_oracle_gain_pp","risk_pair_gain_pp"))
    p = means_by_seed(paired,("dataset","shot"),
        ("oracle_direction_changed","fold0_direction_changed","fold1_direction_changed",
         "risk_direction_changed","arrival_fold_direction_disagreement",
         "final_fold_direction_disagreement","crossfit_readaptation_gain_pp",
         "risk_readaptation_gain_pp","extra_classes")) if paired else []
    for fn,rows in [("summary_e1_fixed.csv",a),("summary_e2_fixed.csv",b),
                    ("summary_e2_selection.csv",c),("summary_e2_strata.csv",d),
                    ("summary_e2_expansion.csv",p)]:
        csv_save(out/fn,rows)
    # E1 independently selected transfer-only or risk-only policies; diagnostic
    # classification evaluation is untouched by the policy selection.
    policy = []
    for kind in ("transfer","risk"):
        chosen = [dict(policy=kind,**r) for r in e1 if r[kind+"_selected"]]
        policy.extend(means_by_seed(chosen,("dataset","shot","policy"),
            ("mean_mse_gain_pct","pair_gain_pp","seen_gain_pp","alpha")))
    csv_save(out/"summary_e1_selection.csv",policy)
    # Each class votes once: do the two objectives prefer different geometry?
    # These are diagnostic empirical optima, NOT deployed selections.
    conflict=[]
    keys=("dataset","seed","shot","class_id")
    for labels,rr in group(e1,keys).items():
        grid=[r["alpha"] for r in rr]
        t=rr[best([r["mean_mse"] for r in rr],grid)]
        copt=rr[best([r["pair_error"] for r in rr],grid)]
        tr=next(r for r in rr if r["transfer_selected"])
        ri=next(r for r in rr if r["risk_selected"])
        conflict.append(dict(zip(keys,labels),
            empirical_transfer_alpha=t["alpha"],empirical_classification_alpha=copt["alpha"],
            optimum_disagrees=int(t["alpha"]!=copt["alpha"]),
            any_transfer_gain_classification_harm=int(any(r["mean_mse_gain"]>TOL and
                r["pair_gain_pp"] < -TOL for r in rr)),
            transfer_optimum_classification_harm=int(t["mean_mse_gain"]>TOL and t["pair_gain_pp"] < -TOL),
            transfer_policy_classification_harm=int(tr["mean_mse_gain"]>TOL and tr["pair_gain_pp"] < -TOL),
            transfer_optimum_pair_gain_pp=t["pair_gain_pp"],
            classification_optimum_pair_gain_pp=copt["pair_gain_pp"],
            risk_vs_transfer_pair_gain_pp=ri["pair_gain_pp"]-tr["pair_gain_pp"]))
    csv_save(out/"e1_classwise_conflict.csv",conflict)
    csv_save(out/"summary_e1_conflict.csv",means_by_seed(conflict,("dataset","shot"),
        ("optimum_disagrees","any_transfer_gain_classification_harm",
         "transfer_optimum_classification_harm","transfer_policy_classification_harm",
         "transfer_optimum_pair_gain_pp","classification_optimum_pair_gain_pp",
         "risk_vs_transfer_pair_gain_pp")))
    return a,b,c,d,p


def plots(out, e1summary, e2summary, selection_summary, strata_summary, expansion_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"cifar100":"CIFAR-100","cub200":"CUB-200","miniimagenet":"miniImageNet","synthetic":"Synthetic"}
    datasets = list(dict.fromkeys(r["dataset"] for r in e1summary))
    shots = sorted(set(r["shot"] for r in e1summary))
    palette = plt.get_cmap("viridis")(np.linspace(.15,.85,len(shots)))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"ps.fonttype":42})
    n = len(datasets)
    fig, ax = plt.subplots(2,n,figsize=(4*n,6.3),squeeze=False)
    for j,ds in enumerate(datasets):
        for shot,col in zip(shots,palette):
            rr=sorted([r for r in e1summary if r["dataset"]==ds and r["shot"]==shot],
                      key=lambda z:z["alpha"])
            if not rr: continue
            x=np.array([r["alpha"] for r in rr])
            for k,key in enumerate(("mean_mse_gain_pct","pair_gain_pp")):
                mean=np.array([r[key+"_mean"] for r in rr]); sd=np.array([r[key+"_seed_sd"] for r in rr])
                ax[k,j].plot(x,mean,"o-",ms=4,color=col,label=f"{shot}-shot")
                ax[k,j].fill_between(x,mean-sd,mean+sd,color=col,alpha=.12)
        for k in range(2):
            ax[k,j].axhline(0,color=".55",lw=.8)
            ax[k,j].axvline(0,color=".7",ls="--",lw=.8)
        ax[0,j].set(title=names.get(ds,ds),ylabel="Mean-estimation error reduction (%)")
        ax[1,j].set(xlabel="Signed prior mixing weight",ylabel="Affected pairwise error reduction (pp)")
        ax[0,j].legend(frameon=False,fontsize=9)
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(out/f"figure_e1_transfer_discrimination.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig)

    # E2: fixed geometry sweep, conditional oracle directions, paired
    # expansion, and independent-fold check of the diagnostic oracle.
    fig, ax = plt.subplots(4,n,figsize=(4.2*n,11.5),squeeze=False)
    focus=5 if 5 in shots else shots[len(shots)//2]
    for j,ds in enumerate(datasets):
        for shot,col in zip(shots,palette):
            rr=sorted([r for r in e2summary if r["dataset"]==ds and r["shot"]==shot and r["stage"]=="arrival"],
                      key=lambda z:z["angle_deg"])
            if rr:
                ax[0,j].plot([r["angle_deg"] for r in rr],[r["pair_gain_pp_mean"] for r in rr],
                             "o-",ms=3,color=col,label=f"{shot}-shot")
        ax[0,j].axhline(0,color=".55",lw=.8)
        ax[0,j].set(title=names.get(ds,ds),xlabel="Signed rotation (degrees)",ylabel="Pair error reduction (pp)")
        ax[0,j].legend(frameon=False,fontsize=8)
        bins=[("low","low"),("low","high"),("high","low"),("high","high")]
        labels=["Low U\nLow C","Low U\nHigh C","High U\nLow C","High U\nHigh C"]
        bottom=np.zeros(4)
        for label,color in [("repel","#537BA4"),("stay","#B9B9B9"),("attract","#D98C55")]:
            vals=[]
            for u,c in bins:
                r=next((r for r in strata_summary if r["dataset"]==ds and r["shot"]==focus and
                        r["stage"]=="arrival" and r["posterior_uncertainty_group"]==u and
                        r["baseline_competition_group"]==c),None)
                vals.append(100*r[label+"_oracle_mean"] if r else 0.)
            ax[1,j].bar(range(4),vals,bottom=bottom,color=color,label=label)
            bottom+=vals
        for idx,(u,c) in enumerate(bins):
            r=next((r for r in strata_summary if r["dataset"]==ds and r["shot"]==focus and
                    r["stage"]=="arrival" and r["posterior_uncertainty_group"]==u and
                    r["baseline_competition_group"]==c),None)
            if r is None: ax[1,j].text(idx,5,"N/A",ha="center",fontsize=8)
            else: labels[idx]+=f"\n(n={r['n_class_seed']})"
        ax[1,j].set(xticks=range(4),xticklabels=labels,ylim=(0,100),
            ylabel=f"Diagnostic optimum (%) | {focus}-shot")
        if j==0: ax[1,j].legend(frameon=False,fontsize=8,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.15))
        rr=[r for r in expansion_summary if r["dataset"]==ds]
        rr.sort(key=lambda r:r["shot"])
        x=np.arange(len(rr))
        for k,(label,key,color) in enumerate([
            ("Fold 0","fold0_direction_changed","#537BA4"),
            ("Fold 1","fold1_direction_changed","#D98C55"),
            ("Risk choice","risk_direction_changed","#888888")]):
            ax[2,j].bar(x+(k-1)*.24,[100*r[key+"_mean"] for r in rr],.24,label=label,color=color)
        ax[2,j].set(xticks=x,xticklabels=[str(r["shot"]) for r in rr],ylim=(0,100),
            xlabel="Support shots",ylabel="Direction changed after expansion (%)")
        if j==0: ax[2,j].legend(frameon=False,fontsize=8)
        rr=[r for r in selection_summary if r["dataset"]==ds and r["stage"]=="arrival"]
        rr.sort(key=lambda r:r["shot"]); x=np.arange(len(rr))
        for k,(label,key,color) in enumerate([
            ("In-sample optimum","oracle_pair_gain_pp","#CCCCCC"),
            ("Cross-fit optimum","crossfit_oracle_gain_pp","#537BA4"),
            ("Risk choice","risk_crossfit_gain_pp","#D98C55")]):
            ax[3,j].bar(x+(k-1)*.24,[r[key+"_mean"] for r in rr],.24,label=label,color=color)
        ax[3,j].axhline(0,color=".55",lw=.8)
        ax[3,j].set(xticks=x,xticklabels=[str(r["shot"]) for r in rr],
                    xlabel="Support shots",ylabel="Pair error reduction (pp)")
        if j==0: ax[3,j].legend(frameon=False,fontsize=8)
    fig.tight_layout(h_pad=2.)
    for ext in ("pdf","png"):
        fig.savefig(out/f"figure_e2_adaptive_geometry.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig)


def load_real(dataset,args):
    from eval_clip_failure import config, features
    from datasets.data_manager import DatasetManager
    cfg=config(dataset,args)
    dm=DatasetManager(cfg)
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):
        raise ValueError("unexpected class ID layout")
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
    return z,ends,cfg.DATASET.NUM_BASE_SHOT


def synthetic(args):
    rng=np.random.default_rng(97)
    c,d=8,24
    centers=unit(rng.normal(size=(c,d)))
    def sample(n):
        y=np.repeat(np.arange(c),n)
        return unit(centers[y]+.3*rng.normal(size=(len(y),d))).astype(np.float32),y
    tr,ty=sample(max(args.shots)+35); te,y=sample(22)
    return dict(train=tr,train_y=ty,test=te,test_y=y,
                text=unit(centers+.2*rng.normal(size=centers.shape))),[4,6,8],-1


def self_test():
    rng=np.random.default_rng(3)
    q=unit(rng.normal(size=(5,8)))
    grid=np.array([-10,-5,0,5,10])
    candidates, actual, deg=rotation_grid(q[2],q[0],grid)
    assert not deg and np.all(np.diff(candidates@q[0])>0)
    np.testing.assert_allclose(candidates@q[2],np.cos(np.deg2rad(actual)),atol=1e-10)
    omega=np.full_like(q,.05)
    def full(p):
        vals=[]
        for i in range(len(p)):
            for j in range(len(p)):
                if i!=j:
                    vals.append(cantelli((p[i]-p[j])[None],q[i],omega[i])[0][0])
        return np.mean(vals)
    qq=q.copy(); qq[2]=candidates[0]
    diff=risk_stats(2,qq[2],q,q,omega,0)["bound"]-risk_stats(2,q[2],q,q,omega,0)["bound"]
    np.testing.assert_allclose(full(qq)-full(q),2*diff/len(q),atol=1e-12)
    # Test tie behavior, including preference for unchanged geometry.
    assert best([1,0,0,0,2],grid)==2
    labels=np.repeat(np.arange(len(q)),8)
    x=unit(q[labels]+.2*rng.normal(size=(len(labels),q.shape[1])))
    folds=split_folds(labels,len(q),123)
    test_args=argparse.Namespace(device="cpu",eval_batch=32)
    ev=Evaluator(x,labels,folds,q,test_args)
    results=ev.evaluate(2,candidates,0,2,baseline_idx=2,split=True)
    for j,pp in enumerate(candidates):
        changed=q.copy(); changed[2]=pp
        s=ev.score(changed)
        for k,mask in enumerate([np.ones(len(labels),dtype=bool),folds==0,folds==1]):
            yy=labels[mask]; ss=s[mask]
            brute=float(np.mean([np.mean(ss[yy==i].argmax(1)==i) for i in range(len(q))]))
            np.testing.assert_allclose(results[j][k]["seen_macro_acc"],brute,atol=1e-12)
            pairs=[]
            for other in range(len(q)):
                if other!=2:
                    pairs.extend([np.mean(ss[yy==2,2]<=ss[yy==2,other]),
                                  np.mean(ss[yy==other,other]<=ss[yy==other,2])])
            np.testing.assert_allclose(results[j][k]["pair_error"],np.mean(pairs),atol=1e-12)
    print("Geometry, conditional-risk, and empirical-evaluation invariants passed.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="auto")
    p.add_argument("--data-root",default=None)
    p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seeds",nargs="+",type=int,default=[1,2,3])
    p.add_argument("--shots",nargs="+",type=int,default=[1,5,10])
    p.add_argument("--alphas",nargs="+",type=float,default=[-.5,-.25,0,.25,.5,.75,1])
    p.add_argument("--angles",nargs="+",type=float,default=[-10,-5,-2.5,0,2.5,5,10])
    p.add_argument("--fold-seed",type=int,default=12345)
    p.add_argument("--tau",type=float,default=.05)
    p.add_argument("--nu",type=float,default=10.)
    p.add_argument("--eps",type=float,default=1e-6)
    p.add_argument("--eval-batch",type=int,default=2048)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--output",default="output/geometry_motivation_v2")
    p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--no-plots",action="store_true")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if (min(args.shots)<1 or min(args.seeds)<0 or args.fold_seed<0 or
        min(args.tau,args.nu,args.eps,args.batch,args.eval_batch)<=0 or
        len(set(args.shots))!=len(args.shots) or len(set(args.seeds))!=len(args.seeds)):
        p.error("invalid shots, seeds or numeric arguments")
    for name,grid in [("alphas",args.alphas),("angles",args.angles)]:
        if not (np.isfinite(grid).all() and len(set(grid))==len(grid) and
                min(grid)<0<max(grid) and 0 in grid):
            p.error(f"{name}: use distinct finite values, negative/zero/positive")
    if max(map(abs,args.angles))>=90:
        p.error("rotation angles must be smaller than 90 degrees")
    if args.dataset=="all" and args.data_root:
        p.error("--data-root requires a single dataset")
    args.alphas.sort(); args.angles.sort()
    args.seed=args.seeds[0]  # compatibility with cache configuration
    if args.self_test:
        args.device="cpu"; self_test()
    elif args.device=="auto":
        import torch
        args.device="cuda:0" if torch.cuda.is_available() else "cpu"
    out=Path(args.output)/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    datasets=("synthetic",) if args.self_test else (DATASETS if args.dataset=="all" else (args.dataset,))
    allrows=[[],[],[],[]]
    for ds in datasets:
        z,ends,base_shot=synthetic(args) if args.self_test else load_real(ds,args)
        rr=experiment(ds,z,ends,base_shot,args,out/ds)
        for a,b in zip(allrows,rr): a.extend(b)
    summaries=summarize(out,*allrows)
    if not args.no_plots:
        try:
            plots(out,*summaries)
        except ImportError:
            print("matplotlib unavailable; all CSV results were saved.",flush=True)
    print("Results directory:",out,flush=True)
    if args.self_test:
        print("Synthetic smoke test only; NOT benchmark evidence.",flush=True)


if __name__=="__main__":
    main()
