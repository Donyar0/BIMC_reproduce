"""ADGO M1 selection ablation. Frozen CLIP, no M2-M4 optimization.
Run from repository root: python scripts/eval_adgo_m1.py --dataset all
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_geometry_motivation_v2 import (DATASETS, unit, csv_save, class_orders,
                                        validate_cache, load_real, synthetic)

ARMS = ("none", "vv_fixed", "tt_fixed", "within_fixed", "dual_fixed", "dual_variance", "dual_loo")


def prior(p, t, history, texts, mode, tau):
    v, h = unit(p), unit(history)
    pairs = {"vv": (v, h), "tt": (t, texts), "vt": (v, texts), "tv": (t, h)}
    weights = []
    keys = {"dual": list(pairs), "within": ["vv", "tt"]}.get(mode, [mode])
    for key in keys:
        a, b = pairs[key]
        score = (a @ b.T) / tau
        w = np.exp(score - score.max(axis=1, keepdims=True))
        weights.append(w / w.sum(axis=1, keepdims=True))
    return np.mean(weights, axis=0) @ history


def fit(x, t, history, texts, arm, args):
    p = x.mean(axis=0)
    if arm == "none":
        return unit(p), 0.
    mode, policy = arm.split("_")
    def predict(m):
        return prior(m, np.broadcast_to(t, m.shape), history, texts, mode, args.tau)
    r = predict(p[None])[0]
    delta = r - p
    if policy == "fixed":
        a = args.strength
    elif policy == "variance":
        # Plug-in shrinkage heuristic. Prior depends on support, so not unbiased.
        noise = x.var(axis=0, ddof=1).sum() / len(x)
        a = noise / max(delta @ delta, 1e-12)
    else:
        # Refit both the query direction and all relation weights without x[k].
        folds = (x.sum(axis=0) - x) / (len(x) - 1)
        d = predict(folds) - folds
        # Minimize sum of squared held-out errors over one class-specific scalar.
        a = ((x - folds) * d).sum() / max((d*d).sum(), 1e-12)
    a = float(np.clip(a, 0., args.strength))
    return unit(p + a * delta), a


def run(ds, data, ends, bs, args, out):
    tr, ty, te, y, text = validate_cache(data, ends)
    rows, detail, summary, indices = [], [], [], {}
    base = ends[0]
    for seed in args.seeds:
        order = class_orders(ty, ends[-1], seed)
        history = []
        banks = {k: [] for k in ARMS}
        old = 0
        for session, count in enumerate(ends):
            arrivals = []
            for i in range(old, count):
                n = bs if i < base else args.shot
                ix = order[i] if n == -1 else order[i][:n]
                if not len(ix) or (n != -1 and len(ix) != n):
                    raise ValueError(f"Insufficient support for class {i}")
                indices[f"s{seed}_c{i}"] = ix
                x = tr[ix].astype(float)
                p = x.mean(0)
                arrivals.append(p)
                for arm in ARMS:
                    q, a = (fit(x, text[i], np.asarray(history), text[:old], arm, args)
                            if old else (unit(p), 0.))
                    banks[arm].append(q)
                    if old:
                        detail.append(dict(dataset=ds, seed=seed, session=session,
                                           label=i, method=arm, strength=a))
            # Freeze each calibrated direction at arrival for all future evaluations.
            history.extend(arrivals)
            mask = y < count
            labels = y[mask]
            z = te[mask]
            for arm in ARMS:
                w = .5 * (np.stack(banks[arm]) + text[:count])
                pred = (z @ w.T).argmax(1)
                ok = pred == labels
                def pct(values):
                    return float(100 * values.mean()) if values.size else None
                rows.append(dict(dataset=ds, seed=seed, session=session, method=arm,
                    acc=pct(ok), base=pct(ok[labels < base]), novel=pct(ok[labels >= base]),
                    current=pct(ok[labels >= old]) if old else None,
                    novel_to_base=pct(pred[labels >= base] < base),
                    base_to_novel=pct(pred[labels < base] >= base)))
            old = count
        for arm in ARMS:
            rr = [r for r in rows if r["seed"] == seed and r["method"] == arm]
            aa = [r["strength"] for r in detail if r["seed"] == seed and r["method"] == arm]
            last = rr[-1]
            summary.append(dict(dataset=ds, seed=seed, method=arm, final=last["acc"],
                avg=float(np.mean([r["acc"] for r in rr])), base=last["base"],
                novel=last["novel"], mean_strength=float(np.mean(aa)),
                zero_fraction=float(np.mean(np.asarray(aa) == 0))))
            print(ds, seed, arm, "Final/Avg %.3f %.3f" % (last["acc"], summary[-1]["avg"]), flush=True)
    csv_save(out / f"{ds}_sessions.csv", rows)
    csv_save(out / f"{ds}_weights.csv", detail)
    np.savez_compressed(out / f"{ds}_supports.npz", **indices)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--shot", type=int, default=5)
    p.add_argument("--strength", type=float, default=.2)
    p.add_argument("--tau", type=float, default=.1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root")
    p.add_argument("--backbone", default="ViT-B/16")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--cache-dir", default="output/clip_failure_cache")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--output", default="output/adgo_m1")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.shot < 2 or not 0 <= args.strength < .5 or args.tau <= 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Need >=2 shots, strength in [0,.5), positive tau and distinct seeds")
    args.seed, args.shots = args.seeds[0], [args.shot]
    out = Path(args.output) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print("Output:", out, flush=True)
    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    results = []
    for ds in (["synthetic"] if args.self_test else datasets):
        data, ends, bs = synthetic(args) if args.self_test else load_real(ds, args)
        results.extend(run(ds, data, ends, bs, args, out))
        csv_save(out / "summary.csv", results)


if __name__ == "__main__":
    main()
