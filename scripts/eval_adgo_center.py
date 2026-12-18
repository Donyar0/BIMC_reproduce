"""One change to ADGO E0: choose the visual share at class arrival.
Unnormalized final weights match E0. Beta(1,1) smoothing is a heuristic:
LOO folds overlap. Never use query labels or future classes for fitting.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_adgo_m1 import (DATASETS, class_orders, csv_save, load_real,
                          synthetic, unit, validate_cache)
from eval_adgo_pair import diagnose


def centered(sv, st, alpha):
    # Remove the common visual-text score gap for each query across seen classes.
    # Exact E0 scores for alpha=.5. No test-batch statistics or test-time fitting.
    gap = sv - st
    return .5*(sv+st) + (alpha-.5)*(gap-gap.mean(axis=1, keepdims=True))


def share(x, own, rival_v, rival_t):
    """Count only discordant correct predictions. Ties go to the rival."""
    full = unit(x.mean(0))
    loo = unit(x.sum(0) - x)
    threshold = (x @ rival_v.T).max(1)
    text_ok = (x @ own) > (x @ rival_t.T).max(1)
    result = {}
    for key, visual_ok in [('reuse', (x @ full) > threshold),
                           ('loo', (x * loo).sum(1) > threshold)]:
        v = int((visual_ok & ~text_ok).sum())
        t = int((text_ok & ~visual_ok).sum())
        result[key] = (v + 1.) / (v + t + 2.)
        result[key + '_v'] = v
        result[key + '_t'] = t
    return result


def run(cache, ends, bs, seed, ds):
    tr, ty, te, y, text = validate_cache(cache, ends)
    order = class_orders(ty, ends[-1], seed)
    base = ends[0]
    methods = ('fixed', 'reuse', 'loo_mean', 'loo', 'center_mean', 'center_reuse', 'center_loo', 'center_shuffle')
    weights = {key: np.full(ends[-1], .5) for key in methods}
    prototypes, rows, detail = [], [], []
    old = 0
    for s, count in enumerate(ends):
        batch = []
        for c in range(old, count):
            n = 5 if s else bs
            ix = order[c] if n == -1 else order[c][:n]
            if not len(ix) or (n != -1 and len(ix) != n):
                raise ValueError(f'Insufficient samples for {c}')
            x = tr[ix].astype(float)
            prototypes.append(unit(x.mean(0)))
            if s:
                batch.append(x)
        V, T = np.stack(prototypes), text[:count]
        for c, x in enumerate(batch, old):
            rivals = np.arange(count) != c
            a = share(x, T[c], V[rivals], T[rivals])
            for key in ('reuse', 'loo'):
                weights[key][c] = a[key]
            detail.append(dict(dataset=ds, seed=seed, session=s, label=c, **a))
        if s:
            weights['loo_mean'][old:count] = weights['loo'][old:count].mean()
            # Matched permutation within this arrival cohort, labels never used.
            rng = np.random.default_rng(np.random.SeedSequence([seed, s, 924]))
            weights['center_shuffle'][old:count] = rng.permutation(weights['loo'][old:count])
        mask = y < count
        labels = y[mask]
        z = te[mask]
        sv, st = z @ V.T, z @ T.T
        ref = .5 * (sv + st)
        for key in methods:
            source = {'center_mean': 'loo_mean', 'center_reuse': 'reuse',
                      'center_loo': 'loo'}.get(key, key)
            alpha = weights[source][:count]
            if key.startswith('center_'):
                scores = centered(sv, st, alpha)
            else:
                scores = alpha * sv + (1-alpha) * st
            pred = scores.argmax(1)
            hit = pred == labels
            b = labels < base
            row = dict(dataset=ds, seed=seed, session=s, method=key,
                       acc=100*hit.mean(), base=100*hit[b].mean(),
                       novel=None, novel_only=None, base_to_novel=None,
                       novel_to_base=None, group_delta=None, rank_delta=None)
            if s:
                d = diagnose([ref, scores], labels, base)
                row.update(novel=d['novel_E4'], novel_only=d['novel_only_E4'],
                           group_delta=d['group_component'], rank_delta=d['rank_component'],
                           base_to_novel=100*(pred[b] >= base).mean(),
                           novel_to_base=100*(pred[~b] < base).mean())
            rows.append(row)
        old = count
    return rows, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=(*DATASETS,'all'), default='all')
    p.add_argument('--seeds', type=int, nargs='+', default=[1,2,3])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--data-root')
    p.add_argument('--cache-dir', default='output/clip_failure_cache')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--self-test', action='store_true')
    p.set_defaults(shots=[5], backbone='ViT-B/16', rebuild_cache=False)
    args = p.parse_args()
    args.seed = args.seeds[0]
    if len(set(args.seeds)) != len(args.seeds):
        p.error('duplicate seed')
    out = Path('output/adgo_center') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out, flush=True)
    (out/'config.json').write_text(json.dumps(vars(args), indent=2))
    datasets = DATASETS if args.dataset == 'all' else [args.dataset]
    rows, detail, summary, paired = [], [], [], []
    for ds in (['synthetic'] if args.self_test else datasets):
        data = synthetic(args) if args.self_test else load_real(ds,args)
        for seed in args.seeds:
            rr, dd = run(*data, seed, ds)
            rows.extend(rr)
            detail.extend(dd)
            by_method = {}
            for key in ('fixed', 'reuse', 'loo_mean', 'loo', 'center_mean', 'center_reuse', 'center_loo', 'center_shuffle'):
                seq = [r for r in rr if r['method']==key]
                last = seq[-1]
                metrics = dict(final=last['acc'], avg=np.mean([r['acc'] for r in seq]),
                               **{k:last[k] for k in ('base','novel','novel_only')})
                summary.append(dict(dataset=ds,seed=seed,method=key,**metrics))
                by_method[key] = metrics
            for key in ('fixed','loo','center_mean','center_reuse','center_shuffle'):
                delta = {k: v-by_method[key][k] for k,v in by_method['center_loo'].items()}
                paired.append(dict(dataset=ds,seed=seed,reference=key,**delta))
        for key in ('fixed','loo','center_mean','center_reuse','center_shuffle'):
            sub = [r for r in paired if r['dataset']==ds and r['reference']==key]
            avg = {k:round(float(np.mean([r[k] for r in sub])),4) for k in delta}
            print(ds,'center_loo minus',key,avg,flush=True)
        for name, table in [('sessions',rows),('weights',detail),('summary',summary),('paired',paired)]:
            csv_save(out/(name+'.csv'),table)


if __name__ == '__main__':
    main()

