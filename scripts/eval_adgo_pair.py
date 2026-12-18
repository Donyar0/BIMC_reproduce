"""Paired diagnosis of E4 vs E0. Test labels used only for reporting.
Novel means all classes added after session zero. No hyperparameter selection.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from eval_adgo_m1 import (DATASETS, unit, fit, csv_save, class_orders,
                          validate_cache, load_real, synthetic)


def diagnose(scores, labels, base):
    # A new-class hit requires both a correct group and a correct within-group rank.
    novel = labels >= base
    gate, rank = [], []
    for s in scores:
        gate.append(s[:, base:].max(1) > s[:, :base].max(1))
        rank.append(s[:, base:].argmax(1) + base == labels)
    g, r = np.array(gate, float), np.array(rank, float)
    group = (g[1] - g[0]) * r.mean(0)
    order = (r[1] - r[0]) * g.mean(0)
    hit = np.array([s.argmax(1) == labels for s in scores], float)
    diff = hit[1] - hit[0]
    np.testing.assert_array_equal(diff[novel], (group + order)[novel])
    def pct(x):
        return float(100 * x[novel].mean())
    return dict(novel_E0=pct(hit[0]), novel_E4=pct(hit[1]),
                novel_delta=pct(diff), base_delta=float(100*diff[~novel].mean()),
                novel_only_E0=pct(r[0]), novel_only_E4=pct(r[1]),
                novel_only_delta=pct(r[1]-r[0]), group_component=pct(group),
                rank_component=pct(order), rank_repairs=int(sum((r[1]-r[0])[novel]>0)),
                rank_damage=int(sum((r[1]-r[0])[novel]<0)))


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
    p.set_defaults(shots=[5], strength=.2, tau=.1, backbone='ViT-B/16',
                   rebuild_cache=False)
    args = p.parse_args()
    args.seed = args.seeds[0]
    out = Path('output/adgo_pair') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out, flush=True)
    (out/'config.json').write_text(json.dumps(vars(args), indent=2))
    rows, finals = [], []
    datasets = DATASETS if args.dataset == 'all' else [args.dataset]
    for ds in (['synthetic'] if args.self_test else datasets):
        cache, ends, bs = synthetic(args) if args.self_test else load_real(ds,args)
        tr, ty, te, y, text = validate_cache(cache, ends)
        base = ends[0]
        for seed in args.seeds:
            order = class_orders(ty, ends[-1], seed)
            hist, raw, dual = [], [], []
            old = 0
            for session, count in enumerate(ends):
                before = np.asarray(hist)
                for i in range(old, count):
                    n = bs if i < base else 5
                    ix = order[i] if n == -1 else order[i][:n]
                    if n != -1 and len(ix) != n:
                        raise ValueError('insufficient support')
                    x = tr[ix].astype(float)
                    hist.append(x.mean(0))
                    raw.append(unit(hist[-1]))
                    dual.append(fit(x, text[i], before, text[:old], 'dual_fixed', args)[0]
                                if old else raw[-1])
                old = count
                if not session:
                    continue
                mask = y < count
                z = te[mask]
                scores = [z @ (.5*(np.stack(bank)+text[:count])).T for bank in (raw,dual)]
                rows.append(dict(dataset=ds, seed=seed, session=session,
                                 **diagnose(scores,y[mask],base)))
            finals.append(rows[-1])
            print(ds,seed,'Final novel delta / novel-only delta / group / rank',
                  *(round(rows[-1][k],4) for k in ('novel_delta','novel_only_delta',
                                                   'group_component','rank_component')),flush=True)
            csv_save(out/'sessions.csv', rows)
            csv_save(out/'final.csv', finals)


if __name__ == '__main__':
    main()
