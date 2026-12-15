"""Frozen sequential diagnostics. Only support statistics fit the axes.
Raw projections (no translation) match E8. Query labels are used only
for scoring and descriptive geometry, never to choose a projection.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from eval_subspace_e8 import unit, span, save


def pca(moment, mean, rank):
    cov = moment - np.outer(mean, mean)
    _, v = np.linalg.eigh(cov)
    return v[:, -rank:].astype('f')


def run(z, tasks, base_shot, seed, controls, out):
    x, ty, q, y, t = [z[k] for k in ('train','train_y','test','test_y','text')]
    b = len(tasks[0])
    rng = np.random.RandomState(seed)
    rand = np.random.default_rng(seed)
    d = x.shape[1]
    moment = np.zeros((d,d))
    means, ids, rows = [], [], []
    for session, task in enumerate(tasks):
        old = len(means)
        for c in task:
            pool = np.flatnonzero(ty == c)
            k = 5 if session else base_shot
            if c != len(means) or len(pool) < (5 if session else 1):
                raise ValueError('Check class order and counts')
            take = pool if k == -1 or k >= len(pool) else rng.choice(pool,k,replace=False)
            ids.append(take.tolist())
            a = x[take].astype(float)
            means.append(a.mean(0))
            moment += a.T @ a / len(a)
        n = len(means)
        p = np.stack(means)
        v, _ = span(t[:n])
        rank = v.shape[1]
        if rank != n-1 or rank >= d:
            raise ValueError('Expected independent centered class contrasts')
        if not session:
            base_axes = np.linalg.eigh(moment/n-np.outer(p.mean(0),p.mean(0)))[1][:,::-1].astype('f')
            base_text = v
        use = y < n
        query, truth = q[use], y[use]
        # Test means provide an independent diagnostic reference only.
        counts = np.bincount(truth,minlength=n)
        if min(counts)<2:
            raise ValueError('Insufficient test data for variance estimates')
        ref = np.stack([query[truth==i].mean(0) for i in range(n)])
        p = p.astype('f')
        spaces = dict(full=None,text=v,base_text=base_text,
                      base_pca=base_axes[:,:rank],
                      support_pca=pca(moment/n,p.astype(float).mean(0),rank))
        if session:
            spaces['previous_text'] = previous
        for j in range(controls):
            w = np.linalg.qr(rand.normal(size=v.shape))[0].astype('f')
            spaces['random_%02d'%j] = w
            if session:
                r = w[:,:rank-previous.shape[1]]
                extra = np.linalg.qr(r-previous@(previous.T@r))[0]
                spaces['expanded_%02d'%j] = np.column_stack([previous,extra])
        previous = v
        spaces['outside'] = None
        for name, axes in spaces.items():
            def project(a):
                if name == 'outside':
                    return a-(a@v)@v.T
                return a if axes is None else a@axes
            u, h, r = map(project,(query,p,ref))
            pred = (unit(u) @ unit(h).T).argmax(1)
            sq = lambda a: np.sum(a*a,axis=1)
            within = np.bincount(truth,weights=sq(u-r[truth]),minlength=n)/(counts-1)
            err = sq(h-r)
            for group, lo, hi in [('all',0,n),('base',0,b),('incremental',b,n),('current',old,n)]:
                if hi<=lo or (not session and group=='current'):
                    continue
                sl = slice(lo,hi)
                mask = (truth>=lo)&(truth<hi)
                test_noise = (within[sl]/counts[sl]).mean()
                between = sq(r[sl]-r[sl].mean(0)).mean()
                rows.append(dict(session=session,group=group,space=name,
                    dim=d-rank if name=='outside' else u.shape[1],
                    acc=100*(pred[mask]==truth[mask]).mean(),
                    wrong_to_base=100*((pred[mask]<b)&(pred[mask]!=truth[mask])).mean(),
                    within=within[sl].mean(),between=between,
                    between_corrected=between-(1-1/(hi-lo))*test_noise,
                    mse=err[sl].mean(),mse_corrected=err[sl].mean()-test_noise))
    out.mkdir(parents=True,exist_ok=True)
    save(out,'sessions',rows)
    summary = []
    for group in ('all','base','incremental','current'):
        bins = {}
        for row in rows:
            if row['group'] != group or not row['session']:
                continue
            key = row['space'].split('_')[0] if row['space'].startswith(('random_','expanded_')) else row['space']
            bins.setdefault(key,[]).append(row)
        for key, parts in bins.items():
            summary.append(dict(group=group,space=key,**{
                k:np.mean([part[k] for part in parts]) for k in list(parts[0])[3:]}))
    if summary:
        save(out,'mean_incremental_sessions',summary)
    (out/'supports.json').write_text(json.dumps(ids))
    return rows


if __name__ == '__main__':
    from eval_clip_failure import config, features, DatasetManager
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='all')
    parser.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    parser.add_argument('--controls',type=int,default=5)
    parser.add_argument('--output',default='output/span_controls')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data-root')
    parser.set_defaults(seed=1,backbone='ViT-B/16',batch=32,workers=4,
                        cache_dir='output/representation_cache',rebuild_cache=False)
    args = parser.parse_args()
    if args.controls<1:
        parser.error('Positive control count required')
    for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
        cfg = config(ds,args)
        dm = DatasetManager(cfg)
        z = features(dm,cfg,args)
        if dm.num_inc_shot != 5 or not all(np.array_equal(z[k+'_y'],getattr(dm,k+'_targets'))
                                          for k in ('train','test')):
            raise ValueError('Protocol/cache mismatch')
        for seed in args.seeds:
            folder = Path(args.output)/ds/f'seed_{seed}_r{args.controls}'
            run(z,dm.class_index_in_task,dm.num_base_shot,seed,args.controls,folder)
            print('Completed',folder,flush=True)
