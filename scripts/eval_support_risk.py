"""Paired single-class support interventions, no training or test-label selection.
For each historical incremental class, use a disjoint training reference
ONLY to rank 30 five-shot draws by angular prototype error. This is a
diagnostic oracle, not information available to an FSCIL classifier.
All competitors are identical within a comparison. Scores are classwise;
no joint calibration. The base and last tasks are not intervention targets.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from eval_subspace_e8 import span, unit, save


def prepare(x, labels, ends, seed, repeats, ref_size, base_shot):
    rng = np.random.default_rng(seed)
    anchors, trials, record = [], {}, {}
    for c in range(ends[-1]):
        pool = np.flatnonzero(labels == c)
        if not len(pool):
            raise ValueError('Empty class')
        if c < ends[0]:
            if 0 < base_shot < len(pool):
                pool = rng.choice(pool,base_shot,replace=False)
            anchors.append(x[pool].mean(0))
            continue
        if len(pool) < 5:
            raise ValueError('Need five supports')
        anchor = rng.choice(pool,5,replace=False)
        anchors.append(x[anchor].mean(0))
        record[int(c)] = dict(anchor=anchor.tolist())
        if c >= ends[-2]:
            continue
        if len(pool) < ref_size+6:
            raise ValueError('Insufficient disjoint reference and support pool')
        perm = rng.permutation(pool)
        ref, eligible = perm[:ref_size], perm[ref_size:]
        ids = np.stack([rng.choice(eligible,5,replace=False) for _ in range(repeats)])
        mu = x[ids].mean(1)
        error = 1-unit(mu)@unit(x[ref].mean(0))
        trials[c] = (mu,error)
        record[int(c)].update(reference=ref.tolist(),draws=ids.tolist())
    return np.stack(anchors), trials, record


def intervention(scores, c, alternatives):
    # Remove c to get the best fixed competitor; resolve ties like argmax.
    masked = scores.copy()
    masked[:,c] = -np.inf
    rival = masked.argmax(1)
    limit = masked[np.arange(len(scores)),rival,None]
    wins = (alternatives>limit) | ((alternatives==limit)&(c<rival[:,None]))
    return np.where(wins,c,rival[:,None])


def evaluate(z, tasks, seed, repeats, ref_size, out, base_shot=-1):
    x, ty, q, y, t = [z[k] for k in ('train','train_y','test','test_y','text')]
    ends = np.cumsum(list(map(len,tasks)))
    if not np.array_equal(np.concatenate([np.asarray(a) for a in tasks]),np.arange(len(t))) or len(ends)<3:
        raise ValueError('Expected contiguous class order, base + at least two increments')
    if not np.array_equal(np.unique(y),np.arange(len(t))):
        raise ValueError('Test coverage')
    anchors, trials, record = prepare(x,ty,ends,seed,repeats,ref_size,base_shot)
    out.mkdir(parents=True,exist_ok=True)
    (out/'draws.json').write_text(json.dumps(record))
    rows, raw = [], []
    tail = repeats//5
    for s,n in enumerate(ends):
        if not s:
            continue
        v,_ = span(t[:n])
        # Score incremental queries only, always against ALL seen classes.
        idx = np.flatnonzero((y>=ends[0]) & (y<n))
        truth = y[idx]
        txt = q[idx]@t[:n].T
        for method in ('visual','equal','span'):
            def transform(a):
                return unit(a@v) if method=='span' else unit(a)
            query = transform(q[idx])
            scores = query@transform(anchors[:n]).T
            if method=='equal':
                scores += txt
            for c,(mu,error) in trials.items():
                if c>=n:
                    continue
                start = int(np.searchsorted(ends,c,side='right'))
                alt = query@transform(mu).T
                if method=='equal':
                    alt += txt[:,c,None]
                order = error.argsort()
                good, bad = order[:tail],order[-tail:]
                groups = [('self',truth==c)]
                if s>start:
                    groups.append(('future_at_arrival',truth>=ends[s-1]))
                    if s==len(ends)-1:
                        groups.append(('future_final',truth>=ends[start]))
                for group,mask in groups:
                    pred = intervention(scores[mask],c,alt[mask])
                    hits = pred==truth[mask,None]
                    acc = 100*hits.mean(0)
                    fp = ((pred==c)&~hits).sum(0)
                    # All cross-tail pairs, averaged within each query.
                    g,h = hits[:,good].mean(1),hits[:,bad].mean(1)
                    meta = dict(seed=seed,method=method,source=c,birth=start,
                                session=s,lag=s-start,group=group,n=int(mask.sum()))
                    rows.append(dict(**meta,good_acc=acc[good].mean(),bad_acc=acc[bad].mean(),
                                     loss_pp=acc[good].mean()-acc[bad].mean(),
                                     harmed=(g*(1-h)).sum(),rescued=((1-g)*h).sum(),
                                     extra_fp=fp[bad].mean()-fp[good].mean(),
                                     mean_acc=acc.mean(),worst20_acc=np.sort(acc)[:tail].mean(),
                                     good_error=error[good].mean(),bad_error=error[bad].mean()))
                    for j in range(repeats):
                        raw.append(dict(**meta,draw=j,error=error[j],acc=acc[j],false_positive=fp[j]))
        print(out,s,flush=True)
    save(out,'effects',rows)
    save(out,'per_draw',raw)
    summary=[]
    for method in ('visual','equal','span'):
        for name in ('self_birth','self_final','future_at_arrival','future_final'):
            part=[r for r in rows if r['method']==method and
                  (r['group']==name or (r['group']=='self' and
                  ((name=='self_birth' and r['lag']==0) or
                   (name=='self_final' and r['session']==len(ends)-1))))]
            # Equal weight per source, including for different exposure lengths.
            stats=[]
            for c in trials:
                block=[r for r in part if r['source']==c]
                stats.append([np.mean([r[k] for r in block]) for k in
                              ('loss_pp','harmed','rescued','extra_fp','mean_acc','worst20_acc')])
            a=np.array(stats)
            summary.append(dict(method=method,group=name,sources=len(a),
                                loss_pp=a[:,0].mean(),sources_hurt=int((a[:,0]>1e-8).sum()),
                                sources_helped=int((a[:,0]<-1e-8).sum()),
                                harmed=a[:,1].mean(),rescued=a[:,2].mean(),extra_fp=a[:,3].mean(),
                                mean_acc=a[:,4].mean(),worst20_acc=a[:,5].mean()))
    save(out,'summary',summary)
    return rows


def self_test():
    import tempfile
    rng=np.random.default_rng(9)
    scores=rng.integers(0,5,(20,8))
    alt=rng.integers(0,5,(20,10))
    for c in range(8):
        got=intervention(scores.astype(float),c,alt)
        for j in range(10):
            a=scores.copy()
            a[:,c]=alt[:,j]
            assert np.array_equal(got[:,j],a.argmax(1))
    z=dict(train=unit(rng.normal(size=(200,32))),train_y=np.repeat(np.arange(10),20),
           test=unit(rng.normal(size=(100,32))),test_y=np.repeat(np.arange(10),10),
           text=unit(rng.normal(size=(10,32))))
    with tempfile.TemporaryDirectory() as path:
        out=Path(path)
        rows=evaluate(z,[range(4),range(4,6),range(6,8),range(8,10)],1,10,8,out)
        for r in rows:
            assert np.isclose(r['loss_pp']*r['n']/100,r['harmed']-r['rescued'])
        for a in json.loads((out/'draws.json').read_text()).values():
            if 'draws' in a:
                assert not np.intersect1d(a['draws'],a['reference']).size
    print('Self-test passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--dataset',default='all',choices=['all','cifar100','cub200','miniimagenet'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    parser.add_argument('--repeats',type=int,default=30)
    parser.add_argument('--ref-size',type=int,default=10)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data-root')
    parser.add_argument('--output',default='output/support_risk')
    parser.set_defaults(seed=1,backbone='ViT-B/16',batch=32,workers=4,
                        cache_dir='output/representation_cache',rebuild_cache=False)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        raise SystemExit
    if args.repeats<5 or args.repeats%5 or args.ref_size<1:
        parser.error('Use positive reference size and repeats divisible by five')
    from eval_clip_failure import config,features,DatasetManager
    for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
        cfg=config(ds,args)
        dm=DatasetManager(cfg)
        z=features(dm,cfg,args)
        if dm.num_inc_shot!=5 or not all(
                np.array_equal(z[k+'_y'],getattr(dm,k+'_targets')) for k in ('train','test')):
            raise ValueError('Check split and feature order')
        for seed in args.seeds:
            folder=Path(args.output)/ds/f'seed_{seed}_r{args.repeats}_ref{args.ref_size}'
            evaluate(z,dm.class_index_in_task,seed,args.repeats,args.ref_size,folder,dm.num_base_shot)
