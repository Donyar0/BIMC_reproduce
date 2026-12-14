"""E4-E7 paired diagnostics. Default: replay E1 base supports and held-out tests.
--archive representation_e1.zip: exploratory resampling WITHIN saved test logits.
Never pool the two protocols. E7 simulates expansion only within base classes.
Run from repo root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
"""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import zipfile
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def center(x):
    return unit(x-x.mean(-1, keepdims=True))


def cosine(s, q):
    return unit(q) @ unit(unit(s).mean(1)).T


def relation(s, q):
    return cosine(center(s), center(q))


def exclude(s, q, remove):
    """Each candidate j loses its own specified axis in support AND all queries.
    No query labels; exact removal plus re-centering using rank-one updates.
    """
    c, k, d = s.shape
    mask = np.ones((c,d), dtype=s.dtype)
    mask[np.arange(c),remove] = 0
    mean = (s*mask[:,None]).sum(-1,keepdims=True)/(d-1)
    proto = unit(unit((s-mean)*mask[:,None]).mean(1))
    u = q-q.mean(1,keepdims=True)
    norm2 = (u*u).sum(1,keepdims=True)-d/(d-1)*u[:,remove]**2
    dot = u @ proto.T + u[:,remove]*proto.sum(1)/(d-1)
    return dot/np.sqrt(np.maximum(norm2,1e-16))


def axes(text, seed):
    rng = np.random.default_rng(seed)
    c,d = text.shape
    # Same Gram matrix, random orientation in CLIP image space.
    basis = np.linalg.qr(rng.standard_normal((d,c)))[0]
    _, r = np.linalg.qr(text.T)
    rotated = (basis @ r).T
    assert np.allclose(rotated@rotated.T,text@text.T,atol=1e-5)
    return basis.T.astype('f'), rotated.astype('f')


def summarize(rows, folder):
    folder.mkdir(parents=True,exist_ok=True)
    def write(name, data):
        with (folder/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write('repeats.csv',rows)
    group={}
    for r in rows:
        group.setdefault((r['shot'],r['scope'],r['method']),[]).append(r)
    result=[]
    for (k,scope,method),block in group.items():
        row=dict(shot=k,scope=scope,method=method)
        for field in ('acc','margin','delta_vs_relation','fixed_pct','broken_pct'):
            a=np.array([r[field] for r in block])
            row[field]=a.mean()
            row[field+'_sd']=a.std(ddof=1)
        row['wins_vs_relation']=sum(r['delta_vs_relation']>0 for r in block)
        result.append(row)
    write('summary.csv',result)


def experiment(train, query, labels, text, schedule, visual, extra, folder, seed):
    c=len(text)
    ids=np.arange(c)
    # Recover the orthogonal projection onto the centered text span from
    # saved logits alone. Remove unequal singular-value weighting.
    centered=text.astype(float)-text.mean(0,dtype=float)
    u,sigma,_=np.linalg.svd(centered,full_matrices=False)
    valid=sigma>sigma.max()*1e-6
    white=(u[:,valid]/sigma[valid]).astype('f')
    white_train=(train-train.mean(1,keepdims=True))@white
    white_query=(query-query.mean(1,keepdims=True))@white
    rows=[]
    for rep,(idx,keep) in enumerate(schedule):
        rng=np.random.default_rng(seed+rep)
        perm=rng.permutation(c)
        other=np.empty(c,int)
        other[perm]=np.roll(perm,1)
        y=labels[keep]
        q=query[keep]
        if visual is not None:
            vx,vq=visual
            ortho,rotated=axes(text,seed+rep)
        for k in (1,2,5,10,20):
            if k>idx.shape[1]:
                continue
            take=idx[:,:k]
            s=train[take]
            ref=relation(s,q)

            def record(scope,name,score,truth,reference):
                ok=score.argmax(1)==truth
                was=reference.argmax(1)==truth
                gap=score.copy()
                right=gap[np.arange(len(truth)),truth].copy()
                gap[np.arange(len(truth)),truth]=-np.inf
                rows.append(dict(repeat=rep,shot=k,scope=scope,method=name,n=len(truth),
                    acc=100*ok.mean(),margin=(right-gap.max(1)).mean(),
                    delta_vs_relation=100*(ok.mean()-was.mean()),
                    fixed_pct=100*(ok&~was).mean(),broken_pct=100*(~ok&was).mean()))

            def full(name,scores):
                record('all',name,scores,y,ref)
            full('relation',ref)
            full('zero_shot',q)
            full('orthogonal_text_span',cosine(white_train[take],white_query[keep]))
            full('uncentered',cosine(s,q))
            full('remove_self',exclude(s,q,ids))
            full('remove_random',exclude(s,q,other))
            # Axis permutation has no effect on cosine if applied consistently.
            if rep==0:
                assert np.allclose(ref,relation(s[:,:,perm],q[:,perm]),atol=2e-5)
            if visual is not None:
                vs,vtest=vx[take],vq[keep]
                full('visual',cosine(vs,vtest))
                for name,t in [('random_orthogonal',ortho),('random_same_gram',rotated)]:
                    full(name,relation(vs@t.T,vtest@t.T))
                if extra is not None:
                    t=extra[rng.choice(len(extra),c,replace=False)]
                    full('external_class_names',relation(vs@t.T,vtest@t.T))
            if k != 5:
                continue
            # Two complementary class folds: all candidates share the SAME axes.
            # All classes serve as queries once. No candidate names in heldout.
            for fold,(a,b) in enumerate([(perm[:c//2],perm[c//2:]),(perm[c//2:],perm[:c//2])]):
                ix=np.isin(y,a)
                truth=np.argsort(a)[np.searchsorted(np.sort(a),y[ix])]
                ss,qq=s[a],q[ix]
                base=relation(ss[:,:,a],qq[:,a])
                def half(name,score):
                    record('half'+str(fold),name,score,truth,base)
                half('own_names',base)
                half('other_names',relation(ss[:,:,b],qq[:,b]))
                half('zero_shot',qq[:,a])
                half('all_names',relation(ss,qq))
                if visual is not None:
                    half('visual',cosine(vs[a],vtest[ix]))
                    half('random',relation(vs[a]@ortho[b].T,vtest[ix]@ortho[b].T))
                # Fixed old queries. Vary candidates and anchor vocabulary separately.
                order=np.r_[a,b]
                for size in (3*c//4,c):
                    cand=order[:size]
                    for mode,anchor in [('fixed',a),('expanded',cand)]:
                        scores=relation(s[cand][:,:,anchor],qq[:,anchor])
                        half(f'{size}_{mode}_old_only',scores[:,:len(a)])
                        half(f'{size}_{mode}_competition',scores)
        if (rep+1)%5==0:
            print(folder,rep+1,flush=True)
    summarize(rows,folder)
    return rows


def exploratory(path, out, repeats, seed):
    with zipfile.ZipFile(path) as z:
        files=[p for p in z.namelist() if p.endswith('/baseline.npz')]
        if not files:
            raise ValueError('Missing E1 baseline.npz')
        for p in files:
            with np.load(io.BytesIO(z.read(p))) as data:
                y,q,t=data['labels'],data['logits'],data['text']
            rng=np.random.default_rng(seed)
            pools=[np.flatnonzero(y==i) for i in range(len(t))]
            schedule=[]
            for _ in range(repeats):
                idx=np.stack([rng.choice(a,10,replace=False) for a in pools])
                keep=np.setdiff1d(np.arange(len(y)),idx)
                assert not np.intersect1d(idx,keep).size
                schedule.append((idx,keep))
            folder=out/Path(p).parts[-3]/Path(p).parts[-2]
            experiment(q,q,y,t,schedule,None,None,folder,seed)
            np.savez_compressed(folder/'support.npz',idx=np.stack([i for i,_ in schedule]))


def latest(root,ds):
    runs=sorted(p.parent for p in (root/ds).glob('*/repeats.csv')
                if (p.parent/'paired_vs_patch.csv').exists())
    if not runs:
        raise FileNotFoundError(f'No completed E1 run for {ds} in {root}')
    return runs[-1]


def replay(ds,root,out,repeats,seed):
    from eval_representation_e1 import get_data, DATASETS
    run=latest(root,ds)
    meta=json.loads((run/'metadata.json').read_text())
    opts=argparse.Namespace(**meta['args'])
    opts.rebuild_cache=False
    path=Path(opts.cache_dir)/ds/meta['cache']
    if not (path/'complete.json').exists():
        raise FileNotFoundError(path)
    cache,names,_,labels,train_ids,test_ids=get_data(ds,opts)
    if cache!=path or names!=meta['classes']:
        raise ValueError('E1 cache mismatch')
    with np.load(run/'splits.npz') as splits:
        support=splits['support'][:repeats]
        assert np.array_equal(splits['test'],test_ids)
        assert not np.intersect1d(support,splits['reference']).size
    idx=np.searchsorted(train_ids,support)
    assert np.array_equal(train_ids[idx],support)
    train=unit(np.load(cache/'train_visual.npy').astype('f'))
    query=unit(np.load(cache/'test_visual.npy').astype('f'))
    with np.load(run/'baseline.npz') as data:
        text=data['text']
        assert np.array_equal(labels,data['labels'])
        assert np.allclose(query@text.T,data['logits'],atol=2e-5)
    external={}
    excluded={n.lower() for n in names}
    for other in DATASETS:
        if other==ds or not (root/other).exists():
            continue
        try:
            src=latest(root,other)
        except FileNotFoundError:
            continue
        other_names=json.loads((src/'metadata.json').read_text())['classes']
        with np.load(src/'baseline.npz') as bank:
            for name,t in zip(other_names,bank['text']):
                if name.lower() not in excluded:
                    external[name.lower()]=t
    extra=np.stack(list(external.values())) if len(external)>=len(text) else None
    folder=out/ds/run.name
    schedule=[(i,np.arange(len(labels))) for i in idx]
    rows=experiment(train@text.T,query@text.T,labels,text,schedule,(train,query),extra,folder,seed)
    with (run/'repeats.csv').open() as f:
        expected={(int(r['repeat']),int(r['shot'])):float(r['cos_acc'])
                  for r in csv.DictReader(f) if r['feature']=='text_relation'}
    error=max(abs(r['acc']-expected[r['repeat'],r['shot']]) for r in rows
              if r['scope']=='all' and r['method']=='relation')
    (folder/'replay.json').write_text(json.dumps(dict(source=str(run),max_delta_pp=error,
            external_names=list(external) if extra is not None else [],n_reps=len(schedule))))
    if error>0.10:
        raise ValueError(f'Check E1 replay: max difference {error} pp')
    print('Completed',ds,'max E1 discrepancy',error,flush=True)


def check():
    import tempfile
    rng=np.random.default_rng(7)
    s=rng.normal(size=(8,5,8))
    q=rng.normal(size=(32,8))
    for drop in (np.arange(8),rng.permutation(8)):
        scores=exclude(s,q,drop)
        for j,col in enumerate(drop):
            mask=np.arange(8)!=col
            assert np.allclose(scores[:,j],relation(s[j:j+1,:,mask],q[:,mask])[:,0])
    t=unit(rng.normal(size=(8,16)))
    v=unit(rng.normal(size=(40,16)))
    with tempfile.TemporaryDirectory() as tmp:
        rows=experiment(v@t.T,v@t.T,np.arange(40)%8,t,
            [(np.arange(40).reshape(8,5),np.arange(40))]*2,(v,v),t,Path(tmp),1)
        for r in rows:
            assert np.isclose(r['delta_vs_relation'],r['fixed_pct']-r['broken_pct'])
            if r['method'].endswith('_fixed_old_only'):
                assert r['delta_vs_relation']==0
    print('Self-test passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive')
    p.add_argument('--root',type=Path,default=Path('output/representation_e1'))
    p.add_argument('--output',type=Path,default=Path('output/relation_e4'))
    p.add_argument('--dataset',default='all',choices=['all','cifar100','cub200','miniimagenet'])
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        check()
    else:
        if args.repeats<2:
            p.error('Need two or more repeats')
        mode='exploratory' if args.archive else 'replay'
        out=args.output/(mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        out.mkdir(parents=True)
        (out/'settings.json').write_text(json.dumps(vars(args),default=str))
        if args.archive:
            exploratory(args.archive,out,args.repeats,args.seed)
        else:
            for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
                replay(ds,args.root,out,args.repeats,args.seed)
