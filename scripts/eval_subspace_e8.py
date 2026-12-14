"""E8-E12 CLIP subspace diagnostics. Run from repository root, BLAS threads=1.
Default: E1 train/test replay + sequential FSCIL using frozen cached features.
--archive: development-only resampling within stored E1 test scores. Never
report that pilot as an independent test. No tuning or model selection.
"""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from eval_relation_e4 import unit, latest


def save(out, name, rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def span(t):
    t=t.astype(float)
    u,s,v=np.linalg.svd(t-t.mean(0),full_matrices=False)
    valid=s>s[0]*1e-6
    return v[valid].T.astype('f'),(u[:,valid]/s[valid]).astype('f')


def score(s,q):
    return unit(q)@unit(unit(s).mean(1)).T


def stats(logits,y):
    hit=logits.argmax(1)==y
    v=logits.copy()
    ix=np.arange(len(y)),y
    v[ix]=-np.inf
    return 100*hit.mean(),(logits[ix]-v.max(1)).mean()


def pilot(path,out,args):
    # E1 provides X T^T. Recover X V for any subset T of base names.
    rows=[]
    with zipfile.ZipFile(path) as z:
        for p in z.namelist():
            if not p.endswith('/baseline.npz'):
                continue
            ds=Path(p).parts[-3]
            if args.dataset not in ('all',ds):
                continue
            with np.load(io.BytesIO(z.read(p))) as data:
                y,l,t=data['labels'],data['logits'],data['text']
            rng=np.random.default_rng(args.seed)
            c=len(t)
            pools=[np.flatnonzero(y==j) for j in range(c)]
            def project(a):
                _,w=span(t[a])
                b=l[:,a]
                return (b-b.mean(1,keepdims=True))@w
            full=project(np.arange(c))
            for rep in range(args.repeats):
                idx=np.stack([rng.choice(pool,5,replace=False) for pool in pools])
                keep=np.setdiff1d(np.arange(len(y)),idx.ravel())
                assert not np.intersect1d(idx,keep).size
                first,second=np.split(rng.permutation(c),2)
                for fold,old in enumerate((first,second)):
                    loc=np.full(c,-1)
                    loc[old]=np.arange(len(old))
                    ix=keep[loc[y[keep]]>=0]
                    target=loc[y[ix]]
                    fixed=project(old)
                    for mode,x in [('fixed',fixed),('expanded',full)]:
                        scores=score(x[idx],x[keep])
                        new=loc[y[keep]]<0
                        nw=scores[new].argmax(1)
                        a=scores[~new]
                        winner=a.argmax(1)
                        old_hit=a[:,old].argmax(1)==target
                        hit=winner==y[ix]
                        rows.append(dict(dataset=ds,repeat=rep,fold=fold,space=mode,n=len(ix),
                            old_only=100*old_hit.mean(),competition=100*hit.mean(),
                            new_acc=100*(nw==y[keep[new]]).mean(),
                            new_to_old=100*(loc[nw]>=0).mean(),
                            total=100*(scores.argmax(1)==y[keep]).mean(),
                            old_to_new=100*(loc[winner]<0).mean()))
            print('Pilot complete',ds,flush=True)
    if not rows:
        raise ValueError('No matching E1 data')
    save(out,'pilot',rows)


def decompose(train,query,y,text,support,refs,out):
    # Same normalized features, before any block-specific renormalization.
    v,_=span(text)
    reference=np.stack([train[i].mean(0) for i in refs])
    estimates=train[support]
    rows=[]
    for name in ('full','inside','outside'):
        def block(x):
            if name=='full':
                return x
            if name=='inside':
                return x@v
            return x-(x@v)@v.T
        target=block(reference)
        test=block(query)
        b=block(estimates.reshape(-1,train.shape[1])).reshape(*support.shape,-1)
        axis=block(text)
        between=((target-target.mean(0))**2).sum(1).mean()
        refvar=np.mean([np.var(block(train[i]),0,ddof=1).sum()/len(i) for i in refs])
        dim={'full':train.shape[1],'inside':v.shape[1],'outside':train.shape[1]-v.shape[1]}[name]
        for k in (1,2,5,10,20):
            for rep,x in enumerate(b[:,:,:k]):
                mu=x.mean(1)
                err=((mu-target)**2).sum(1).mean()
                acc,margin=stats(score(x,test),y)
                ref_acc,_=stats(unit(test)@unit(target).T,y)
                # A raw residual-derived prototype direction; query uses no label.
                # Not QR-Prompt's codebook, prompts, or trained method.
                residual_acc,_=stats(unit(test)@unit(mu-axis).T,y)
                # Compare signed raw dot-product margins against the SAME
                # reference rival across blocks, allowing additive attribution.
                if name=='full' and rep==0 and k==1:
                    base=query@reference.T
                    base[np.arange(len(y)),y]=-np.inf
                    rival=base.argmax(1)
                def gap(p):
                    return np.einsum('ij,ij->i',test,p[y]-p[rival])
                gap_ref=gap(target)
                gap_est=gap(mu)
                rows.append(dict(space=name,dim=dim,shot=k,repeat=rep,acc=acc,
                    margin=margin,ref_acc=ref_acc,raw_residual_acc=residual_acc,
                    mse=err,mse_per_dim=err/dim,ref_variance=refvar,between=between,
                    relative_error=err/max(between,1e-12),ref_gap=gap_ref.mean(),
                    support_gap=gap_est.mean(),gap_error_rms=np.sqrt(np.mean((gap_ref-gap_est)**2))))
    for group in zip(*np.array_split(np.array(rows,dtype=object),3)):
        for key in ('mse','between','ref_gap','support_gap'):
            if not np.isclose(group[0][key],group[1][key]+group[2][key],atol=2e-5):
                raise ValueError('Nonadditive geometry: '+key)
    save(out,'geometry',rows)
    summary=[]
    for name in ('full','inside','outside'):
        for k in (1,2,5,10,20):
            part=[r for r in rows if r['space']==name and r['shot']==k]
            row=dict(space=name,shot=k)
            for key in part[0]:
                if key not in ('space','shot','repeat'):
                    a=[r[key] for r in part]
                    row[key]=np.mean(a)
                    row[key+'_sd']=np.std(a,ddof=1)
            summary.append(row)
    save(out,'geometry_summary',summary)


def incremental(train,ty,query,y,text,tasks,base_shot,seed,out):
    # Store one unprojected mean per class. No old-image replay. Normalize
    # only AFTER averaging so axes can change without retaining examples.
    rows=[]
    rng=np.random.RandomState(seed)
    control=np.random.default_rng(seed)
    means=[]
    previous=None
    chosen=[]
    for session,task in enumerate(tasks):
        old=len(means)
        for c in task:
            assert c==len(means)
            ids=np.flatnonzero(ty==c)
            shot=5 if session else base_shot
            if session and len(ids)<5:
                raise ValueError('Missing support')
            take=ids if shot==-1 or shot>=len(ids) else rng.choice(ids,shot,replace=False)
            means.append(train[take].mean(0))
            chosen.append(take.tolist())
        n=len(means)
        x=query[y<n]
        truth=y[y<n]
        p=np.stack(means)
        current,_=span(text[:n])
        if session==0:
            first=current
        spaces={'visual':None,'base_fixed':first,'current':current}
        if session:
            spaces['previous']=previous
            extra=current.shape[1]-previous.shape[1]
            delta=current-previous@(previous.T@current)
            u,_,_=np.linalg.svd(delta,full_matrices=False)
            spaces['added_only']=u[:,:extra]
            for j in range(3):
                noise=control.normal(size=(p.shape[1],extra))
                random=np.linalg.qr(noise-previous@(previous.T@noise))[0]
                spaces['random'+str(j)]=np.column_stack([previous,random]).astype('f')
        for mode,v in spaces.items():
            if v is not None and not v.shape[1]:
                continue
            scores=unit(x)@unit(p).T if v is None else unit(x@v)@unit(p@v).T
            pred=scores.argmax(1)
            hit=pred==truth
            before=truth<old
            def rate(a,mask):
                return 100*a[mask].mean() if mask.any() else None
            rows.append(dict(session=session,mode=mode,classes=n,
                dim=x.shape[1] if v is None else v.shape[1],acc=100*hit.mean(),
                base_acc=rate(hit,truth<len(tasks[0])),inc_acc=rate(hit,truth>=len(tasks[0])),
                old_acc=rate(hit,before),new_acc=rate(hit,~before) if session else None,
                old_only=100*(scores[before,:old].argmax(1)==truth[before]).mean() if old else None,
                old_to_new=rate(pred>=old,before),new_to_old=rate(pred<old,~before) if session else None))
        previous=current
    save(out,'sessions',rows)
    (out/'supports.json').write_text(json.dumps(chosen))


def run(ds,args,out):
    from eval_clip_failure import config, DatasetManager, features
    src=latest(args.root,ds)
    meta=json.loads((src/'metadata.json').read_text())
    opts=argparse.Namespace(**meta['args'])
    opts.device=args.device
    opts.rebuild_cache=False
    cfg=config(ds,opts)
    dm=DatasetManager(cfg)
    z=features(dm,cfg,opts)
    n=len(meta['classes'])
    if list(dm.class_names[:n])!=meta['classes'] or dm.num_inc_shot!=5:
        raise ValueError('Protocol or class mismatch')
    if not (np.array_equal(z['train_y'],dm.train_targets) and np.array_equal(z['test_y'],dm.test_targets)):
        raise ValueError('Cache label mismatch')
    folder=out/ds
    folder.mkdir()
    with np.load(src/'splits.npz') as f:
        s=f['support'][:args.repeats]
        refs=np.split(f['reference'],np.cumsum(f['ref_sizes'])[:-1])
        test=f['test']
        assert not np.intersect1d(f['reference'],s).size
        assert np.array_equal(test,np.flatnonzero(z['test_y']<n))
        assert np.all(z['train_y'][s]==np.arange(n)[None,:,None])
        assert all(np.all(z['train_y'][a]==c) for c,a in enumerate(refs))
    with np.load(src/'baseline.npz') as b:
        assert np.allclose(z['text'][:n],b['text'],atol=1e-4)
        assert np.allclose(z['test'][test]@z['text'][:n].T,b['logits'],atol=.001)
    (folder/'source.json').write_text(json.dumps(dict(e1=str(src),runs=len(s),base_shot=int(dm.num_base_shot))))
    decompose(z['train'],z['test'][test],z['test_y'][test],z['text'][:n],s,refs,folder)
    print(ds,'geometry complete',flush=True)
    incremental(z['train'],z['train_y'],z['test'],z['test_y'],z['text'],
                dm.class_index_in_task,dm.num_base_shot,args.seed,folder)
    print(ds,'sessions complete',flush=True)


def check():
    import tempfile
    rng=np.random.default_rng(1)
    t=unit(rng.normal(size=(12,32))).astype('f')
    ty=np.repeat(np.arange(12),30)
    x=unit(t[ty]+.12*rng.normal(size=(len(ty),32))).astype('f')
    v,w=span(t)
    assert np.allclose(x@v,((x@t.T)-(x@t.T).mean(1,keepdims=True))@w,atol=1e-5)
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        s=np.arange(240).reshape(8,30)
        decompose(x,t[:8],np.arange(8),t[:8],np.stack([s[:,:20],s[:,1:21]]),s[:,22:],out)
        incremental(x,ty,t,np.arange(12),t,[np.arange(8),np.arange(8,10),np.arange(10,12)],-1,1,out)
        a=list(csv.DictReader((out/'sessions.csv').open()))
        for i in (1,2):
            r={x['mode']:x for x in a if int(x['session'])==i}
            assert r['current']['dim']==r['random0']['dim']
            assert r['added_only']['dim']=='2'
    print('Self-test passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--dataset',choices=['all','cub200','cifar100','miniimagenet'],default='all')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--root',type=Path,default=Path('output/representation_e1'))
    p.add_argument('--output',type=Path,default=Path('output/subspace_e8'))
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--repeats',type=int,default=30)
    args=p.parse_args()
    if args.self_test:
        check()
    else:
        if args.repeats<2:
            p.error('Need multiple repetitions')
        out=args.output/(('pilot_' if args.archive else 'formal_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        out.mkdir(parents=True)
        (out/'settings.json').write_text(json.dumps(vars(args),default=str))
        if args.archive:
            pilot(args.archive,out,args)
        else:
            for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
                run(ds,args,out)
