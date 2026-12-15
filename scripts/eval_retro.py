"""Paired retrospective FSCIL audit. Run from repo root. No test-set fitting.
Class means and within-class scatter suffice. Reference examples are only
for offline stratification, never used to fit transformations. A birth cohort
is evaluated with its initial candidates and with all final candidates.
In the latter control, future prototypes are shared by BOTH arms.
"""
import argparse
from pathlib import Path
import numpy as np
from eval_support_risk import prepare, span, unit, save


def audit(z,tasks,seed,repeats,ref_size,out,base_shot):
    x,ty,q,y,t = [z[k] for k in ('train','train_y','test','test_y','text')]
    ends = np.cumsum([len(a) for a in tasks])
    if len(ends)<3 or not np.array_equal(np.concatenate(list(tasks)),np.arange(len(t))):
        raise ValueError('Expected base and at least two contiguous increments')
    p,trials,record = prepare(x,ty,ends,seed,repeats,ref_size,base_shot)
    b = ends[0]
    # Reproduce the base sampling policy in prepare.
    rng = np.random.default_rng(seed)
    cov = np.zeros((x.shape[1],x.shape[1]))
    for c in range(b):
        ids = np.flatnonzero(ty==c)
        if 0<base_shot<len(ids):
            ids = rng.choice(ids,base_shot,replace=False)
        a = x[ids].astype(float)-p[c]
        cov += a.T@a/(len(a)-1)
    # Only these per-session increments are used for future covariance.
    inc=[]
    for lo,hi in zip(ends[:-1],ends[1:]):
        a=x[[record[c]['anchor'] for c in range(lo,hi)]].astype(float)
        r=(a-a.mean(1,keepdims=True)).reshape(-1,x.shape[1])
        inc.append(r.T@r/4)
    final=span(t)[0]
    rows=[]
    for s in range(1,len(ends)-1):
        lo,n=ends[s-1:s+1]
        v=span(t[:n])[0]
        future=sum(inc[s:])
        for c in range(lo,n):
            mu,err=trials[c]
            idx=np.argsort(err)
            tail=repeats//5
            query=q[y==c]
            if not len(query):
                raise ValueError('Missing test class')
            # No target anchor in the fitted covariance, even if it overlaps
            # the held-out reference. Replace its contribution by each draw.
            other=cov.copy()
            for j in range(lo,n):
                if j!=c:
                    a=x[record[j]['anchor']].astype(float)-p[j]
                    other+=a.T@a/4
            a=x[np.array(record[c]['draws'])].astype(float)-mu[:,None,:]
            inside=a@v
            prior=v.T@other@v
            later=v.T@future@v
            # Same old evidence, with or without future within-class scatter.
            eye=np.eye(v.shape[1])
            def metric(delta):
                g=prior+delta+inside.transpose(0,2,1)@inside/4
                h=g+eye[None]*np.trace(g,axis1=1,axis2=2)[:,None,None]/len(eye)
                return np.linalg.inv(h+1e-10*eye)
            def margins(axis,G=None):
                # Per draw, rank the target against all competitors. Query
                # normalization cancels in the sign of the cosine margin.
                u,h,l=query@axis,mu@axis,p@axis
                if G is None:
                    own=unit(h)@u.T
                    alt=unit(l)@u.T
                    alt[c]=-np.inf
                    return {k:own>alt[:j].max(0) for k,j in [('birth',n),('final',len(t))]}
                gh=(G@h[:,:,None])[:,:,0]
                own=(gh@u.T)/np.sqrt(np.maximum((gh*h).sum(1,keepdims=True),1e-12))
                gl=l@G
                alt=(gl@u.T)/np.sqrt(np.maximum((gl*l).sum(2,keepdims=True),1e-12))
                alt[:,c,:]=-np.inf
                return {k:own>alt[:,:j].max(1) for k,j in [('birth',n),('final',len(t))]}
            before=margins(v)
            after=margins(final)
            start=margins(v,metric(0))
            end=margins(v,metric(later))
            # Null: rotate added scatter in the fixed birth span.
            rot=np.linalg.qr(np.random.default_rng(seed*1000+s).normal(size=prior.shape))[0]
            null=margins(v,metric(rot.T@later@rot))
            for method,left,right in [('text',before,after),('within',start,end),
                                      ('rotated',start,null),('within_vs_rotated',null,end)]:
                for candidates in ('birth','final'):
                    for group,sel in [('poor',idx[-tail:]),('good',idx[:tail]),('all',idx)]:
                        f=left[candidates][sel]
                        g=right[candidates][sel]
                        rows.append(dict(seed=seed,source=c,session=s,method=method,
                            candidates=candidates,group=group,n=len(query),
                            before=100*f.mean(),after=100*g.mean(),
                            gain_pp=100*(g.mean()-f.mean()),fixed_pct=100*(~f&g).mean(),
                            broken_pct=100*(f&~g).mean()))
        cov+=inc[s-1]
        print(out,'cohort',s,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out,'paired',rows)
    summary=[]
    for method,candidates,group in dict.fromkeys((r['method'],r['candidates'],r['group']) for r in rows):
        part=[r for r in rows if (r['method'],r['candidates'],r['group'])==(method,candidates,group)]
        summary.append(dict(method=method,candidates=candidates,group=group,classes=len(part),
            **{k:np.mean([r[k] for r in part]) for k in ('before','after','gain_pp','fixed_pct','broken_pct')}))
    save(out,'summary',summary)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='all',choices=['all','cifar100','cub200','miniimagenet'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    parser.add_argument('--repeats',type=int,default=30)
    parser.add_argument('--ref-size',type=int,default=10)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data-root')
    parser.add_argument('--output',default='output/retro')
    parser.set_defaults(seed=1,backbone='ViT-B/16',batch=32,workers=4,
                        cache_dir='output/representation_cache',rebuild_cache=False)
    args=parser.parse_args()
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
            audit(z,dm.class_index_in_task,seed,args.repeats,args.ref_size,folder,dm.num_base_shot)
