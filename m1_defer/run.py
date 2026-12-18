"""Use from BiMC root. E5 uses labels only for offline reporting."""
import sys, argparse, shutil, json
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from eval_adgo_lda import (metric, lda, fit, centers, unit, class_orders,
    csv_save, validate_cache, load_real, DATASETS)

def covariance(x):
    a=x-x.mean(0)
    return a.T@a/(len(x)-1)

def candidates(z,t,V,P,D):
    v=z@V.T
    a=.5*(v+t)
    b=lda(z,V,t,P)
    i,j=a.argmax(1),b.argmax(1)
    r=np.arange(len(i))
    h=np.stack([t[r,j]-t[r,i],v[r,j]-v[r,i],
                (t.argmax(1)==v.argmax(1)).astype(float),D[j]-D[i]],1)
    return a,b,i,j,h

def learn(xs,text,seed):
    rng=np.random.default_rng([seed,725])
    H=[]; Y=[]
    # Random pseudo-novel classes. Queries excluded from all prototype/covariance fits.
    for _ in range(12):
        ids=rng.permutation(len(xs))
        n=max(2,len(xs)//3)
        old=[xs[k] for k in ids[n:]]
        supp=[]; query=[]; labels=[]
        for c,k in enumerate(ids[:n]):
            x=rng.permutation(xs[k])
            if len(x)<6: raise ValueError('need >=6 base examples per class')
            supp.append(x[:5]); query.append(x[5:45]); labels.extend([c]*len(query[-1]))
        z=np.vstack(query); y=np.array(labels)
        V=np.stack([unit(x.mean(0)) for x in supp])
        D=np.array([x.var(0,ddof=1).sum() for x in supp])
        P=metric(sum(map(covariance,old+supp))/len(xs))
        a,b,i,j,h=candidates(z,z@text[ids[:n]].T,V,P,D)
        diff=i!=j
        H.append(h[diff]); Y.append(((j==y).astype(float)-(i==y))[diff])
    h=np.vstack(H); y=np.concatenate(Y)
    if not len(y): return np.zeros(4),0.,0
    scale=h.std(0).clip(min=1e-7)
    x=(h-h.mean(0))/scale
    w=np.linalg.solve(x.T@x+np.eye(4),x.T@(y-y.mean()))/scale
    return w,float(y.mean()-h.mean(0)@w),len(y)

def confidence(a):
    e=np.exp(100*(a-a.max(1,keepdims=True)))
    return 1/e.sum(1)

def gap(a):
    x=np.partition(a,-2,axis=1)
    return x[:,-1]-x[:,-2]

def run(cache,ends,bs,seed,ds):
    tr,ty,te,y,text=validate_cache(cache,ends)
    order=class_orders(ty,ends[-1],seed)
    base=ends[0]
    xs=[tr[ix if bs==-1 else ix[:bs]].astype(float) for ix in order[:base]]
    w,b,n=learn(xs,text[:base],seed)
    model=fit(xs,seed)
    W=sum(map(covariance,xs))
    V=[unit(x.mean(0)) for x in xs]; A=V.copy(); D=[]
    rows=[]
    for s,count in enumerate(ends):
        for c in range(len(V),count):
            x=tr[order[c][:5]].astype(float)
            if len(x)!=5: raise ValueError('need 5 supports')
            W+=covariance(x)
            D.append(x.var(0,ddof=1).sum())
            V.append(unit(x.mean(0))); A.append(centers(x,model)['directional'])
        z=te[y<count]; truth=y[y<count]; old=truth<base
        t=z@text[:count].T
        group=(z@np.stack(A).T+t).argmax(1)
        fixed=(z@np.stack(V).T+t).argmax(1)
        if s:
            a,l,i,j,h=candidates(z,t[:,base:],np.stack(V[base:]),metric(W/count),np.array(D))
            masks=[np.zeros(len(z),bool),np.ones(len(z),bool),confidence(l)>confidence(a),
                   gap(l)>gap(a),h@w+b>0]
            ranks=[np.where(mask,j,i)+base for mask in masks]
            preds=[np.where(group<base,group,r) for r in ranks]
            # Offline E5, never used for learning or selection.
            ranks.append(np.where(ranks[1]==truth,ranks[1],ranks[0]))
            preds.append(np.where(group<base,group,ranks[-1]))
        else:
            preds=[group]*6; ranks=[group]*6
        hit0=preds[0]==truth
        for key,p,r in zip(['E0_group','E1_lda','E2_conf','E3_gap','E4_linear','E5_oracle','fixed'],
                           preds+[fixed],ranks+[fixed if not s else a.argmax(1)+base]):
            if key!='fixed': assert np.array_equal(p<base,group<base)
            hit=p==truth
            rows.append(dict(dataset=ds,seed=seed,session=s,method=key,acc=100*hit.mean(),
                base=100*hit[old].mean(),novel=100*hit[~old].mean() if s else None,
                novel_only=100*(r[~old]==truth[~old]).mean() if s else None,
                repaired=int((hit&~hit0).sum()),broken=int((~hit&hit0).sum()),changed=int((p!=preds[0]).sum())))
    return rows,dict(dataset=ds,seed=seed,weights=w.tolist(),bias=b,disagreements=n)

def simulate(mode,seed):
    rng=np.random.default_rng(seed)
    c,d=100,128
    a=np.ones(d) if mode=='uniform' else np.repeat([1.35,.42],64)
    centers=rng.normal(size=(c,d))*a
    if mode=='reverse': centers[60:]=centers[60:,::-1].copy()
    def sample(n):
        y=np.repeat(np.arange(c),n)
        noise=rng.normal(size=(len(y),d))*a[::-1]
        if mode=='reverse': noise[y>=60]=noise[y>=60,::-1].copy()
        return unit(centers[y]+2.5*noise),y
    tr,ty=sample(40); te,y=sample(20)
    return dict(train=tr,train_y=ty,test=te,test_y=y,text=unit(centers+2*rng.normal(size=centers.shape))),list(range(60,101,5)),40

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--dataset',default='all',choices=['all',*DATASETS])
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--data-root')
    p.set_defaults(workers=4,batch=64,shots=[5],backbone='ViT-B/16',rebuild_cache=False)
    args=p.parse_args(); args.seed=args.seeds[0]
    out=Path('output/m1_defer')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    rows=[]; summary=[]; models=[]
    for ds in (['uniform','shared','reverse'] if args.self_test else DATASETS if args.dataset=='all' else [args.dataset]):
        if not args.self_test: data=load_real(ds,args)
        for seed in args.seeds:
            rr,m=run(*(simulate(ds,seed) if args.self_test else data),seed,ds)
            rows.extend(rr); models.append(m)
            for key in dict.fromkeys(r['method'] for r in rr):
                seq=[r for r in rr if r['method']==key]
                summary.append(dict(**seq[-1],avg=np.mean([r['acc'] for r in seq])))
        for key in dict.fromkeys(r['method'] for r in rr):
            sub=[r for r in summary if r['method']==key and r['dataset']==ds]
            print(ds,key,'Final Avg NovelOnly',*[round(float(np.mean([r[k] for r in sub])),3) for k in ('acc','avg','novel_only')],flush=True)
        csv_save(out/'sessions.csv',rows); csv_save(out/'summary.csv',summary)
        (out/'models.json').write_text(json.dumps(models,indent=2))
    print(shutil.make_archive(str(out.resolve()),'zip',out))
