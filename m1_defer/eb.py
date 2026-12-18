"""Use from BiMC root. Base-only training, fixed group. E5 uses labels for offline diagnostics only."""
import sys, argparse, shutil, json
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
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

# Nested ablations: original inputs, score margins, raw vs moderated uncertainty.
FEATURES = ('E4_linear','M_margin','R_raw','B_moderated')
def design(z,t,V,P,D,support,W0):
    a,b,i,j,h=candidates(z,t,V,P,D)
    r=np.arange(len(i))
    ma=a[r,i]-a[r,j]
    mb=b[r,j]-b[r,i]
    # Delta method for normalized prototypes: gradient of q dot unit(mean).
    # q=z for cosine, q=(z-v)P for the LDA discriminant.
    means=support.mean(1)
    residual=support-means[:,None,:]
    norms=np.linalg.norm(means,axis=1).clip(min=1e-8)
    def uncertainty(use_lda):
        raw=np.zeros(len(z)); prior=raw.copy()
        for c in range(len(V)):
            ix=np.flatnonzero(((i==c)|(j==c)) & (i!=j))
            if not len(ix): continue
            q=(z[ix]-V[c])@P if use_lda else z[ix]
            grad=(q-(q@V[c])[:,None]*V[c])/norms[c]
            raw[ix]+=np.square(grad@residual[c].T).sum(1)/4
            prior[ix]+=np.sum((grad@W0)*grad,axis=1)
        # 4 sample df and 4 fixed prior df. Base covariance is empirical.
        return np.sqrt(raw/20+1e-12),np.sqrt(np.maximum((raw+prior)/40,0)+1e-12)
    ra,ea=uncertainty(False); rb,eb=uncertainty(True)
    basic=np.column_stack((h,ma,mb))
    raw=np.column_stack((basic,ma/ra,mb/rb))
    moderated=np.column_stack((basic,ma/ea,mb/eb))
    return a,b,i,j,dict(zip(FEATURES,[h,basic,raw,moderated]))

def regress(h,y):
    if not len(y): return np.zeros(h.shape[1]),0.
    scale=h.std(0).clip(min=1e-7)
    x=(h-h.mean(0))/scale
    w=np.linalg.solve(x.T@x+np.eye(h.shape[1]),x.T@(y-y.mean()))/scale
    return w,float(y.mean()-h.mean(0)@w)

def learn(xs,text,seed):
    rng=np.random.default_rng([seed,725])
    H={key:[] for key in FEATURES}; Y=[]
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
        a,b,i,j,h=design(z,z@text[ids[:n]].T,V,P,D,np.stack(supp),sum(map(covariance,old))/len(old))
        diff=i!=j
        for key in H: H[key].append(h[key][diff])
        Y.append(((j==y).astype(float)-(i==y))[diff])
    y=np.concatenate(Y)
    return {key:regress(np.vstack(values),y) for key,values in H.items()},len(y)

def choose_mix(support,text,W0,base):
    """Five matched folds across all seen novel classes. Refit precision without held-out samples."""
    grid=np.linspace(0.,1.,5)
    losses=np.zeros(len(grid))
    y=np.arange(len(text))
    for k in range(5):
        x=np.delete(support,k,axis=1)
        z=support[:,k]
        V=unit(x.mean(1))
        residual=(x-x.mean(1,keepdims=True)).reshape(-1,x.shape[-1])
        P=metric((base*W0+residual.T@residual/3)/(base+len(y)))
        t=z@text.T
        a=.5*(z@V.T+t)
        b=lda(z,V,t,P)
        for m,u in enumerate(grid):
            logits=100*((1-u)*a+u*b)
            logits-=logits.max(1,keepdims=True)
            losses[m]+=np.mean(np.log(np.exp(logits).sum(1))-logits[y,y])
    return float(grid[losses.argmin()])

def run(cache,ends,bs,seed,ds):
    tr,ty,te,y,text=validate_cache(cache,ends)
    order=class_orders(ty,ends[-1],seed)
    base=ends[0]
    xs=[tr[ix if bs==-1 else ix[:bs]].astype(float) for ix in order[:base]]
    models,n=learn(xs,text[:base],seed)
    model=fit(xs,seed)
    W=sum(map(covariance,xs))
    V=[unit(x.mean(0)) for x in xs]; A=V.copy(); D=[]
    W0=W/base; support=[]
    keys=["E0_group","E1_lda",*FEATURES,"L_support","E5_oracle"]
    rows=[]
    for s,count in enumerate(ends):
        for c in range(len(V),count):
            x=tr[order[c][:5]].astype(float)
            if len(x)!=5: raise ValueError('need 5 supports')
            support.append(x)
            W+=covariance(x)
            D.append(x.var(0,ddof=1).sum())
            V.append(unit(x.mean(0))); A.append(centers(x,model)['directional'])
        mix=choose_mix(np.stack(support),text[base:count],W0,base) if s else None
        z=te[y<count]; truth=y[y<count]; old=truth<base
        t=z@text[:count].T
        group=(z@np.stack(A).T+t).argmax(1)
        fixed=(z@np.stack(V).T+t).argmax(1)
        if s:
            a,l,i,j,h=design(z,t[:,base:],np.stack(V[base:]),metric(W/count),np.array(D),np.stack(support),W0)
            masks=[np.zeros(len(z),bool),np.ones(len(z),bool)]
            for key,(w,b) in models.items():
                masks.append(h[key]@w+b>0)
            ranks=[np.where(mask,j,i)+base for mask in masks]
            ranks.append(((1-mix)*a+mix*l).argmax(1)+base)
            preds=[np.where(group<base,group,r) for r in ranks]
            # E5 bounds binary selection only, not the continuous mixture. Offline E5, never used for learning or selection.
            ranks.append(np.where(ranks[1]==truth,ranks[1],ranks[0]))
            preds.append(np.where(group<base,group,ranks[-1]))
        else:
            preds=[group]*len(keys); ranks=[group]*len(keys)
        hit0=preds[0]==truth
        for key,p,r in zip(keys+['fixed'],
                           preds+[fixed],ranks+[fixed if not s else a.argmax(1)+base]):
            if key!='fixed': assert np.array_equal(p<base,group<base)
            hit=p==truth
            rows.append(dict(dataset=ds,seed=seed,session=s,method=key,lda_weight=mix if key=='L_support' else None,acc=100*hit.mean(),
                base=100*hit[old].mean(),novel=100*hit[~old].mean() if s else None,
                novel_only=100*(r[~old]==truth[~old]).mean() if s else None,
                repaired=int((hit&~hit0).sum()),broken=int((~hit&hit0).sum()),changed=int((p!=preds[0]).sum())))
    return rows,dict(dataset=ds,seed=seed,models={k:[v.tolist(),u] for k,(v,u) in models.items()},disagreements=n)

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
    out=Path('output/m1_eb')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    rows=[]; summary=[]; models=[]
    for ds in (['uniform','shared','reverse'] if args.self_test else DATASETS if args.dataset=='all' else [args.dataset]):
        if not args.self_test: data=load_real(ds,args)
        for seed in args.seeds:
            rr,m=run(*(simulate(ds,seed) if args.self_test else data),seed,ds)
            print(ds,seed,'done',flush=True)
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
