"""Two-way probes on nearest text neighbours. --archive is exploratory only.
Default reads E8 caches (base classes only) with --cache-dir; official train/test separation.
No tuning. Equal weight per unordered pair and per class within pair.
"""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np


def scores(x,draws):
    # First n rows are class A. Score sign + for A, - for B.
    a=x[draws[:,0]].mean(1)
    b=x[draws[:,1]].mean(1)
    return (a-b)@x.T-((a+b)*(a-b)).sum(1,keepdims=True)/2


def basis(t,l,pair):
    # Remove span of BOTH absolute text vectors, including shared component.
    u,s,v=np.linalg.svd(t[pair],full_matrices=False)
    m=(l[:,pair]@u)/s
    r=t-(t@v.T)@v
    z=l-m@(t@v.T).T
    assert np.max(abs(z[:,pair]))<1e-7

    def project(j):
        a=r[j]-r[j].mean(0)
        h=z[:,j]-z[:,j].mean(1,keepdims=True)
        u,s,_=np.linalg.svd(a,full_matrices=False)
        keep=s>s[0]*1e-6
        return h@(u[:,keep]/s[keep])
    return project,m


def run(ds,t,train,y,test,labels,args,visual=None):
    t=t.astype(float)
    if args.shot<1 or min(np.sum(y==i) for i in range(len(t)))<=args.shot:
        raise ValueError('Insufficient examples for requested support size')
    sim=t@t.T
    np.fill_diagonal(sim,-np.inf)
    pairs=sorted({tuple(sorted([i,int(j)])) for i,j in enumerate(sim.argmax(1))})
    rng=np.random.default_rng(args.seed)
    pools=[np.flatnonzero(y==i) for i in range(len(t))]
    queries=[np.flatnonzero(labels==i) for i in range(len(t))]
    choices=np.array([[rng.choice(pool,args.shot,replace=False) for pool in pools]
                      for _ in range(args.repeats)])
    rows=[]
    for i,j in pairs:
        pair=[i,j]
        tr=np.concatenate([pools[c] for c in pair])
        te=np.concatenate([queries[c] for c in pair])
        l=np.vstack([train[tr],test[te]]).astype(float)
        idx=np.full(len(y),-1)
        idx[tr]=np.arange(len(tr))
        draws=idx[choices[:,pair]]
        assert draws.min()>=0
        truth=labels[te]==i
        valid=np.ones((args.repeats,len(te)),bool)
        if args.archive:
            for b,ids in enumerate(choices[:,pair]):
                valid[b]=~np.isin(te,ids)
        weights=sum((valid&(truth==k))/((valid&(truth==k)).sum(1,keepdims=True)*2) for k in [0,1])
        assert np.allclose(weights.sum(1),1)
        direct=(l[:,i]-l[:,j])[:,None]/np.linalg.norm(t[i]-t[j])
        project,m=basis(t,l,pair)
        other=np.setdiff1d(np.arange(len(t)),pair)
        order=other[np.argsort(np.maximum(sim[i,other],sim[j,other]))]
        def dec(a):
            return scores(a,draws)[:,len(tr):]
        d=dec(direct)
        context=dec(project(other))
        pred={'clip':np.broadcast_to(direct[len(tr):,0],d.shape),
              'contrast':d,'both_text_axes':dec(m),'context':context,
              'contrast_plus_context':d+context}
        for name,k in [('near',order[-12:]),('far',order[:12]),('random',rng.choice(other,12,replace=False))]:
            u=dec(project(k))
            pred[name]=u
            pred['plus_'+name]=d+u
        if visual is not None:
            x=np.vstack([visual[0][tr],visual[1][te]]).astype(float)
            _,_,v=np.linalg.svd(t[pair],full_matrices=False)
            assert np.allclose(x@t.T,l,atol=2e-5)
            pred['full_visual']=dec(x)
            x=x-(x@v.T)@v
            pred['visual_without_pair']=dec(x)
            pred['plus_visual_without_pair']=d+dec(x)
            gen=np.random.default_rng(args.seed+i*len(t)+j)
            for k in [11,len(other)-1]:
                w=gen.normal(size=(t.shape[1],k))
                w=np.linalg.qr(w-v.T@(v@w))[0]
                u=dec(x@w)
                pred['orth_random_'+str(k)]=u
                pred['plus_orth_random_'+str(k)]=d+u
        baseline=(pred['clip']>0)==truth
        for name,values in pred.items():
            ok=(values>0)==truth
            metric=lambda a:100*(a*weights).sum(1)
            for b,(acc,fix,harm) in enumerate(zip(metric(ok),metric(~baseline&ok),metric(baseline&~ok))):
                rows.append(dict(dataset=ds,i=i,j=j,repeat=b,method=name,acc=acc,
                                 corrected_pp=fix,damaged_pp=harm))
    print(ds,len(pairs),'pairs',flush=True)
    return rows


def main(args):
    rows=[]
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            for p in z.namelist():
                if not p.endswith('/baseline.npz'):continue
                a=np.load(io.BytesIO(z.read(p)))
                rows+=run(Path(p).parts[-3],a['text'],a['logits'],a['labels'],a['logits'],a['labels'],args)
    else:
        from eval_clip_failure import config,features,DatasetManager
        for ds in ['cifar100','cub200','miniimagenet']:
            cfg=config(ds,args)
            dm=DatasetManager(cfg)
            a=features(dm,cfg,args)
            n=len(dm.class_index_in_task[0])
            t=a['text'][:n]
            x,q=a['train'],a['test']
            rows+=run(ds,t,x@t.T,a['train_y'],q@t.T,a['test_y'],args,(x,q))
    mode='pilot' if args.archive else 'train_test'
    out=Path(args.output)/f'{mode}_shot{args.shot}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    (out/'args.json').write_text(json.dumps(vars(args)))
    with (out/'pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    buckets={}
    for r in rows:
        buckets.setdefault((r['dataset'],r['method']),[]).append(r['acc'])
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','method','pairs','acc','delta_vs_contrast','pair_median_delta','pairs_improved'])
        for (ds,m),a in buckets.items():
            gain=(np.array(a)-np.array(buckets[ds,'contrast'])).reshape(-1,args.repeats).mean(1)
            w.writerow([ds,m,len(gain),np.mean(a),gain.mean(),np.median(gain),sum(gain>1e-8)])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive')
    p.add_argument('--shot',type=int,default=5)
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--output',default='output/pair_context')
    p.add_argument('--device',default='cuda:0')
    p.set_defaults(backbone='ViT-B/16',data_root=None,batch=32,workers=4,
                   cache_dir='output/representation_cache',rebuild_cache=False)
    args=p.parse_args()
    main(args)
