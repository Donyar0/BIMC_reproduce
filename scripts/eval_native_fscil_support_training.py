"""Matched prototype-training objectives on frozen native CLIP features.
A0 identity; A1 abundant support; A2 five-shot; A3 balanced mixture.
Same linear residual map, query minibatches, seed, CE, drift penalty and
optimizer updates. Three predeclared heldout class blocks; original train
split only. No concept dictionary, text, R, covariance or test evaluation.
A1 is a fresh linear residual control, not a verified reproduction of P3.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_m2_transfer import summarize_scores

METHODS=('A0','A1','A2','A3')
FOLDS=(0,1,2)
REPEATS=3
MODES=('matched5','matched15','mixed5')

def partition(y,base,seed):
    if base%5:raise ValueError('Need base divisible by five')
    blocks=np.random.default_rng(np.random.SeedSequence([seed,1206])).permutation(base).reshape(5,base//5)
    pools=[];queries=[]
    for c in range(base):
        ids=np.flatnonzero(y==c)
        ids=np.random.default_rng(np.random.SeedSequence([seed,1207,c])).permutation(ids)
        nq=len(ids)//3
        if nq<1 or len(ids)-nq<15:raise ValueError('Insufficient class samples')
        queries.append(ids[:nq]);pools.append(ids[nq:])
    return blocks,pools,queries

def normalized(x):
    if not torch.isfinite(x).all() or (x.norm(dim=-1)<=1e-12).any():raise ValueError('Invalid feature')
    return F.normalize(x,dim=-1)

def apply(x,B):
    return x if B is None else x+x@B

def episodes(X,pools,seen,args):
    # Every method receives precisely the same per-class queries, support
    # candidates and half-class assignments. Full support excludes ALL
    # current queries. Five-shot sampled from remaining pool.
    counts=torch.tensor([len(pools[c]) for c in seen],device=X.device,dtype=X.dtype)
    sums=torch.stack([X[pools[c]].sum(0) for c in seen])
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,1208]))
    k=args.queries_per_class
    if int(counts.min())<k+5:raise ValueError('Insufficient disjoint support/query images')
    C=len(seen)
    labels=torch.arange(C,device=X.device).repeat_interleave(k)
    for step in range(args.steps):
        qids=[];sids=[]
        for c in seen:
            ids=rng.choice(pools[c],size=k+5,replace=False)
            qids.append(ids[:k]);sids.append(ids[k:])
        Q=X[np.stack(qids).ravel()].reshape(C,k,-1)
        few=X[np.stack(sids).ravel()].reshape(C,5,-1).mean(1)
        many=(sums-Q.sum(1))/(counts[:,None]-k)
        low=rng.permutation(C)[:C//2]
        mixed=many.clone();mixed[low]=few[low]
        yield Q.reshape(C*k,-1),labels,{'A1':many,'A2':few,'A3':mixed}

def train_all(X,pools,seen,args):
    d=X.shape[1]
    maps={m:torch.zeros(d,d,device=X.device,dtype=X.dtype,requires_grad=True) for m in METHODS[1:]}
    optim={m:torch.optim.AdamW([B],lr=args.lr,weight_decay=.01) for m,B in maps.items()}
    logs=[]
    for step,(q,y,banks) in enumerate(episodes(X,pools,seen,args),1):
        for m,B in maps.items():
            raw=apply(q,B);p=apply(banks[m],B)
            s=normalized(raw)@normalized(p).T
            ce=F.cross_entropy(args.temperature*s,y)
            # Same query-feature drift regularization and queries for all arms.
            drift=(raw-q).square().sum(1).mean()
            loss=ce+args.reg*drift
            opt=optim[m];opt.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(B.grad).all():raise ValueError('Nonfinite training')
            opt.step()
            if not torch.isfinite(B).all():raise ValueError('Nonfinite map')
            if step==1 or step%20==0 or step==args.steps:
                logs.append(dict(method=m,step=step,ce=float(ce.detach()),drift=float(drift.detach()),
                    loss=float(loss.detach()),episode_accuracy=float(100*(s.argmax(1)==y).float().mean()),
                    map_norm=float(B.detach().norm()),queries=len(y),
                    abundant_support_mean=float(np.mean([len(pools[c])-args.queries_per_class for c in seen]))))
    return {'A0':None,**{k:v.detach() for k,v in maps.items()}},logs

@torch.no_grad()
def evaluate(X,y,blocks,pools,queries,seen,unseen,maps,args,fold):
    qix=np.concatenate(queries);yy=y[qix]
    order_sets=[[np.random.default_rng(np.random.SeedSequence([args.seed,1209,r,c])).permutation(p)
                 for c,p in enumerate(pools)] for r in range(REPEATS)]
    rows=[];preds={}
    for r,orders in enumerate(order_sets):
        for mode in MODES:
            shot=15 if mode=='matched15' else 5
            support=[pools[c] if mode=='mixed5' and c in seen else order[:shot] for c,order in enumerate(orders)]
            if any(np.intersect1d(ix,qix).size for ix in support):raise ValueError('Query leakage')
            P=torch.stack([X[ix].mean(0) for ix in support])
            for m,B in maps.items():
                # Linear map commutes with arithmetic mean; normalize after
                # pooling, rather than normalizing each transformed support.
                s=(normalized(apply(X[qix],B))@normalized(apply(P,B)).T).cpu().numpy()
                data,pred,within=summarize_scores(s,yy,seen,unseen,blocks,mode)
                rows.extend(dict(fold=fold,method=m,repeat=r,mode=mode,**row) for row in data)
                preds[f'f{fold}_{m}_{mode}_r{r}']=pred.astype(np.int16)
    return rows,preds

def aggregate(rows,dataset):
    summary=[];fold_rows=[]
    fields=('accuracy','within_accuracy','within_margin','mean_margin','cross_group_error')
    for f in FOLDS:
        for mode in MODES:
            for m in METHODS:
                for g in ('seen','unseen'):
                    a=[r for r in rows if (r['fold'],r['mode'],r['method'],r['group'])==(f,mode,m,g)]
                    b=[r for r in rows if (r['fold'],r['mode'],r['method'],r['group'])==(f,mode,'A1',g)]
                    if len(a)!=REPEATS or len(b)!=REPEATS:raise ValueError('Incomplete fold')
                    row=dict(dataset=dataset,fold=f,mode=mode,method=m,group=g)
                    for k in fields:
                        row[k]=float(np.mean([v[k] for v in a]))
                        row[k+'_delta_A1']=row[k]-float(np.mean([v[k] for v in b]))
                    fold_rows.append(row)
    for mode in MODES:
        for m in METHODS:
            for g in ('seen','unseen'):
                a=[r for r in fold_rows if (r['mode'],r['method'],r['group'])==(mode,m,g)]
                row=dict(dataset=dataset,mode=mode,method=m,group=g,folds=len(a))
                for k in fields:
                    row[k]=float(np.mean([r[k] for r in a]))
                    delta=np.array([r[k+'_delta_A1'] for r in a])
                    row[k+'_delta_A1']=float(delta.mean())
                    row[k+'_delta_fold_sd']=float(delta.std(ddof=1))
                    if k in ('accuracy','within_accuracy'):row[k+'_positive_folds']=int((delta>0).sum())
                summary.append(row)
    return summary,fold_rows

def run(dataset,args):
    start=time.monotonic();cfg=config(dataset,args);dm=DatasetManager(cfg)
    base=len(dm.class_index_in_task[0])
    expected=100 if dataset=='cub200' else 60
    if base!=expected or not np.array_equal(dm.class_index_in_task[0],np.arange(base)):raise ValueError('Unexpected base protocol')
    fp=fingerprint(dm,cfg)
    cache=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+'.npz')
    if not cache.exists():raise FileNotFoundError('Existing frozen CLIP feature cache required: '+str(cache))
    with np.load(cache,allow_pickle=False) as z:
        y=np.asarray(z['train_y']);raw=np.asarray(z['train'],dtype=np.float32)
    if not np.array_equal(y,dm.train_targets):raise ValueError('Train label mismatch')
    # Remove official incremental classes before fitting or evaluation.
    orig=np.flatnonzero(y<base);y=y[orig];raw=raw[orig]
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    X=normalized(torch.as_tensor(raw,device=dev));del raw
    if X.shape[1]!=512:raise ValueError('Expected ViT-B/16 features')
    blocks,pools,queries=partition(y,base,args.seed)
    qix=np.concatenate(queries)
    if np.intersect1d(np.concatenate(pools),qix).size:raise ValueError('Split leakage')
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        blocks=blocks.tolist(),folds=list(FOLDS),repeats=REPEATS,train_rows=len(y),query_rows=len(qix),
        note='Fresh native CLIP linear residual control A1, not exact archived P3 reproduction. A0 original unit CLIP. A1 all fitting-pool samples except current queries; A2 random disjoint 5-shot every update; A3 random half 5-shot, other half abundant. Same all-seen candidate classes, zero map initialization, queries, AdamW, CE and drift, fixed updates. Class folds share image pools and overlap training classes; heldout blocks disjoint, not independent full runs. Each class reserves one third as independent queries; all learned maps fit only seen pools. Query validation occurs after training, no official test or official novel features read for scoring. Map is linear, normalize after averaging. No K/R, dictionary, tuning grid or replay. No claim of novel objective. One fixed configuration, exploratory validation.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'split_indices.npz',blocks=blocks,query=orig[qix],
        **{f'pool_{c}':orig[ix] for c,ix in enumerate(pools)})
    rows=[];logs=[];preds={}
    for f in FOLDS:
        unseen=np.sort(blocks[f]);seen=np.sort(np.delete(blocks,f,axis=0).ravel())
        fit=np.concatenate([pools[c] for c in seen])
        if np.intersect1d(fit,np.concatenate([pools[c] for c in unseen])).size or np.intersect1d(fit,qix).size:
            raise ValueError('Class or image leakage')
        maps,log=train_all(X,pools,seen,args)
        logs.extend(dict(fold=f,**r) for r in log)
        torch.save({k:v.cpu() for k,v in maps.items() if v is not None},out/f'maps_fold{f}.pt')
        data,pr=evaluate(X,y,blocks,pools,queries,seen,unseen,maps,args,f)
        rows.extend(data);preds.update(pr)
        write_csv(out/'training.csv',logs);write_csv(out/'evaluation.csv',rows)
        print(dataset,'fold',f,'mixed5 unseen',[(m,round(np.mean([r['accuracy'] for r in data if r['mode']=='mixed5' and r['group']=='unseen' and r['method']==m]),3)) for m in METHODS],flush=True)
    summary,fold_rows=aggregate(rows,dataset)
    write_csv(out/'summary.csv',summary);write_csv(out/'fold_summary.csv',fold_rows)
    np.savez_compressed(out/'predictions.npz',y=y[qix],query_train_indices=orig[qix],**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,parameter_count=int(X.shape[1]**2))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    from types import SimpleNamespace
    rng=np.random.default_rng(1)
    y=np.repeat(np.arange(10),30)
    X=normalized(torch.from_numpy((np.eye(10)[y]+.2*rng.normal(size=(len(y),10))).astype(np.float32)))
    blocks,pools,queries=partition(y,10,1)
    seen=np.sort(blocks[1:].ravel());unseen=np.sort(blocks[0])
    args=SimpleNamespace(seed=1,steps=2,queries_per_class=3,lr=.001,reg=.1,temperature=20.)
    epi1=list(episodes(X,pools,seen,args));epi2=list(episodes(X,pools,seen,args))
    for (q,y1,b),(q2,y2,b2) in zip(epi1,epi2):
        assert torch.equal(q,q2) and torch.equal(y1,y2)
        for k in b:assert torch.equal(b[k],b2[k])
        # Exactly half mixed prototypes come from the five-shot bank.
        assert int((b['A3']==b['A2']).all(1).sum())==len(seen)//2
    maps,logs=train_all(X,pools,seen,args)
    assert all(maps[k].norm()>0 for k in METHODS[1:])
    rows,pred=evaluate(X,y,blocks,pools,queries,seen,unseen,maps,args,0)
    assert len(rows)==REPEATS*len(MODES)*len(METHODS)*2
    assert len(pred)==REPEATS*len(MODES)*len(METHODS)
    print('Deterministic matched episodes / training / isolated evaluation PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--data-root',default=None)
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--output',default='output/native_fscil_support_training')
    p.add_argument('--steps',type=int,default=120);p.add_argument('--queries-per-class',type=int,default=8)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if min(args.steps,args.queries_per_class,args.lr,args.temperature,args.batch)<=0 or args.reg<0:p.error('Invalid settings')
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires single dataset')
        summary=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:summary.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,summary);print('Combined summary:',path,flush=True)
