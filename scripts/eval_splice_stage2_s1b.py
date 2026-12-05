"""S1-B paired factorial shot imbalance, using S1-A read-only caches.
No training, decomposition, fusion or official test evaluation.
All 100 candidates visible; group memberships from repository FSCIL split.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
from eval_splice_stage2_s1a import unit, make_mean, attr_bank, classify, pair_margin, stats, write_csv

CONDS=('B0','B1','B2','B3')
METHODS=('E0','E1','E2','E3')


def read_cache(folder,n,k,batch,tol):
    parts=[]
    for i in range(0,n,batch):
        p=folder/f'train_{i:07d}.npz'
        q=p.with_suffix('.json')
        if not p.exists() or not q.exists():
            raise FileNotFoundError(f'Missing S1-A cache: {p}; B never recomputes')
        w=sp.load_npz(p).tocsr();w.eliminate_zeros()
        g=np.asarray(json.loads(q.read_text())['gap'])
        if w.shape!=(min(batch,n-i),k) or g.shape!=(w.shape[0],):
            raise ValueError(f'Cache dimensions mismatch: {p}')
        if not np.isfinite(w.data).all() or (w.data<0).any() or not np.isfinite(g).all() or (g>tol).any() or (np.diff(w.indptr)==0).any():
            raise ValueError(f'Invalid or unconverged cache: {p}')
        parts.append(w)
    return sp.vstack(parts,format='csr')


def group_top(s, ids, y=None):
    sub=s[:,ids].copy()
    if y is not None:
        sub[ids[None,:]==y[:,None]]=-np.inf
    j=sub.argmax(1);return ids[j],sub[np.arange(len(s)),j]


def group_readout(s,y,base):
    i=np.arange(len(y));g=base[y]
    bc=np.flatnonzero(base);nc=np.flatnonzero(~base)
    pb,sb=group_top(s,bc);pn,sn=group_top(s,nc)
    jb,mb=group_top(s,bc,y);jn,mn=group_top(s,nc,y)
    own_pred=np.where(g,pb,pn);own_wrong=np.where(g,jb,jn)
    cross_rival=np.where(g,pn,pb)
    own_top=np.where(g,sb,sn);cross_top=np.where(g,sn,sb)
    true=s[i,y];within=true-np.where(g,mb,mn);cross=true-cross_top
    pred,rv,dyn,ties=classify(s,y)
    return dict(pred=pred,rival=rv,dynamic=dyn,own_pred=own_pred,
                own_wrong=own_wrong,cross_rival=cross_rival,within=within,cross=cross,
                group_gap=own_top-cross_top,true_score=true,own_top=own_top,cross_top=cross_top,ties=ties)


def self_test():
    base=np.array([1,1,0,0],bool);y=np.arange(4)
    lo=np.array([[.5,.3,.7,.1],[.5,.6,.4,.1],[.1,.2,.8,.6],[.3,.2,.5,.4]],np.float32)
    hi=lo+.1;hi[:,:2]+=.1
    mixed=lo.copy();mixed[:,base]=hi[:,base]
    a,b,c=[group_readout(s,y,base) for s in [lo,hi,mixed]]
    assert np.array_equal(c['own_pred'][base[y]],b['own_pred'][base[y]])
    assert np.array_equal(c['own_pred'][~base[y]],a['own_pred'][~base[y]])
    np.testing.assert_allclose(c['dynamic'],np.minimum(c['within'],c['cross']),atol=1e-6)
    print('Factorial column swap / within-group invariant / margin identity: PASS')


def run(args):
    from eval_clip_failure import config,fingerprint
    from datasets.data_manager import DatasetManager
    from eval_attribute_foundation import normalize_coeff
    start=time.monotonic();src=Path(args.source_dir)
    meta=json.loads((src/'metadata.json').read_text())
    if not meta.get('complete'):raise ValueError('S1-A incomplete')
    opt=SimpleNamespace(**meta['args']);opt.device=args.device
    cfg=config('cifar100',opt);dm=DatasetManager(cfg);fp=fingerprint(dm,cfg)
    yall=np.asarray(dm.train_targets,dtype=np.int64);C=len(dm.class_names)
    if C!=100 or list(dm.class_names)!=meta['class_names'] or len(yall)!=50000:
        raise ValueError('Dataset/class order differs from S1-A')
    base_ids=np.asarray(dm.class_index_in_task[0],dtype=int)
    novel_ids=np.concatenate(dm.class_index_in_task[1:]).astype(int)
    if len(base_ids)!=60 or len(novel_ids)!=40 or not np.array_equal(np.sort(np.r_[base_ids,novel_ids]),np.arange(C)):
        raise ValueError('Unexpected FSCIL class groups')
    base=np.isin(np.arange(C),base_ids)
    with np.load(src/'split_indices.npz',allow_pickle=False) as z:
        refs,vals,pools,orders,shots,y=[z[k] for k in ('reference','validation','support_pool','support_orders','shots','val_y')]
    val=vals.ravel();n=len(y);R=len(orders)
    if not np.array_equal(yall[val],y) or R!=opt.repeats or not {5,100}.issubset(set(shots.tolist())):
        raise ValueError('Prior labels/shots/repeats mismatch')
    flat=np.r_[refs.ravel(),vals.ravel(),pools.ravel()]
    if not np.array_equal(np.sort(flat),np.arange(len(yall))):raise ValueError('Prior partition invalid')
    for c in range(C):
        if not all(np.all(yall[x[c]]==c) for x in [refs,vals,pools]):raise ValueError('Class split mismatch')
        if not np.all(np.sort(orders[:,c,:],axis=1)==np.sort(pools[c])[None,:]):
            raise ValueError('Prior support orders mismatch')
    with np.load(meta['feature_cache'],allow_pickle=False) as z:
        if not np.array_equal(z['train_y'],yall):raise ValueError('Feature labels mismatch')
        raw=unit(z['train'].astype(np.float32))
    root=Path(opt.attribute_cache)
    words=[s.strip() for s in (root/'vocab/laion.txt').read_text(encoding='utf-8').splitlines() if s.strip()][-opt.vocab_size:]
    key=hashlib.sha256(('ViT-B/16-fp32-v1\n'+'\n'.join(words)).encode()).hexdigest()[:16]
    with np.load(root/f'dictionary_{key}.npz',allow_pickle=False) as z:D,mt=z['D'],z['mu_t']
    mi=torch.load(root/'means/clip_ViT-B-16_image.pt',map_location='cpu',weights_only=True).float().reshape(-1).numpy()
    centered=unit(raw-mi)
    key=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+centered.tobytes()+
         json.dumps([fp,opt.penalty,opt.max_iter,opt.tol,opt.decomp_batch,'s1-full-v1']).encode()).hexdigest()[:24]
    if Path(meta['attribute_cache']).name!=key or Path(meta['feature_cache']).stem!=fp:
        raise ValueError('S1-A cache identity mismatch')
    print('Reading S1-A sparse cache without solving:',meta['attribute_cache'],flush=True)
    W=read_cache(Path(meta['attribute_cache']),len(yall),len(D),opt.decomp_batch,opt.tol)
    A,recon=normalize_coeff(W,D);del W
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    T=[torch.as_tensor(x,dtype=torch.float32,device=dev) for x in (raw[val],centered[val],recon[val],A[val].toarray())]
    def scores(ids):
        q=make_mean(A,ids);b,p2=attr_bank(q,D)
        banks=(unit(make_mean(raw,ids)),unit(make_mean(centered,ids)),p2,b)
        with torch.inference_mode():
            return {m:(x@torch.as_tensor(p,dtype=torch.float32,device=dev).T).cpu().numpy() for m,x,p in zip(METHODS,T,banks)}
    ref=scores(refs);rd={m:group_readout(s,y,base) for m,s in ref.items()}
    with np.load(src/'reference.npz',allow_pickle=False) as z:
        for m in METHODS:
            np.testing.assert_allclose(ref[m],z[f'{m}_scores'],atol=3e-6,rtol=2e-5)
            if not np.array_equal(rd[m]['pred'],z[f'{m}_pred']):raise ValueError('Reference prediction mismatch')
    print('S1-A reference reproduced',flush=True)
    with np.load(src/'paired_queries.npz',allow_pickle=False) as z:
        if not np.array_equal(z['y'],y) or not np.array_equal(z['val_index'],val) or not np.array_equal(z['shots'],shots):
            raise ValueError('Prior query order mismatch')
        old={k:{m:z[f'{m}_pred'][np.flatnonzero(shots==k)[0]] for m in METHODS} for k in [5,100]}
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    group=base[y];masks={'all':np.ones(n,bool),'base':group,'novel':~group}
    np.savez_compressed(out/'split_indices.npz',reference=refs,validation=vals,support_pool=pools,
                       support_orders=orders,val_y=y,base_ids=base_ids,novel_ids=novel_ids)
    info=dict(source_dir=str(src),source_metadata=meta,base_ids=base_ids.tolist(),novel_ids=novel_ids.tolist(),
         conditions={'B0':[100,100],'B1':[5,5],'B2':[100,5],'B3':[5,100]},complete=False,
         note='Fixed candidate set; not actual incremental learning. Group comparisons use same queries, group sizes and supports. Negative fixed margin differs from dynamic classification; ties follow argmax. Reference is offline diagnostic only.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];per=[];pairrows=[];covrows=[]
    # Saved paired arrays: condition, method, repeat, query.
    keys=['pred','rival','own_pred','cross_rival','dynamic','within','cross','group_gap','true_score','own_top','cross_top']
    arr={k:np.empty((4,4,R,n),dtype=np.int16 if k in ('pred','rival','own_pred','cross_rival') else np.float32) for k in keys}
    # Fixed E2 reference rival for overall, within and cross competition.
    rk={'overall':rd['E2']['rival'],'within':rd['E2']['own_wrong'],'cross':rd['E2']['cross_rival']}
    dmarg=np.empty((4,3,R,n),np.float32);diarg=np.empty_like(dmarg);fm=np.empty_like(dmarg)
    ix=np.arange(n)
    for r in range(R):
        high=scores(orders[r,:,:100]);low=scores(orders[r,:,:5])
        for m in METHODS:
            for k,s in [(5,low[m]),(100,high[m])]:
                if not np.array_equal(s.argmax(1),old[k][m][r]):
                    raise ValueError(f'A reproduction failed: {m} K{k} repeat {r}')
        ss=[high,low,
            {m:np.where(base[None,:],high[m],low[m]) for m in METHODS},
            {m:np.where(base[None,:],low[m],high[m]) for m in METHODS}]
        for ci,cond in enumerate(CONDS):
            s=ss[ci]
            for mi,m in enumerate(METHODS):
                v=group_readout(s[m],y,base)
                np.testing.assert_allclose(v['dynamic'],np.minimum(v['within'],v['cross']),atol=2e-6)
                for k in keys:arr[k][ci,mi,r]=v[k]
                ok=v['pred']==y;own=v['own_pred']==y;other=base[v['pred']]!=group
                for name,mask in masks.items():
                    rows.append(dict(condition=cond,repeat=r,method=m,group=name,n=int(mask.sum()),
                        accuracy=100*stats(ok[mask]),within_only_accuracy=100*stats(own[mask]),
                        cross_group_error_pct=100*stats(other[mask]),
                        within_group_error_pct=100*stats((~ok&~other)[mask]),
                        lost_to_other_group_pct=100*stats((own&~ok)[mask]),
                        mean_dynamic_margin=stats(v['dynamic'][mask]),
                        mean_within_margin=stats(v['within'][mask]),mean_cross_margin=stats(v['cross'][mask]),
                        mean_group_gap=stats(v['group_gap'][mask]),mean_true_score=stats(v['true_score'][mask]),
                        mean_other_top=stats(v['cross_top'][mask]),tie_pct=100*stats(v['ties'][mask])))
                for c in range(C):
                    mask=y==c
                    per.append(dict(condition=cond,repeat=r,method=m,class_id=c,accuracy=100*stats(ok[mask]),
                                    cross_group_error_pct=100*stats(other[mask]),within_only_accuracy=100*stats(own[mask])))
            for j,(name,rv) in enumerate(rk.items()):
                refM=pair_margin(ref['E3'],y,rv);refS=pair_margin(ref['E2'],y,rv)
                curM=pair_margin(s['E3'],y,rv);curS=pair_margin(s['E2'],y,rv)
                dM=curM-refM;dI=(curS-curM)-(refS-refM)
                np.testing.assert_allclose(dM+dI,curS-refS,atol=2e-6,rtol=2e-4)
                dmarg[ci,j,r]=dM;diarg[ci,j,r]=dI;fm[ci,j,r]=curS
        # B2 base group uses B0 bank, novel group uses B1 bank, and conversely B3.
        for ci,ownbase,ownnovel in [(2,0,1),(3,1,0)]:
            for k in ['own_pred','within','true_score','own_top']:
                np.testing.assert_array_equal(arr[k][ci,:,r][:,group],arr[k][ownbase,:,r][:,group])
                np.testing.assert_array_equal(arr[k][ci,:,r][:,~group],arr[k][ownnovel,:,r][:,~group])
        # Controlled changes in competitor-group shots while own prototypes are identical.
        for new,oldci,name,mask in [(2,0,'base',group),(2,1,'novel',~group),(3,1,'base',group),(3,0,'novel',~group)]:
            for mi,m in enumerate(METHODS):
                a=arr['pred'][oldci,mi,r]==y;b=arr['pred'][new,mi,r]==y
                ca=arr['cross'][oldci,mi,r];cb=arr['cross'][new,mi,r]
                pairrows.append(dict(condition=CONDS[new],control=CONDS[oldci],group=name,method=m,repeat=r,
                    accuracy_change_pp=100*stats((b.astype(float)-a)[mask]),
                    harmed=int((a&~b&mask).sum()),rescued=int((~a&b&mask).sum()),
                    cross_margin_change=stats((cb-ca)[mask]),
                    competitor_max_score_change=stats((arr['cross_top'][new,mi,r]-arr['cross_top'][oldci,mi,r])[mask]),
                    cross_rival_changed_pct=100*stats((arr['cross_rival'][new,mi,r]!=arr['cross_rival'][oldci,mi,r])[mask])))
        print(f'Repeat {r+1}/{R}: A controls reproduced; '+', '.join(f'{c} E2={100*stats(arr["pred"][i,2,r]==y):.2f}' for i,c in enumerate(CONDS)),flush=True)
    # Covariance is computed across repetitions for each fixed query/pair.
    for ci,cond in enumerate(CONDS):
        for j,name in enumerate(rk):
            x=dmarg[ci,j].astype(np.float64);v=diarg[ci,j].astype(np.float64)
            vm=x.var(0,ddof=1);vi=v.var(0,ddof=1)
            cov=((x-x.mean(0))*(v-v.mean(0))).sum(0)/(R-1)
            vt=(x+v).var(0,ddof=1)
            np.testing.assert_allclose(vt,vm+vi+2*cov,atol=1e-10,rtol=1e-8)
            for gn,mask in masks.items():
                a,b,c,d=map(lambda a:stats(a[mask]),(vm,vi,cov,vt))
                covrows.append(dict(condition=cond,pair=name,group=gn,var_match=a,var_interaction=b,
                    cov_match_interaction=c,var_total=d,negative_cov_pct=100*stats(cov[mask]<0),
                    compensation_fraction=-2*c/(a+b) if a+b>0 else None,
                    opposite_sign_pct=100*stats((x[:,mask]*v[:,mask])<0),
                    mean_match_error=stats(x[:,mask]),mean_interaction_error=stats(v[:,mask]),
                    fixed_margin_mean=stats(fm[ci,j][:,mask])))
    summary=[]
    for ci,cond in enumerate(CONDS):
        for mi,m in enumerate(METHODS):
            for gn,mask in masks.items():
                rr=[q for q in rows if q['condition']==cond and q['method']==m and q['group']==gn]
                vals0=np.array([q['accuracy'] for q in rr])
                row=dict(condition=cond,method=m,group=gn,mean_accuracy=stats(vals0),std_accuracy=float(vals0.std(ddof=1)))
                for k in ('within_only_accuracy','cross_group_error_pct','within_group_error_pct','lost_to_other_group_pct','mean_dynamic_margin','mean_within_margin','mean_cross_margin','mean_group_gap','mean_true_score','mean_other_top','tie_pct'):
                    row[k]=stats([q[k] for q in rr])
                summary.append(row)
    # Paired advantage E2 vs E0, including imbalance-induced change relative to matched own shot.
    adv=[]
    for ci,cond in enumerate(CONDS):
        for gn,mask in masks.items():
            a=(arr['pred'][ci,2][:,mask]==y[mask]).mean(1)
            b=(arr['pred'][ci,0][:,mask]==y[mask]).mean(1)
            v=100*(a-b)
            adv.append(dict(condition=cond,group=gn,mean_gain_pp=stats(v),std_gain_pp=float(v.std(ddof=1)),min_gain_pp=float(v.min()),max_gain_pp=float(v.max()),positive_repeats=int((v>0).sum())))
    for name,data in [('trials',rows),('summary',summary),('per_class_trials',per),('paired_competitor_changes',pairrows),('margin_covariance',covrows),('attribute_advantage',adv)]:
        write_csv(out/(name+'.csv'),data)
    np.savez_compressed(out/'paired_queries.npz',conditions=CONDS,methods=METHODS,pair_types=list(rk),
         y=y,val_index=val,base_ids=base_ids,reference_rivals=np.stack(list(rk.values())),
         delta_match=dmarg,delta_interaction=diarg,fixed_margin=fm,**arr)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,reproduced_A=True)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='output/splice_stage2_s1b/cifar100')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif not a.source_dir:p.error('--source-dir required')
    else:run(a)
