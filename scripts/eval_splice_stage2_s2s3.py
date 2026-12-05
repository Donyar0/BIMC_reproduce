"""S2/S3: isolate candidate-set expansion and shot imbalance with fixed banks.
Read-only A/B caches. No training, new sparse solving, or official test scoring.
C0..C3 are B0..B3 with sequential class visibility.
Old score columns never change; this is competition, not parameter forgetting.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from eval_splice_stage2_s1b import read_cache, group_readout, group_top, METHODS
from eval_splice_stage2_s1a import unit, make_mean, attr_bank, classify, pair_margin, stats, write_csv

CONDS=('C0','C1','C2','C3')


def self_test():
    s=np.array([[.8,.4,.9,.1],[.3,.6,.2,.7],[.2,.1,.9,.3],[.1,.2,.3,.8]],np.float32)
    y=np.arange(4)
    p0,_,m0,_=classify(s[:2,:2],y[:2])
    p1,_,m1,_=classify(s,y)
    assert np.all(p0==y[:2]) and np.all(p1[:2]!=y[:2])
    assert np.all(m1[:2]<=m0)
    np.testing.assert_allclose(m1[:2],np.minimum(m0,s[np.arange(2),y[:2]]-s[:2,2:].max(1)))
    print('Fixed-column expansion / old-query monotonicity / margin identity: PASS')


def run(args):
    from eval_clip_failure import config,fingerprint
    from datasets.data_manager import DatasetManager
    from eval_attribute_foundation import normalize_coeff
    start=time.monotonic();bsrc=Path(args.source_dir)
    bmeta=json.loads((bsrc/'metadata.json').read_text())
    if not bmeta.get('complete') or not bmeta.get('reproduced_A'):
        raise ValueError('S1-B is incomplete or unverified')
    src=Path(bmeta['source_dir'])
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
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    if [len(t) for t in tasks]!=[60]+[5]*8 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Expected ordered 60+8x5 tasks')
    ends=np.cumsum([len(t) for t in tasks]);ns=len(ends)
    task_of=np.empty(C,dtype=int)
    for j,t in enumerate(tasks):task_of[t]=j
    birth=task_of[y]
    if bmeta['base_ids']!=base_ids.tolist() or bmeta['novel_ids']!=novel_ids.tolist():
        raise ValueError('A/B class groups mismatch')
    with np.load(bsrc/'split_indices.npz',allow_pickle=False) as z:
        for k,x in [('reference',refs),('validation',vals),('support_pool',pools),('support_orders',orders),('val_y',y)]:
            np.testing.assert_array_equal(z[k],x,err_msg='B split '+k)
    with np.load(bsrc/'paired_queries.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['y'],y);np.testing.assert_array_equal(z['val_index'],val)
        np.testing.assert_array_equal(z['conditions'],['B0','B1','B2','B3'])
        np.testing.assert_array_equal(z['methods'],METHODS)
        bpred=z['pred'].copy()
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    info=dict(source_B=str(bsrc),source_A=str(src),conditions={'C0':[100,100],'C1':[5,5],'C2':[100,5],'C3':[5,100]},
              task_classes=[x.tolist() for x in tasks],repeats=R,complete=False,
              note='All scores fixed across sessions. Full banks computed offline solely to emulate column visibility; unseen columns never participate in classification. Reference is offline only. No parameter forgetting claim; no formal FSCIL benchmark.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'split_indices.npz',reference=refs,validation=vals,support_pool=pools,
                       support_orders=orders,val_y=y,base_ids=base_ids,novel_ids=novel_ids)
    # Condition, method, repeat, session, query. Invisible queries are -1/NaN.
    shape=(4,4,R,ns,n)
    pred=np.full(shape,-1,np.int16);rival=np.full(shape,-1,np.int16)
    margin=np.full(shape,np.nan,np.float32)
    # Per-session E2 reference rivals: fixed within each query across trials,
    # not necessarily the same rival across sessions.
    refs_riv=np.full((ns,n),-1,np.int16);refs_cross=np.full_like(refs_riv,-1)
    ref_m=np.full((ns,n),np.nan,np.float32);ref_cross_m=np.full_like(ref_m,np.nan)
    for t,end in enumerate(ends):
        idx=np.flatnonzero(birth<=t);yy=y[idx]
        _,rv,ma,_=classify(ref['E2'][idx,:end],yy)
        refs_riv[t,idx]=rv;ref_m[t,idx]=ma
        if t:
            b=base[yy]
            cross=np.where(b,group_top(ref['E2'][idx,:end],np.arange(60,end))[0],
                               group_top(ref['E2'][idx,:end],np.arange(60))[0])
            refs_cross[t,idx]=cross
            ref_cross_m[t,idx]=pair_margin(ref['E2'][idx,:end],yy,cross)
    # Fixed pair errors for overall and base-vs-novel reference competitor.
    dmarg=np.full((4,2,R,ns,n),np.nan,np.float32);diarg=np.full_like(dmarg,np.nan)
    rows=[];cohorts=[];trans=[];competition=[];covrows=[];paired=[]
    ix=np.arange(n)
    for r in range(R):
        high=scores(orders[r,:,:100]);low=scores(orders[r,:,:5])
        for m in METHODS:
            for k,s in [(5,low[m]),(100,high[m])]:
                np.testing.assert_array_equal(s.argmax(1),old[k][m][r],err_msg='A control mismatch')
        ss=[high,low,{m:np.where(base[None,:],high[m],low[m]) for m in METHODS},
                     {m:np.where(base[None,:],low[m],high[m]) for m in METHODS}]
        for ci,cond in enumerate(CONDS):
            for mi,m in enumerate(METHODS):
                full=ss[ci][m]
                np.testing.assert_array_equal(full.argmax(1),bpred[ci,mi,r],err_msg='B endpoint mismatch')
                for t,end in enumerate(ends):
                    idx=np.flatnonzero(birth<=t);yy=y[idx];s=full[idx,:end]
                    pr,rv,ma,ti=classify(s,yy)
                    pred[ci,mi,r,t,idx]=pr;rival[ci,mi,r,t,idx]=rv;margin[ci,mi,r,t,idx]=ma
                    ok=pr==yy;g=base[yy];other=base[pr]!=g
                    own=np.ones(len(idx),bool);cross=np.full(len(idx),np.nan,np.float32)
                    if t:
                        v=group_readout(s,yy,base[:end])
                        own=v['own_pred']==yy;cross=v['cross']
                        np.testing.assert_allclose(ma,np.minimum(v['within'],v['cross']),atol=2e-6)
                    else:own=ok.copy()
                    masks={'all':np.ones(len(idx),bool),'base':g,'novel':~g,'current':birth[idx]==t,'previous':birth[idx]<t}
                    for name,mask in masks.items():
                        if not mask.any():continue
                        rows.append(dict(condition=cond,method=m,repeat=r,session=t,group=name,n=int(mask.sum()),
                            accuracy=100*stats(ok[mask]),within_only_accuracy=100*stats(own[mask]),
                            cross_group_error_pct=100*stats(other[mask]),lost_to_other_group_pct=100*stats((own&~ok)[mask]),
                            mean_dynamic_margin=stats(ma[mask]),mean_cross_margin=stats(cross[mask]) if t else None,
                            mean_true_score=stats(s[np.arange(len(yy)),yy][mask]),ties_pct=100*stats(ti[mask])))
                    for cohort in range(t+1):
                        mask=birth[idx]==cohort
                        cohorts.append(dict(condition=cond,method=m,repeat=r,session=t,cohort=cohort,n=int(mask.sum()),
                            accuracy=100*stats(ok[mask]),cross_group_error_pct=100*stats(other[mask]),
                            mean_margin=stats(ma[mask]),mean_cross_margin=stats(cross[mask]) if t else None))
                    if t:
                        oldidx=np.flatnonzero(birth<t);prev=pred[ci,mi,r,t-1,oldidx];now=pred[ci,mi,r,t,oldidx]
                        oldy=y[oldidx];p0=prev==oldy;p1=now==oldy
                        if (p1&~p0).any():raise AssertionError('Fixed old score columns cannot rescue an old query')
                        oldm=margin[ci,mi,r,t-1,oldidx];newm=margin[ci,mi,r,t,oldidx]
                        if (newm>oldm+1e-6).any():raise AssertionError('Old query margin increased')
                        newcomer=task_of[now]==t
                        if np.any(p0&~p1&~newcomer):raise AssertionError('Lost old correct prediction not taken by newcomer')
                        newmax=full[oldidx,ends[t-1]:end].max(1)
                        newmargin=full[oldidx,oldy]-newmax
                        np.testing.assert_allclose(newm,np.minimum(oldm,newmargin),atol=2e-6)
                        for name,mask in [('all_old',np.ones(len(oldidx),bool)),('base',base[oldy]),('previous_novel',~base[oldy])]:
                            if not mask.any():continue
                            lost=p0&~p1&mask
                            trans.append(dict(condition=cond,method=m,repeat=r,session=t,group=name,n=int(mask.sum()),
                                previous_correct=int((p0&mask).sum()),lost_count=int(lost.sum()),
                                loss_pp=100*stats(lost[mask]),conditional_loss_pct=100*lost.sum()/max(1,(p0&mask).sum()),
                                mean_margin_change=stats((newm-oldm)[mask]),mean_newcomer_margin=stats(newmargin[mask])))
                        # Newly arriving queries: identify whether errors go to base, previous novel, or same session.
                        cur=birth[idx]==t;wrong=~ok
                        competition.append(dict(condition=cond,method=m,repeat=r,session=t,n=int(cur.sum()),
                            new_accuracy=100*stats(ok[cur]),new_to_base_pct=100*stats((wrong&base[pr])[cur]),
                            new_to_previous_novel_pct=100*stats((wrong&(~base[pr])&(task_of[pr]<t))[cur]),
                            new_to_same_session_pct=100*stats((wrong&(task_of[pr]==t))[cur])))
            for t,end in enumerate(ends):
                idx=np.flatnonzero(birth<=t);yy=y[idx]
                for j,rvtable in enumerate([refs_riv,refs_cross]):
                    if j and t==0:continue
                    rv=rvtable[t,idx]
                    refS=pair_margin(ref['E2'][idx,:end],yy,rv);refM=pair_margin(ref['E3'][idx,:end],yy,rv)
                    curS=pair_margin(ss[ci]['E2'][idx,:end],yy,rv);curM=pair_margin(ss[ci]['E3'][idx,:end],yy,rv)
                    dM=curM-refM;dI=(curS-curM)-(refS-refM)
                    np.testing.assert_allclose(dM+dI,curS-refS,atol=2e-6,rtol=2e-4)
                    dmarg[ci,j,r,t,idx]=dM;diarg[ci,j,r,t,idx]=dI
        print(f'Repeat {r+1}/{R}: C endpoints match B; fixed-column invariants passed',flush=True)
    np.testing.assert_array_equal(pred[:,:,:,ns-1,:],bpred)
    # Within-own-shot contrast: same target cohort and target prototypes;
    # measure competitor-shot effect at birth and later, not changing cohort composition.
    for ci,control,gname,gm in [(2,0,'base',base[y]),(2,1,'novel',~base[y]),(3,1,'base',base[y]),(3,0,'novel',~base[y])]:
        for mi,m in enumerate(METHODS):
            for r in range(R):
                for cohort in range(ns):
                    mask=(birth==cohort)&gm
                    if not mask.any():continue
                    def contrast(t):
                        a=(pred[ci,mi,r,t,mask]==y[mask]).astype(float)
                        b=(pred[control,mi,r,t,mask]==y[mask]).astype(float)
                        return 100*stats(a-b)
                    initial=contrast(cohort)
                    for t in range(cohort,ns):
                        effect=contrast(t)
                        paired.append(dict(condition=CONDS[ci],control=CONDS[control],method=m,repeat=r,
                            group=gname,cohort=cohort,session=t,competitor_effect_pp=effect,
                            effect_at_birth_pp=initial,change_since_birth_pp=effect-initial,
                            margin_effect=stats(margin[ci,mi,r,t,mask]-margin[control,mi,r,t,mask])))
    # Decompose random variation and mean shift separately, holding rival fixed within session.
    for ci,cond in enumerate(CONDS):
        for t in range(ns):
            idx=np.flatnonzero(birth<=t)
            for j,name in enumerate(['overall_reference_rival','cross_reference_rival']):
                if j and t==0:continue
                x=dmarg[ci,j,:,t][:,idx].astype(np.float64);v=diarg[ci,j,:,t][:,idx].astype(np.float64)
                vm=x.var(0,ddof=1);vi=v.var(0,ddof=1);cv=((x-x.mean(0))*(v-v.mean(0))).sum(0)/(R-1);vt=(x+v).var(0,ddof=1)
                np.testing.assert_allclose(vt,vm+vi+2*cv,atol=1e-10,rtol=1e-8)
                for g,mask in [('all',np.ones(len(idx),bool)),('base',base[y[idx]]),('novel',~base[y[idx]]),('current',birth[idx]==t)]:
                    if not mask.any():continue
                    a,b,c,d=[stats(z[mask]) for z in (vm,vi,cv,vt)]
                    bias=(x+v).mean(0)[mask]
                    covrows.append(dict(condition=cond,session=t,pair=name,group=g,n_queries=int(mask.sum()),
                        var_match=a,var_interaction=b,cov_match_interaction=c,var_total=d,
                        compensation_fraction=-2*c/(a+b) if a+b>0 else None,negative_cov_pct=100*stats(cv[mask]<0),
                        mean_match_error=stats(x[:,mask]),mean_interaction_error=stats(v[:,mask]),mean_total_error=stats(bias),
                        mean_squared_bias=stats(bias**2),mean_error_mse=stats((x[:,mask]+v[:,mask])**2)))
    def aggregate(data,keys):
        groups={}
        for row in data:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
        result=[]
        for k,rr in groups.items():
            a=dict(zip(keys,k))
            for f in rr[0]:
                if f in keys or f=='repeat':continue
                v=[z[f] for z in rr if z[f] is not None]
                a[f]=stats(v) if v else None
                if f in ['accuracy','new_accuracy','competitor_effect_pp','change_since_birth_pp','loss_pp'] and len(v)>1:
                    a[f+'_std']=float(np.std(v,ddof=1))
            result.append(a)
        return result
    for fname,data,keys in [
        ('session',rows,['condition','method','session','group']),
        ('cohort',cohorts,['condition','method','session','cohort']),
        ('transition',trans,['condition','method','session','group']),
        ('new_class_errors',competition,['condition','method','session']),
        ('paired_competitor_effect',paired,['condition','control','method','group','cohort','session'])]:
        write_csv(out/(fname+'_trials.csv'),data);write_csv(out/(fname+'_summary.csv'),aggregate(data,keys))
    write_csv(out/'margin_covariance.csv',covrows)
    np.savez_compressed(out/'paired_queries.npz',conditions=CONDS,methods=METHODS,y=y,val_index=val,task_of=task_of,
        pred=pred,rival=rival,margin=margin,reference_rivals=refs_riv,reference_cross_rivals=refs_cross,
        reference_margin=ref_m,reference_cross_margin=ref_cross_m,delta_match=dmarg,delta_interaction=diarg)
    info.update(complete=True,reproduced_A_B=True,elapsed_seconds=time.monotonic()-start)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='output/splice_stage2_s2s3/cifar100')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif not a.source_dir:p.error('--source-dir must point to completed B run')
    else:run(a)
