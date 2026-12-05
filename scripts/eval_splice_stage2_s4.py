"""S4 final mechanism diagnostic: prototype radial attenuation, orthogonal error,
and competitor switching. Read-only A/B/C caches; no training or new sparse solve.
Oracle score interventions use 200-shot reference directions for diagnosis only.
Compare E0/E1/E2, not a deployable method or an official FSCIL benchmark.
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
METH=('E0','E1','E2')


def parts(s,ref,p,pref):
    gamma=(p*pref).sum(1)
    e=p-gamma[:,None]*pref
    np.testing.assert_allclose((e*pref).sum(1),0,atol=3e-6)
    np.testing.assert_allclose((e*e).sum(1)+gamma**2,1,atol=5e-6)
    radial=(gamma[None,:]-1)*ref
    orth=s-gamma[None,:]*ref
    np.testing.assert_allclose(radial+orth,s-ref,atol=2e-6,rtol=2e-4)
    return gamma,e,radial,orth


def switch_change(low,high,ids):
    """High-minus-low competitor max, anchored at low-shot winner."""
    j0,lmax=group_top(low,ids);j1,hmax=group_top(high,ids)
    i=np.arange(len(low))
    fixed=high[i,j0]-low[i,j0]
    switch=hmax-high[i,j0]
    total=hmax-lmax
    np.testing.assert_allclose(fixed+switch,total,atol=2e-6)
    if np.any(switch < -1e-7):raise AssertionError('Negative switch premium')
    return j0,j1,fixed,switch,total


def self_test():
    rng=np.random.default_rng(7)
    p=unit(rng.normal(size=(4,8)).astype(np.float32))
    r=unit(rng.normal(size=(4,8)).astype(np.float32))
    x=unit(rng.normal(size=(12,8)).astype(np.float32))
    s=x@p.T;ref=x@r.T
    g,e,a,b=parts(s,ref,p,r)
    np.testing.assert_allclose(b,x@e.T,atol=2e-6)
    np.testing.assert_allclose(s-a-b,ref,atol=2e-6)
    low=np.array([[.7,.5,.2],[.1,.4,.5]],np.float32)
    high=np.array([[.8,.9,.3],[.1,.6,.55]],np.float32)
    j0,j1,f,w,total=switch_change(low,high,np.array([1,2]))
    np.testing.assert_allclose(f+w,total,atol=1e-6)
    print('Unit-direction decomposition / oracle identity / competitor switch identity: PASS')


def run(args):
    from eval_clip_failure import config,fingerprint
    from datasets.data_manager import DatasetManager
    from eval_attribute_foundation import normalize_coeff
    start=time.monotonic();csrc=Path(args.source_dir)
    cmeta=json.loads((csrc/'metadata.json').read_text())
    if not cmeta.get('complete') or not cmeta.get('reproduced_A_B'):
        raise ValueError('S2/S3 incomplete or unverified')
    bsrc=Path(cmeta['source_B'])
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
    def scores(ids,return_banks=False):
        q=make_mean(A,ids);b,p2=attr_bank(q,D)
        banks=(unit(make_mean(raw,ids)),unit(make_mean(centered,ids)),p2,b)
        with torch.inference_mode():
            score={m:(x@torch.as_tensor(p,dtype=torch.float32,device=dev).T).cpu().numpy() for m,x,p in zip(METHODS,T,banks)}
        return (score,dict(zip(METHODS,banks))) if return_banks else score
    ref,refbank=scores(refs,True);rd={m:group_readout(s,y,base) for m,s in ref.items()}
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
    if cmeta['source_A']!=str(src) or cmeta['task_classes']!=[x.tolist() for x in tasks]:
        raise ValueError('C source or task order mismatch')
    with np.load(csrc/'paired_queries.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['y'],y);np.testing.assert_array_equal(z['val_index'],val)
        np.testing.assert_array_equal(z['conditions'],CONDS);np.testing.assert_array_equal(z['methods'],METHODS)
        cpred=z['pred'].copy()
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    info=dict(source_C=str(csrc),source_B=str(bsrc),source_A=str(src),complete=False,
        conditions={'C0':[100,100],'C1':[5,5],'C2':[100,5],'C3':[5,100]},
        note='Oracle scores use independent reference directions and may not be unit cosine scores after one component is removed. No renormalization. All interventions are offline and not usable FSCIL methods. Fixed reference rivals and low-shot dynamic rivals are distinct. Results from one fixed split are exploratory.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    rows=[];geometry=[];pairrows=[];interventions=[];switchrows=[]
    # Final-session and all visible-session paired effects. Query-level values
    # retained for C2 at the final session, including signed terms.
    ix=np.arange(n);group=base[y];npair={}
    for r in range(R):
        high,hbank=scores(orders[r,:,:100],True)
        low,lbank=scores(orders[r,:,:5],True)
        for m in METHODS:
            for k,s in [(5,low[m]),(100,high[m])]:
                np.testing.assert_array_equal(s.argmax(1),old[k][m][r],err_msg='A mismatch')
        for m in METH:
            gh,eh,ah,bh=parts(high[m],ref[m],hbank[m],refbank[m])
            gl,el,al,bl=parts(low[m],ref[m],lbank[m],refbank[m])
            mi=METHODS.index(m)
            # Independently check orthogonal score formula in feature space.
            q=T[mi].detach().cpu().numpy()
            np.testing.assert_allclose(q[:32]@eh.T,bh[:32],atol=3e-6,rtol=2e-4)
            np.testing.assert_allclose(q[:32]@el.T,bl[:32],atol=3e-6,rtol=2e-4)
            for shot,g,e,aa,bb in [(100,gh,eh,ah,bh),(5,gl,el,al,bl)]:
                for c in range(C):
                    mask=y==c
                    geometry.append(dict(method=m,repeat=r,shot=shot,class_id=c,group='base' if base[c] else 'novel',
                        gamma=float(g[c]),direction_error=float(1-g[c]),orthogonal_norm=float(np.linalg.norm(e[c])),
                        mean_reference_true_score=stats(ref[m][mask,c]),mean_radial_true_error=stats(aa[mask,c]),
                        mean_orthogonal_true_error=stats(bb[mask,c])))
            for ci,cond in enumerate(CONDS):
                rich=np.ones(C,bool) if ci==0 else np.zeros(C,bool) if ci==1 else base if ci==2 else ~base
                full=np.where(rich[None,:],high[m],low[m])
                a=np.where(rich[None,:],ah,al);b=np.where(rich[None,:],bh,bl)
                np.testing.assert_allclose(full-a-b,ref[m],atol=2e-6,rtol=2e-4)
                np.testing.assert_array_equal(full.argmax(1),bpred[ci,mi,r])
                for t,end in enumerate(ends):
                    idx=np.flatnonzero(birth<=t);yy=y[idx];s=full[idx,:end];sr=ref[m][idx,:end]
                    aa=a[idx,:end];bb=b[idx,:end]
                    p,rv,ma,_=classify(s,yy);pr,j0,mr,_=classify(sr,yy)
                    np.testing.assert_array_equal(p,cpred[ci,mi,r,t,idx],err_msg='C endpoint/session mismatch')
                    ok=p==yy;g=base[yy]
                    masks={'all':np.ones(len(idx),bool),'base':g,'novel':~g,'current':birth[idx]==t}
                    rivals={'overall':j0}
                    if t:
                        rivals['cross']=np.where(g,group_top(sr,np.arange(60,end))[0],
                                                  group_top(sr,np.arange(60))[0])
                    for kind,j in rivals.items():
                        ar=pair_margin(aa,yy,j);bo=pair_margin(bb,yy,j)
                        actual=pair_margin(s,yy,j)-pair_margin(sr,yy,j)
                        np.testing.assert_allclose(ar+bo,actual,atol=2e-6,rtol=2e-4)
                        for gn,mask in masks.items():
                            if not mask.any():continue
                            for subset,submask in [('all',mask),('reference_correct',mask&(pr==yy)),('harmed',mask&(pr==yy)&~ok)]:
                                if not submask.any():continue
                                pairrows.append(dict(condition=cond,method=m,repeat=r,session=t,pair=kind,group=gn,subset=subset,
                                  n=int(submask.sum()),radial_margin_change=stats(ar[submask]),orthogonal_margin_change=stats(bo[submask]),
                                  total_margin_change=stats(actual[submask]),radial_abs=stats(np.abs(ar[submask])),
                                  orthogonal_abs=stats(np.abs(bo[submask])),both_negative_pct=100*stats(((ar<0)&(bo<0))[submask]),
                                  opposite_sign_pct=100*stats((ar*bo<0)[submask])))
                    # Record oracle removing one signed component; remove in all classes
                    # and separately in the low-shot group (where present).
                    variants={'original':s,'remove_radial_all':s-aa,'remove_orthogonal_all':s-bb,'reference_all':sr}
                    if (~rich[:end]).any() and rich[:end].any():
                        mask=(~rich[:end])[None,:]
                        variants.update(remove_radial_low=s-aa*mask,remove_orthogonal_low=s-bb*mask,
                                        reference_low=s-(aa+bb)*mask)
                    for name,sc in variants.items():
                        pp,_,mm,_=classify(sc,yy);good=pp==yy;other=base[pp]!=g
                        for gn,mask in masks.items():
                            if not mask.any():continue
                            interventions.append(dict(condition=cond,method=m,repeat=r,session=t,intervention=name,group=gn,
                                n=int(mask.sum()),accuracy=100*stats(good[mask]),
                                change_pp=100*stats((good.astype(float)-ok)[mask]),
                                cross_group_error_pct=100*stats(other[mask]),mean_margin=stats(mm[mask]),
                                harmed=int((ok&~good&mask).sum()),rescued=int((~ok&good&mask).sum())))
                    if ci==2 and t==ns-1:
                        j=rivals['cross']
                        vals0=dict(radial=pair_margin(aa,yy,j),orthogonal=pair_margin(bb,yy,j),
                                   actual=pair_margin(s,yy,j)-pair_margin(sr,yy,j),original_pred=p,
                                   reference_pred=pr,reference_rival=j)
                        for k,v in vals0.items():npair.setdefault(f'{m}_{k}',[]).append(v)
            # Controlled B1->B2 (novel queries) and B1->B3 (base queries):
            # keep target group scores unchanged; only replace competitor columns.
            # Decompose competitor increase at low-shot winner, plus switching.
            for t,end in enumerate(ends):
                if t==0:continue
                for gn,mask,ids in [('novel',(~group)&(birth<=t),np.arange(60)),
                                   ('base',group,np.arange(60,end))]:
                    idx=np.flatnonzero(mask);yy=y[idx]
                    j0,j1,f,sw,total=switch_change(low[m][idx,:end],high[m][idx,:end],ids)
                    i=np.arange(len(idx))
                    dr=(ah-al)[idx,j0];do=(bh-bl)[idx,j0]
                    np.testing.assert_allclose(dr+do,f,atol=2e-6,rtol=2e-4)
                    mixed=low[m][idx,:end].copy();mixed[:,ids]=high[m][idx][:,ids]
                    before=low[m][idx,:end].argmax(1)==yy;after=mixed.argmax(1)==yy
                    own_ids=np.arange(60,end) if gn=='novel' else np.arange(60)
                    own=group_top(low[m][idx,:end],own_ids)[0]==yy
                    for name,sub in [('all',np.ones(len(idx),bool)),('own_correct',own),('harmed',before&~after),('rescued',~before&after)]:
                        if not sub.any():continue
                        switchrows.append(dict(method=m,repeat=r,session=t,group=gn,subset=name,n=int(sub.sum()),
                            competitor_radial_change=stats(dr[sub]),competitor_orthogonal_change=stats(do[sub]),
                            fixed_competitor_change=stats(f[sub]),switch_premium=stats(sw[sub]),
                            max_competitor_change=stats(total[sub]),rival_switch_pct=100*stats((j0!=j1)[sub]),
                            accuracy_change_pp=100*stats((after.astype(float)-before)[sub])))
                    if t==ns-1:
                        for k,v in dict(index=idx,radial=dr,orthogonal=do,fixed=f,switch=sw,total=total,
                                        old_rival=j0,new_rival=j1,before=before,after=after).items():
                            npair.setdefault(f'{m}_{gn}_switch_{k}',[]).append(v)
        print(f'Repeat {r+1}/{R}: A/B/C controls and signed decomposition identities passed',flush=True)

    def aggregate(data,keys):
        groups={}
        for row in data:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
        result=[]
        for k,rr in groups.items():
            a=dict(zip(keys,k));a['n_repeats']=len(rr)
            for f in rr[0]:
                if f in keys or f=='repeat':continue
                v=[z[f] for z in rr if z[f] is not None]
                a[f]=stats(v) if v else None
                if f in ['accuracy','change_pp','accuracy_change_pp','radial_margin_change','orthogonal_margin_change','max_competitor_change','switch_premium'] and len(v)>1:
                    a[f+'_std']=float(np.std(v,ddof=1))
            result.append(a)
        return result
    for fname,data,keys in [
        ('geometry',geometry,['method','shot','group','class_id']),
        ('fixed_margin',pairrows,['condition','method','session','pair','group','subset']),
        ('oracle_intervention',interventions,['condition','method','session','intervention','group']),
        ('competitor_switch',switchrows,['method','session','group','subset'])]:
        write_csv(out/(fname+'_trials.csv'),data)
        write_csv(out/(fname+'_summary.csv'),aggregate(data,keys))
    np.savez_compressed(out/'paired_final_queries.npz',y=y,val_index=val,**{k:np.stack(v) for k,v in npair.items()})
    info.update(complete=True,reproduced_A_B_C=True,elapsed_seconds=time.monotonic()-start)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='output/splice_stage2_s4/cifar100')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    elif not a.source_dir:p.error('--source-dir must point to completed S2/S3 run')
    else:run(a)
