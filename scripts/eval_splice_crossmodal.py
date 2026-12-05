"""Cache-only cross-modal reconstruction diagnostics on a completed SpLiCE run.
No encoder, training, sparse optimization, or official test access.
Compare original vs unit-restored vs radius-restored image/text features.
Track fixed original rival margin and current hardest rival separately.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import scipy.sparse as sp
import torch


def unit(x):
    n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(n).all() or (n<=1e-12).any():
        raise ValueError('Nonfinite or zero direction')
    return x/n


def reconstruct(raw,mean,r):
    radius=np.linalg.norm(raw-mean,axis=1,keepdims=True)
    return unit(r+mean),unit(radius*r+mean),radius[:,0]


def read_coeff(root,kind,n,k,batch):
    chunks=[];gaps=[]
    for begin in range(0,n,batch):
        p=root/f'{kind}_{begin:07d}.npz';q=p.with_suffix('.json')
        if not p.exists() or not q.exists():
            raise FileNotFoundError(f'Missing previous decomposition {p} or {q}; no recomputation performed')
        w=sp.load_npz(p).tocsr();w.eliminate_zeros()
        g=np.asarray(json.loads(q.read_text())['gap'])
        if w.shape!=(min(batch,n-begin),k) or g.shape!=(w.shape[0],):
            raise ValueError(f'Cache shape mismatch: {p}')
        if not np.isfinite(w.data).all() or (w.data<0).any() or not np.isfinite(g).all():
            raise ValueError(f'Invalid coefficients or gaps: {p}')
        chunks.append(w);gaps.append(g)
    return sp.vstack(chunks,format='csr'),np.concatenate(gaps)


def write(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def check_previous(src,name,s,y):
    with np.load(src/(name+'.npz'),allow_pickle=False) as z:
        if not np.array_equal(z['y'],y) or not z['valid'].all():
            raise ValueError(f'Prior label/coverage mismatch: {name}')
        np.testing.assert_allclose(s,z['scores'],atol=3e-6,rtol=2e-5,err_msg=name)
        if not np.array_equal(s.argmax(1),z['pred']):
            raise ValueError(f'Prior predictions differ: {name}')
    print('Reproduced:',name,flush=True)


def rivals(s,y):
    other=s.copy();other[np.arange(len(y)),y]=-np.inf
    return other.argmax(1)


def error_terms(x,t,x1,t1,y,rival):
    i=np.arange(len(y))
    d=t[y]-t[rival];dt=(t1[y]-t1[rival])-d;dx=x1-x
    a=(dx*d).sum(1);b=(x*dt).sum(1);c=(dx*dt).sum(1)
    direct=(x1*t1[y]).sum(1)-(x1*t1[rival]).sum(1)-((x*t[y]).sum(1)-(x*t[rival]).sum(1))
    np.testing.assert_allclose(a+b+c,direct,atol=3e-6,rtol=2e-5)
    return a,b,c


def run(args):
    src=Path(args.source_dir)
    meta=json.loads((src/'metadata.json').read_text())
    if not meta.get('complete'):
        raise ValueError('Previous diagnostic run is not complete')
    opts=meta['args'];C=meta['n_classes']
    with np.load(src/'split_indices.npz',allow_pickle=False) as z:
        si,vi,ys,y=[z[k] for k in ('support_index','val_index','support_y','val_y')]
    if len(np.intersect1d(si,vi)) or len(np.unique(np.r_[si,vi]))!=len(si)+len(vi):
        raise ValueError('Prior split invalid')
    idx=np.sort(np.r_[si,vi]);iv=np.searchsorted(idx,vi);isup=np.searchsorted(idx,si)
    labels=np.empty(len(idx),dtype=np.int64);labels[iv]=y;labels[isup]=ys
    with np.load(meta['feature_cache'],allow_pickle=False) as z:
        if 'train' in z.files:
            if not np.array_equal(z['train_y'][idx],labels):
                raise ValueError('Original feature labels mismatch')
            raw=unit(z['train'][idx].astype(np.float32))
        else:
            if not np.array_equal(z['indices'],idx) or not np.array_equal(z['labels'],labels):
                raise ValueError('Subset feature ordering mismatch')
            raw=unit(z['image'].astype(np.float32))
        t=unit(z['text'].astype(np.float32))
    if len(t)!=C:raise ValueError('Text bank class count mismatch')
    root=Path(opts['attribute_cache'])
    words=[x.strip() for x in (root/'vocab/laion.txt').read_text(encoding='utf-8').splitlines() if x.strip()][-opts['vocab_size']:]
    key=hashlib.sha256(('ViT-B/16-fp32-v1\n'+'\n'.join(words)).encode()).hexdigest()[:16]
    with np.load(root/('dictionary_'+key+'.npz'),allow_pickle=False) as z:
        D,mt=z['D'],z['mu_t']
    mi=torch.load(root/'means/clip_ViT-B-16_image.pt',map_location='cpu',weights_only=True).float().reshape(-1).numpy()
    xc=unit(raw-mi);tc=unit(t-mt);x=raw[iv]
    check_previous(src,'E0_T_base_',x@t.T,y)
    check_previous(src,'E1_T_base_',xc[iv]@tc.T,y)
    # Oracle: exact inverse of center+unit, independent of sparse reconstruction.
    _,oracle_i,_=reconstruct(raw,mi,xc);_,oracle_t,_=reconstruct(t,mt,tc)
    np.testing.assert_allclose(oracle_i,raw,atol=2e-6,rtol=2e-5)
    np.testing.assert_allclose(oracle_t,t,atol=2e-6,rtol=2e-5)
    out=Path(args.output)/meta['dataset']/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    base=x@t.T;i=np.arange(len(y));r0=rivals(base,y);base_pred=base.argmax(1)
    bm=base[i,y]-base[i,r0];ok0=base_pred==y
    rows=[];per=[];rec=[];terms=[]
    for p in opts['penalties']:
        if p not in (.05,.025):continue
        cache=Path(meta['diagnostic_cache'])
        def load(kind,n,iterations,tol):
            folder=cache/f'{kind}_p{p:g}_i{iterations}_tol{tol:g}_b{opts["decomp_batch"]}'
            w,g=read_coeff(folder,kind,n,len(D),opts['decomp_batch'])
            if (g>tol).any():raise ValueError(f'Previous solve did not meet threshold: {folder}')
            if (np.diff(w.indptr)==0).any():raise ValueError(f'Zero reconstruction rows: {folder}')
            return unit(np.asarray(w@D)),g
        ri,gi=load('image',len(raw),opts['image_iter'],opts['image_tol'])
        rt,gt=load('text',C,opts['text_iter'],opts['text_tol'])
        ui,ai,rad_i=reconstruct(raw,mi,ri);ut,at,rad_t=reconstruct(t,mt,rt)
        check_previous(src,f'E2_T_{p}_refined',ri[iv]@rt.T,y)
        check_previous(src,f'RESTORED_T_{p}_refined',ui[iv]@ut.T,y)
        check_previous(src,f'RESTORED-IMAGE-RAW-TEXT_T_{p}_',ui[iv]@t.T,y)
        for name,rr,cc,uu,aa,rad,g in [('image',raw,xc,ui,ai,rad_i,gi),('text',t,tc,ut,at,rad_t,gt)]:
            rec.append(dict(penalty=p,modality=name,n=len(rr),radius_mean=float(rad.mean()),
                            radius_p05=float(np.quantile(rad,.05)),radius_p95=float(np.quantile(rad,.95)),
                            unit_restored_cos=float((rr*uu).sum(1).mean()),
                            radius_restored_cos=float((rr*aa).sum(1).mean()),gap_max=float(g.max())))
        def record(space,im,tx,xx,tt):
            s=xx@tt.T;pred=s.argmax(1);ok=pred==y;r=rivals(s,y)
            margin=s[i,y]-s[i,r];fixed=s[i,y]-s[i,r0]
            delta=fixed-bm
            row=dict(penalty=p,space=space,image=im,text=tx,accuracy=100*float(ok.mean()),
                     delta_acc_pp=100*float(ok.mean()-ok0.mean()),
                     harmed=int((ok0&~ok).sum()),rescued=int((~ok0&ok).sum()),
                     mean_margin=float(margin.mean()),mean_fixed_rival_margin=float(fixed.mean()),
                     mean_fixed_margin_change=float(delta.mean()),
                     rival_changed_pct=100*float((r!=r0).mean()),
                     original_correct_fixed_margin_flip=int((ok0&(fixed<0)).sum()),
                     n=len(y))
            rows.append(row);print(row,flush=True)
            for c in range(C):
                mask=y==c
                per.append(dict(penalty=p,space=space,image=im,text=tx,class_id=c,
                                class_name=meta['class_names'][c],accuracy=100*float(ok[mask].mean()),
                                mean_margin=float(margin[mask].mean()),mean_fixed_margin_change=float(delta[mask].mean())))
            np.savez_compressed(out/f'p{p:g}_{space}_{im}_{tx}.npz',scores=s,pred=pred,y=y,
                                val_index=vi,rival=r,original_rival=r0,margin=margin,
                                fixed_rival_margin=fixed,fixed_margin_change=delta)
        for im,xx in [('raw',x),('unit',ui[iv]),('radius',ai[iv])]:
            for tx,tt in [('raw',t),('unit',ut),('radius',at)]:
                record('original',im,tx,xx,tt)
        for im,xx in [('center',xc[iv]),('recon',ri[iv])]:
            for tx,tt in [('center',tc),('recon',rt)]:
                record('centered',im,tx,xx,tt)
        for scheme,xx,tt in [('unit',ui[iv],ut),('radius',ai[iv],at)]:
            a,b,c=error_terms(x,t,xx,tt,y,r0)
            full=xx@tt.T;ok=full.argmax(1)==y
            for group,mask in [('all',np.ones(len(y),bool)),('harmed',ok0&~ok),('rescued',~ok0&ok),('both_correct',ok0&ok),('both_wrong',~ok0&~ok)]:
                def avg(v):return float(v[mask].mean()) if mask.any() else None
                terms.append(dict(penalty=p,scheme=scheme,group=group,n=int(mask.sum()),
                                  image_error=avg(a),text_error=avg(b),interaction_error=avg(c),total_fixed_margin_change=avg(a+b+c)))
            np.savez_compressed(out/f'error_terms_p{p:g}_{scheme}.npz',image_error=a,text_error=b,
                                interaction_error=c,total=a+b+c,original_margin=bm,original_rival=r0,
                                original_correct=ok0,new_correct=ok,y=y,val_index=vi)
        write(out/'summary.csv',rows);write(out/'per_class.csv',per)
        write(out/'reconstruction.csv',rec);write(out/'margin_error_terms.csv',terms)
    if not rows:raise ValueError('No agreed penalty present in source')
    (out/'metadata.json').write_text(json.dumps(dict(source_dir=str(src),source_metadata=meta,complete=True,
       note='All comparisons use original validation indices. Fixed rival is original raw CLIP highest incorrect class; dynamic rival may change. Error terms are exact algebraic decomposition, not causal effects. Radius is original centered norm, not sparse reconstruction norm. Centered score changes vs raw also include coordinate change.'),indent=2))
    print('DONE:',out,flush=True)


def self_test():
    rng=np.random.default_rng(1)
    x=unit(rng.normal(size=(12,8)).astype(np.float32));t=unit(rng.normal(size=(3,8)).astype(np.float32))
    m=rng.normal(size=8).astype(np.float32)*.1
    _,a,_=reconstruct(x,m,unit(x-m))
    np.testing.assert_allclose(a,x,atol=1e-6)
    y=np.arange(len(x))%len(t);r=rivals(x@t.T,y)
    xx=unit(x+.1);tt=unit(t-.1)
    error_terms(x,t,xx,tt,y,r)
    print('Exact inverse / fixed-rival error identity: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir')
    p.add_argument('--output',default='output/splice_crossmodal_diagnostics')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    elif not args.source_dir:p.error('--source-dir required')
    else:run(args)
