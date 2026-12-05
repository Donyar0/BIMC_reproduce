"""Training-only SpLiCE diagnostics on CIFAR100, CUB200, miniImageNet.
D1 text solver convergence, D2 penalty, D3 centered vs mean-restored scoring.
No official test images/features are encoded or scored, no FSCIL, no model training.
Reuse full CLIP cache when available; otherwise encode only selected train rows.
Original CIFAR100 defaults and caches remain unchanged.
"""
import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import scipy.sparse as sp
import torch

from eval_attribute_foundation import (
    unit, dictionary, decompose, normalize_coeff, mean_bank, evaluate, write_csv,
)
from eval_clip_failure import config, fingerprint, PROMPT
from datasets.data_manager import DatasetManager, TaskDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F


def split_indices(labels, C, n_support, n_val, seed):
    support, val = [], []
    for c in range(C):
        idx = np.flatnonzero(labels == c)
        if len(idx) < n_support + n_val:
            raise ValueError(f'Class {c}: insufficient training rows')
        rng = np.random.default_rng(np.random.SeedSequence([seed,c]))
        idx = rng.permutation(idx)
        support.extend(idx[:n_support])
        val.extend(idx[n_support:n_support+n_val])
    support, val = np.sort(support), np.sort(val)
    assert not np.intersect1d(support,val).size
    return support, val


def old_folder(root, D, mi, mt, fp, args):
    # Exact cache key of the foundation script with its original defaults.
    key = hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+
          json.dumps([fp,.25,'fista',300,.01,128,'v1']).encode()).hexdigest()[:24]
    return root/key


def read_old(folder, split, idx, n_total, k):
    """Read selected rows from old full-data sparse cache in sorted order."""
    idx = np.asarray(idx)
    if len(idx)==0 or np.any(np.diff(idx)<=0) or idx[0]<0 or idx[-1]>=n_total:
        raise ValueError('Cache selection must be sorted unique valid indices')
    chunks, gaps, iters = [], [], []
    for begin in np.unique(idx//128)*128:
        p = folder/f'{split}_{begin:07d}.npz'
        q = p.with_suffix('.json')
        if not p.exists() or not q.exists():
            return None
        w = sp.load_npz(p).tocsr()
        info = json.loads(q.read_text())
        g = np.asarray(info['gap'])
        if w.shape!=(min(128,n_total-begin),k) or g.shape!=(w.shape[0],):
            raise ValueError(f'Bad original cache {p}')
        loc = idx[(idx>=begin)&(idx<begin+128)]-begin
        chunks.append(w[loc]); gaps.extend(g[loc]); iters.append(info['iterations'])
    return sp.vstack(chunks,format='csr'),np.asarray(gaps),iters


def normalized(w,D):
    w=w.tocsr();w.eliminate_zeros()
    a,r=normalize_coeff(w,D,allow_zero_train=True)
    valid=np.diff(w.indptr)>0
    return a,r,valid,np.diff(w.indptr)


def restore(r,valid,mean):
    # A zero coefficient has no centered direction. Do not convert it into
    # a valid mean-only prediction or silently omit a validation example.
    z=np.zeros_like(r)
    if valid.any():
        z[valid]=unit(r[valid]+mean)
    return z


def bank(x,labels,C,valid=None):
    if valid is not None:
        x=x[valid];labels=labels[valid]
    return unit(mean_bank(x,labels,C))


def metrics(scores,labels,valid):
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite score')
    pred=scores.argmax(1)
    pred[~valid]=-1
    good=pred==labels
    i=np.arange(len(labels))
    other=scores.copy();other[i,labels]=-np.inf
    margin=scores[i,labels]-other.max(1)
    margin[~valid]=np.nan
    ties=(scores==scores.max(1,keepdims=True)).sum(1)>1
    return dict(accuracy=100*float(good.mean()),
                valid_only_accuracy=100*float(good[valid].mean()) if valid.any() else None,
                coverage_pct=100*float(valid.mean()),n_eval=len(labels),
                mean_margin=float(np.nanmean(margin)) if valid.any() else None,
                n_ties=int((ties&valid).sum())),pred,margin


def validate_dataset(dm,dataset):
    C=len(dm.class_names)
    expected=200 if dataset=='cub200' else 100
    ty=np.asarray(dm.train_targets,dtype=np.int64)
    if C!=expected or not np.array_equal(np.unique(ty),np.arange(C)):
        raise ValueError(f'Unexpected train class IDs for {dataset}')
    if dataset=='cifar100' and len(ty)!=50000:
        raise ValueError('Expected original CIFAR100 training split')
    if dataset=='miniimagenet':
        # Existing loader assigns IDs by first occurrence, independently per CSV.
        # Verify the repository's existing mapping before using the class-name bank.
        def csv_order(name):
            with open(Path(dm.root)/'miniimagenet'/'split'/(name+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        tr,te=csv_order('train'),csv_order('test')
        if len(tr)!=C or tr!=te:
            raise ValueError('MiniImageNet CSV class order mismatch; check mapping before diagnostics')
        return ty,tr
    return ty,None


@torch.inference_mode()
def subset_features(dm,cfg,args,fp,ty,idx):
    full=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+'.npz')
    if full.exists():
        with np.load(full,allow_pickle=False) as z:
            if not np.array_equal(z['train_y'],ty):
                raise ValueError('Existing CLIP cache labels do not match dataset')
            image=unit(z['train'][idx].astype(np.float32))
            text=unit(z['text'].astype(np.float32))
        print('Using full feature cache (selected train rows only):',full,flush=True)
        return image,text,full,'full_train_cache'
    root=Path(args.diagnostic_cache)/'subset_features'/args.dataset
    root.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(fp.encode()+idx.tobytes()+b'subset-fp32-v1').hexdigest()[:24]
    path=root/(key+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z['indices'],idx) or not np.array_equal(z['labels'],ty[idx]):
                raise ValueError('Subset feature cache mismatch')
            image=unit(z['image'].astype(np.float32));text=unit(z['text'].astype(np.float32))
        print('Using subset-only feature cache:',path,flush=True)
        return image,text,path,'subset_train_cache'
    from models.bimc import load_clip_to_cpu
    import models.clip.clip as clip
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    prompts=[PROMPT.format(c.replace('_',' ').replace('-',' ')) for c in dm.class_names]
    tokens=clip.tokenize(prompts)
    text=torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(),dim=-1).cpu()
                    for t in tokens.split(args.batch)]).numpy()
    data=np.asarray(dm.train_data)[idx]
    ds=TaskDataset(data,ty[idx],dm.test_transform)
    loader=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'))
    chunks,ys=[],[]
    for b in tqdm(loader,desc=f'{args.dataset} selected train encoding'):
        x=b['image'].to(args.device,non_blocking=True)
        chunks.append(F.normalize(model.encode_image(x).float(),dim=-1).cpu().numpy())
        ys.append(b['label'].numpy())
    if not np.array_equal(np.concatenate(ys),ty[idx]):
        raise ValueError('Subset feature/label ordering mismatch')
    image=np.concatenate(chunks)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,image=image,text=text,indices=idx,labels=ty[idx]);tmp.replace(path)
    del model
    print('Saved subset-only feature cache:',path,flush=True)
    return unit(image.astype(np.float32)),unit(text.astype(np.float32)),path,'subset_encoded'


def run(args):
    start=time.monotonic()
    cfg=config(args.dataset,args);dm=DatasetManager(cfg)
    C=len(dm.class_names);ty,csv_class_order=validate_dataset(dm,args.dataset)
    counts=np.bincount(ty,minlength=C)
    # CUB has much smaller train classes: equal support and validation, capped
    # at 15 each and limited by the smallest train class. No accuracy-based choice.
    default_n=min(15,int(counts.min())//2) if args.dataset=='cub200' else 50
    ns=args.support_per_class if args.support_per_class is not None else default_n
    nv=args.val_per_class if args.val_per_class is not None else default_n
    if min(ns,nv)<1:
        raise ValueError('Insufficient training images for independent support/validation')
    si,vi=split_indices(ty,C,ns,nv,args.seed)
    idx=np.sort(np.concatenate([si,vi]))
    isup=np.searchsorted(idx,si);ival=np.searchsorted(idx,vi)
    ys,yv=ty[si],ty[vi]
    print(f'{args.dataset}: {C} classes; train min/max={counts.min()}/{counts.max()}; support/val per class={ns}/{nv}',flush=True)
    fp=fingerprint(dm,cfg)
    image_raw,text,path,feature_origin=subset_features(dm,cfg,args,fp,ty,idx)
    if image_raw.shape[0]!=len(idx) or text.shape[0]!=C or image_raw.shape[1]!=text.shape[1]:
        raise ValueError('Feature dimensions inconsistent with dataset')
    root=Path(args.attribute_cache)
    D,mi,mt,words=dictionary(cfg,args,root)
    image_center=unit(image_raw-mi);text_center=unit(text-mt)
    old=old_folder(root,D,mi,mt,fp,args)
    subset_hash=hashlib.sha256(idx.tobytes()).hexdigest()[:16]
    hash_input=D.tobytes()+mi.tobytes()+mt.tobytes()+fp.encode()+subset_hash.encode()
    # Preserve existing CIFAR full-cache key; bind new datasets/subset caches
    # to exact input features as well, preventing accidental reuse.
    if args.dataset!='cifar100' or feature_origin!='full_train_cache':
        hash_input+=image_center.tobytes()+text_center.tobytes()
    config_hash=hashlib.sha256(hash_input).hexdigest()[:24]
    cachedir=Path(args.diagnostic_cache)/config_hash
    out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    np.savez_compressed(out/'split_indices.npz',support_index=si,val_index=vi,support_y=ys,val_y=yv)
    rows,per,diag=[],[],[]
    allval=np.ones(len(vi),dtype=bool)
    meta=dict(args=vars(args),dataset=args.dataset,prompt=PROMPT,class_names=list(dm.class_names),
              original_cache=str(old),diagnostic_cache=str(cachedir),feature_origin=feature_origin,
              feature_cache=str(path),n_classes=C,n_support=len(si),n_val=len(vi),
              support_per_class=ns,val_per_class=nv,train_class_counts=counts.tolist(),
              miniimagenet_csv_class_order=csv_class_order,
              protocol='Training-only stratified disjoint support/validation. Official test image features never read or scored; dataset fingerprint checks split metadata. All classes visible. Subset diagnostic, not full-shot or FSCIL benchmark.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    def record(method,penalty,source,score,valid,precision=''):
        m,pred,margin=metrics(score,yv,valid)
        row=dict(method=method,penalty=penalty,source=source,text_precision=precision,**m)
        rows.append(row)
        for c in range(C):
            mask=yv==c
            per.append(dict(method=method,penalty=penalty,source=source,text_precision=precision,
                            class_id=c,accuracy=100*float((pred[mask]==c).mean()),
                            coverage_pct=100*float(valid[mask].mean())))
        tag=f'{method}_{source}_{penalty}_{precision}'
        np.savez_compressed(out/f'{tag}.npz',scores=score,pred=pred,margin=margin,valid=valid,y=yv)
        write_csv(out/'summary.csv',rows);write_csv(out/'per_class.csv',per)
        print(row,flush=True)
    record('E0','base','T',image_raw[ival]@text.T,allval)
    record('E0','base','V',image_raw[ival]@bank(image_raw[isup],ys,C).T,allval)
    record('E1','base','T',image_center[ival]@text_center.T,allval)
    record('E1','base','V',image_center[ival]@bank(image_center[isup],ys,C).T,allval)

    def solve(x,penalty,kind,max_iter,tol):
        opts=copy.copy(args)
        opts.penalty=penalty;opts.solver='fista';opts.max_iter=max_iter;opts.tol=tol
        folder=cachedir/f'{kind}_p{penalty:g}_i{max_iter}_tol{tol:g}_b{args.decomp_batch}'
        return decompose(x,D,opts,folder,kind)
    def describe(w,g,it,raw,center,mean,penalty,split,precision,origin):
        a,r,valid,nnz=normalized(w,D)
        q=restore(r,valid,mean)
        cc=np.full(len(valid),np.nan,dtype=np.float32)
        oc=cc.copy()
        cc[valid]=(center[valid]*r[valid]).sum(1)
        oc[valid]=(raw[valid]*q[valid]).sum(1)
        target=args.text_tol if split=='text' and precision=='refined' else args.image_tol
        row=dict(penalty=penalty,split=split,precision=precision,origin=origin,n=len(valid),
                 n_zero=int((~valid).sum()),mean_nnz=float(nnz.mean()),
                 centered_cos=float(np.nanmean(cc)) if valid.any() else None,
                 restored_cos=float(np.nanmean(oc)) if valid.any() else None,
                 gap_p50=float(np.median(g)),gap_p95=float(np.quantile(g,.95)),gap_max=float(np.max(g)),
                 gap_target=target,fraction_gap_above_target=float((g>target).mean()),
                 fraction_gap_above_001=float((g>.01).mean()),max_iterations=int(max(it)))
        diag.append(row);write_csv(out/'reconstruction.csv',diag)
        np.savez_compressed(out/f'diag_{penalty}_{split}_{precision}.npz',
                            centered_cosine=cc,restored_cosine=oc,nnz=nnz,gap=g,valid=valid)
        print(row,flush=True)
        return a,r,q,valid

    for penalty in args.penalties:
        print(f'=== penalty {penalty:g} ===',flush=True)
        iw=None
        if args.dataset=='cifar100' and feature_origin=='full_train_cache' and penalty==.25 and args.image_tol==.01:
            iw=read_old(old,'train',idx,len(ty),len(D))
            if iw is not None and np.any(iw[1]>args.image_tol):
                print('Old image cache exceeds tolerance; solving selected subset again',flush=True)
                iw=None
        origin='foundation_cache' if iw is not None else 'diagnostic_solver'
        if iw is None:
            iw=solve(image_center,penalty,'image',args.image_iter,args.image_tol)
        w,g,it=iw
        # Separate support and validation diagnostics, no mixing of labels.
        A,R,Q,V=describe(w,g,it,image_raw,image_center,mi,penalty,'image','standard',origin)
        valid_val=V[ival];valid_sup=V[isup]
        if not np.all(np.bincount(ys[valid_sup],minlength=C)>0):
            raise ValueError('Class without valid support direction; configuration unsuitable')
        av=A[ival];rv=R[ival];qv=Q[ival]
        Bv,Rb=normalize_coeff(mean_bank(A[isup],ys,C),D)
        record('E2',penalty,'V',rv@Rb.T,valid_val)
        record('E3',penalty,'V',np.asarray(av@Bv.T),valid_val)
        record('RESTORED',penalty,'V',qv@bank(Q[isup],ys,C,valid_sup).T,valid_val)
        record('RESTORED-IMAGE-RAW-TEXT',penalty,'T',qv@text.T,valid_val)
        if not valid_sup.all():
            record('E0-MATCHED',penalty,'V',image_raw[ival]@bank(image_raw[isup],ys,C,valid_sup).T,allval)
            record('E1-MATCHED',penalty,'V',image_center[ival]@bank(image_center[isup],ys,C,valid_sup).T,allval)
        print(f'Coverage support={valid_sup.sum()}/{len(si)}, validation={valid_val.sum()}/{len(vi)}',flush=True)
        np.savez_compressed(out/f'coverage_{penalty}.npz',support_valid=valid_sup,val_valid=valid_val)
        variants=[]
        if penalty==.25:
            tw=read_old(old,'text',np.arange(C),C,len(D)) if args.dataset=='cifar100' and feature_origin=='full_train_cache' else None
            if tw is None:
                tw=solve(text_center,penalty,'text',300,.01)
                variants.append(('original300','diagnostic_solver',tw))
            else:
                variants.append(('original300','foundation_cache',tw))
        variants.append(('refined','diagnostic_solver',
                         solve(text_center,penalty,'text',args.text_iter,args.text_tol)))
        for precision,torigin,(tw,tg,ti) in variants:
            B,Rt,Qt,tvalid=describe(tw,tg,ti,text,text_center,mt,penalty,'text',precision,torigin)
            if not tvalid.all():
                raise ValueError('Zero class text reconstruction; configuration unsuitable')
            record('E2',penalty,'T',rv@Rt.T,valid_val,precision)
            record('E3',penalty,'T',np.asarray(av@B.toarray().T),valid_val,precision)
            record('RESTORED',penalty,'T',qv@Qt.T,valid_val,precision)
    meta['elapsed_seconds']=time.monotonic()-start
    meta['complete']=True
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('DONE:',out,flush=True)


def self_test():
    from tempfile import TemporaryDirectory
    y=np.repeat(np.arange(3),20)
    s,v=split_indices(y,3,5,6,1)
    assert len(s)==15 and len(v)==18 and not np.intersect1d(s,v).size
    np.testing.assert_array_equal(np.bincount(y[s]),[5,5,5])
    np.testing.assert_array_equal(np.bincount(y[v]),[6,6,6])
    s2,v2=split_indices(y,3,5,6,1)
    np.testing.assert_array_equal(s,s2);np.testing.assert_array_equal(v,v2)
    D=np.eye(3,dtype=np.float32)
    W=sp.csr_matrix(np.array([[1.,0,0],[0,0,0],[0,2.,0]],dtype=np.float32))
    a,r,valid,nnz=normalized(W,D)
    q=restore(r,valid,np.array([.1,.1,.1],dtype=np.float32))
    assert np.all(q[1]==0)
    m,p,margin=metrics(r@D.T,np.array([0,0,1]),valid)
    assert p.tolist()==[0,-1,1] and abs(m['accuracy']-200/3)<1e-6
    assert np.isnan(margin[1])
    with TemporaryDirectory() as d:
        root=Path(d)
        for begin,n in [(0,128),(128,2)]:
            w=sp.csr_matrix(np.arange(begin,begin+n,dtype=np.float32)[:,None])
            f=root/f'train_{begin:07d}.npz';sp.save_npz(f,w)
            f.with_suffix('.json').write_text(json.dumps(dict(gap=[0.]*n,iterations=1)))
        a,g,it=read_old(root,'train',np.array([0,9,127,129]),130,1)
        np.testing.assert_array_equal(a.toarray().ravel(),[0,9,127,129])
    print('Training split / zero coverage / cache selection self-test: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['cifar100','cub200','miniimagenet'],default='cifar100')
    p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--diagnostic-cache',default='output/splice_diagnostic_cache')
    p.add_argument('--output',default=None)
    p.add_argument('--vocab-size',type=int,default=10000)
    p.add_argument('--support-per-class',type=int,default=None)
    p.add_argument('--val-per-class',type=int,default=None)
    p.add_argument('--penalties',type=float,nargs='+',default=[.25,.1,.025])
    p.add_argument('--decomp-batch',type=int,default=128)
    p.add_argument('--image-iter',type=int,default=1000)
    p.add_argument('--image-tol',type=float,default=.01)
    p.add_argument('--text-iter',type=int,default=3000)
    p.add_argument('--text-tol',type=float,default=.001)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.output is None:
        a.output=f'output/splice_diagnostics/{a.dataset}'
    if any(x is not None and x<1 for x in [a.support_per_class,a.val_per_class]) or min(a.decomp_batch,a.image_iter,a.text_iter,a.batch,a.vocab_size)<1 or a.seed<0 or min(a.image_tol,a.text_tol)<=0 or any(x<=0 for x in a.penalties) or len(set(a.penalties))!=len(a.penalties):
        p.error('Invalid diagnostic configuration')
    if a.self_test:self_test()
    else:run(a)
