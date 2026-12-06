"""M1 visually grounded dictionary diagnostic VDA0-VDA4.
One parameter-free diagonal-majorization dictionary update from actual
base images and ORIGINAL nonnegative SpLiCE codes. Preserve atom indexing.
VDA0 original SpLiCE; VDA1 original codes/new dictionary;
VDA2 archived J4; VDA3 J4 codes/new dictionary; VDA4 J4 recoded with new dictionary.
No new labels, descriptions, gradient training, M2, pseudo tasks, or test fitting.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,emb,normalize_sparse
from eval_splice_fscil_m2_base import base_means
from eval_splice_fscil_m1_classification import raw_coeff,REFINE_STEPS
from eval_splice_fscil_m1_budget import capped_raw
from eval_splice_fscil_m1_structure import source_run
METHODS=('VDA0','VDA1','VDA2','VDA3','VDA4')

def moments(W,x,D):
    # Sparse A^T E and diagonal of majorizer H = diag(A^T A 1).
    # Chunk actual images; no M x M Gram matrix.
    R=np.zeros_like(D,dtype=np.float64)
    h=np.zeros(len(D),dtype=np.float64)
    n=0
    for i in range(0,len(x),512):
        a=W[i:i+512].tocsr().astype(np.float32)
        if (a.data<0).any():raise ValueError('Nonnegative codes required')
        e=x[i:i+512]-a@D
        R+=a.T@e
        h+=np.asarray(a.T@np.asarray(a.sum(1)).ravel()).ravel()
        n+=len(e)
    if not np.isfinite(R).all() or not np.isfinite(h).all():raise ValueError('Invalid moments')
    return R,h,n

def update(D,R,h):
    # For nonnegative A, H - A^T A is PSD (weighted graph Laplacian).
    # Minimize separable quadratic upper bound on unit row spheres.
    d=D.astype(np.float64).copy()
    valid=h>0
    d[valid]+=R[valid]/h[valid,None]
    norms=np.linalg.norm(d,axis=1)
    # Zero argument is a tie on the unit sphere; retain original direction.
    valid=valid&(norms>1e-12)
    out=D.copy()
    out[valid]=(d[valid]/norms[valid,None]).astype(np.float32)
    if not np.isfinite(out).all():raise ValueError('Invalid updated dictionary')
    np.testing.assert_allclose(np.linalg.norm(out,axis=1),1.,atol=3e-5,rtol=3e-5)
    return out

def errors(W,x,D):
    total=0.;n=0
    for i in range(0,len(x),512):
        e=x[i:i+512]-W[i:i+512]@D
        total+=float(np.square(e,dtype=np.float64).sum());n+=len(e)
    return total/n

def error_row(W,x,D,V,**meta):
    old=errors(W,x,D);new=errors(W,x,V)
    return dict(**meta,n=len(x),mse_sum_original=old,mse_sum_visual=new,
                relative_reduction=(old-new)/max(old,1e-15))

def fit_visual(W,x,D,groups,seed):
    # Two folds of actual base classes, only dictionary fit withheld.
    # Original SpLiCE codes are per-image, independent of class membership;
    # inherited modality centering may depend on original source statistics.
    rng=np.random.default_rng(seed)
    folds=np.array_split(rng.permutation(len(groups)),2)
    parts=[]
    for cs in folds:
        ix=np.concatenate([groups[c] for c in cs])
        parts.append((ix,*moments(W[ix],x[ix],D)))
    R=sum(p[1] for p in parts);h=sum(p[2] for p in parts)
    V=update(D,R,h)
    rows=[error_row(W,x,D,V,scope='base_full',fold=-1)]
    for k in range(2):
        fit,r,hh,_=parts[k];held=parts[1-k][0]
        vv=update(D,r,hh)
        rows.append(error_row(W[fit],x[fit],D,vv,scope='fit_classes',fold=k))
        rows.append(error_row(W[held],x[held],D,vv,scope='heldout_base_classes',fold=k))
    for row in rows:
        if row['scope']!='heldout_base_classes' and row['mse_sum_visual']>row['mse_sum_original']+1e-5:
            raise ValueError('Majorization descent violated')
    return V,h,rows,[a.tolist() for a in folds]

def make_codes(W,x,D,V,Dt,Vt,B,L,Lv,args,split):
    raw=capped_raw(W,x,Dt,B,L,args)
    visual=capped_raw(W,x,Vt,B,Lv,args)
    variants={'VDA0':(W,D),'VDA1':(W,V),'VDA2':(raw,D),'VDA3':(raw,V),'VDA4':(visual,V)}
    result={}
    for tag,(a,dd) in variants.items():
        z,zero=normalize_sparse(a,dd,tag+'/'+split)
        if zero.any():raise ValueError('Zero reconstruction '+tag+'/'+split)
        result[tag]=z
    return result

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL protocol')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet class mapping mismatch')
    z=features(dm,cfg,args);ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature label mismatch')
    picked=support_indices(dm,args.seed)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c) or len(ids)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32));del z
    fp=fingerprint(dm,cfg)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
    cache=Path(args.formal_cache)/dataset
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    centered_all=unit(raw-mi);test_center=unit(test-mi)
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    B,w,source=source_run(args.source_root,dataset,args,fp,picked,dev,D.shape[1],len(D))
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),
        note='One unit-sphere diagonal majorization step using original raw nonnegative SpLiCE coefficients and centered actual base image features. H_j = sum_i A_ij sum_k A_ik; R=A^T(X-AD); normalize(D+R/H) rowwise, unsupported atoms unchanged. Fixed coefficients fit reconstruction cannot increase (up to rounding). Two-fold actual base class holdout, no pseudo episodes. Original dictionary and centering inherited. No claim of verified attribute semantics. VDA0 original SpLiCE, VDA1 same raw coefficients reconstructed with visual dictionary, VDA2 archived J4, VDA3 same J4 raw coefficients reconstructed with visual dictionary, VDA4 J4 target and original initialization/budget with visual dictionary used for 32-step refinement. J4 map frozen; new dictionary has its own Lipschitz constant. All variants unit-normalize reconstructions before class mean, single cosine classifier. VDA1/VDA3 fixed-code readouts overlap knowledge utilization and are diagnostic, not final M1. No M2/O3, test fitting, external descriptions or new learned map. Prior test results inspected; one seed exploratory.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    ng=cuts[base];diags={}
    def raw_codes(x,split):
        a,d=raw_coeff(x,D,args,cache,fp,split);a.eliminate_zeros();diags[split]=d
        return a
    W0=raw_codes(centered_all[:ng],'base')
    V,h,fitrows,folds=fit_visual(W0,centered_all[:ng],D,groups[:base],args.seed)
    Vt=torch.as_tensor(V,device=dev,dtype=torch.float32)
    Lv=float(torch.linalg.eigvalsh(Vt.T@Vt).max())*1.001
    atom_cos=np.sum(D*V,axis=1)
    np.savez_compressed(out/'visual_dictionary.npz',D_text=D,D_visual=V,evidence=h,words=np.asarray(words))
    write_csv(out/'atom_diagnostics.csv',[dict(atom=j,word=str(words[j]),evidence=float(h[j]),cos_to_text=float(atom_cos[j])) for j in range(len(D))])
    write_csv(out/'dictionary_fit.csv',fitrows)
    print(dataset,'dictionary transfer',fitrows,flush=True)
    ones=torch.ones(len(D),device=dev)
    dicts={tag:(Dt if tag in ('VDA0','VDA2') else Vt) for tag in METHODS}
    # Base-only fit complete before official test inference.
    A=make_codes(W0,centered_all[:ng],D,V,Dt,Vt,B,L,Lv,args,'base');del W0
    bbase={tag:base_means(a,groups[:base],dev) for tag,a in A.items()};del A
    Wq=raw_codes(test_center,'test')
    Q=make_codes(Wq,test_center,D,V,Dt,Vt,B,L,Lv,args,'test');del Wq
    qfeat={tag:torch.cat([emb(dense(a,ix,dev),dicts[tag],ones) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for tag,a in Q.items()}
    del Q
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in METHODS}
    proto_rows=[];novel_rows=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:
            bs=bbase
        else:
            x=centered_all[i0:i1];W=raw_codes(x,f'session{t}')
            for c,ix in zip(ids,local):
                novel_rows.append(error_row(W[ix],x[ix],D,V,session=t,class_id=int(c),scope='novel_support'))
            write_csv(out/'novel_transfer.csv',novel_rows)
            A=make_codes(W,x,D,V,Dt,Vt,B,L,Lv,args,f'session{t}');del W
            bs={tag:base_means(a,local,dev) for tag,a in A.items()}
            for tag,a in A.items():
                for c,ix in zip(ids,local):
                    proto_rows.append(dict(method=tag,session=t,class_id=int(c),
                        mean_nnz=float(a[ix].getnnz(axis=1).mean())))
            del A
        ps={tag:emb(b,dicts[tag],ones,strict=True) for tag,b in bs.items()}
        if t:write_csv(out/'prototype_diagnostics.csv',proto_rows)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for name,p in ps.items():
                banks[name]=torch.cat([banks[name],p]) if t else p
                s=(qfeat[name][ix]@banks[name].T).cpu().numpy()
                pr=s.argmax(1);ok=pr==yy
                other=s.copy();other[ar,yy]=-np.inf
                margin=s[ar,yy]-other.max(1)
                acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
                for group,mask in masks.items():
                    if not mask.any():continue
                    row=dict(method=name,session=t,group=group,n=int(mask.sum()),
                        accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                        novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                        base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                        within_group_accuracy=None,cross_group_margin=None)
                    if group=='novel':
                        row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                        row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,:base].max(1)).mean())
                    elif group=='base':
                        row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                        if end>base:row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,base:].max(1)).mean())
                    rows.append(row)
                for j in range(t+1):
                    mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                    cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],
                           avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for t in range(len(tasks)):
            a=preds[f'VDA2_s{t}'];b=old[f'J4_E2_s{t}']
            checks.append(dict(method='VDA2',session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('J4 reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,class_folds=folds,dict_fit=fitrows,mean_atom_cos=float(atom_cos.mean()),active_atoms=int((h>0).sum()),refine_steps=REFINE_STEPS)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    rng=np.random.default_rng(11)
    D=unit(rng.normal(size=(24,8)).astype(np.float32))
    x=unit(rng.normal(size=(20,8)).astype(np.float32))
    a=rng.uniform(0,1,size=(20,24)).astype(np.float32);a[a<.65]=0;a[:,-1]=0
    W=sp.csr_matrix(a);groups=[np.arange(i*5,(i+1)*5) for i in range(4)]
    V,h,rows,_=fit_visual(W,x,D,groups,1)
    np.testing.assert_array_equal(V[-1],D[-1])
    assert h[-1]==0.
    assert errors(W,x,V)<=errors(W,x,D)+1e-5
    # Exact dense check of sparse sufficient statistics and majorizer.
    R,hh,_=moments(W,x,D)
    np.testing.assert_allclose(R,a.T@(x-a@D),atol=2e-5,rtol=2e-5)
    np.testing.assert_allclose(hh,(a.T@a).sum(1),atol=2e-5,rtol=2e-5)
    assert np.linalg.eigvalsh(np.diag(hh)-a.T@a).min()>-1e-4
    print('Sparse moments / majorization descent / unsupported atom PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--formal-cache',default='output/splice_fscil_cache')
    p.add_argument('--output',default='output/splice_fscil_m1_visual_dictionary')
    p.add_argument('--source-root',default='output/splice_fscil_m1_budget')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1);p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
