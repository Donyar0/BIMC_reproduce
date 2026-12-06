"""M1 center-preserving residual compensation, S0-S6.
Use full actual base residuals only; minimum-norm linear least squares
via thin QR + SVD, no covariance classifier, no gradient training.
S0 native; S1 P3; S2 archived QBP; S3 B minus QBP; S4 analytical
residual compensation; S5 replace QBP in frozen B; S6 shuffled within-
class pairing control. No LLM, M2, pseudo tasks or test selection.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_v0 import support_indices
from eval_m1_base_span import normalize,source_run,load_global,projectors,decompose_map
VARIANTS=tuple('S'+str(i) for i in range(7))
RANK_RTOL=1e-7

def bases(x,groups):
    means=torch.stack([x[ix].mean(0) for ix in groups]).double()
    _,sv,vh=torch.linalg.svd(means,full_matrices=True)
    rank=int((sv>sv[0]*RANK_RTOL).sum())
    if rank<=0 or rank>=x.shape[1]:raise ValueError('Degenerate base span')
    U=vh[:rank].T.contiguous();V=vh[rank:].T.contiguous()
    return U,V

def residuals(x,groups):
    return torch.cat([x[ix].double()-x[ix].double().mean(0,keepdim=True) for ix in groups])

def solve_lsq(X,Y):
    # Thin QR avoids an SVD of a large sample matrix. SVD of R gives
    # the minimum-norm solution in the retained numerical rank.
    # No covariance or Gram inversion; no ridge hyperparameter search.
    if X.shape[0]<X.shape[1]:
        a,s,vh=torch.linalg.svd(X,full_matrices=False)
        target=a.T@Y
    else:
        q,r=torch.linalg.qr(X,mode='reduced')
        a,s,vh=torch.linalg.svd(r,full_matrices=False)
        target=a.T@(q.T@Y)
    if not torch.isfinite(s).all():raise ValueError('Nonfinite singular values')
    keep=s>s[0]*RANK_RTOL
    W=vh[keep].T@(target[keep]/s[keep,None])
    if not torch.isfinite(W).all():raise ValueError('Nonfinite regression')
    return W,int(keep.sum()),s

@torch.no_grad()
def fit_compensation(x,groups,U,V,seed,shuffle=False):
    E=residuals(x,groups)
    X=E@V;Y=E@U
    if shuffle:
        # Permute paired Q residuals independently within each real base
        # class, preserving the marginal distribution and sample count.
        rng=np.random.default_rng(seed+1206)
        order=[];offset=0
        for ix in groups:
            order.extend((offset+rng.permutation(len(ix))).tolist());offset+=len(ix)
        X=X[order]
    W,rank,sv=solve_lsq(X,-Y)
    M=V@W@U.T
    return M.float(),dict(rank=rank,largest_singular=float(sv[0]),
                          smallest_retained=float(sv[rank-1]) if rank else 0.,
                          map_norm=float(M.norm()),shuffled=shuffle)

def residual_log(E,U,V,M,tag,split):
    ep=E@U;eq=E@V
    delta=E@M.double()
    # Measure before normalization, exactly the objective being solved.
    before=float(ep.square().sum(1).mean())
    after=float((ep+delta@U).square().sum(1).mean())
    return dict(method=tag,split=split,n=len(E),P_energy_before=before,P_energy_after=after,
        fractional_reduction=1-after/before if before>1e-15 else 0.,
        Q_update_energy=float((delta@V).square().sum(1).mean()),
        update_energy=float(delta.square().sum(1).mean()))

@torch.no_grad()
def crossfit(x,groups,seed):
    # Deterministic two-fold actual-base-class holdout. Each fold learns
    # its OWN span and regression using all images of the fitting classes.
    # Evaluate residual prediction only, not synthetic incremental episodes.
    # These logs never choose parameters or alter final fit.
    order=np.random.default_rng(seed+321).permutation(len(groups))
    logs=[]
    for fold in range(2):
        train=[groups[i] for i in order[fold::2]]
        hold=[groups[i] for i in order[1-fold::2]]
        U,V=bases(x,train)
        M,_=fit_compensation(x,train,U,V,seed)
        C,_=fit_compensation(x,train,U,V,seed,True)
        for name,A in [('S4',M),('S6',C)]:
            for split,gg in [('fit',train),('heldout_class',hold)]:
                logs.append(dict(fold=fold,**residual_log(residuals(x,gg),U,V,A,name,split)))
    return logs

def reps(x,maps):
    return {tag:normalize(x+x@M) if M is not None else x for tag,M in maps.items()}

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
    picked=support_indices(dm,args.seed)
    ty=np.asarray(dm.train_targets);y=np.asarray(dm.test_targets)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c) or len(ids)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    fp=fingerprint(dm,cfg)
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    source=source_run(args.source_root,dataset,args,fp,picked)
    train,test,mg,B,path=load_global(dm,cfg,args,flat,fp,source,dev)
    ng=cuts[base]
    torch.testing.assert_close(train[:ng].mean(0,keepdim=True),mg,rtol=1e-5,atol=2e-6)
    x=normalize(train-mg);q=normalize(test-mg)
    U,V=bases(x[:ng],groups[:base])
    P,Q,sv,residual,rank=projectors(x[:ng],groups[:base])
    torch.testing.assert_close((U@U.T).float(),P,atol=3e-6,rtol=3e-5)
    blocks=decompose_map(B,P,Q)
    M,fit=fit_compensation(x[:ng],groups[:base],U,V,args.seed)
    Cmap,control=fit_compensation(x[:ng],groups[:base],U,V,args.seed,True)
    maps={'S0':None,'S1':B,'S2':blocks['QP'],'S3':B-blocks['QP'],
          'S4':M,'S5':B-blocks['QP']+M,'S6':Cmap}
    E=residuals(x[:ng],groups[:base])
    logs=[residual_log(E,U,V,maps[tag],tag,'base_full') for tag in ('S1','S2','S3','S4','S5','S6')]
    write_csv(out/'residual_objective.csv',logs)
    write_csv(out/'crossfit_residual.csv',crossfit(x[:ng],groups[:base],args.seed))
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        source=str(source),rank=rank,base_mean_span_relative_residual=residual,
        fit=fit,shuffled_fit=control,
        note='S0=P1; S1=P3; S2=archived QBP; S3=archived B-QBP; S4=minimum-norm LS of EV W=-EU on all actual base residuals, map VWU^T; S5 replaces archived QBP alone in full adapter with S4 map; S6 fits the same LS after independently shuffling Q residuals within each real base class. Thin QR and SVD of R, fixed relative numerical rank cutoff 1e-7. No covariance classifier, ridge search, new gradient training, pseudo tasks, or official test fitting. All base-class means preserved before per-image unit normalization by S4/S6; normalized prototypes need not remain fixed. Crossfit fits span and map only on each actual fitting-class fold and reports heldout-class residual objective without selecting parameters. Crossfit is not a simulated FSCIL task. Frozen maps, one cosine prototype classifier. S5 is an interaction control, not a standalone closed-form method.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'compensation_parameters.npz',U=U.cpu().numpy(),V=V.cpu().numpy(),
                        **{k:v.cpu().numpy() for k,v in maps.items() if v is not None})
    qfeat=reps(q,maps);rf_all=reps(x,maps)
    centers=[]
    for c,ix in enumerate(groups[:base]):
        mu=x[ix].mean(0)
        for tag in ('S2','S4','S6'):
            shift=mu@maps[tag]
            centers.append(dict(method=tag,class_id=c,pre_normalization_center_shift=float(shift.norm()),
                post_normalization_center_shift=float((rf_all[tag][ix].mean(0)-mu).norm())))
    write_csv(out/'center_preservation.csv',centers)
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in VARIANTS}
    novel_residuals=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        rf={tag:r[i0:i1] for tag,r in rf_all.items()}
        ps={name:normalize(torch.stack([R[ix].mean(0) for ix in local])) for name,R in rf.items()}
        if t:
            # Only actual arrived five-shot supports, descriptive sample
            # scatter; not an estimate of the unseen novel population risk.
            En=residuals(x[i0:i1],local)
            for tag in ('S1','S2','S3','S4','S5','S6'):
                novel_residuals.append(dict(session=t,**residual_log(En,U,V,maps[tag],tag,'novel_support')))
            write_csv(out/'novel_support_residual.csv',novel_residuals)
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
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as z:
        if not np.array_equal(z['y'],y):raise ValueError('Reference labels mismatch')
        for new,old in [('S0','P1'),('S1','P3')]:
            for t in range(len(tasks)):
                checks.append(dict(method=new,reference=old,session=t,
                    agreement=float((preds[f'{new}_s{t}']==z[f'{old}_s{t}']).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,readout_cache=path,
        min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(11)
    X=torch.randn(80,5,dtype=torch.float64)
    W=torch.randn(5,3,dtype=torch.float64)
    fit,rank,_=solve_lsq(X,X@W)
    torch.testing.assert_close(fit,W,rtol=1e-8,atol=1e-8)
    # Rank-deficient minimum norm and underdetermined cases.
    for A in (torch.cat([X,X[:,:1]],1),X[:3]):
        target=torch.randn(len(A),2,dtype=A.dtype)
        got,_,_=solve_lsq(A,target)
        torch.testing.assert_close(got,torch.linalg.pinv(A,rtol=RANK_RTOL)@target,atol=1e-8,rtol=1e-8)
    x=normalize(torch.randn(48,8));groups=[np.arange(i*12,(i+1)*12) for i in range(4)]
    U,V=bases(x,groups)
    M,_=fit_compensation(x,groups,U,V,1)
    E=residuals(x,groups)
    d=residual_log(E,U,V,M,'S4','base')
    assert d['P_energy_after']<=d['P_energy_before']+1e-7
    means=torch.stack([x[ix].mean(0) for ix in groups])
    torch.testing.assert_close(means@M,torch.zeros_like(means),atol=2e-6,rtol=0.)
    torch.testing.assert_close(M.double()@V,torch.zeros((8,V.shape[1]),dtype=torch.float64),atol=2e-6,rtol=0.)
    assert len(crossfit(x,groups,1))==8
    print('Minimum-norm LS / residual objective / raw center preservation / actual-class crossfit PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--readout-cache',default='output/native_readout_cache')
    p.add_argument('--source-root',default='output/m1_native_readout')
    p.add_argument('--output',default='output/m1_residual_compensation')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if args.batch<1 or args.workers<0 or args.temperature<=0:p.error('Invalid parameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
