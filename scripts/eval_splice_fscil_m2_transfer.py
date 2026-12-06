"""Class-isolated transfer diagnostic on original TRAIN split only.
Refit J1 (H3) on fitting classes/images, then freeze. Same K objective
and snapshots as m2_epochs, no R, no official test evaluation.
Equal candidate counts and matched support sizes for seen/unseen
within-group evaluation; full-class matched and mixed-support controls.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices
from eval_splice_fscil_m1_classification import raw_coeff,train_map
from eval_splice_fscil_m12_recovery import encode_variant
from eval_splice_fscil_m2_epochs import train_snapshots,EPOCHS
from eval_splice_fscil_m2_context import sparse_gpu,mapped
from eval_splice_fscil_m2_kernel import ResidualMap,project,strict_unit

SHOTS=(5,15)
REPEATS=3

def partition(groups,seed):
    C=len(groups)
    if C%5 or C<10:raise ValueError('Need >=10 classes, divisible by 5')
    rng=np.random.default_rng(np.random.SeedSequence([seed,20261206]))
    classes=rng.permutation(C).reshape(5,C//5)
    seen=np.sort(classes[:4].ravel());unseen=np.sort(classes[4])
    pools=[];queries=[]
    for c,g in enumerate(groups):
        order=np.random.default_rng(np.random.SeedSequence([seed,20261206,c])).permutation(g)
        n=len(g)//3
        if n<1 or len(g)-n<max(SHOTS):raise ValueError('Insufficient train images for matched support pools')
        queries.append(order[:n]);pools.append(order[n:])
    fit=np.concatenate([pools[c] for c in seen])
    q=np.concatenate(queries)
    if np.intersect1d(fit,q).size or np.intersect1d(fit,np.concatenate([pools[c] for c in unseen])).size:
        raise ValueError('Fitting leakage')
    local=[np.arange(i,j) for i,j in zip(np.r_[0,np.cumsum([len(pools[c]) for c in seen])[:-1]],np.cumsum([len(pools[c]) for c in seen]))]
    orders=[[np.random.default_rng(np.random.SeedSequence([seed,71206,r,c])).permutation(p)
             for c,p in enumerate(pools)] for r in range(REPEATS)]
    return classes,seen,unseen,pools,queries,fit,local,orders

def summarize_scores(s,y,seen,unseen,blocks,mode):
    # s uses original base class IDs, all rows correspond only to reserved
    # train images. Equal-candidate within comparisons use four disjoint
    # seen blocks and one unseen block, each with C/5 classes.
    n=len(y);ar=np.arange(n)
    pred=s.argmax(1);other=s.copy();other[ar,y]=-np.inf
    margin=s[ar,y]-other.max(1)
    within=np.empty(n,dtype=bool);wm=np.empty(n,dtype=np.float32)
    for ids in blocks:
        mask=np.isin(y,ids);sub=s[mask][:,ids];yy=y[mask]
        # Blocks from permutation are unordered; use explicit lookup.
        target=np.argmax(yy[:,None]==ids[None,:],axis=1)
        within[mask]=ids[sub.argmax(1)]==yy
        true=sub[np.arange(len(yy)),target]
        sub[np.arange(len(yy)),target]=-np.inf
        wm[mask]=true-sub.max(1)
    rows=[]
    for cohort,ids,rivals in [('seen',seen,unseen),('unseen',unseen,seen)]:
        mask=np.isin(y,ids);yy=y[mask];ok=pred[mask]==yy
        # class macro avoids sample count differences across classes
        def macro(v):
            return float(np.mean([np.asarray(v)[yy==c].mean() for c in ids]))
        rows.append(dict(group=cohort,n=int(mask.sum()),classes=len(ids),
            within_candidates=len(blocks[0]),accuracy=100*macro(ok),
            within_accuracy=100*macro(within[mask]),
            within_margin=macro(wm[mask]),mean_margin=macro(margin[mask]),
            cross_group_error=100*macro(np.isin(pred[mask],rivals))))
    return rows,pred,within

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    base=len(dm.class_index_in_task[0])
    expected=100 if dataset=='cub200' else 60
    if base!=expected or not np.array_equal(dm.class_index_in_task[0],np.arange(base)):
        raise ValueError('Unexpected base protocol')
    fp=fingerprint(dm,cfg)
    # Read TRAIN arrays only from existing frozen CLIP cache. Never
    # encode or read official test feature arrays for this diagnostic.
    cache_path=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+'.npz')
    if not cache_path.exists():raise FileNotFoundError('Existing frozen CLIP cache required: '+str(cache_path))
    with np.load(cache_path,allow_pickle=False) as z:
        ty=z['train_y'];raw=z['train']
    if not np.array_equal(ty,dm.train_targets):raise ValueError('Train label mismatch')
    picked=support_indices(dm,args.seed)[:base]
    if any(len(ix)!=int((ty==c).sum()) or not np.all(ty[ix]==c) for c,ix in enumerate(picked)):
        raise ValueError('Expected full original base classes')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(base)]
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    x=unit(unit(raw[flat].astype(np.float32))-mi);del raw
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    blocks,seen,unseen,pools,queries,fit,local,orders=partition(groups,args.seed)
    qix=np.concatenate(queries);y=ty[flat[qix]]
    # FISTA is label-free, per-image, dictionary fixed externally. Reuse
    # full-base cache, then slice BEFORE any fitting. No heldout data
    # affects learned parameters or normalization statistics.
    W,diag=raw_coeff(x,D,args,Path(args.formal_cache)/dataset,fp,'base')
    W.eliminate_zeros()
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        seen_classes=seen.tolist(),unseen_classes=unseen.tolist(),blocks=blocks.tolist(),
        fitting_samples=len(fit),query_samples=len(qix),shots=list(SHOTS),repeats=REPEATS,
        note='One predefined 80/20 class split of original base classes. Each class reserves one third of its original training images as queries; J1/H3 and K fit only remaining images from seen classes. Original H3 and K training routines; external dictionary and fixed external image mean unchanged. No archived full-base learned maps, no official test evaluation, no R, no novel official classes. Support pools never overlap queries. Seen support pool was used for fitting; unseen support pool was not. Three fixed nested 5/15-shot draws. Full competition uses matched shots for both groups or all seen fitting supports plus five unseen supports (mixed); within metric restricts to disjoint equal-size candidate blocks. Class-macro metrics. Same fixed query set and support draw across epochs. One class partition, not a statistically independent estimate of all novel classes. Training overfit and cross-class transfer may coexist.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'split_indices.npz',fit=flat[fit],query=flat[qix],
        **{f'pool_{c}':flat[p] for c,p in enumerate(pools)},
        **{f'order_{r}_{c}':flat[p] for r,o in enumerate(orders) for c,p in enumerate(o)})
    B,mlog=train_map(W[fit].tocsr(),x[fit],local,Dt,L,args,'H3')
    write_csv(out/'m1_training.csv',mlog);np.savez_compressed(out/'H3_map.npz',B=B.cpu().numpy())
    A,rec=encode_variant(W,x,D,Dt,B,L,args,'J1','all_base')
    del W
    Af=A[fit].tocsr();X=project(Af,Dt);S=sparse_gpu(Af,dev)
    states,logs=train_snapshots(S,X,local,Dt,args,'K',EPOCHS)
    write_csv(out/'training.csv',logs);torch.save(states,out/'maps.pt')
    del Af,X,S
    # No fitting after this point. All views use the very same J1.
    X=project(A,Dt);S=sparse_gpu(A,dev);del A
    rows=[];preds={};allpred={}
    with torch.no_grad():
        for epoch in (0,*EPOCHS):
            if epoch==0:Z=X
            else:
                net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
                net.load_state_dict(states[epoch],strict=True);net.eval().requires_grad_(False)
                Z=mapped(net,S,Dt,X,'K')
            Q=strict_unit(Z[qix])
            for r,order in enumerate(orders):
                for mode in ('matched5','matched15','mixed5'):
                    shot=15 if mode=='matched15' else 5
                    support=[pools[c] if mode=='mixed5' and c in seen else order[c][:shot] for c in range(base)]
                    if any(np.intersect1d(p,qix).size for p in support):raise ValueError('Support/query overlap')
                    bank=strict_unit(torch.stack([Z[p].mean(0) for p in support]))
                    score=(Q@bank.T).cpu().numpy()
                    if not np.isfinite(score).all():raise ValueError('Nonfinite score')
                    data,pred,within=summarize_scores(score,y,seen,unseen,blocks,mode)
                    for row in data:rows.append(dict(epoch=epoch,repeat=r,mode=mode,**row))
                    preds[f'e{epoch}_{mode}_r{r}']=pred.astype(np.int16)
                    allpred[f'e{epoch}_{mode}_r{r}']=within
            write_csv(out/'evaluation.csv',rows)
            print(dataset,'epoch',epoch,'matched5',[(g,round(np.mean([v['within_accuracy'] for v in rows if v['epoch']==epoch and v['mode']=='matched5' and v['group']==g]),3)) for g in ('seen','unseen')],flush=True)
    summary=[]
    metrics=('accuracy','within_accuracy','within_margin','mean_margin','cross_group_error')
    for mode in ('matched5','matched15','mixed5'):
        for epoch in (0,*EPOCHS):
            by={}
            for group in ('seen','unseen'):
                v=[a for a in rows if a['mode']==mode and a['epoch']==epoch and a['group']==group]
                base_rows=[a for a in rows if a['mode']==mode and a['epoch']==0 and a['group']==group]
                if len(v)!=REPEATS or len(base_rows)!=REPEATS:raise ValueError('Incomplete evaluations')
                row=dict(dataset=dataset,mode=mode,epoch=epoch,group=group,
                         optimizer_steps=next((a['steps'] for a in logs if a['epoch']==epoch),0))
                for metric in metrics:
                    a=np.array([r[metric] for r in v]);b=np.array([r[metric] for r in base_rows])
                    row[metric]=float(a.mean());row[metric+'_delta']=float((a-b).mean())
                    row[metric+'_repeat_sd']=float(a.std(ddof=1))
                summary.append(row);by[group]=row
            # Difference of changes, not absolute accuracies.
            by['unseen']['transfer_gap_delta']=by['unseen']['within_accuracy_delta']-by['seen']['within_accuracy_delta']
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,query_train_indices=flat[qix],**preds)
    np.savez_compressed(out/'within_correct.npz',y=y,**allpred)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,raw_solver=diag,reconstruction=rec)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    groups=[np.arange(c*30,(c+1)*30) for c in range(10)]
    blocks,seen,unseen,pools,queries,fit,local,orders=partition(groups,1)
    assert len(seen)==8 and len(unseen)==2 and len(fit)==160
    assert not np.intersect1d(fit,np.concatenate(queries)).size
    assert np.array_equal(np.concatenate(local),np.arange(len(fit)))
    y=np.repeat(np.arange(10),3);s=np.eye(10,dtype=np.float32)[y]
    rows,pred,within=summarize_scores(s,y,seen,unseen,blocks,'matched5')
    assert all(r['accuracy']==r['within_accuracy']==100 and r['cross_group_error']==0 for r in rows)
    # Make a cross-group error without changing within-block prediction.
    i=np.flatnonzero(y==unseen[0])[0];s[i,seen[0]]=2.
    rows,pred,within=summarize_scores(s,y,seen,unseen,blocks,'matched5')
    assert rows[1]['accuracy']<100 and rows[1]['within_accuracy']==100
    from eval_splice_fscil_m2_epochs import self_test as epoch_test
    epoch_test()
    print('Class isolation / equal candidate blocks / matched support / snapshot training PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--formal-cache',default='output/splice_fscil_cache')
    p.add_argument('--output',default='output/splice_fscil_m2_transfer')
    p.add_argument('--kernel-width',type=int,default=64);p.add_argument('--kernel-lr',type=float,default=.001)
    p.add_argument('--kernel-reg',type=float,default=.1);p.add_argument('--kernel-epochs',type=int,default=32,choices=[32])
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.batch,args.kernel_width,args.kernel_lr,args.penalty,args.max_iter,args.tol,args.decomp_batch,args.temperature)<=0 or args.kernel_reg<0:p.error('Invalid settings')
        rows=[]
        for dataset in DATASETS if args.dataset=='all' else [args.dataset]:rows.extend(run(dataset,args))
        write_csv(Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv',rows)
