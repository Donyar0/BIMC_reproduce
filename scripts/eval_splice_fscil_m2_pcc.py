"""Pair-conditioned concept contrast (PCC), standalone M2 on frozen J1.
One pair-specific reliability-weighted prototype contrast and maximin
decision over current competitors. No K/R inside PCC, no new training.
Global prototype-only control separates local context from asymmetric
readout; uncorrected pair control isolates the finite-support correction.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices
from eval_splice_fscil_m1_classification import raw_coeff
from eval_splice_fscil_m1_budget import load_h3
from eval_splice_fscil_m1_structure import source_run
from eval_splice_fscil_m12_complement import find_roles
from eval_splice_fscil_m12_recovery import encode_variant
from eval_splice_fscil_m2_epochs import find_recovery
from eval_splice_fscil_m2_transfer import partition,summarize_scores,REPEATS
from eval_splice_fscil_m2_context import sparse_gpu,mapped
from eval_splice_fscil_m2_kernel import ResidualMap,project,strict_unit,mean_moments

METHODS=('J1','J1_R','K2','K2_R','CCM','GLOBAL_PROTO','PAIR_U','PCC')
TRANSFER_METHODS=('J1','K2','K8','CCM','GLOBAL_PROTO','PAIR_U','PCC')

def moments(A,groups,dev):
    # Per-class sufficient statistics in normalized J1 coefficient space.
    # Sparse second moments; no dense sample-by-vocabulary matrices.
    mu=[];var=[];counts=[]
    for ix in groups:
        n=len(ix)
        if n<2:raise ValueError('Need two support samples')
        a=A[ix].astype(np.float64)
        m=np.asarray(a.mean(0)).ravel()
        v=(np.asarray(a.multiply(a).sum(0)).ravel()-n*m*m)/(n-1)
        if not np.isfinite(v).all() or v.min()<-1e-9:raise ValueError('Invalid coefficient variance')
        mu.append(m);var.append(np.maximum(v,0));counts.append(n)
    return (torch.as_tensor(np.stack(mu),device=dev,dtype=torch.float32),
            torch.as_tensor(np.stack(var),device=dev,dtype=torch.float32),
            torch.as_tensor(counts,device=dev,dtype=torch.float32))

def metric(mu,var,n,correct=True):
    if len(mu)<2 or (n<2).any():raise ValueError('Invalid context')
    # B is unbiased across class means, not across all images. Under
    # independent support sampling, its noise contribution is mean(var/n).
    B=mu.var(dim=0,unbiased=True)
    W=var.mean(0)
    noise=(var/n[:,None]).mean(0)
    signal=(B-noise).clamp_min(0) if correct else B
    denom=signal+W
    rho=torch.where(denom>0,signal/denom.clamp_min(torch.finfo(mu.dtype).tiny),torch.zeros_like(denom))
    if not torch.isfinite(rho).all():raise ValueError('Invalid concept reliability')
    # Identity-anchored atom gain: w^2=1+rho, no learned or swept strength.
    # This preserves nonzero atom coefficients, not necessarily accuracy
    # or the original reconstructed direction. No extra classifier score.
    w=(1+rho.clamp(0,1)).sqrt()
    return w,dict(mean_rho=float(rho.mean()),mean_weight=float(w.mean()),
        active_signal=int((signal>0).sum()),mean_between=float(B.mean()),
        mean_noise=float(noise.mean()),mean_within=float(W.mean()))

def weighted_scores(Q,mu,D,w):
    # One common, symmetric contextual atom map for query and support.
    # Full semantic cross terms remain via D D^T; not diagonal Mahalanobis
    # in CLIP feature space. No covariance matrix is estimated/inverted.
    dw=w[:,None]*D
    return strict_unit(project(Q,dw))@strict_unit(mu@dw).T


def pair_readout(q,mu,var,n,D,groups,correct=True,identity=False,block=4):
    # For every unordered pair the same positive atom gain is applied to
    # BOTH class means. Compute ordered pairs in small batches to avoid a
    # C x C x V tensor. Query remains original unit J1 representation.
    # Pair margin q dot (p_c^cd - p_d^cd) is antisymmetric; score of c
    # is its minimum margin to another candidate (maximin rule).
    # In the identity/global metric case this preserves cosine argmax.
    # Unlike symmetric CCM, this is a pair-conditioned PROTOTYPE readout.
    C=len(mu);dev=mu.device
    if C<2 or (n<2).any():raise ValueError('Invalid pair context')
    membership=torch.full((C,),-1,device=dev,dtype=torch.long)
    for g,ids in enumerate(groups):
        ids=torch.as_tensor(ids,device=dev,dtype=torch.long)
        if len(ids)<2 or (membership[ids]>=0).any():raise ValueError('Invalid candidate partition')
        membership[ids]=g
    if (membership<0).any():raise ValueError('Incomplete candidate partition')
    scores=[];within=[];rhos=[];row_norms=[];wins=[]
    ids=torch.arange(C,device=dev)
    noise=var/n[:,None]
    for i in range(0,C,block):
        j=min(i+block,C);ii=ids[i:j]
        diff=(mu[i:j,None,:]-mu[None,:,:]).square()
        signal=(diff-noise[i:j,None,:]-noise[None,:,:]).clamp_min(0) if correct else diff
        den=signal+var[i:j,None,:]+var[None,:,:]
        rho=torch.where(den>0,signal/den.clamp_min(torch.finfo(mu.dtype).tiny),torch.zeros_like(den)).clamp(0,1)
        w=torch.ones_like(rho) if identity else (1+rho).sqrt()
        p=strict_unit((w*mu[i:j,None,:]).reshape(-1,mu.shape[1])@D).reshape(j-i,C,-1)
        r=strict_unit((w*mu[None,:,:]).reshape(-1,mu.shape[1])@D).reshape(j-i,C,-1)
        normal=p-r
        margin=(q@normal.reshape(-1,D.shape[1]).T).reshape(len(q),j-i,C)
        diag=ii[:,None]==ids[None,:]
        m=margin.masked_fill(diag[None,:,:],float('inf'))
        scores.append(m.min(-1).values)
        same=membership[ii,None]==membership[None,:]
        within.append(m.masked_fill(~same[None,:,:],float('inf')).min(-1).values)
        wins.append((m.min(-1).values>0))
        rhos.append(float(rho.masked_select((~diag)[:,:,None]).sum()))
        row_norms.append(float(normal.norm(dim=-1).masked_select(~diag).sum()))
        del diff,signal,den,rho,w,p,r,normal,margin,m
    s=torch.cat(scores,dim=1);z=torch.cat(within,dim=1)
    if not torch.isfinite(s).all() or not torch.isfinite(z).all():raise ValueError('Nonfinite pair scores')
    # No strict Condorcet winner iff no class beats every other class.
    no_winner=float(100*(~torch.cat(wins,dim=1).any(1)).float().mean())
    return s,z,dict(mean_rho=sum(rhos)/(C*(C-1)*mu.shape[1]),
        mean_normal_norm=sum(row_norms)/(C*(C-1)),no_strict_winner_pct=no_winner)

def global_proto(q,mu,D,w):
    return q@strict_unit((mu*w)@D).T


def load_net(state,D,args):
    net=ResidualMap(D.shape[1],args.kernel_width).to(D.device)
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False)

def find_transfer(args,dataset,fp,flat,blocks,seen,unseen,fit,qix,pools,orders):
    paths=sorted((Path(args.transfer_root)/dataset).glob(f'seed_{args.seed}_*/metadata.json'))
    hits=[]
    keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','kernel_width','kernel_lr','kernel_reg')
    for p in paths:
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if m['blocks']!=blocks.tolist() or m['seen_classes']!=seen.tolist() or m['unseen_classes']!=unseen.tolist():continue
        if not all((p.parent/k).exists() for k in ('split_indices.npz','H3_map.npz','maps.pt','predictions.npz')):continue
        with np.load(p.parent/'split_indices.npz',allow_pickle=False) as z:
            if not np.array_equal(z['fit'],flat[fit]) or not np.array_equal(z['query'],flat[qix]):continue
            if not all(np.array_equal(z[f'pool_{c}'],flat[ix]) for c,ix in enumerate(pools)):continue
            if not all(np.array_equal(z[f'order_{r}_{c}'],flat[ix]) for r,o in enumerate(orders) for c,ix in enumerate(o)):continue
        hits.append(p.parent)
    if len(hits)!=1:raise ValueError(f'Expected one completed isolated transfer archive, found {hits}')
    return hits[0]

@torch.no_grad()
def transfer(dataset,args):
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
    out=Path(args.output)/'transfer'/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    blocks,seen,unseen,pools,queries,fit,local,orders=partition(groups,args.seed)
    qix=np.concatenate(queries);y=ty[flat[qix]]
    # FISTA is label-free, per-image, dictionary fixed externally. Reuse
    # full-base cache, then slice BEFORE any fitting. No heldout data
    # affects learned parameters or normalization statistics.
    W,diag=raw_coeff(x,D,args,Path(args.formal_cache)/dataset,fp,'base')
    W.eliminate_zeros()
    reference=find_transfer(args,dataset,fp,flat,blocks,seen,unseen,fit,qix,pools,orders)
    with np.load(reference/'H3_map.npz',allow_pickle=False) as z:
        B=torch.as_tensor(z['B'],device=dev,dtype=torch.float32)
    if B.shape!=(D.shape[1],D.shape[1]) or not torch.isfinite(B).all():raise ValueError('Invalid isolated H3')
    A,rec=encode_variant(W,x,D,Dt,B,L,args,'J1','all_base')
    del W
    states=torch.load(reference/'maps.pt',map_location=dev,weights_only=True)
    X=project(A,Dt);S=sparse_gpu(A,dev)
    views={'J1':X}
    for e in (2,8):views['K'+str(e)]=mapped(load_net(states[e],Dt,args),S,Dt,X,'K')
    del S
    Q=A[qix].tocsr()
    rows=[];weights=[];checks=[];preds={}
    with np.load(reference/'predictions.npz',allow_pickle=False) as ref:
        if not np.array_equal(ref['y'],y):raise ValueError('Isolated label mismatch')
        for r,order in enumerate(orders):
            for mode in ('matched5','matched15','mixed5'):
                shot=15 if mode=='matched15' else 5
                supports=[pools[c] if mode=='mixed5' and c in seen else order[c][:shot] for c in range(base)]
                if any(np.intersect1d(ix,qix).size for ix in supports):raise ValueError('Support/query overlap')
                mu,var,n=moments(A,supports,dev)
                ss={}
                for name,Z in views.items():
                    bank=strict_unit(torch.stack([Z[ix].mean(0) for ix in supports]))
                    ss[name]=(strict_unit(Z[qix])@bank.T).cpu().numpy()
                w,diag=metric(mu,var,n,True)
                q=strict_unit(X[qix])
                ss['CCM']=weighted_scores(Q,mu,Dt,w).cpu().numpy()
                ss['GLOBAL_PROTO']=global_proto(q,mu,Dt,w).cpu().numpy()
                local_scores={}
                for name,correct in [('PAIR_U',False),('PCC',True)]:
                    pair,local,diag=pair_readout(q,mu,var,n,Dt,blocks,correct)
                    ss[name]=pair.cpu().numpy();local_scores[name]=local.cpu().numpy()
                    weights.append(dict(method=name,mode=mode,repeat=r,**diag))
                for name,s in ss.items():
                    data,pred,within=summarize_scores(s,y,seen,unseen,blocks,mode)
                    if name in local_scores:
                        lr,_,within=summarize_scores(local_scores[name],y,seen,unseen,blocks,mode)
                        for row,lrow in zip(data,lr):
                            row['within_accuracy']=lrow['within_accuracy']
                            row['within_margin']=lrow['within_margin']
                    rows.extend(dict(method=name,mode=mode,repeat=r,**v) for v in data)
                    preds[f'{name}_{mode}_r{r}']=pred.astype(np.int16)
                    if name in views:
                        e=0 if name=='J1' else int(name[1:])
                        old=ref[f'e{e}_{mode}_r{r}']
                        checks.append(dict(method=name,mode=mode,repeat=r,agreement=float((pred==old).mean())))
    write_csv(out/'evaluation.csv',rows);write_csv(out/'metric_stats.csv',weights)
    write_csv(out/'reference_agreement.csv',checks)
    if min(v['agreement'] for v in checks)<.999:raise ValueError('Isolated reference mismatch')
    summary=[]
    for mode in ('matched5','matched15','mixed5'):
        for name in TRANSFER_METHODS:
            for group in ('seen','unseen'):
                v=[r for r in rows if r['mode']==mode and r['method']==name and r['group']==group]
                b=[r for r in rows if r['mode']==mode and r['method']=='J1' and r['group']==group]
                row=dict(dataset=dataset,mode=mode,method=name,group=group)
                for k in ('accuracy','within_accuracy','within_margin','mean_margin','cross_group_error'):
                    row[k]=float(np.mean([a[k] for a in v]))
                    row[k+'_delta']=row[k]-float(np.mean([a[k] for a in b]))
                summary.append(row)
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,query_train_indices=flat[qix],**preds)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),complete=True,reference=str(reference),
        feature_fingerprint=fp,elapsed_seconds=time.monotonic()-start,min_reference_agreement=min(v['agreement'] for v in checks),
        note='No official test feature arrays loaded. Reuse isolated J1/K; current supports only for CCM/PCC. PCC compares each pair using a shared pair-specific gain on prototypes, original J1 query, maximin margin. GLOBAL_PROTO uses the same prototype-only readout with global weights; PAIR_U omits sampling noise subtraction. Within-block PCC recomputes minimum only over rivals in that block. Three repeats, one class partition. No new training or query-based fitting.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE transfer',out,flush=True)
    return summary

@torch.no_grad()
def formal(dataset,args):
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
    out=Path(args.output)/'formal'/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    centered_all=unit(raw-mi);test_center=unit(test-mi)
    L=float(torch.linalg.eigvalsh(Dt.T@Dt).max())*1.001
    B,w,source=source_run(args.source_root,dataset,args,fp,picked,dev,D.shape[1],len(D))
    oldsource=find_roles(args.roles_root,dataset,args,fp,picked,source)
    B1,h3source=load_h3(args.h3_root,dataset,args,fp,picked,dev,D.shape[1])
    budget_meta=json.loads((source/'metadata.json').read_text())
    if Path(budget_meta['h3_source']).resolve()!=h3source.resolve():raise ValueError('H3 source mismatch')
    reference=find_recovery(args,dataset,fp,picked,source,oldsource,h3source)
    state=torch.load(reference/'maps.pt',map_location=dev,weights_only=True)['J1']
    net=load_net(state,Dt,args)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),complete=False,reference=str(reference),
        feature_fingerprint=fp,h3_source=str(h3source),
        note='Frozen full-base J1 and archived K2. PCC is a standalone pair-conditioned prototype contrast, no K/R inside. Store per-class normalized coefficient mean, variance, count. Query remains original J1. Shared pair-specific gain for both prototypes, antisymmetric pair margin, maximin over current rivals; within-group recomputes min over group rivals. Global prototype-only and uncorrected pair controls. No historical image replay, covariance inverse, score ensemble or new fitting. Same fixed gain as CCM, no sweep. O(C^2) pair construction; batched processing. Official test exploratory; no test-based selection.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    def encode(x,split):
        W,_=raw_coeff(x,D,args,cache,fp,split)
        W.eliminate_zeros()
        A,_=encode_variant(W,x,D,Dt,B1,L,args,'J1',split)
        return A
    Q=encode(test_center,'test')
    xq=project(Q,Dt)
    q={'J1':strict_unit(xq),'K2':strict_unit(mapped(net,sparse_gpu(Q,dev),Dt,xq,'K'))}
    mu=var=n=None;means={};norms={};dens={}
    rows=[];cohorts=[];checks=[];preds={};weights=[];acc={m:[] for m in METHODS}
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    with np.load(reference/'predictions.npz',allow_pickle=False) as ref:
        if not np.array_equal(ref['y'],y):raise ValueError('Formal label mismatch')
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
            local=[groups[c]-i0 for c in ids]
            A=encode(centered_all[i0:i1],'base' if t==0 else f'session{t}')
            m,v,nn=moments(A,local,dev)
            mu=append(mu,m);var=append(var,v);n=append(n,nn)
            x=project(A,Dt)
            for name,Z in [('J1',x),('K2',mapped(net,sparse_gpu(A,dev),Dt,x,'K'))]:
                mm,nm,dd,_=mean_moments(Z,local)
                means[name]=append(means.get(name),mm)
                norms[name]=append(norms.get(name),nm);dens[name]=append(dens.get(name),dd)
            del A,x,Z
            end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix));prev=int(ends[t-1]) if t else 0
            masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,'current':yy>=prev,'previous':yy<prev}
            ss={}
            for name in q:
                s=q[name][ix]@strict_unit(means[name]).T
                ss[name]=s.cpu().numpy();ss[name+'_R']=(s*(norms[name]/dens[name])).cpu().numpy()
            w,diag=metric(mu,var,n,True)
            ss['CCM']=weighted_scores(Q[ix].tocsr(),mu,Dt,w).cpu().numpy()
            ss['GLOBAL_PROTO']=global_proto(q['J1'][ix],mu,Dt,w).cpu().numpy()
            group_ids=[np.arange(base)]+([np.arange(base,end)] if end>base else [])
            local_scores={}
            for name,correct in [('PAIR_U',False),('PCC',True)]:
                pair,local,diag=pair_readout(q['J1'][ix],mu,var,n,Dt,group_ids,correct)
                ss[name]=pair.cpu().numpy();local_scores[name]=local.cpu().numpy()
                weights.append(dict(session=t,method=name,**diag))
            if set(ss)!=set(METHODS):raise ValueError('Unexpected method set')
            for name,s in ss.items():
                if not np.isfinite(s).all():raise ValueError('Nonfinite scores')
                pr=s.argmax(1);ok=pr==yy;acc[name].append(float(100*ok.mean()))
                preds[f'{name}_s{t}']=pr.astype(np.int16)
                other=s.copy();other[ar,yy]=-np.inf
                margin=s[ar,yy]-other.max(1)
                references={'J1':'J1_E0','J1_R':'J1_E2','K2':'J1_K','K2_R':'J1_K_R'}
                if name in references:
                    old=ref[f'{references[name]}_s{t}']
                    checks.append(dict(method=name,session=t,agreement=float((pr==old).mean())))
                for group,mask in masks.items():
                    if not mask.any():continue
                    row=dict(method=name,session=t,group=group,n=int(mask.sum()),accuracy=float(100*ok[mask].mean()),
                        mean_margin=float(margin[mask].mean()),within_group_accuracy=None,
                        novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                        base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None)
                    ls=local_scores.get(name,s)
                    if group=='novel':row['within_group_accuracy']=float(100*((ls[mask,base:].argmax(1)+base)==yy[mask]).mean())
                    elif group=='base':row['within_group_accuracy']=float(100*(ls[mask,:base].argmax(1)==yy[mask]).mean())
                    rows.append(row)
                for j in range(t+1):
                    mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                    cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
            write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts);write_csv(out/'metric_stats.csv',weights)
            print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
    summary=[dict(dataset=dataset,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)) for m,v in acc.items()]
    write_csv(out/'summary.csv',summary);write_csv(out/'reference_agreement.csv',checks)
    if min(v['agreement'] for v in checks)<.999:raise ValueError('Formal reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,min_reference_agreement=min(v['agreement'] for v in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE formal',out,flush=True);return summary

def self_test():
    import scipy.sparse as sp
    a=np.array([[1.,0.,1.],[1.,0.,1.],[0.,1.,1.],[0.,1.,1.]],dtype=np.float32)
    A=sp.csr_matrix(a);D=torch.eye(3)
    mu,var,n=moments(A,[np.arange(2),np.arange(2,4)],D.device)
    w,diag=metric(mu,var,n)
    torch.testing.assert_close(w,torch.tensor([2.,2.,1.]).sqrt())
    # Permutation invariance of the common context.
    wp,_=metric(mu.flip(0),var.flip(0),n.flip(0))
    torch.testing.assert_close(w,wp)
    # Noise-only class-mean differences must not be amplified.
    noisy=torch.ones_like(var)*2
    w0,_=metric(mu,noisy,n)
    torch.testing.assert_close(w0,torch.ones_like(w0))
    s=weighted_scores(A,mu,D,torch.ones(3))
    torch.testing.assert_close(s,strict_unit(torch.from_numpy(a))@strict_unit(mu).T)
    assert s.argmax(1).tolist()==[0,0,1,1]
    q=strict_unit(torch.from_numpy(a))
    full,local,diag=pair_readout(q,mu,var,n,D,[np.arange(2)],identity=True)
    torch.testing.assert_close(full[:,0],s[:,0]-s[:,1])
    torch.testing.assert_close(full[:,1],-full[:,0])
    assert torch.equal(full.argmax(1),s.argmax(1))
    p,z,d=pair_readout(q,mu,var,n,D,[np.arange(2)])
    assert torch.equal(p.argmax(1),s.argmax(1)) and d['no_strict_winner_pct']==0
    # Four classes: maximin identity and group-specific ranks.
    m=torch.tensor([[1.,0.,.1],[0.,1.,.1],[.2,0.,1.],[.1,1.,.2]])
    vv=torch.zeros_like(m);nn=torch.full((4,),5.)
    q=strict_unit(m);raw=q@strict_unit(m).T
    p,z,d=pair_readout(q,m,vv,nn,D,[np.array([0,1]),np.array([2,3])],identity=True,block=2)
    assert torch.equal(p.argmax(1),raw.argmax(1))
    assert torch.equal(z[:,:2].argmax(1),raw[:,:2].argmax(1))
    assert torch.equal(z[:,2:].argmax(1),raw[:,2:].argmax(1))
    # Permuting candidates must permute output, including contextual pairs.
    order=torch.tensor([2,0,3,1])
    p,_,_=pair_readout(q,m,vv,nn,D,[np.arange(4)])
    perm,_,_=pair_readout(q,m[order],vv[order],nn[order],D,[np.arange(4)])
    torch.testing.assert_close(perm,p[:,order],atol=1e-6,rtol=1e-5)
    print('Pair antisymmetry / maximin identity / within-group / permutation PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_pcc')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--h3-root',default='output/splice_fscil_m1_classification')
    p.add_argument('--kernel-width',type=int,default=64)
    p.add_argument('--kernel-epochs',type=int,default=2,choices=[2])
    p.add_argument('--transfer-root',default='output/splice_fscil_m2_transfer')
    p.add_argument('--protocol',choices=['transfer','formal','both'],default='transfer')
    p.add_argument('--recovery-root',default='output/splice_fscil_m12_recovery')
    p.add_argument('--recovery-run',default=None)
    p.add_argument('--kernel-lr',type=float,default=.001)
    p.add_argument('--kernel-reg',type=float,default=.1)
    p.add_argument('--relation-root',default='output/splice_fscil_m2_relation')
    p.add_argument('--source-root',default='output/splice_fscil_m1_budget')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--reg',type=float,default=.1);p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if min(args.kernel_width,args.kernel_epochs,args.kernel_lr)<=0 or args.kernel_reg<0:p.error('Invalid kernel settings')
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and (args.data_root or args.recovery_run):p.error('--data-root/--recovery-run requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        for protocol in ('transfer','formal') if args.protocol=='both' else (args.protocol,):
            results=[]
            for ds in DATASETS if args.dataset=='all' else [args.dataset]:
                results.extend((transfer if protocol=='transfer' else formal)(ds,args))
            path=Path(args.output)/protocol/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
            write_csv(path,results);print('Combined summary:',path,flush=True)
