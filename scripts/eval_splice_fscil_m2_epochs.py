"""Fixed J1, existing K and R, snapshots at 2/4/8/16/32 epochs.
Identical full-base leave-one-out optimization to train_context, only
capture snapshots. No novel fitting, score ensemble, or test selection.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,emb,normalize_sparse
from eval_splice_fscil_m2_base import base_means
from eval_splice_fscil_m1_classification import raw_coeff
from eval_splice_fscil_m1_budget import capped_raw,load_h3,refined_raw
from eval_splice_fscil_m12_complement import find_roles
from eval_splice_fscil_m1_structure import source_run
from eval_splice_fscil_m2_relation import norm_coeff,relation_eval,scores,multipliers,REL_BATCH
from eval_splice_fscil_m2_relation_attribution import find_relation,self_scores,support_moments,interventions
from torch import nn
from eval_splice_fscil_m2_kernel import ResidualMap,strict_unit,own_logits,project,mean_moments
from eval_splice_fscil_m2_context import sparse_gpu,train_context,mapped
from eval_splice_fscil_m2_crossmatch import find_context

from eval_splice_fscil_m12_recovery import encode_variant
EPOCHS=(2,4,8,16,32)
KEYS=('E',)+tuple('K'+str(e) for e in EPOCHS)
METHODS=('J1','J1_R')+tuple('K'+str(e)+suffix for e in EPOCHS for suffix in ('','_R'))

def train_snapshots(A,X,groups,D,args,tag,epochs):
    dev=D.device
    torch.manual_seed(args.seed)
    net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=args.kernel_lr,weight_decay=.01)
    n=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=D.dtype)
    yy=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(yy))) or (n<2).any():raise ValueError('Invalid base groups')
    labels=torch.as_tensor(yy,device=dev)
    # Compute exact current-map support means, differentiable through all
    # base supports; subtract the current query's own transformed row.
    M=F.one_hot(labels,len(groups)).T.to(X.dtype)
    p0=(M@X)/n[:,None]
    rng=np.random.default_rng(args.seed)
    batch=8*len(groups);logs=[];step=0;states={}
    for epoch in range(1,max(epochs)+1):
        order=rng.permutation(len(yy));stats=np.zeros(5)
        for start in range(0,len(order),batch):
            ix=torch.as_tensor(order[start:start+batch],device=dev)
            y=labels[ix];q0=X[ix]
            z=mapped(net,A,D,X,tag)
            sums=M@z;p=sums/n[:,None];q=z[ix]
            own=(sums[y]-q)/(n[y,None]-1)
            own0=(n[y,None]*p0[y]-q0)/(n[y,None]-1)
            s=own_logits(q,p,own,y)
            ce=F.cross_entropy(args.temperature*s,y)
            def drift(u,v):
                return ((u-v).square().sum(1)/v.square().sum(1).clamp_min(1e-12)).mean()
            reg=(drift(q,q0)+drift(p,p0)+drift(own,own0))/3
            loss=ce+args.kernel_reg*reg
            opt.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise ValueError('Nonfinite training')
            opt.step();step+=1
            if any(not torch.isfinite(p).all() for p in net.parameters()):raise ValueError('Nonfinite parameters')
            stats+=len(ix)*np.array([float(ce.detach()),float(reg.detach()),float(loss.detach()),
                float((s.argmax(1)==y).float().mean()),len(ix)])
        with torch.no_grad():
            z=mapped(net,A,D,X,tag)
            p=(M@z)/n[:,None]
            # Report current-map training accuracy in bounded chunks.
            correct=0;drift_total=0.
            for i in range(0,len(yy),1024):
                ix=slice(i,min(i+1024,len(yy)));q=z[ix];y=labels[ix]
                own=(n[y,None]*p[y]-q)/(n[y,None]-1)
                correct+=int((own_logits(q,p,own,y).argmax(1)==y).sum())
                drift_total+=float(((q-X[ix]).square().sum(1)/X[ix].square().sum(1).clamp_min(1e-12)).sum())
        row=dict(method=tag,epoch=epoch,steps=step,total_base=len(yy),batch=batch,
            mean_ce=stats[0]/len(yy),mean_drift=stats[1]/len(yy),mean_loss=stats[2]/len(yy),
            online_accuracy=100*stats[3]/len(yy),current_base_loo_accuracy=100*correct/len(yy),
            final_relative_sample_drift=drift_total/len(yy))
        logs.append(row);print('context training',row,flush=True)
        if epoch in epochs:
            states[epoch]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    return states,logs

def find_recovery(args,dataset,fp,picked,source,roles,h3):
    root=Path(args.recovery_root)/dataset
    paths=[Path(args.recovery_run)/'metadata.json'] if args.recovery_run else sorted(root.glob(f'seed_{args.seed}_*/metadata.json'))
    hits=[]
    keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg','kernel_width','kernel_lr','kernel_reg')
    for p in paths:
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp or m.get('seed')!=args.seed:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys) or m['args'].get('kernel_epochs')!=2:continue
        if any(Path(m[k]).resolve()!=v.resolve() for k,v in (('m1_source',source),('roles_source',roles),('h3_source',h3))):continue
        if not all((p.parent/k).exists() for k in ('support_indices.npz','predictions.npz','maps.pt')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if not hits:raise ValueError('No matching recovery reference')
    # Multiple repeats must agree on all archived J1 predictions.
    # Select lexicographically last matching timestamp only after checking.
    with np.load(hits[-1]/'predictions.npz',allow_pickle=False) as ref:
        for p in hits[:-1]:
            with np.load(p/'predictions.npz',allow_pickle=False) as z:
                if set(z.files)!=set(ref.files) or not all(np.array_equal(ref[k],z[k]) for k in ref.files if k=='y' or k.startswith('J1_')):
                    raise ValueError('Recovery repeats differ; specify --recovery-run for one dataset')
    return hits[-1]

@torch.no_grad()
def views(A,D,nets):
    x=project(A,D);s=sparse_gpu(A,D.device)
    return {'E':x,**{k:mapped(net,s,D,x,'K') for k,net in nets.items()}}

def method_names(k):
    return ('J1','J1_R') if k=='E' else (k,k+'_R')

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
    oldsource=find_roles(args.roles_root,dataset,args,fp,picked,source)
    B1,h3source=load_h3(args.h3_root,dataset,args,fp,picked,dev,D.shape[1])
    budget_meta=json.loads((source/'metadata.json').read_text())
    if Path(budget_meta['h3_source']).resolve()!=h3source.resolve():raise ValueError('H3 source mismatch')
    reference=find_recovery(args,dataset,fp,picked,source,oldsource,h3source)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        m1_source=str(source),roles_source=str(oldsource),h3_source=str(h3source),
        recovery_source=str(reference),epochs=list(EPOCHS),method_count=len(METHODS),
        note='Fixed uncapped J1. Original K architecture, AdamW, full-base LOO, CE and drift objective, 8*C batch rule, seed and epoch permutations unchanged. One continuous trajectory; snapshots only at predeclared epochs 2/4/8/16/32. No training or model selection using novel classes or official tests. All checkpoints trained before evaluation; each evaluated independently with the same support selection and optional unchanged R. Different datasets have different optimizer updates per epoch; 32 epochs not a matched-update comparison. Repeated official test exploration, one seed; no final epoch selected on test.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={};recon=[]
    def encode(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        A,r=encode_variant(W,x,D,Dt,B1,L,args,'J1',split)
        diags[split]=d;recon.append(r);return A
    A=encode(centered_all[:cuts[base]],'base')
    X=project(A,Dt);S=sparse_gpu(A,dev)
    states,logs=train_snapshots(S,X,groups[:base],Dt,args,'K',EPOCHS)
    write_csv(out/'training.csv',logs)
    torch.save(states,out/'maps.pt')
    archived=torch.load(reference/'maps.pt',map_location='cpu',weights_only=True)['J1']
    if set(archived)!=set(states[2]):raise ValueError('Archived K parameter names mismatch')
    maxdiff=max(float((archived[k]-states[2][k]).abs().max()) for k in archived)
    info['epoch2_parameter_max_abs_difference']=maxdiff
    nets={}
    for e,state in states.items():
        net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
        net.load_state_dict(state,strict=True);net.eval().requires_grad_(False)
        nets['K'+str(e)]=net
    with torch.no_grad():
        base_mom={'E':mean_moments(X,groups[:base])}
        for k,net in nets.items():
            base_mom[k]=mean_moments(mapped(net,S,Dt,X,'K'),groups[:base])
    del A,X,S
    A=encode(test_center,'test')
    q={k:strict_unit(v) for k,v in views(A,Dt,nets).items()}
    del A
    means={};norms={};dens={}
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];pair_rows=[]
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:mom=base_mom
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            mom={k:mean_moments(v,local) for k,v in views(A,Dt,nets).items()}
            del A
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        ss={}
        for k,(m,n,d,diag) in mom.items():
            means[k]=append(means.get(k),m)
            norms[k]=append(norms.get(k),n)
            dens[k]=append(dens.get(k),d)
            moment_rows.extend(dict(kernel=k,class_id=int(c),session=t,
                group='base' if c<base else 'novel',**r) for c,r in zip(ids,diag))
            cos=q[k][ix]@strict_unit(means[k]).T
            name,with_r=method_names(k)
            ss[name]=cos.cpu().numpy()
            ss[with_r]=(cos*(norms[k]/dens[k])).cpu().numpy()
        if set(ss)!=set(METHODS) or any(not np.isfinite(v).all() for v in ss.values()):
            raise ValueError('Invalid scores')
        for name,score in ss.items():
            ref='J1_R' if name.endswith('_R') else 'J1'
            refok=ss[ref].argmax(1)==yy
            pr=score.argmax(1);ok=pr==yy
            other=score.copy();other[ar,yy]=-np.inf
            margin=score[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
            for group,mask in masks.items():
                if not mask.any():continue
                row=dict(method=name,session=t,group=group,n=int(mask.sum()),
                    accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                    within_group_accuracy=None,cross_group_margin=None)
                if group=='novel':
                    row['within_group_accuracy']=float(100*((score[mask,base:].argmax(1)+base)==yy[mask]).mean())
                    row['cross_group_margin']=float((score[ar,yy][mask]-score[mask,:base].max(1)).mean())
                elif group=='base':
                    row['within_group_accuracy']=float(100*(score[mask,:base].argmax(1)==yy[mask]).mean())
                    if end>base:row['cross_group_margin']=float((score[ar,yy][mask]-score[mask,base:].max(1)).mean())
                rows.append(row)
                pair_rows.append(dict(method=name,reference=ref,session=t,group=group,n=int(mask.sum()),
                    rescued=int((ok&~refok&mask).sum()),harmed=int((~ok&refok&mask).sum()),
                    delta_accuracy=float(100*(ok[mask].mean()-refok[mask].mean()))))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'kernel_moments.csv',moment_rows);write_csv(out/'paired_effects.csv',pair_rows)
        write_csv(out/'reconstruction.csv',recon)
    by={r['epoch']:r for r in logs}
    for m in METHODS:
        v=acc[m];e=0 if m.startswith('J1') else int(m.split('_')[0][1:])
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,epochs=e,
            optimizer_steps=by[e]['steps'] if e else 0,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(reference/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for name,ref in (('J1','J1_E0'),('J1_R','J1_E2'),('K2','J1_K'),('K2_R','J1_K_R')):
            for t in range(len(tasks)):
                a=preds[f'{name}_s{t}'];b=old[f'{ref}_s{t}']
                checks.append(dict(method=name,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Recovery prediction mismatch')
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        parameters_per_m2=sum(p.numel() for p in nets['K2'].parameters()),
        min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    from types import SimpleNamespace
    D=torch.eye(3)
    X=torch.tensor([[1.,.2,0.],[1.,.1,0.],[0.,1.,.1],[0.,1.,.2]])
    A=X.to_sparse().coalesce()
    groups=[np.array([0,1]),np.array([2,3])]
    args=SimpleNamespace(seed=1,kernel_width=4,kernel_lr=.001,kernel_reg=.1,
                         temperature=20.,kernel_epochs=2)
    states,logs=train_snapshots(A,X,groups,D,args,'K',(2,4))
    old,_=train_context(A,X,groups,D,args,'K')
    for k,v in old.state_dict().items():
        torch.testing.assert_close(states[2][k],v,atol=1e-7,rtol=1e-6)
    assert set(states)=={2,4} and len(logs)==4 and logs[-1]['steps']==4
    assert len(set(METHODS))==len(METHODS)==12
    print('Original epoch-2 training equivalence / snapshot count / method names PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_epochs')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--h3-root',default='output/splice_fscil_m1_classification')
    p.add_argument('--kernel-width',type=int,default=64)
    p.add_argument('--kernel-epochs',type=int,default=32,choices=[32])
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
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
