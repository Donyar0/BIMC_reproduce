"""Return to validated concept extraction: archived J1/J2/J4 x E0/E2/K/K_R.
J1 and J2 share exactly the H3 map; only terminal sparsity cap differs.
J4 is the established capped, classification-trained control.
Refit identical K only for J1 and J2; reuse the archived J4 K unchanged.
No new M1, no LLM, no new classifier operation or test-based selection.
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
M1=('J1','J2','J4')
M2=('E0','E2','K','K_R')
METHODS=tuple(a+'_'+b for a in M1 for b in M2)

@torch.no_grad()
def encode_variant(W,x,D,Dt,B,L,args,tag,split):
    Z=refined_raw(W,x,Dt,B,L,args) if tag=='J1' else capped_raw(W,x,Dt,B,L,args)
    Z=Z.tocsr();Z.eliminate_zeros()
    if (Z.data<0).any() or not np.isfinite(Z.data).all():
        raise ValueError('Invalid raw coefficients')
    if tag!='J1' and np.any(Z.getnnz(axis=1)>W.getnnz(axis=1)):
        raise ValueError('Hard budget violated')
    r=np.asarray(Z@D)
    n=np.linalg.norm(r,axis=1)
    l2=np.square(x-r).sum(1)
    l1=np.asarray(Z.sum(1)).ravel()
    row=dict(variant=tag,split=split,n=len(x),mean_nnz=float(Z.getnnz(axis=1).mean()),
        raw_mse_sum=float(l2.mean()),lasso_objective=float((l2+args.penalty*l1).mean()),
        mean_reconstruction_cosine=float(((x*r).sum(1)/np.maximum(n,1e-12)).mean()),
        zero_rows=int((n<=1e-12).sum()))
    A,zero=normalize_sparse(Z,D,tag+'/'+split)
    if zero.any():raise ValueError(f'{tag}/{split}: zero encoding; cannot run exact matched K training')
    return A,row

@torch.no_grad()
def features_for(A,D,net):
    x=project(A,D)
    return {'E':x,'K':mapped(net,sparse_gpu(A,D.device),D,x,'K')}

def factorial_effects(summary):
    by={r['method']:r for r in summary}
    rows=[]
    for metric in ('avg','final'):
        for tag in M1:
            v=lambda m:by[tag+'_'+m][metric]
            rows.append(dict(metric=metric,variant=tag,
                interaction_gain=v('K')-v('E0'),aggregation_gain=v('E2')-v('E0'),
                full_gain=v('K_R')-v('E0'),interaction_given_aggregation=v('K_R')-v('E2'),
                aggregation_given_interaction=v('K_R')-v('K'),
                interaction_synergy=v('K_R')-v('K')-v('E2')+v('E0')))
    return rows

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
    states=torch.load(oldsource/'maps.pt',map_location=dev,weights_only=True)
    maps={'J1':B1,'J2':B1,'J4':B}
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        m1_source=str(source),roles_source=str(oldsource),h3_source=str(h3source),
        note='J1 archived H3 without terminal hard budget, J2 same H3 with original hard budget, J4 archived budget-trained classification map. J1/J2 isolate inference cap on the same map, J4 comparison also changes map training. K fit separately for J1/J2 using the existing full-base LOO protocol; J4 K loaded unchanged from archived roles. E2/K_R use the same existing noise-floor normalization. No new M1 training, external text, replay, test fitting, ensemble or M3. Official test exploration, one seed. No claim of a final method.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={};recon_rows=[];logs=[];nets={};base_mom={}
    def raw_split(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        diags[split]=d;return W
    def encode(W,x,tag,split):
        A,r=encode_variant(W,x,D,Dt,maps[tag],L,args,tag,split)
        recon_rows.append(r);return A
    xb=centered_all[:cuts[base]]
    W=raw_split(xb,'base')
    for tag in M1:
        A=encode(W,xb,tag,'base')
        X=project(A,Dt);S=sparse_gpu(A,dev)
        if tag=='J4':
            net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
            net.load_state_dict(states[tag],strict=True);net.eval().requires_grad_(False)
        else:
            net,log=train_context(S,X,groups[:base],Dt,args,'K')
            logs.extend(dict(variant=tag,**r) for r in log)
            net.eval().requires_grad_(False)
        nets[tag]=net
        with torch.no_grad():
            base_mom[tag]={'E':mean_moments(X,groups[:base]),
                'K':mean_moments(mapped(net,S,Dt,X,'K'),groups[:base])}
        del A,X,S
    del W
    write_csv(out/'training.csv',logs)
    torch.save({k:v.state_dict() for k,v in nets.items()},out/'maps.pt')
    # No fitting after this point.
    W=raw_split(test_center,'test')
    q={}
    for tag in M1:
        A=encode(W,test_center,tag,'test')
        q[tag]={k:strict_unit(v) for k,v in features_for(A,Dt,nets[tag]).items()}
        del A
    del W
    means={};norms={};dens={}
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];pair_rows=[]
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:mom=base_mom
        else:
            xx=centered_all[i0:i1]
            W=raw_split(xx,f'session{t}');mom={}
            for tag in M1:
                A=encode(W,xx,tag,f'session{t}')
                mom[tag]={k:mean_moments(v,local) for k,v in features_for(A,Dt,nets[tag]).items()}
                del A
            del W
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        st={}
        for tag in M1:
            for k,(m,n,d,diag) in mom[tag].items():
                key=(tag,k)
                means[key]=append(means.get(key),m)
                norms[key]=append(norms.get(key),n)
                dens[key]=append(dens.get(key),d)
                moment_rows.extend(dict(variant=tag,kernel=k,class_id=int(c),session=t,
                    group='base' if c<base else 'novel',**r) for c,r in zip(ids,diag))
                cos=q[tag][k][ix]@strict_unit(means[key]).T
                st[tag+'_'+('E0' if k=='E' else 'K')]=cos
                st[tag+'_'+('E2' if k=='E' else 'K_R')]=cos*(norms[key]/dens[key])
        if any(not torch.isfinite(v).all() for v in st.values()):raise ValueError('Nonfinite scores')
        ss={k:v.cpu().numpy() for k,v in st.items()}
        for name,score in ss.items():
            tag=name.split('_')[0]
            refok=ss[tag+'_E0'].argmax(1)==yy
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
                pair_rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    rescued=int((ok&~refok&mask).sum()),harmed=int((~ok&refok&mask).sum()),
                    delta_accuracy=float(100*(ok[mask].mean()-refok[mask].mean()))))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'kernel_moments.csv',moment_rows);write_csv(out/'paired_effects.csv',pair_rows)
        write_csv(out/'reconstruction.csv',recon_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    write_csv(out/'factorial_effects.csv',factorial_effects(summary))
    checks=[]
    for path,pairs in [(source/'predictions.npz',[(tag+'_E0',tag+'_E2') for tag in M1]),
        (oldsource/'predictions.npz',[('J4_'+tag,'J4_'+tag) for tag in M2])]:
        with np.load(path,allow_pickle=False) as old:
            if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
            for tag,ref in pairs:
                for t in range(len(tasks)):
                    a=preds[f'{tag}_s{t}'];b=old[f'{ref}_s{t}']
                    checks.append(dict(method=tag,reference=ref,source=str(path),session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    # Archived deterministic M1 baselines and unchanged E2 must match.
    # K and K_R refit can differ slightly across GPU/library versions.
    fixed=[r['agreement'] for r in checks]
    if min(fixed)<.999:raise ValueError('Archived deterministic reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        parameters_per_m2=sum(p.numel() for p in nets['J4'].parameters()),
        min_fixed_reference_agreement=min(fixed),min_all_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    from eval_splice_fscil_m2_context import self_test as context_test
    from eval_splice_fscil_m1_budget import self_test as budget_test
    context_test()
    budget_test()
    vals={'E0':70.,'E2':71.,'K':72.,'K_R':74.}
    rows=[dict(method=m+'_'+k,avg=v,final=v-1) for m in M1 for k,v in vals.items()]
    for r in factorial_effects(rows):
        assert r['full_gain']==4 and r['interaction_gain']==2 and r['interaction_synergy']==1
    print('Archived budget operator / matched K / factorial effect arithmetic PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m12_recovery')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--h3-root',default='output/splice_fscil_m1_classification')
    p.add_argument('--kernel-width',type=int,default=64)
    p.add_argument('--kernel-epochs',type=int,default=2)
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
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
