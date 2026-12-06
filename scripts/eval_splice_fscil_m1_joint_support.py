"""M1 joint support concept acquisition, actual FSCIL.
JNT0 J4; JNT1 O3; JNT2 joint group sparse support refinement;
JNT3 independent L1 refinement matched to JNT2 penalty value at W0.
Same frozen J4 target, original dictionary, finite steps, terminal per-image
budget, base bank and query representation. No M2 or pseudo tasks.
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
from eval_splice_fscil_m1_classification import raw_coeff,refine,REFINE_STEPS
from eval_splice_fscil_m1_budget import capped_raw,budget_project
from eval_splice_fscil_m1_structure import source_run
from eval_splice_fscil_m1_metric_risk import fit_geometry,shrink_geometry
METHODS=('JNT0','JNT1','JNT2','JNT3')

def group_prox(v,threshold):
    # Exact prox of nonnegative constraint + sum column L2 norms.
    u=v.clamp_min(0)
    return u*(1-threshold/u.norm(dim=0,keepdim=True).clamp_min(1e-12)).clamp_min(0)

@torch.no_grad()
def joint_refine(x,a,D,B,L,penalty,group):
    n=len(a)
    # sqrt(n)*L2 column penalty coincides with L1 for identical rows.
    # Match initial scalar regularizer value in independent control,
    # not sparsity, trajectory, or final objective.
    ratio=float(n**.5*a.norm(dim=0).sum()/a.sum().clamp_min(1e-12))
    if ratio<1-1e-5 or ratio>n**.5+1e-5:raise ValueError('Invalid penalty ratio')
    if not group:
        w=refine(x,a,D,B,L,penalty*ratio)
    else:
        dot=(x+x@B)@D.T;w=a;v=a;t=1.
        for _ in range(REFINE_STEPS):
            new=group_prox(v-((v@D)@D.T-dot)/L,penalty*n**.5/(2*L))
            nt=(1+(1+4*t*t)**.5)/2
            v=new+(t-1)/nt*(new-w);w,t=new,nt
    raw=budget_project(w,(a>0).sum(1))
    if not torch.isfinite(raw).all() or ((raw>0).sum(1)>(a>0).sum(1)).any():raise ValueError('Invalid joint code')
    norm=(raw@D).norm(dim=1,keepdim=True)
    if (norm<=1e-12).any():raise ValueError('Zero joint reconstruction; cannot compare fairly')
    z=raw/norm
    return z,ratio

def diagnostics(a,D,target):
    pos=a>0;counts=pos.sum(0)
    union=int((counts>0).sum())
    return dict(mean_nnz=float(pos.sum(1).float().mean()),union_nnz=union,
        shared_all_nnz=int((counts==len(a)).sum()),
        singleton_mass_fraction=float(a[:,counts==1].sum()/a.sum().clamp_min(1e-12)),
        mean_target_cos=float(F.cosine_similarity(a@D,target,dim=1).mean()),
        class_code_norm=float(a.mean(0).norm()))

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
        j4_source=str(source),note='JNT0=J4_E2, JNT1=O3_E2, JNT2 uses group penalty lambda sqrt(n) sum_j ||A_:j||_2, JNT3 uses independent lambda times sqrt(n)*sum_j ||W0_:j||_2 / ||W0||_1 (penalty value matched at original W0 only). Same 32 FISTA-style iterations, same initial W0 and J4 target x+xB, same final per-image original nonzero-count budget, unit reconstruction normalization and class mean. Terminal cap makes this finite procedure not a global optimum. Group sparsity encourages shared atoms but may suppress discriminative rare concepts. Actual five-shot supports only, per arrived class; same base bank and fixed J4 query encoder for all arms. JNT1 O3 fits full real base geometry from unweighted dictionary only. No M2, text descriptions, pseudo tasks, future support statistics, score calibration or test fitting. Single seed exploratory, prior test results already inspected.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={}
    def encode(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        Z=capped_raw(W,x,Dt,B,L,args)
        A,zero=normalize_sparse(Z,D,split)
        if zero.any():raise ValueError('Unexpected zero J4 encoding')
        diags[split]=d
        return W,A
    _,A=encode(centered_all[:cuts[base]],'base')
    bbase=base_means(A,groups[:base],dev)
    ones=torch.ones(len(D),device=dev)
    geom,glogs,grows=fit_geometry(A,bbase,groups[:base],{'E2':Dt})
    del A
    write_csv(out/'geometry_fit.csv',glogs)
    _,Q=encode(test_center,'test')
    qfeat=torch.cat([emb(dense(Q,ix,dev),Dt,ones) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
    del Q
    rows=[];cohorts=[];preds={};summary=[];proto_rows=[];banks={}
    acc={m:[] for m in METHODS}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        counts=[len(ix) for ix in local]
        if t==0:
            ps={name:emb(bbase,Dt,ones,strict=True) for name in METHODS}
        else:
            x=centered_all[i0:i1]
            W,A=encode(x,f'session{t}')
            b=base_means(A,local,dev)
            c3,aa,pre=shrink_geometry(b,geom['E2'],counts)
            ps={'JNT0':emb(b,Dt,ones,strict=True),'JNT1':emb(c3,Dt,ones,strict=True)}
            groups_new={'JNT2':[],'JNT3':[]}
            for c,ix in zip(ids,local):
                xx=torch.as_tensor(x[ix],device=dev,dtype=torch.float32)
                a=dense(W,ix,dev);orig=dense(A,ix,dev)
                target=xx+xx@B
                proto_rows.append(dict(method='JNT0',session=t,class_id=int(c),**diagnostics(orig,Dt,target)))
                for tag,group in [('JNT2',True),('JNT3',False)]:
                    z,ratio=joint_refine(xx,a,Dt,B,L,args.penalty,group)
                    groups_new[tag].append(z.mean(0))
                    proto_rows.append(dict(method=tag,session=t,class_id=int(c),penalty_ratio=ratio,
                        proto_cos_to_J4=float(F.cosine_similarity((z.mean(0)@Dt)[None,:],(orig.mean(0)@Dt)[None,:]).item()),
                        **diagnostics(z,Dt,target)))
            for tag,bb in groups_new.items():ps[tag]=emb(torch.stack(bb),Dt,ones,strict=True)
            write_csv(out/'concept_support.csv',proto_rows)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for name,p in ps.items():
                banks[name]=torch.cat([banks[name],p]) if t else p
                s=(qfeat[ix]@banks[name].T).cpu().numpy()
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
            a=preds[f'JNT0_s{t}'];b=old[f'J4_E2_s{t}']
            checks.append(dict(method='JNT0',session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('J4 reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,geometry_fit=glogs)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    u=torch.tensor([[3.,-1.,0.],[4.,2.,0.]])
    got=group_prox(u,1.)
    torch.testing.assert_close(got,torch.tensor([[2.4,0.,0.],[3.2,1.,0.]]))
    torch.manual_seed(11)
    D=F.normalize(torch.randn(24,8),dim=1);x=F.normalize(torch.randn(5,8),dim=1)
    a=torch.rand(5,24);a[:,12:]=0
    B=torch.zeros(8,8);L=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    for group in (True,False):
        z,r=joint_refine(x,a,D,B,L,.025,group)
        torch.testing.assert_close((z@D).norm(dim=1),torch.ones(5),atol=2e-6,rtol=2e-6)
        assert ((z>0).sum(1)<=(a>0).sum(1)).all()
    a=a[:1].repeat(5,1);x=x[:1].repeat(5,1)
    z1,_=joint_refine(x,a,D,B,L,.025,True);z2,_=joint_refine(x,a,D,B,L,.025,False)
    torch.testing.assert_close(z1@D,z2@D,atol=3e-5,rtol=3e-5)
    print('Group prox / unit code / budget / identical-support limit PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_joint_support')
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
