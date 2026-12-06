"""M1 center-shift attribution: frozen S1/S5 factorial and support intervention.
T0 S1 query/S1 bank; T1 S5 query/S5 bank; T2 S5 query/S1 bank;
T3 S1 query/S5 bank; T4 S5 query/center-corrected S5 bank.
No new training, test fitting, true query labels in prediction, or M2.
All variants are diagnostic, not final proposed methods.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_v0 import support_indices
from eval_m1_base_span import normalize,source_run,load_global
VARIANTS=tuple('T'+str(i) for i in range(5))

def find_residual_run(root,dataset,args,fp,picked,source):
    candidates=[]
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in ('backbone','seed','temperature')):continue
        if Path(m['source']).resolve()!=source.resolve():continue
        if not all((p.parent/f).exists() for f in ('support_indices.npz','compensation_parameters.npz','predictions.npz')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if len(z.files)!=len(picked) or not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        candidates.append(p.parent)
    if len(candidates)!=1:raise ValueError(f'Expected one matching complete S run, found {candidates}')
    return candidates[0]

def make_prototypes(x,groups,B,A):
    # B is S1, A is S5. Use exact archived maps for both raw readouts.
    raw0=x+x@B;raw1=x+x@A
    delta=A-B
    p0=[];p1=[];pc=[];rows=[]
    for ix in groups:
        v=x[ix];u=raw0[ix];w=raw1[ix]
        shift=v.mean(0)@delta
        c=w-shift
        torch.testing.assert_close(c.mean(0),u.mean(0),atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(c-c.mean(0),w-w.mean(0),atol=3e-6,rtol=3e-5)
        m0=normalize(u).mean(0);m1=normalize(w).mean(0);mc=normalize(c).mean(0)
        a,b,d=normalize(torch.stack([m0,m1,mc]))
        p0.append(a);p1.append(b);pc.append(d)
        e=v-v.mean(0)
        rows.append(dict(n=len(ix),raw_mean_shift=float(shift.norm()),
            raw_mean_shift_relative=float(shift.norm()/u.mean(0).norm().clamp_min(1e-12)),
            raw_residual_delta_rms=float((e@delta).square().sum(1).mean().sqrt()),
            corrected_raw_center_error=float((c.mean(0)-u.mean(0)).norm()),
            S1_mean_norm=float(m0.norm()),S5_mean_norm=float(m1.norm()),corrected_mean_norm=float(mc.norm()),
            S1_S5_proto_cos=float(a@b),S1_corrected_proto_cos=float(a@d),
            S5_corrected_proto_cos=float(b@d),
            S1_S5_post_normalization_center_shift=float((m0-m1).norm()),
            S1_corrected_post_normalization_center_shift=float((m0-mc).norm())))
    p0,p1,pc=(torch.stack(v) for v in (p0,p1,pc))
    return dict(T0=p0,T1=p1,T2=p0,T3=p1,T4=pc),rows

def attribution(scores,y,base,t):
    # Fixed rival selected by T0. Shapley two-factor average is an exact
    # attribution of score-margin differences, not causal attribution of acc.
    rows=[]
    end=scores['T0'].shape[1];ar=np.arange(len(y))
    for group,mask in [('base',y<base),('novel',y>=base)]:
        if not mask.any():continue
        for typ,lo,hi in [('all',0,end),
            ('within',0 if group=='base' else base,base if group=='base' else end),
            ('cross',base if group=='base' else 0,end if group=='base' else base)]:
            if hi<=lo or (typ=='within' and hi-lo<2):continue
            a=scores['T0'][mask,lo:hi].copy();yy=y[mask]
            inside=(yy>=lo)&(yy<hi)
            a[inside,yy[inside]-lo]=-np.inf
            rival=a.argmax(1)+lo
            m={k:v[ar,y][mask]-v[mask,rival] for k,v in scores.items()}
            q=.5*((m['T2']-m['T0'])+(m['T1']-m['T3']))
            p=.5*((m['T3']-m['T0'])+(m['T1']-m['T2']))
            total=m['T1']-m['T0']
            np.testing.assert_allclose(q+p,total,atol=3e-7,rtol=3e-5)
            corr=m['T4']-m['T1']
            rows.append(dict(session=t,group=group,rival_type=typ,n=len(yy),
                **{k+'_margin':float(v.mean()) for k,v in m.items()},
                query_effect=float(q.mean()),prototype_effect=float(p.mean()),
                interaction=float((m['T1']-m['T2']-m['T3']+m['T0']).mean()),
                total_change=float(total.mean()),center_correction_effect=float(corr.mean())))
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
    residual_source=find_residual_run(args.residual_root,dataset,args,fp,picked,source)
    with np.load(residual_source/'compensation_parameters.npz',allow_pickle=False) as z:
        A=torch.as_tensor(z['S5'],device=dev,dtype=torch.float32)
        B_ref=torch.as_tensor(z['S1'],device=dev,dtype=torch.float32)
    torch.testing.assert_close(B,B_ref,rtol=0.,atol=0.)
    if A.shape!=B.shape or not torch.isfinite(A).all():raise ValueError('Invalid archived S5 map')
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        source=str(source),residual_source=str(residual_source),
        note='T0=S1, T1=S5, T2=S5 queries with S1 bank, T3=S1 queries with S5 bank. T4=S5 queries with corrected S5 support vectors, subtracting mu_c@(S5-S1) before per-image normalization for ALL arrived classes. Exactly preserves raw S1 sample mean and raw S5 within-class residuals. Does not guarantee normalized prototype preservation or query-side correction. True query labels only used in evaluation. No class-conditioned query adjustment. Mismatched representations are intentional diagnostic controls. Fixed rival selected by T0; symmetric factorial effects exactly sum to fixed-rival margin change, not accuracy or changing-rival margin attribution. No fitting or hyperparameter choice.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    q1=normalize(q+q@B);q5=normalize(q+q@A)
    qfeat=dict(T0=q1,T1=q5,T2=q5,T3=q1,T4=q5)
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in VARIANTS}
    centers=[];effects=[];paired=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        ps,diag=make_prototypes(x[i0:i1],local,B,A)
        centers.extend(dict(session=t,class_id=int(c),group='base' if c<base else 'novel',**d) for c,d in zip(ids,diag))
        write_csv(out/'center_decomposition.csv',centers)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        scores={}
        for name,p in ps.items():
            banks[name]=torch.cat([banks[name],p]) if t else p
            s=(qfeat[name][ix]@banks[name].T).cpu().numpy()
            scores[name]=s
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
        effects.extend(attribution(scores,yy,base,t))
        write_csv(out/'margin_attribution.csv',effects)
        for left,right in [('T1','T0'),('T2','T0'),('T3','T0'),('T4','T1')]:
            a=preds[f'{left}_s{t}']==yy;b=preds[f'{right}_s{t}']==yy
            for group in ('all','base','novel'):
                mask=masks[group]
                if not mask.any():continue
                paired.append(dict(method=left,reference=right,session=t,group=group,n=int(mask.sum()),
                    rescued=int((a&~b&mask).sum()),harmed=int((~a&b&mask).sum()),
                    accuracy_delta=float(100*(a[mask].mean()-b[mask].mean()))))
        write_csv(out/'paired_effects.csv',paired)
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(residual_source/'predictions.npz',allow_pickle=False) as z:
        if not np.array_equal(z['y'],y):raise ValueError('Reference labels mismatch')
        for new,old in [('T0','S1'),('T1','S5')]:
            for t in range(len(tasks)):
                checks.append(dict(method=new,reference=old,session=t,
                    agreement=float((preds[f'{new}_s{t}']==z[f'{old}_s{t}']).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<0.999:raise ValueError('Archived S1/S5 reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,readout_cache=path,
        min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(11)
    x=normalize(torch.randn(32,8));groups=[np.arange(i*8,(i+1)*8) for i in range(4)]
    B=torch.randn(8,8)*.1;A=B+torch.randn(8,8)*.2
    ps,rows=make_prototypes(x,groups,B,A)
    assert max(r['corrected_raw_center_error'] for r in rows)<3e-6
    torch.testing.assert_close(ps['T0'],ps['T2'],rtol=0.,atol=0.)
    torch.testing.assert_close(ps['T1'],ps['T3'],rtol=0.,atol=0.)
    same,_=make_prototypes(x,groups,B,B)
    torch.testing.assert_close(same['T0'],same['T4'],atol=1e-6,rtol=1e-6)
    q0=normalize(x+x@B);q1=normalize(x+x@A)
    scores={k:((q0 if k in ('T0','T3') else q1)@v.T).numpy() for k,v in ps.items()}
    out=attribution(scores,np.repeat(np.arange(4),8),2,1)
    assert len(out)==6
    assert max(abs(r['query_effect']+r['prototype_effect']-r['total_change']) for r in out)<1e-6
    print('Raw center preservation / residual preservation / zero-delta limit / factorial margin identity PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--readout-cache',default='output/native_readout_cache')
    p.add_argument('--source-root',default='output/m1_native_readout')
    p.add_argument('--residual-root',default='output/m1_residual_compensation')
    p.add_argument('--output',default='output/m1_center_attribution')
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
