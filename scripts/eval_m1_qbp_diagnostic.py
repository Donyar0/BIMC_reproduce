"""Isolate QBP in the archived base-supervised CLIP adapter.
R0 native centered; R1 full B; R2 B-QBP; R3 QBP only; R4 PBP only.
R5/R6 match R1/R2 per-image angles; R7/R8 match R3/R4 angles.
Use the same fixed P3 adapter and P/Q construction as Q diagnostic.
No new training, dictionary, LLM, M2, pseudo tasks or test fitting.
All interventions are diagnostics, not proposed final methods.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_v0 import support_indices
from eval_m1_base_span import (
    normalize,source_run,load_global,projectors,decompose_map,
    energy_rows,class_rows_for,match)
VARIANTS=tuple('R'+str(i) for i in range(9))

@torch.no_grad()
def reps(x,B,blocks):
    r=dict(R0=x,R1=normalize(x+x@B),
           R2=normalize(x+x@(B-blocks['QP'])),
           R3=normalize(x+x@blocks['QP']),
           R4=normalize(x+x@blocks['PP']))
    a,b,t1,e1=match(x,r['R1'],r['R2'])
    c,d,t2,e2=match(x,r['R3'],r['R4'])
    r.update(R5=a,R6=b,R7=c,R8=d)
    return r,{'full_vs_remove_QP':(t1,e1),'QP_vs_PP':(t2,e2)}

def margins(t,ids,yy,base,bank,qfeat,ix,P,Q):
    # Attribution uses the SAME rival selected by R0, not each method's
    # potentially different argmax. Each score equals P component + Q
    # component after full-vector normalization. Test labels only used
    # to measure outcomes; no statistics are fed back into adaptation.
    out=[]
    if t==0:return out
    end=len(bank['R0'])
    ys=torch.as_tensor(yy,device=P.device,dtype=torch.long)
    novel=ys>=base
    x0=qfeat['R0'][ix];s0=x0@bank['R0'].T
    for group,mask in [('base',~novel),('novel',novel)]:
        if not mask.any():continue
        y=ys[mask]
        for rival_type,lo,hi in [('all',0,end),('within',base if group=='novel' else 0,end if group=='novel' else base),
                                ('cross',0 if group=='novel' else base,base if group=='novel' else end)]:
            if hi-lo<2 and rival_type!='cross':continue
            s=s0[mask,lo:hi].clone()
            inside=(y>=lo)&(y<hi)
            s[inside,y[inside]-lo]=-torch.inf
            rival=s.argmax(1)+lo
            for tag in VARIANTS:
                x=qfeat[tag][ix][mask];p=bank[tag];diff=p[y]-p[rival]
                full=(x*diff).sum(1)
                a=((x@P)*(diff@P)).sum(1);b=((x@Q)*(diff@Q)).sum(1)
                torch.testing.assert_close(a+b,full,atol=3e-6,rtol=3e-5)
                row=dict(method=tag,session=t,group=group,rival_type=rival_type,n=len(y),
                         mean_fixed_rival_margin=float(full.mean()),P_margin=float(a.mean()),Q_margin=float(b.mean()))
                if rival_type=='within':
                    # Signed component-only scores, without renormalizing.
                    # This is a diagnostic, not a competing classifier.
                    sp=(x@P)@(p[lo:hi]@P).T;sq=(x@Q)@(p[lo:hi]@Q).T
                    row['P_component_accuracy']=float(100*((sp.argmax(1)+lo)==y).float().mean())
                    row['Q_component_accuracy']=float(100*((sq.argmax(1)+lo)==y).float().mean())
                out.append(row)
    return out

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
    P,Q,sv,residual,rank=projectors(x[:ng],groups[:base])
    blocks=decompose_map(B,P,Q)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        source=str(source),rank=rank,base_mean_span_relative_residual=residual,
        map_energy={k:float(v.square().sum()) for k,v in blocks.items()},
        note='R0=P1=Q0; R1=P3=Q1; R2 removes QBP alone; R3 retains QBP alone; R4=PBP=Q3. R5/R6 and R7/R8 respectively match full vs remove-QBP and QBP-only vs PBP-only per-image angular changes to the smaller actual angle, separately for each support/query. Same frozen P3 map, actual base class means, no retraining. All interventions keep original residual connection and normalize final vectors. QBP maps orthogonal-complement input into base mean span; output normalization can change both components. A removal experiment measures contribution conditional on remaining blocks, not independently optimized capacity. Fixed-rival margins select R0 rival, split cosine into P and Q inner products. No new method selection by test tuning.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'span_parameters.npz',P=P.cpu().numpy(),singular_values=sv.cpu().numpy(),
                        **{k:v.cpu().numpy() for k,v in blocks.items()})
    qfeat,qa=reps(q,B,blocks)
    rf_all,ra=reps(x,B,blocks)
    write_csv(out/'update_energy.csv',energy_rows(x,ty[flat],base,P,Q,blocks,'train')+energy_rows(q,y,base,P,Q,blocks,'test'))
    anglelogs=[]
    for split,records,labels in [('train',ra,ty[flat]),('test',qa,y)]:
        for pair,(target,error) in records.items():
            for group,mask in [('base',labels<base),('novel',labels>=base)]:
                if not mask.any():continue
                anglelogs.append(dict(split=split,pair=pair,group=group,n=int(mask.sum()),
                    target_mean_deg=float(target[mask].mean()*180/np.pi),max_error_rad=float(error[mask].max())))
    write_csv(out/'angle_matching.csv',anglelogs)
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in VARIANTS}
    classes=[];components=[];paired=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        rf={tag:r[i0:i1] for tag,r in rf_all.items()}
        ps={name:normalize(torch.stack([R[ix].mean(0) for ix in local])) for name,R in rf.items()}
        classes.extend(class_rows_for(t,ids,local,rf,P,Q))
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
        for left,right in [('R1','R2'),('R3','R0'),('R3','R4'),('R5','R6'),('R7','R8')]:
            a=preds[f'{left}_s{t}']==yy;b=preds[f'{right}_s{t}']==yy
            for group in ('all','base','novel'):
                mask=masks[group]
                if not mask.any():continue
                paired.append(dict(method=left,reference=right,session=t,group=group,n=int(mask.sum()),
                    rescued=int((a&~b&mask).sum()),harmed=int((~a&b&mask).sum()),
                    accuracy_delta=float(100*(a[mask].mean()-b[mask].mean()))))
        write_csv(out/'paired_effects.csv',paired)
        components.extend(margins(t,ids,yy,base,banks,qfeat,ix,P,Q))
        write_csv(out/'component_margins.csv',components)
        write_csv(out/'class_structure.csv',classes)
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(source/'predictions.npz',allow_pickle=False) as z:
        if not np.array_equal(z['y'],y):raise ValueError('Reference labels mismatch')
        for new,old in [('R0','P1'),('R1','P3')]:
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
    x=normalize(torch.randn(24,8));groups=[np.arange(i*6,(i+1)*6) for i in range(4)]
    P,Q,sv,residual,rank=projectors(x,groups)
    B=torch.randn(8,8)*.1;blocks=decompose_map(B,P,Q)
    torch.testing.assert_close((x@blocks['QP'])@Q,torch.zeros_like(x),atol=2e-6,rtol=0)
    torch.testing.assert_close((x@P)@blocks['QP'],torch.zeros_like(x),atol=2e-6,rtol=0)
    torch.testing.assert_close(x@B-x@(B-blocks['QP']),x@blocks['QP'],atol=2e-6,rtol=2e-5)
    r,records=reps(x,B,blocks)
    for t,e in records.values():assert float(e.max())<2e-6
    for v in r.values():torch.testing.assert_close(v.norm(dim=1),torch.ones(len(x)),atol=2e-6,rtol=2e-6)
    bank={k:normalize(torch.stack([v[ix].mean(0) for ix in groups])) for k,v in r.items()}
    labels=np.repeat(np.arange(4),6)
    log=margins(1,np.arange(2,4),labels,2,bank,r,np.arange(len(x)),P,Q)
    assert len(log)==len(VARIANTS)*6
    print('Isolated QBP direction / exact removal / paired angle / cosine decomposition PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--readout-cache',default='output/native_readout_cache')
    p.add_argument('--source-root',default='output/m1_native_readout')
    p.add_argument('--output',default='output/m1_qbp_diagnostic')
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
