"""M1 base-discriminant-span diagnostic, Q0-Q5, no training.
Reuse P3 learned linear map and exact native global feature cache.
Q0 original centered global; Q1 archived P3; Q2 remove cross-span blocks;
Q3 only PBP (identity on orthogonal complement); Q4/Q5 match Q1/Q3
per-image angular change to the smaller of their actual changes.
All projected maps and angular controls are diagnostic interventions.
No M2, dictionary, LLM, fake tasks, covariance classifier or test fitting.
"""
import argparse,hashlib,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager
from eval_splice_fscil_v0 import support_indices
from eval_m1_native_readout import normalize,CACHE_VERSION
from eval_splice_fscil_m1_geometry import match
VARIANTS=tuple('Q'+str(i) for i in range(6))
RANK_RTOL=1e-7

def source_run(root,dataset,args,fp,picked):
    candidates=[]
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in ('backbone','seed','temperature')):continue
        if not all((p.parent/f).exists() for f in ('support_indices.npz','readout_parameters.npz','predictions.npz')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if len(z.files)!=len(picked) or not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        candidates.append(p.parent)
    if len(candidates)!=1:raise ValueError(f'Expected one matching complete P run, found {candidates}')
    return candidates[0]

def load_global(dm,cfg,args,flat,fp,source,dev):
    key=hashlib.sha256((fp+CACHE_VERSION).encode()+np.asarray(flat,dtype=np.int64).tobytes()).hexdigest()[:24]
    path=Path(args.readout_cache)/cfg.DATASET.NAME.lower()/(key+'.npz')
    if not path.exists():raise FileNotFoundError(f'Native readout cache required: {path}; run P experiment first')
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z['flat'],flat) or not np.array_equal(z['train_y'],np.asarray(dm.train_targets)[flat]) or not np.array_equal(z['test_y'],dm.test_targets):
            raise ValueError('Readout cache labels/support mismatch')
        train=torch.as_tensor(z['train_g'],device=dev,dtype=torch.float32)
        test=torch.as_tensor(z['test_g'],device=dev,dtype=torch.float32)
    with np.load(source/'readout_parameters.npz',allow_pickle=False) as z:
        mg=torch.as_tensor(z['mg'],device=dev,dtype=torch.float32)
        B=torch.as_tensor(z['P3'],device=dev,dtype=torch.float32)
    if train.shape!=(len(flat),512) or test.shape!=(len(dm.test_targets),512) or mg.shape!=(1,512) or B.shape!=(512,512):
        raise ValueError('Invalid cached feature or adapter shape')
    if not all(torch.isfinite(v).all() for v in (train,test,mg,B)):raise ValueError('Nonfinite cached data')
    return train,test,mg,B,str(path)

def projectors(x,groups):
    means=torch.stack([x[ix].mean(0) for ix in groups])
    # LINEAR span, not centered affine span: every observed base mean
    # is included (up to numerical rank tolerance).
    _,sv,Vh=torch.linalg.svd(means.double(),full_matrices=False)
    U=Vh[sv>sv[0]*RANK_RTOL].T
    P=(U@U.T).float();Q=torch.eye(x.shape[1],device=x.device)-P
    residual=float((means@Q).norm()/means.norm().clamp_min(1e-12))
    if residual>1e-5:raise ValueError('Base mean span residual too large')
    return P,Q,sv,residual,int(U.shape[1])

def decompose_map(B,P,Q):
    blocks={'PP':P@B@P,'PQ':P@B@Q,'QP':Q@B@P,'QQ':Q@B@Q}
    torch.testing.assert_close(sum(blocks.values()),B,atol=2e-6,rtol=2e-5)
    return blocks

@torch.no_grad()
def reps(x,B,blocks):
    full=normalize(x+x@B)
    blockdiag=normalize(x+x@(blocks['PP']+blocks['QQ']))
    protected=normalize(x+x@blocks['PP'])
    f,p,target,err=match(x,full,protected)
    return dict(Q0=x,Q1=full,Q2=blockdiag,Q3=protected,Q4=f,Q5=p),target,err

def energy_rows(x,labels,base,P,Q,blocks,split):
    rows=[]
    vals={k:(x@v).square().sum(1) for k,v in blocks.items()}
    for group,mask in [('base',labels<base),('novel',labels>=base)]:
        if not mask.any():continue
        r=dict(split=split,group=group,n=int(mask.sum()),
               original_P_energy=float((x[mask]@P).square().sum(1).mean()),
               original_Q_energy=float((x[mask]@Q).square().sum(1).mean()))
        for k,v in vals.items():r[k+'_update_energy']=float(v[mask].mean())
        rows.append(r)
    return rows

def class_rows_for(t,ids,local,rf,P,Q):
    rows=[]
    for tag,x in rf.items():
        for c,ix in zip(ids,local):
            v=x[ix];mu=v.mean(0)
            q=v@Q;mq=mu@Q
            rows.append(dict(method=tag,session=t,class_id=int(c),n=len(ix),
                mean_norm=float(mu.norm()),mean_Q_energy=float(mq.square().sum()),
                mean_P_energy=float((mu@P).square().sum()),
                sample_Q_energy=float(q.square().sum(1).mean()),
                within_Q_energy=float((q-mq).square().sum()/(len(ix)-1))))
    return rows

def margins(t,ids,yy,base,bank,qfeat,ix,P,Q):
    # Attribution uses the SAME rival selected by Q0, not each method's
    # potentially different argmax. Each score equals P component + Q
    # component after full-vector normalization. Test labels only used
    # to measure outcomes; no statistics are fed back into adaptation.
    out=[]
    if t==0:return out
    end=len(bank['Q0'])
    ys=torch.as_tensor(yy,device=P.device,dtype=torch.long)
    novel=ys>=base
    x0=qfeat['Q0'][ix];s0=x0@bank['Q0'].T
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
        note='Q0=P1, Q1=P3. Base span is the numerical linear span of actual centered-unit base class means. Q2 removes PBQ and QBP but keeps both diagonal blocks. Q3 keeps only PBP; unnormalized orthogonal component is unchanged, final normalization can still change its scale. Q4/Q5 match Q1/Q3 per-image correction angle to the smaller actual angle, including supports and queries, without labels or extrapolation. No new training; all interventions diagnostic. Fixed-rival margins select Q0 rival for every variant, split exact normalized cosine into P and Q inner products. Component-only scores not independent classifiers. Base mean span is not the entire space of base supervised signal. No official test fitting, pseudo tasks or M2.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'span_parameters.npz',P=P.cpu().numpy(),singular_values=sv.cpu().numpy(),
                        **{k:v.cpu().numpy() for k,v in blocks.items()})
    qfeat,ta,err=reps(q,B,blocks)
    rf_all,st,se=reps(x,B,blocks)
    write_csv(out/'update_energy.csv',energy_rows(x,ty[flat],base,P,Q,blocks,'train')+energy_rows(q,y,base,P,Q,blocks,'test'))
    anglelogs=[]
    for split,target,error,labels in [('train',st,se,ty[flat]),('test',ta,err,y)]:
        for group,mask in [('base',labels<base),('novel',labels>=base)]:
            anglelogs.append(dict(split=split,group=group,n=int(mask.sum()),
                target_mean_deg=float(target[mask].mean()*180/np.pi),max_error_rad=float(error[mask].max())))
    write_csv(out/'angle_matching.csv',anglelogs)
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in VARIANTS}
    classes=[];components=[]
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
        for new,old in [('Q0','P1'),('Q1','P3')]:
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
    torch.testing.assert_close(P@Q,torch.zeros_like(P),atol=2e-6,rtol=0)
    B=torch.randn(8,8)*.1;blocks=decompose_map(B,P,Q)
    torch.testing.assert_close((x+x@blocks['PP'])@Q,x@Q,atol=2e-6,rtol=2e-5)
    r,t,e=reps(x,B,blocks)
    assert float(e.max())<2e-6
    for v in r.values():torch.testing.assert_close(v.norm(dim=1),torch.ones(len(x)),atol=2e-6,rtol=2e-6)
    bank={k:normalize(torch.stack([v[ix].mean(0) for ix in groups])) for k,v in r.items()}
    labels=np.repeat(np.arange(4),6)
    log=margins(1,np.arange(2,4),labels,2,bank,r,np.arange(len(x)),P,Q)
    assert len(log)==len(VARIANTS)*6
    print('Map decomposition / orthogonal preservation / matched angle / additive cosine margin PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--readout-cache',default='output/native_readout_cache')
    p.add_argument('--source-root',default='output/m1_native_readout')
    p.add_argument('--output',default='output/m1_base_span')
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
