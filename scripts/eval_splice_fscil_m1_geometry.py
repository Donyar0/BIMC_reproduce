"""M1 matched-angle geometry diagnostic (no new candidate modules).
N0 J4; N1 L3 clipped concept; N2 L4 shared reconstruction;
N3 random reconstruction affine prior; N4 signed concept (no clamp).
N5/N6 N1 vs N2 matched angle; N7/N8 N2 vs N3 matched angle;
N9/N10 N1 vs N4 matched angle. Every pair matches per class and classifier branch.
Only real base moments, fixed J4/M2, no text, pseudo tasks or test fitting.
Signed and matched feature-space outputs are diagnostic, not new concept models.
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
from eval_splice_fscil_m1_classification import raw_coeff,REFINE_STEPS
from eval_splice_fscil_m1_budget import capped_raw

from eval_splice_fscil_m1_structure import source_run,fit_structure,shrink,perpendicular,RANK_RTOL
VARIANTS=tuple('N'+str(i) for i in range(11))

def unit_strict(x):
    if not torch.isfinite(x).all() or (x.norm(dim=1)<=1e-12).any():
        raise ValueError('Invalid prototype')
    return F.normalize(x,dim=1)

def arc(p,q):
    # Double precision: atan2 of tangential magnitude and inner product
    # avoids unstable acos near identical prototypes.
    p=unit_strict(p.double());q=unit_strict(q.double())
    cos=(p*q).sum(1,keepdim=True).clamp(-1,1)
    v=q-cos*p
    vn=v.norm(dim=1,keepdim=True)
    theta=torch.atan2(vn,cos)
    if ((vn<1e-12)&(cos<0)).any():raise ValueError('Antipodal ambiguous arc')
    return p,v/vn.clamp_min(1e-15),theta

def arc_angle(p,q):
    return arc(p,q)[2][:,0]

def advance(p,q,theta):
    pp,tangent,old=arc(p,q)
    theta=theta.reshape(-1,1).double()
    if (theta<0).any() or (theta>old+1e-10).any():raise ValueError('Angle would extrapolate')
    z=pp*torch.cos(theta)+tangent*torch.sin(theta)
    return unit_strict(z).to(p.dtype)

def match(p,q,r):
    aq=arc_angle(p,q);ar=arc_angle(p,r)
    target=torch.minimum(aq,ar)
    u=advance(p,q,target);v=advance(p,r,target)
    au=arc_angle(p,u);av=arc_angle(p,v)
    error=torch.maximum((au-target).abs(),(av-target).abs())
    if float(error.max())>2e-6:raise ValueError('Angle match failed')
    return u,v,target,error

def feature_diagnostics(t,ids,m,p,ps,pairs,alphas,clipped,signed):
    rows=[]
    for tag,q in ps.items():
        theta=arc_angle(p,q)
        for j,c in enumerate(ids):
            rows.append(dict(method=tag,branch=m,session=t,class_id=int(c),
                angle_rad=float(theta[j]),angle_deg=float(theta[j]*180/np.pi),
                cosine_to_original=float((p[j]*q[j]).sum()),
                alpha=float(alphas[tag][j]) if tag in alphas else None,
                negative_before_clamp=int((signed[j]<0).sum()) if tag in ('N1','N4','N5','N9','N10') else None,
                clamp_shift_norm=float((clipped[j]-signed[j]).norm()) if tag in ('N1','N4','N5','N9','N10') else None))
    matches=[]
    for label,a,b,tar,err in pairs:
        for j,c in enumerate(ids):
            matches.append(dict(pair=label,branch=m,session=t,class_id=int(c),
                method_a=a,method_b=b,target_rad=float(tar[j]),
                actual_a_rad=float(arc_angle(p[j:j+1],ps[a][j:j+1])[0]),
                actual_b_rad=float(arc_angle(p[j:j+1],ps[b][j:j+1])[0]),
                error_rad=float(err[j])))
    return rows,matches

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
        j4_source=str(source),rank_rtol=RANK_RTOL,
        note='N0 original; N1 previous L3 nonnegative concept estimate; N2 previous L4 shared reconstruction estimate; N3 equal-rank random reconstruction affine estimate with its own base moment alpha; N4 same N1 before clamp, signed diagnostic only. N5/N6 compare N1/N2; N7/N8 compare N2/N3; N9/N10 compare N1/N4. Each pair uses spherical interpolation along its original correction arc with per-class target min of the two original angles, separately for E2 and weighted M2 geometry, no extrapolation and no accuracy optimization. All base and historical prototypes unchanged. Concept estimates use original L3 formula. Signed and angular matched outputs are classifier-space diagnostic arms, not learned nonnegative concept prototypes. Random rank matched to shared basis and held-out rank as in original fit_structure. No new training, text, pseudo episodes or test tuning. Matched magnitude does not isolate all geometric differences, including how the underlying direction was estimated.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={}
    def encode(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        Z=capped_raw(W,x,Dt,B,L,args)
        A,zero=normalize_sparse(Z,D,split)
        if zero.any():raise ValueError('Unexpected zero J4 encoding')
        diags[split]=d
        return A
    A=encode(centered_all[:cuts[base]],'base')
    bbase=base_means(A,groups[:base],dev)
    weights={'E2':torch.ones_like(w),'M2':w}
    dicts={m:Dt*ww[:,None] for m,ww in weights.items()}
    models={};fitlogs=[];momentlogs=[]
    mdl,log,vals=fit_structure(A,bbase,groups[:base],'shared',args.seed)
    models['N1']=mdl;fitlogs.append(dict(method='N1',branch='concept',**log))
    momentlogs.extend(dict(method='N1',branch='concept',**v) for v in vals)
    for m,DD in dicts.items():
        X=np.asarray(A@DD.cpu().numpy())
        for tag,kind in [('N2','shared'),('N3','random')]:
            mdl,log,vals=fit_structure(X,bbase@DD,groups[:base],kind,args.seed)
            models[tag+'_'+m]=mdl;fitlogs.append(dict(method=tag,branch=m,**log))
            momentlogs.extend(dict(method=tag,branch=m,**v) for v in vals)
        del X
    del A
    write_csv(out/'structure_fit.csv',fitlogs);write_csv(out/'base_moments.csv',momentlogs)
    print(dataset,'structure fit',fitlogs,flush=True)
    np.savez_compressed(out/'structure_parameters.npz',**{f'{k}_{nm}':v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        for k,model in models.items() for nm,v in zip(('g','U','V','S'),model)})
    Q=encode(test_center,'test')
    qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
         for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for m,ww in weights.items()}
    del Q
    rows=[];cohorts=[];preds={};summary=[];proto_rows=[];match_rows=[];banks={}
    methods=[tag+'_'+m for tag in VARIANTS for m in weights]
    acc={m:[] for m in methods}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        counts=[len(ix) for ix in local]
        if t==0:b=bbase
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev);del A
        ps={}
        if t:
            clipped,ac,signed=shrink(b,models['N1'],counts,True)
        for m,DD in dicts.items():
            p=emb(b,Dt,weights[m],strict=True)
            if not t:
                ps.update({tag+'_'+m:p for tag in VARIANTS})
                continue
            rawp=b@DD
            q2,a2,_=shrink(rawp,models['N2_'+m],counts,False)
            q3,a3,_=shrink(rawp,models['N3_'+m],counts,False)
            pp={'N0':p,'N1':emb(clipped,Dt,weights[m],strict=True),
                'N2':unit_strict(q2),'N3':unit_strict(q3),
                'N4':unit_strict(signed@DD)}
            pairs=[]
            for label,left,right,out1,out2 in [
                ('concept_vs_reconstruction','N1','N2','N5','N6'),
                ('shared_vs_random','N2','N3','N7','N8'),
                ('clipped_vs_signed','N1','N4','N9','N10')]:
                u,v,tar,err=match(p,pp[left],pp[right])
                pp[out1]=u;pp[out2]=v
                pairs.append((label,out1,out2,tar,err))
            d,mm=feature_diagnostics(t,ids,m,p,pp,pairs,
                  {'N1':ac,'N2':a2,'N3':a3,'N4':ac},clipped,signed)
            proto_rows.extend(d);match_rows.extend(mm)
            ps.update({tag+'_'+m:q for tag,q in pp.items()})
        if proto_rows:
            write_csv(out/'prototype_diagnostics.csv',proto_rows)
            write_csv(out/'angle_matching.csv',match_rows)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for name,p in ps.items():
                m=name.split('_')[-1]
                banks[name]=torch.cat([banks[name],p]) if t else p
                s=(qfeat[m][ix]@banks[name].T).cpu().numpy()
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
    with np.load(source/'predictions.npz') as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for m in weights:
            for t in range(len(tasks)):
                a=preds[f'N0_{m}_s{t}'];b=old[f'J4_{m}_s{t}']
                checks.append(dict(method='N0_'+m,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
                structure_fit=fitlogs)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(11)
    p=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    q=unit_strict(torch.tensor([[1.,1.,0.],[0.,1.,0.],[1.,0.,1.]]))
    r=unit_strict(torch.tensor([[1.,0.,.3],[1.,1.,0.],[0.,1.,1.]]))
    u,v,t,e=match(p,q,r)
    torch.testing.assert_close(arc_angle(p,u),t,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(arc_angle(p,v),t,atol=2e-6,rtol=1e-5)
    assert float(t[1])==0.
    torch.testing.assert_close(u[1],p[1]);torch.testing.assert_close(v[1],p[1])
    assert float(e.max())<2e-6
    # Interpolation at full angle recovers original endpoint.
    torch.testing.assert_close(advance(p,q,arc_angle(p,q)),q,atol=2e-6,rtol=1e-5)
    # At zero angle both branches recover original prototype.
    torch.testing.assert_close(advance(p,q,torch.zeros(len(p))),p,atol=2e-6,rtol=1e-5)
    rng=np.random.default_rng(11)
    X=rng.normal(size=(24,8)).astype(np.float32)
    groups=[np.arange(i*6,(i+1)*6) for i in range(4)]
    means=torch.from_numpy(np.stack([X[ix].mean(0) for ix in groups]))
    shared,_,_=fit_structure(X,means,groups,'shared',1)
    random,_,_=fit_structure(X,means,groups,'random',1)
    assert shared[1].shape==random[1].shape
    for model in (shared,random):
        U=model[1]
        torch.testing.assert_close(U.T@U,torch.eye(U.shape[1]),atol=2e-5,rtol=2e-5)
    print('Exact paired angles / zero and full endpoints / matched random rank: PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_geometry')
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
