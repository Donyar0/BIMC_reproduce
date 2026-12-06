"""Competition-aware concept evidence, frozen J4. No new training.
Compare local concept contrast, uniform concept contrast, frozen-at-arrival
local contrast, signed visual coordinate contrast and visual rival residual.
All competitors are actual seen classes, equal prior. Original E2 support
normalization is held fixed in _R arms. No test fitting, replay, pseudo
tasks, score ensemble or M3. Exploratory diagnostics, not final model.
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
from eval_splice_fscil_m1_budget import capped_raw
from eval_splice_fscil_m1_structure import source_run
from eval_splice_fscil_m2_relation import norm_coeff,relation_eval,scores,multipliers,REL_BATCH
from eval_splice_fscil_m2_relation_attribution import find_relation,self_scores,support_moments,interventions
from torch import nn
from eval_splice_fscil_m2_kernel import ResidualMap,strict_unit,own_logits,project,mean_moments
from eval_splice_fscil_m2_crossmatch import find_context
METHODS=('E0','E2','C','C_R','U','U_R','F','F_R','V','V_R','L','L_R')

def normalize_codes(b,D):
    n=(b@D).norm(dim=1,keepdim=True)
    if not torch.isfinite(n).all() or (n<=1e-12).any() or (b<0).any():
        raise ValueError('Invalid concept bank')
    return b/n

def rival_weights(p,temperature,uniform=False):
    if len(p)<2:raise ValueError('Need at least two classes')
    sim=p@p.T
    eye=torch.eye(len(p),device=p.device,dtype=torch.bool)
    w=torch.softmax((torch.zeros_like(sim) if uniform else temperature*sim).masked_fill(eye,-torch.inf),dim=1)
    if not torch.isfinite(w).all():raise ValueError('Invalid rival weights')
    return w

def positive_contrast(a,r):
    # 2*a^2/(a+r) = a if evidence equals rival, 2*a if absent
    # from rivals. Zero atoms remain zero. This is a deterministic
    # evidence-ratio reweighting, not a posterior calibrated probability.
    if (a<0).any() or (r<0).any():raise ValueError('Expected nonnegative evidence')
    total=a+r
    frac=torch.where(total>0,a/total.clamp_min(torch.finfo(a.dtype).tiny),torch.zeros_like(a))
    return 2*a*frac

def normalize_or_original(z,p):
    n=z.norm(dim=1,keepdim=True)
    if not torch.isfinite(n).all():raise ValueError('Nonfinite contrast prototype')
    fallback=n.squeeze(1)<=1e-12
    return torch.where(fallback[:,None],p,z/n.clamp_min(1e-12)),fallback

@torch.no_grad()
def competition(b,D,temperature):
    b=normalize_codes(b,D)
    p=strict_unit(b@D)
    w=rival_weights(p,temperature);wu=rival_weights(p,temperature,True)
    r=w@b;ru=wu@b
    c,fc=normalize_or_original(positive_contrast(b,r)@D,p)
    u,fu=normalize_or_original(positive_contrast(b,ru)@D,p)
    # Same evidence ratio on signed visual coordinates: positive and
    # negative components are separate features (not concept identities).
    rv=w@p
    # Pool rival positive/negative evidence BEFORE cancellation, exactly
    # as pooling nonnegative rival concept coefficients above.
    v,fv=normalize_or_original(
        positive_contrast(p.clamp_min(0),w@p.clamp_min(0))-
        positive_contrast((-p).clamp_min(0),w@(-p).clamp_min(0)),p)
    l,fl=normalize_or_original(p-rv,p)
    banks={'E0':p,'C':c,'U':u,'V':v,'L':l}
    diag={'effective_rivals':1/w.square().sum(1),'top_rival_weight':w.max(1).values,
        'top_rival_id':w.argmax(1),'top_rival_similarity':(p@p.T).gather(1,w.argmax(1)[:,None]).squeeze(1),
        'C_fallback':fc,'U_fallback':fu,'V_fallback':fv,'L_fallback':fl}
    for tag,z in banks.items():diag[tag+'_cos_original']=(p*z).sum(1)
    # How much coefficient mass has rival-equal-or-greater evidence?
    diag['shared_mass_fraction']=(b*(r>=b)).sum(1)/b.sum(1).clamp_min(1e-12)
    return banks,diag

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
    oldsource=find_context(args.context_root,dataset,args,fp,picked,source)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),context_source=str(oldsource),
        note='No new training. Each class code normalized by original reconstructed feature norm. Rival weights softmax over current original class cosine similarities excluding self, temperature fixed to existing CE temperature 20, equal class priors. C reweights nonnegative concept mass by 2*b/(b+r); U uniform rivals; F same local rule but freeze class prototype at arrival, including all classes in its arrival session. V same ratio in positive/negative visual coordinates with separately pooled rival mass; L normalized visual prototype minus local rival average. E0/E2 archived controls. All _R arms use unchanged original E2 support-only class scale, not reestimated on transformed prototypes. Zero contrast norm falls back to original. Class bank updated only using arrived supports. Query-independent competitor context, not learned attention. Diagnostics on previous class subset test old decision changes with fixed candidate sets; labels only used for reporting. No pseudo tasks, test fitting, replay, external descriptions, ensemble, or M3. Single seed on repeatedly inspected official test.')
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
    base_mom=mean_moments(project(A,Dt),groups[:base])
    del A
    Q=encode(test_center,'test')
    query=strict_unit(project(Q,Dt));del Q
    all_b=None;scales=None;frozen=None;previous=None
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];pair_rows=[];competition_rows=[];drift_rows=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:b=bbase;mom=base_mom
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev)
            mom=mean_moments(project(A,Dt),local);del A
        m,n,d,diag=mom
        scale=n/d
        scales=scale if scales is None else torch.cat([scales,scale])
        moment_rows.extend(dict(kernel='original',class_id=int(c),session=t,
            group='base' if c<base else 'novel',**r) for c,r in zip(ids,diag))
        all_b=b if t==0 else torch.cat([all_b,b])
        banks,di=competition(all_b,Dt,args.temperature)
        end=int(ends[t]);prev=int(ends[t-1]) if t else 0
        frozen=banks['C'].clone() if t==0 else torch.cat([frozen,banks['C'][prev:].clone()])
        banks['F']=frozen
        for c in range(end):
            row=dict(session=t,class_id=c,group='base' if c<base else 'novel',
                C_cos_arrival=float((banks['C'][c]*frozen[c]).sum()),
                C_cos_previous=float((banks['C'][c]*previous['C'][c]).sum()) if t and c<prev else None)
            row.update({k:float(v[c]) for k,v in di.items()})
            competition_rows.append(row)
        if t:
            oldix=np.flatnonzero(y<prev);oldy=y[oldix]
            # Compare previous versus current prototypes on exactly the
            # same old queries and candidate classes, with same scales.
            for tag in ('E0','C','U','F','V','L'):
                for reliable in (False,True):
                    sc=scales[:prev] if reliable else torch.ones_like(scales[:prev])
                    before=(query[oldix]@previous[tag].T*sc).argmax(1).cpu().numpy()
                    after=(query[oldix]@banks[tag][:prev].T*sc).argmax(1).cpu().numpy()
                    drift_rows.append(dict(method=('E2' if tag=='E0' else tag+'_R') if reliable else tag,
                        session=t,old_candidates=prev,n=len(oldix),before_accuracy=float(100*(before==oldy).mean()),
                        after_accuracy=float(100*(after==oldy).mean()),prediction_change_pct=float(100*(before!=after).mean()),
                        rescued=int(((before!=oldy)&(after==oldy)).sum()),harmed=int(((before==oldy)&(after!=oldy)).sum())))
        previous={k:v.clone() for k,v in banks.items()}
        ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        st={}
        for tag,p in banks.items():
            cos=query[ix]@p.T
            st[tag]=cos
            st['E2' if tag=='E0' else tag+'_R']=cos*scales
        if any(not torch.isfinite(s).all() for s in st.values()):raise ValueError('Nonfinite scores')
        ss={k:v.cpu().numpy() for k,v in st.items()}
        refok=ss['E0'].argmax(1)==yy
        for name,s in ss.items():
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
                pair_rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    rescued=int((ok&~refok&mask).sum()),harmed=int((~ok&refok&mask).sum()),
                    delta_accuracy=float(100*(ok[mask].mean()-refok[mask].mean()))))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'kernel_moments.csv',moment_rows);write_csv(out/'paired_effects.csv',pair_rows)
        write_csv(out/'competition.csv',competition_rows)
        if drift_rows:write_csv(out/'old_candidate_drift.csv',drift_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(oldsource/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for tag in ('E0','E2'):
            for t in range(len(tasks)):
                a=preds[f'{tag}_s{t}'];b=old[f'{tag}_s{t}']
                checks.append(dict(method=tag,reference=tag,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Archived reference mismatch')
    import shutil
    shutil.copyfile(oldsource/'summary.csv',out/'archived_summary.csv')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        new_trainable_parameters=0,min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(11)
    D=F.normalize(torch.randn(24,8),dim=1)
    b=torch.rand(5,24);b[b<.65]=0
    p=strict_unit(b@D)
    w=rival_weights(p,20.)
    torch.testing.assert_close(w.sum(1),torch.ones(5))
    torch.testing.assert_close(w.diag(),torch.zeros(5))
    torch.testing.assert_close(rival_weights(p,20.,True), (1-torch.eye(5))/4)
    a=torch.tensor([[0.,1.,2.,2.]])
    r=torch.tensor([[0.,1.,0.,6.]])
    torch.testing.assert_close(positive_contrast(a,r),torch.tensor([[0.,1.,4.,1.]]))
    identical=b[:1].repeat(4,1)
    bank,di=competition(identical,D,20.)
    for tag in ('C','U','V'):
        torch.testing.assert_close(bank[tag],bank['E0'],atol=3e-6,rtol=3e-6)
    banks,di=competition(b,D,20.)
    for z in banks.values():torch.testing.assert_close(z.norm(dim=1),torch.ones(5))
    order=torch.tensor([2,4,1,0,3]);shuffled,_=competition(b[order],D,20.)
    for tag,z in banks.items():
        torch.testing.assert_close(shuffled[tag],z[order],atol=4e-6,rtol=4e-6)
    scaled,_=competition(b*torch.tensor([1.,2.,3.,4.,5.])[:,None],D,20.)
    for tag,z in banks.items():torch.testing.assert_close(scaled[tag],z,atol=4e-6,rtol=4e-6)
    before,_=competition(b[:3],D,20.)
    arrival=torch.cat([before['C'],banks['C'][3:]])
    torch.testing.assert_close(arrival[:3],before['C'])
    # Explicit zero fallback (avoid expecting exact cancellation under FP).
    z,f=normalize_or_original(torch.zeros_like(p),p)
    assert f.all();torch.testing.assert_close(z,p)
    print('Rival mask / evidence ratio / identical-class limit / permutation / scaling / arrival freeze PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_competition')
    p.add_argument('--context-root',default='output/splice_fscil_m2_context')
    p.add_argument('--relation-root',default='output/splice_fscil_m2_relation')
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
