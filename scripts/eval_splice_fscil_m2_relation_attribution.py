"""M2 R4 failure attribution. Frozen J4 and archived R4, no fitting.
D0 J4, D1 R4, D2 self-score normalization, D3 finite-sample
overlap denominator correction, D4 both. Diagnostic interventions only.
No pseudo tasks, subsampling, test tuning, M1 modifications or M3.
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
METHODS=('D0','D1','D2','D3','D4')

def find_relation(root,dataset,args,fp,picked,source):
    matches=[]
    keys=('backbone','vocab_size','penalty','max_iter','tol','decomp_batch','temperature','steps','lr','reg')
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if Path(m['j4_source']).resolve()!=source.resolve():continue
        if not all((p.parent/n).exists() for n in ('relation_parameters.npz','predictions.npz','support_indices.npz')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if len(z.files)!=len(picked) or not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        matches.append(p.parent)
    if len(matches)!=1:raise ValueError(f'Expected unique matching archived R run, found {matches}')
    return matches[0]

@torch.no_grad()
def self_scores(a,D,theta):
    # Diagonal of original directional R4 score, no NxN matrix.
    an=norm_coeff(a,D);r=(an@D)@D.T-an
    f=torch.stack([an.square().sum(1),(an*r.clamp_min(0)).sum(1),
        (an*(-r).clamp_min(0)).sum(1),torch.ones(len(a),device=a.device)],dim=-1)
    v=scores(f,theta,'R4')
    if (v<=1e-12).any() or not torch.isfinite(v).all():
        raise ValueError('Nonpositive R4 self score: self normalization undefined')
    return v

def support_moments(A,groups,dev):
    # E ||mean||^2 = ||mu||^2 + tr(Sigma)/n, iid assumption.
    # Pairwise U-statistic for squared mean norm, no subsampling or new fit.
    # Nonnegative codes imply nonnegative pairwise products in exact arithmetic.
    rows=[];scales=[]
    for ix in groups:
        X=A[ix].astype(np.float64)
        n=len(ix)
        if n<2:raise ValueError('Need two actual support rows')
        b=np.asarray(X.mean(0)).ravel()
        observed=float(b@b)
        second=float(X.multiply(X).sum()/n)
        noise=max((second-observed)/(n-1),0.)
        signal=observed-noise
        if signal < -1e-10 or observed<=1e-15:raise ValueError('Invalid coefficient moments')
        signal=max(signal,0.)
        # If no pairwise overlap, data cannot estimate a nonzero population
        # norm; retain original overlap rather than divide by zero.
        fallback=signal<=1e-12*observed
        scale=1. if fallback else (observed/signal)**.5
        scales.append(scale)
        rows.append(dict(n=n,observed_mean_norm_sq=observed,estimated_mean_norm_sq=signal,
            estimated_noise_in_mean_norm_sq=noise,noise_fraction=noise/observed,
            overlap_scale=scale,zero_signal_fallback=bool(fallback)))
    return torch.as_tensor(scales,dtype=torch.float32,device=dev),rows

@torch.no_grad()
def interventions(f,theta,scale,qa,bc):
    raw=scores(f,theta,'R4')
    fc=f.clone()
    h=f[...,3]*scale[None,:]
    fc[...,3]=h.clamp(0,1)
    corrected=scores(fc,theta,'R4')
    # Use original R4 self scores as fixed normalization in both arms.
    # This is diagonal rescaling, NOT a PSD cosine or symmetry guarantee.
    den=(qa[:,None]*bc[None,:]).sqrt()
    ss={'D0':f[...,0]+f[...,1]-f[...,2],'D1':raw,
        'D2':raw/den,'D3':corrected,'D4':corrected/den}
    return ss,fc[...,3],h>1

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
    rsource=find_relation(args.relation_root,dataset,args,fp,picked,source)
    with np.load(rsource/'relation_parameters.npz',allow_pickle=False) as z:
        theta=torch.as_tensor(z['R4'],device=dev,dtype=torch.float32)
    if theta.shape!=(4,) or not torch.isfinite(theta).all():raise ValueError('Invalid archived R4')
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),relation_source=str(rsource),theta=theta.cpu().tolist(),
        note='D0 original J4; D1 archived R4; D2 R4 divided by sqrt(s_R4(a,a)*s_R4(b,b)), a diagonal self-score rescaling, not a true metric or PSD guarantee. D3 modifies only h, the coefficient cosine supplied to frozen R4 gates, using min(1,h*sqrt(observed_norm_sq/estimated_signal_norm_sq)). Estimated signal = pairwise cross-support inner-product average, unbiased for population squared mean norm under iid, not an unbiased cosine estimate. Zero signal uses uncorrected h. D4 both interventions with same original self-score denominator. No changes to stored coefficients, direct/relation terms or reconstruction norms. All class moments computed on actual arrived samples, including all base rows; no pseudo tasks or subsampling. No parameter fitting or selection. Diagnostic tests on previously inspected official test sets, one seed. Cross-group sign and quantile statistics use labels only for evaluation. No causal claim separating shot count from category identity.')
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
    scale0,mom0=support_moments(A,groups[:base],dev)
    del A
    Q=encode(test_center,'test')
    qself=torch.cat([self_scores(dense(Q,ix,dev),Dt,theta) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+REL_BATCH-1)//REL_BATCH))])
    ones=torch.ones(len(D),device=dev)
    qfeat=torch.cat([emb(dense(Q,ix,dev),Dt,ones) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];cross_rows=[];pair_rows=[];gate_rows=[]
    all_f=None;all_scale=None;all_self=None;bank=None;maxerr=0.
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:b=bbase;scale=scale0;mom=mom0
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev);scale,mom=support_moments(A,local,dev);del A
        bs=self_scores(b,Dt,theta)
        moment_rows.extend(dict(class_id=int(c),session=t,group='base' if c<base else 'novel',
            self_score=float(v),**m) for c,v,m in zip(ids,bs,mom))
        write_csv(out/'support_moments.csv',moment_rows)
        f,r,err=relation_eval(Q,b,Dt,dev);maxerr=max(maxerr,err)
        all_f=f if t==0 else torch.cat([all_f,f],dim=1)
        all_scale=scale if t==0 else torch.cat([all_scale,scale])
        all_self=bs if t==0 else torch.cat([all_self,bs])
        p=emb(b,Dt,ones,strict=True)
        bank=p if t==0 else torch.cat([bank,p])
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        f=all_f[ix]
        st,hc,clipped=interventions(f,theta,all_scale,qself[ix],all_self)
        ref=(qfeat[ix]@bank.T).cpu().numpy()
        err=float(np.max(np.abs(st['D0'].cpu().numpy()-ref)));maxerr=max(maxerr,err)
        if err>5e-5:raise ValueError('Original cosine identity mismatch')
        ss={k:v.cpu().numpy() for k,v in st.items()};ss['D0']=ref
        h=f[...,3].cpu().numpy();hc=hc.cpu().numpy();clipped=clipped.cpu().numpy()
        for group,mask in masks.items():
            if not mask.any():continue
            gate_rows.append(dict(session=t,group=group,n=int(mask.sum()),
                mean_true_overlap=float(h[ar,yy][mask].mean()),
                corrected_true_overlap=float(hc[ar,yy][mask].mean()),
                true_clipped_fraction=float(clipped[ar,yy][mask].mean()),
                all_candidate_clipped_fraction=float(clipped[mask].mean())))
        write_csv(out/'overlap_diagnostics.csv',gate_rows)
        refok=ss['D1'].argmax(1)==yy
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
                    cm=s[ar,yy][mask]-s[mask,:base].max(1)
                    old=ss['D1'][ar,yy][mask]-ss['D1'][mask,:base].max(1)
                elif group=='base':
                    row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                    cm=s[ar,yy][mask]-s[mask,base:].max(1) if end>base else None
                    old=ss['D1'][ar,yy][mask]-ss['D1'][mask,base:].max(1) if end>base else None
                else:cm=old=None
                if cm is not None:
                    row['cross_group_margin']=float(cm.mean())
                    cross_rows.append(dict(method=name,session=t,group=group,n=len(cm),
                        negative_fraction=float((cm<0).mean()),q10=float(np.quantile(cm,.1)),
                        q25=float(np.quantile(cm,.25)),median=float(np.median(cm)),q75=float(np.quantile(cm,.75)),
                        mean=float(cm.mean()),cross_rescued=int(((old<0)&(cm>=0)).sum()),
                        cross_harmed=int(((old>=0)&(cm<0)).sum())))
                rows.append(row)
                pair_rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                    rescued=int((ok&~refok&mask).sum()),harmed=int((~ok&refok&mask).sum()),
                    delta_accuracy=float(100*(ok[mask].mean()-refok[mask].mean()))))
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'cross_margin.csv',cross_rows);write_csv(out/'paired_effects.csv',pair_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(rsource/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for tag,ref in [('D0','R0'),('D1','R4')]:
            for t in range(len(tasks)):
                a=preds[f'{tag}_s{t}'];b=old[f'{ref}_s{t}']
                checks.append(dict(method=tag,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('R reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        max_relation_identity_error=maxerr,min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    from eval_splice_fscil_m2_relation import relation_bank,relation_features
    torch.manual_seed(11)
    D=F.normalize(torch.randn(24,8),dim=1)
    a=torch.rand(12,24);a[a<.65]=0;a=norm_coeff(a,D)
    groups=[np.arange(i*4,(i+1)*4) for i in range(3)]
    A=sp.csr_matrix(a.numpy());b=base_means(A,groups,D.device)
    scale,rows=support_moments(A,groups,D.device)
    for ix,row in zip(groups,rows):
        g=a[ix].double()@a[ix].double().T
        signal=float((g.sum()-g.diag().sum())/(len(ix)*(len(ix)-1)))
        np.testing.assert_allclose(row['estimated_mean_norm_sq'],signal,atol=1e-9,rtol=1e-8)
    same=sp.csr_matrix(a[:1].repeat(4,1).numpy())
    sc,_=support_moments(same,[np.arange(4)],D.device)
    torch.testing.assert_close(sc,torch.ones_like(sc))
    orth=sp.eye(4,format='csr')
    sc,rr=support_moments(orth,[np.arange(4)],D.device)
    assert rr[0]['zero_signal_fallback'] and float(sc[0])==1.
    theta=torch.tensor([.5,.4,.6,-.3])
    aa=self_scores(a,D,theta);bb=self_scores(b,D,theta)
    f,ref,_=relation_features(a,relation_bank(b,D),D)
    s,h,cl=interventions(f,theta,scale,aa,bb)
    torch.testing.assert_close(s['D0'],ref,atol=3e-5,rtol=3e-5)
    torch.testing.assert_close(s['D1'],scores(f,theta,'R4'))
    fs,_,_=relation_features(a,relation_bank(a,D),D)
    torch.testing.assert_close(aa,scores(fs,theta,'R4').diag(),atol=3e-5,rtol=3e-5)
    ss,_,_=interventions(f,torch.zeros(4),scale,torch.ones_like(aa),torch.ones_like(bb))
    for v in ss.values():torch.testing.assert_close(v,ref,atol=3e-5,rtol=3e-5)
    assert (h>=f[...,3]-1e-6).all() and (h<=1).all()
    print('Pairwise norm identity / zero-noise / zero-signal / R4 diagonal / identity limit PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_relation_attribution')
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
