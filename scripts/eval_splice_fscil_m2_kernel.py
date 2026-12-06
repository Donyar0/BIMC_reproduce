"""Unified concept interaction kernel / noise-regularized mean aggregation.
Frozen J4; full real base training; exact differentiable own LOO;
no synthetic tasks, test fitting, replay, ensemble or M3.
E0 original J4, E1 learned atom kernel, E2 original kernel + reliable
aggregation, E3 learned kernel + reliable aggregation, D4 archived
attribution control, V1 parameter-matched reconstructed visual adapter,
C2/C3 cohort-scale-only matched controls for E2/E3.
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
METHODS=('E0','E1','E2','E3','D4','V1','C2','C3')

class ResidualMap(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.down=nn.Linear(dim,width,bias=False)
        self.up=nn.Linear(width,dim,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return x+self.up(F.gelu(self.down(x)))

def strict_unit(x):
    n=x.norm(dim=-1,keepdim=True)
    if not torch.isfinite(n).all() or (n<=1e-12).any():raise ValueError('Invalid kernel norm')
    return x/n

def own_logits(q,p,own,y):
    qn=strict_unit(q)
    s=qn@strict_unit(p).T
    return s.scatter(1,y[:,None],(qn*strict_unit(own)).sum(1,keepdim=True))

def kernel_train(A,b,groups,D,args,tag):
    # Same network and exact full-base leave-one-out CE for both arms.
    # K: map atoms before linear combination. V: map reconstructed
    # query and mean prototype after combination. V is NOT an adapter
    # on the uncompressed original CLIP representation.
    dev=D.device
    torch.manual_seed(args.seed)
    net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=args.kernel_lr,weight_decay=.01)
    counts=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=D.dtype)
    yy=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(yy))) or (counts<2).any():
        raise ValueError('Invalid full-base order or count')
    labels=torch.as_tensor(yy,device=dev)
    p0=b@D
    rng=np.random.default_rng(args.seed);cursor=len(yy);seen=np.zeros(len(yy),bool)
    batch=8*len(groups);logs=[]
    for step in range(args.kernel_steps):
        if cursor>=len(yy):order=rng.permutation(len(yy));cursor=0
        ix=order[cursor:cursor+batch];cursor+=len(ix);seen[ix]=True
        a=dense(A,ix,dev);y=labels[ix]
        q0=a@D
        own0=(counts[y,None]*p0[y]-q0)/(counts[y,None]-1)
        if tag=='K':
            T=net(D);q=a@T;p=b@T
            own=(counts[y,None]*p[y]-q)/(counts[y,None]-1)
        elif tag=='V':
            q=net(q0);p=net(p0);own=net(own0)
        else:raise ValueError(tag)
        s=own_logits(q,p,own,y)
        ce=F.cross_entropy(args.temperature*s,y)
        # Same relative output-change penalty, not atom-norm penalty.
        def drift(z,z0):
            return ((z-z0).square().sum(1)/z0.square().sum(1).clamp_min(1e-12)).mean()
        penalty=(drift(q,q0)+drift(p,p0)+drift(own,own0))/3
        loss=ce+args.kernel_reg*penalty
        opt.zero_grad(set_to_none=True);loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
            raise ValueError('Nonfinite kernel training')
        opt.step()
        if any(not torch.isfinite(p).all() for p in net.parameters()):raise ValueError('Nonfinite parameters')
        if step==0 or (step+1)%20==0 or step+1==args.kernel_steps:
            row=dict(method=tag,step=step+1,ce=float(ce.detach()),drift=float(penalty.detach()),
                loss=float(loss.detach()),train_acc=float(100*(s.argmax(1)==y).float().mean()),
                unique_base_seen=int(seen.sum()),total_base=len(yy))
            logs.append(row);print('kernel train',row,flush=True)
    return net.eval(),logs

@torch.no_grad()
def project(A,T):
    # Exact linear pooling of sparse coefficients in mapped dictionary
    # space. CPU sparse-dense product avoids materializing full Nx10000.
    x=np.asarray(A@T.detach().cpu().numpy(),dtype=np.float32)
    if not np.isfinite(x).all():raise ValueError('Nonfinite projected evidence')
    return torch.as_tensor(x,device=T.device)

@torch.no_grad()
def mean_moments(X,groups):
    # Symmetric PSD kernel k(x,y)=z(x)^T z(y); retain support magnitudes
    # to preserve E0 exactly. mu is the population kernel mean.
    # v = unbiased trace(Sigma)/n; u = unbiased ||mu||^2.
    # d^2 = min(obs,max(u,v)): use estimated sampling-noise energy
    # as a conservative floor; if u<=0, keep original scale.
    # This floor is a fixed heuristic, not a proven optimal estimator.
    means=[];norms=[];den=[];rows=[]
    for ix in groups:
        z=X[ix].double();n=len(ix)
        if n<2:raise ValueError('Need >=2 actual support rows')
        m=z.mean(0);obs=m.square().sum()
        if not torch.isfinite(obs) or obs<=1e-20:raise ValueError('Zero class mean')
        v=((z-m).square().sum()/(n*(n-1))).clamp_min(0)
        u=obs-v
        d2=torch.minimum(obs,torch.maximum(u,v))
        if not torch.isfinite(d2) or d2<=0:raise ValueError('Invalid norm floor')
        means.append(m.to(X.dtype));norms.append(obs.sqrt().to(X.dtype));den.append(d2.sqrt().to(X.dtype))
        rows.append(dict(n=n,observed_norm_sq=float(obs),signal_norm_sq=float(u),noise_energy=float(v),
            noise_fraction=float(v/obs),floor_active=bool(v>u),fallback=bool(u<=0),
            aggregation_scale=float((obs/d2).sqrt())))
    return torch.stack(means),torch.stack(norms),torch.stack(den),rows

def cohort_scales(s,base):
    # Same average multiplicative correction within each known cohort
    # as E2/E3, calculated only from available support statistics.
    x=s.clone()
    x[:base]=s[:base].mean()
    if len(s)>base:x[base:]=s[base:].mean()
    return x

def find_attribution(root,dataset,args,fp,picked,source,rsource):
    hits=[]
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if Path(m['j4_source']).resolve()!=source.resolve() or Path(m['relation_source']).resolve()!=rsource.resolve():continue
        if not (p.parent/'predictions.npz').exists() or not (p.parent/'support_indices.npz').exists():continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if len(hits)!=1:raise ValueError(f'Expected unique archived D4 source, found {hits}')
    return hits[0]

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
    asource=find_attribution(args.attribution_root,dataset,args,fp,picked,source,rsource)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),relation_source=str(rsource),attribution_source=str(asource),
        note='E0 archived J4. E1 shared residual atom map, E2 original atoms with noise-floor kernel mean normalization, E3 same E1 kernel with E2 aggregation; factorial uses identical learned parameters, trained with ordinary cosine CE only, not yet joint end-to-end. k(a,b)=(aT)(bT)^T; numerator mean inner product, query normalized by its own norm; corrected class denominator sqrt(min(obs,max(obs-v,v))) with v=sample trace variance/n, no tuned threshold. Conservative heuristic; not a true cosine and not optimal unbiased ratio. C2/C3 replace individual class multipliers by the mean multiplier of each arrived base/novel cohort; support-only control, not an optimized calibration baseline. V1 matched residual MLP on J4 reconstructed query and mean prototype, same train loss/steps but not raw CLIP. D4 reproduced from archived R4. Actual full base LOO CE, no pseudo tasks, test fitting, ensemble, historical images at inference, M1 changes or M3. Seed1 exploration on previously inspected official tests.')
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
    knet,kl=kernel_train(A,bbase,groups[:base],Dt,args,'K')
    vnet,vl=kernel_train(A,bbase,groups[:base],Dt,args,'V')
    write_csv(out/'training.csv',kl+vl)
    torch.save({'kernel':knet.state_dict(),'visual':vnet.state_dict()},out/'maps.pt')
    params=sum(p.numel() for p in knet.parameters())
    assert params==sum(p.numel() for p in vnet.parameters())
    with torch.no_grad():T=knet(Dt).detach()
    np.savez_compressed(out/'mapped_atoms.npz',T=T.cpu().numpy())
    X0=project(A,Dt);X1=project(A,T)
    base_mom=[mean_moments(X0,groups[:base]),mean_moments(X1,groups[:base])]
    scale0,_=support_moments(A,groups[:base],dev)
    del A,X0,X1
    # No further fitting after this point.
    Q=encode(test_center,'test')
    q0=project(Q,Dt);q1=project(Q,T)
    with torch.no_grad():qv=strict_unit(vnet(q0))
    q1=strict_unit(q1)
    qself=torch.cat([self_scores(dense(Q,ix,dev),Dt,theta) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+REL_BATCH-1)//REL_BATCH))])
    ones=torch.ones(len(D),device=dev)
    qfeat=torch.cat([emb(dense(Q,ix,dev),Dt,ones) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))])
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];pair_rows=[];all_f=None;all_scale=None;all_self=None;bank=None
    means=[None,None];norms=[None,None];dens=[None,None];maxerr=0.
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:
            b=bbase;scale=scale0;mom=base_mom
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev)
            mom=[mean_moments(project(A,U),local) for U in (Dt,T)]
            scale,_=support_moments(A,local,dev);del A
        for j,(m,n,d,diag) in enumerate(mom):
            means[j]=append(means[j],m);norms[j]=append(norms[j],n);dens[j]=append(dens[j],d)
            moment_rows.extend(dict(kernel='original' if j==0 else 'learned',class_id=int(c),
                session=t,group='base' if c<base else 'novel',**r) for c,r in zip(ids,diag))
        bs=self_scores(b,Dt,theta)
        f,r,err=relation_eval(Q,b,Dt,dev);maxerr=max(maxerr,err)
        all_f=f if t==0 else torch.cat([all_f,f],dim=1)
        all_scale=append(all_scale,scale);all_self=append(all_self,bs)
        bank=append(bank,emb(b,Dt,ones,strict=True))
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        ref=qfeat[ix]@bank.T
        e0_check=strict_unit(q0[ix])@strict_unit(means[0]).T
        err=float((e0_check-ref).abs().max());maxerr=max(maxerr,err)
        if err>5e-5:raise ValueError(f'E0 aggregation identity mismatch {err}')
        e1=q1[ix]@strict_unit(means[1]).T
        sc0=norms[0]/dens[0];sc1=norms[1]/dens[1]
        d4,_,_=interventions(all_f[ix],theta,all_scale,qself[ix],all_self)
        with torch.no_grad():v1=qv[ix]@strict_unit(vnet(means[0])).T
        st={'E0':ref,'E1':e1,'E2':ref*sc0,'E3':e1*sc1,'D4':d4['D4'],'V1':v1,
            'C2':ref*cohort_scales(sc0,base),'C3':e1*cohort_scales(sc1,base)}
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
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(asource/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for tag,ref in [('E0','D0'),('D4','D4')]:
            for t in range(len(tasks)):
                a=preds[f'{tag}_s{t}'];b=old[f'{ref}_s{t}']
                checks.append(dict(method=tag,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Archived reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        parameters_per_map=params,max_identity_error=maxerr,min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    import scipy.sparse as sp
    torch.manual_seed(11)
    D=F.normalize(torch.randn(24,8),dim=1)
    a=torch.rand(12,24);a[a<.65]=0
    a=a/(a@D).norm(dim=1,keepdim=True)
    groups=[np.arange(i*4,(i+1)*4) for i in range(3)]
    A=sp.csr_matrix(a.numpy());b=base_means(A,groups,D.device)
    net=ResidualMap(8,3)
    torch.testing.assert_close(net(D),D)
    z=project(A,D)
    torch.testing.assert_close(z,a@D,atol=3e-6,rtol=3e-6)
    m,n,d,rr=mean_moments(z,groups)
    torch.testing.assert_close(m,b@D,atol=3e-6,rtol=3e-6)
    for ix,r in zip(groups,rr):
        g=z[ix].double()@z[ix].double().T
        u=float((g.sum()-g.diag().sum())/(len(ix)*(len(ix)-1)))
        np.testing.assert_allclose(r['signal_norm_sq'],u,atol=1e-10,rtol=1e-8)
    assert (n/d>=1-1e-6).all() and (n/d<=2**.5+1e-6).all()
    m0,n0,d0,_=mean_moments(z[:1].repeat(4,1),[np.arange(4)])
    torch.testing.assert_close(n0,d0)
    _,n1,d1,r1=mean_moments(torch.tensor([[1.,0.],[-.5,0.]]),[np.arange(2)])
    assert r1[0]['fallback'];torch.testing.assert_close(n1,d1)
    yy=torch.arange(3).repeat_interleave(4);p=b@D
    own=(4*p[yy]-z)/3
    logits=own_logits(z,p,own,yy)
    for i in range(len(z)):
        pp=p.clone();pp[yy[i]]=z[groups[int(yy[i])][groups[int(yy[i])]!=i]].mean(0)
        torch.testing.assert_close(logits[i],strict_unit(z[i:i+1])[0]@strict_unit(pp).T,atol=3e-6,rtol=3e-6)
    args=argparse.Namespace(seed=1,kernel_width=3,kernel_steps=3,kernel_lr=.001,kernel_reg=.1,temperature=20.)
    for tag in ('K','V'):
        nn0,log=kernel_train(A,b,groups,D,args,tag)
        assert len(log)>0 and sum(p.numel() for p in nn0.parameters())==48
    sc=torch.tensor([1.,1.2,1.3,1.4])
    torch.testing.assert_close(cohort_scales(sc,2),torch.tensor([1.1,1.1,1.35,1.35]))
    print('Identity / exact LOO / kernel U-statistic / noise floor / matched training PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_kernel')
    p.add_argument('--attribution-root',default='output/splice_fscil_m2_relation_attribution')
    p.add_argument('--kernel-width',type=int,default=64)
    p.add_argument('--kernel-steps',type=int,default=120)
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
    if min(args.kernel_width,args.kernel_steps,args.kernel_lr)<=0 or args.kernel_reg<0:p.error('Invalid kernel settings')
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
