"""M2 cross-concept matching: nonlinear concept evidence before pooling.
Frozen J4; actual full-base LOO; same 2 complete training epochs.
M symmetric bilinear relation; V nonlinear pooled visual matching;
C symmetric, concept-level nonlinear matching with opposite-side context.
_R suffix applies identical original E2 support-only normalization.
No external descriptions, pseudo tasks, replay, test fitting, ensemble or M3.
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
METHODS=('E0','E2','M','M_R','V','V_R','C','C_R')
TAGS=('M','V','C')
EVAL_BATCH=256

class MatchMap(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.u=nn.Linear(dim,width,bias=False)
        self.v=nn.Linear(dim,width,bias=False)
        nn.init.zeros_(self.v.weight)

def unit_codes(a,D):
    x=a@D
    n=x.norm(dim=1,keepdim=True)
    if not torch.isfinite(n).all() or (n<=1e-12).any():
        raise ValueError('Invalid reconstruction norm')
    return a/n,x/n

def response(r,delta,nonlinear):
    # One learned interaction function anchored at the original CLIP
    # relation. Delta=0 recovers the exact original relation.
    return torch.tanh(r+delta)-torch.tanh(r) if nonlinear else delta

def matching(a,b,D,net,tag,own=None,y=None,nonlinear=True):
    # a,b: nonnegative codes; normalize by ORIGINAL reconstruction norms.
    # C: each query atom against candidate's reconstructed context, and
    # each candidate atom against query's context. No full atom-pair tensor.
    # Opposite-side context is a pooled semantic vector, not pair attention.
    # M: identical relation but linear response (pooling commutes).
    # V: same nonlinearity AFTER pooling, matched parameters.
    an,q=unit_codes(a,D);bn,p=unit_codes(b,D)
    ref=q@p.T
    qu,qv=net.u(q),net.v(q)
    pu,pv=net.u(p),net.v(p)
    if tag in ('M','V'):
        l=qu@pv.T;r=qv@pu.T
        s=ref+.5*(response(ref,l,tag=='V')+response(ref,r,tag=='V'))
    elif tag=='C':
        du=net.u(D)
        r1=D@p.T;d1=du@pv.T
        left=response(r1,d1,nonlinear)
        r2=q@D.T;d2=qv@du.T
        right=response(r2,d2,nonlinear)
        s=ref+.5*(an@left+right@bn.T)
    else:raise ValueError(tag)
    if own is not None:
        if y is None:raise ValueError('LOO labels required')
        ob,op=unit_codes(own,D)
        original=(q*op).sum(1)
        ou,ov=net.u(op),net.v(op)
        if tag in ('M','V'):
            l=(qu*ov).sum(1);r=(qv*ou).sum(1)
            true=original+.5*(response(original,l,tag=='V')+response(original,r,tag=='V'))
        else:
            own_left=response(op@D.T,ov@du.T,nonlinear)
            true=original+.5*((an*own_left).sum(1)+(right*ob).sum(1))
        s=s.scatter(1,y[:,None],true[:,None])
        ref=ref.scatter(1,y[:,None],original[:,None])
    return s,ref

def fit_match(A,b,groups,D,args,tag):
    dev=D.device
    torch.manual_seed(args.seed)
    net=MatchMap(D.shape[1],args.kernel_width).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=args.kernel_lr,weight_decay=.01)
    n=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=D.dtype)
    labels=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(labels))) or (n<2).any():
        raise ValueError('Invalid base order/count')
    yy=torch.as_tensor(labels,device=dev)
    rng=np.random.default_rng(args.seed)
    batch=8*len(groups);logs=[];steps=0
    for epoch in range(1,args.kernel_epochs+1):
        order=rng.permutation(len(labels));stats=np.zeros(4)
        for i in range(0,len(order),batch):
            ix=order[i:i+batch];a=dense(A,ix,dev);y=yy[ix]
            own=(n[y,None]*b[y]-a)/(n[y,None]-1)
            if float(own.min()) < -1e-6:raise ValueError('Negative LOO coefficients')
            s,ref=matching(a,b,D,net,tag,own.clamp_min(0),y)
            ce=F.cross_entropy(args.temperature*s,y)
            reg=(s-ref).square().mean()
            loss=ce+args.kernel_reg*reg
            opt.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise ValueError('Nonfinite matching optimization')
            opt.step();steps+=1
            if any(not torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError('Nonfinite parameters')
            stats+=len(ix)*np.array([float(ce.detach()),float(reg.detach()),float(loss.detach()),
                float((s.argmax(1)==y).float().mean())])
        row=dict(method=tag,epoch=epoch,steps=steps,total_base=len(labels),batch=batch,
            mean_ce=stats[0]/len(labels),mean_score_drift=stats[1]/len(labels),
            mean_loss=stats[2]/len(labels),online_accuracy=100*stats[3]/len(labels))
        logs.append(row);print('cross-match train',row,flush=True)
    return net.eval(),logs

@torch.no_grad()
def eval_new(Q,b,D,nets):
    parts={k:[] for k in ('E0',*TAGS)};maxerr=0.
    for i in range(0,Q.shape[0],EVAL_BATCH):
        ix=np.arange(i,min(i+EVAL_BATCH,Q.shape[0]))
        a=dense(Q,ix,D.device)
        _,q=unit_codes(a,D);_,p=unit_codes(b,D)
        ref=q@p.T
        parts['E0'].append(ref)
        for tag in TAGS:
            s,r=matching(a,b,D,nets[tag],tag)
            maxerr=max(maxerr,float((r-ref).abs().max()))
            if not torch.isfinite(s).all():raise ValueError('Nonfinite cross match')
            parts[tag].append(s)
    if maxerr>5e-5:raise ValueError('Original matching identity mismatch')
    return {k:torch.cat(v,dim=0) for k,v in parts.items()},maxerr

def find_context(root,dataset,args,fp,picked,source):
    hits=[]
    keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if Path(m['j4_source']).resolve()!=source.resolve():continue
        if m['args'].get('kernel_epochs')!=2 or m['args'].get('kernel_width')!=64:continue
        if not all((p.parent/n).exists() for n in ('support_indices.npz','predictions.npz','summary.csv')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if len(hits)!=1:raise ValueError(f'Expected unique prior context run, found {hits}')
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
    oldsource=find_context(args.context_root,dataset,args,fp,picked,source)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),context_source=str(oldsource),
        note='M symmetric bilinear residual, V same tanh anchored residual on pooled visual scores, C concept-wise tanh anchored residual using opposite-side reconstructed context before weighted pooling, averaged over both directions. Not explicit all-pairs concept attention; C reduces exactly to M with linear response. Two shared rank-width projections, identity initialization, same true full-base LOO CE plus mean squared score drift, same complete epochs. _R methods use identical ORIGINAL E2 class normalization (not a learned-kernel variance or guaranteed PSD metric), no new formula. The class bank stores mean J4 codes and original support moment statistics only. All models frozen after base. No pseudo tasks, replay, external descriptions, test fitting, score ensemble or M3. Seed1 exploratory on previously inspected official tests.')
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
    nets={};logs=[]
    for tag in TAGS:
        nets[tag],log=fit_match(A,bbase,groups[:base],Dt,args,tag);logs.extend(log)
    params={k:sum(p.numel() for p in v.parameters()) for k,v in nets.items()}
    if len(set(params.values()))!=1:raise ValueError('Parameter count mismatch')
    write_csv(out/'training.csv',logs)
    torch.save({k:v.state_dict() for k,v in nets.items()},out/'maps.pt')
    base_mom=mean_moments(project(A,Dt),groups[:base])
    del A
    # No fitting after this point.
    Q=encode(test_center,'test')
    banks={};scales=None;maxerr=0.
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];pair_rows=[]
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
        new,err=eval_new(Q,b,Dt,nets);maxerr=max(maxerr,err)
        for tag,v in new.items():banks[tag]=v if t==0 else torch.cat([banks[tag],v],dim=1)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        st={}
        for tag in ('E0',*TAGS):
            cos=banks[tag][ix]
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
        parameters_per_map=params,max_original_identity_error=maxerr,min_reference_agreement=min(r['agreement'] for r in checks))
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
    net=MatchMap(8,3)
    for tag in TAGS:
        s,r=matching(a,b,D,net,tag)
        torch.testing.assert_close(s,r)
    with torch.no_grad():net.v.weight.normal_(std=.3)
    sc,_=matching(a,b,D,net,'C')
    rev,_=matching(b,a,D,net,'C')
    torch.testing.assert_close(sc,rev.T,atol=3e-6,rtol=3e-6)
    linear,_=matching(a,b,D,net,'C',nonlinear=False)
    sm,_=matching(a,b,D,net,'M')
    torch.testing.assert_close(linear,sm,atol=3e-6,rtol=3e-6)
    y=torch.arange(3).repeat_interleave(4);own=(4*b[y]-a)/3
    for tag in TAGS:
        s,r=matching(a,b,D,net,tag,own.clamp_min(0),y)
        for i in range(len(a)):
            bb=b.clone();bb[y[i]]=a[groups[int(y[i])][groups[int(y[i])]!=i]].mean(0)
            si,_=matching(a[i:i+1],bb,D,net,tag)
            torch.testing.assert_close(s[i],si[0],atol=5e-6,rtol=5e-6)
    # Nonlinear explicit atom contributions checked against scalar loop.
    an,q=unit_codes(a,D);bn,p=unit_codes(b,D)
    r=q[0]@p[0]
    du=net.u(D);l=net.v(p[:1])[0];rr=net.v(q[:1])[0]
    direct=r+.5*((an[0]*(torch.tanh(D@p[0]+du@l)-torch.tanh(D@p[0]))).sum()+
        (bn[0]*(torch.tanh(D@q[0]+du@rr)-torch.tanh(D@q[0]))).sum())
    torch.testing.assert_close(sc[0,0],direct,atol=3e-6,rtol=3e-6)
    args=argparse.Namespace(seed=1,kernel_width=3,kernel_epochs=2,kernel_lr=.001,kernel_reg=.1,temperature=20.)
    for tag in TAGS:
        model,log=fit_match(A,b,groups,D,args,tag)
        assert len(log)==2 and log[-1]['steps']==2
        assert sum(p.numel() for p in model.parameters())==48
    print('Identity / symmetry / linear limit / exact LOO / explicit concept evidence / gradient PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_crossmatch')
    p.add_argument('--context-root',default='output/splice_fscil_m2_context')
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
