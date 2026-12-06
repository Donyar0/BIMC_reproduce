"""M2 context-sensitive interaction: actual base epochs, exact LOO.
Frozen J4; same kernel mean aggregation as E2/E3.
K: context-free atom map. X: sample-conditioned atom interaction.
V: same residual MLP applied to reconstructed samples before pooling.
Each evaluated with ordinary cosine and unchanged E2/E3 aggregation.
No pseudo tasks, test fitting, replay, ensemble or M3.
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
METHODS=('E0','E2','K','K_R','X','X_R','V','V_R')
TAGS=('K','X','V')

def sparse_gpu(A,dev):
    a=A.tocoo()
    ij=torch.as_tensor(np.stack([a.row,a.col]),device=dev,dtype=torch.long)
    v=torch.as_tensor(a.data,device=dev,dtype=torch.float32)
    return torch.sparse_coo_tensor(ij,v,size=a.shape,device=dev).coalesce()

def mapped(net,A,D,x,tag):
    if tag=='V':return net(x)
    # First combine semantic atom responses. Context-sensitive X then
    # modulates them by a shared function of the actual sample mixture.
    # X(a) = aD + W2[(a GELU(D W1)) * (1+tanh((aD)W1))].
    # K is exactly the old residual atom kernel; no per-class parameters.
    h=torch.sparse.mm(A,F.gelu(net.down(D)))
    if tag=='X':h=h*(1+torch.tanh(net.down(x)))
    elif tag!='K':raise ValueError(tag)
    return x+net.up(h)

def class_sums(z,labels,C):
    # Dense indicator multiply avoids nondeterministic atomic scatter sums.
    M=F.one_hot(labels,C).T.to(z.dtype)
    return M@z

def train_context(A,X,groups,D,args,tag):
    dev=D.device
    torch.manual_seed(args.seed)
    net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=args.kernel_lr,weight_decay=.01)
    n=torch.as_tensor([len(ix) for ix in groups],device=dev,dtype=D.dtype)
    yy=np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)])
    if not np.array_equal(np.concatenate(groups),np.arange(len(yy))) or (n<2).any():raise ValueError('Invalid base groups')
    labels=torch.as_tensor(yy,device=dev)
    # Compute exact current-map support means, differentiable through all
    # base supports; subtract the current query's own transformed row.
    M=F.one_hot(labels,len(groups)).T.to(X.dtype)
    p0=(M@X)/n[:,None]
    rng=np.random.default_rng(args.seed)
    batch=8*len(groups);logs=[];step=0
    for epoch in range(1,args.kernel_epochs+1):
        order=rng.permutation(len(yy));stats=np.zeros(5)
        for start in range(0,len(order),batch):
            ix=torch.as_tensor(order[start:start+batch],device=dev)
            y=labels[ix];q0=X[ix]
            z=mapped(net,A,D,X,tag)
            sums=M@z;p=sums/n[:,None];q=z[ix]
            own=(sums[y]-q)/(n[y,None]-1)
            own0=(n[y,None]*p0[y]-q0)/(n[y,None]-1)
            s=own_logits(q,p,own,y)
            ce=F.cross_entropy(args.temperature*s,y)
            def drift(u,v):
                return ((u-v).square().sum(1)/v.square().sum(1).clamp_min(1e-12)).mean()
            reg=(drift(q,q0)+drift(p,p0)+drift(own,own0))/3
            loss=ce+args.kernel_reg*reg
            opt.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise ValueError('Nonfinite training')
            opt.step();step+=1
            if any(not torch.isfinite(p).all() for p in net.parameters()):raise ValueError('Nonfinite parameters')
            stats+=len(ix)*np.array([float(ce.detach()),float(reg.detach()),float(loss.detach()),
                float((s.argmax(1)==y).float().mean()),len(ix)])
        with torch.no_grad():
            z=mapped(net,A,D,X,tag)
            p=(M@z)/n[:,None]
            # Report current-map training accuracy in bounded chunks.
            correct=0;drift_total=0.
            for i in range(0,len(yy),1024):
                ix=slice(i,min(i+1024,len(yy)));q=z[ix];y=labels[ix]
                own=(n[y,None]*p[y]-q)/(n[y,None]-1)
                correct+=int((own_logits(q,p,own,y).argmax(1)==y).sum())
                drift_total+=float(((q-X[ix]).square().sum(1)/X[ix].square().sum(1).clamp_min(1e-12)).sum())
        row=dict(method=tag,epoch=epoch,steps=step,total_base=len(yy),batch=batch,
            mean_ce=stats[0]/len(yy),mean_drift=stats[1]/len(yy),mean_loss=stats[2]/len(yy),
            online_accuracy=100*stats[3]/len(yy),current_base_loo_accuracy=100*correct/len(yy),
            final_relative_sample_drift=drift_total/len(yy))
        logs.append(row);print('context training',row,flush=True)
    return net.eval(),logs

def find_kernel(root,dataset,args,fp,picked,source):
    hits=[]
    keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if Path(m['j4_source']).resolve()!=source.resolve():continue
        if m['args'].get('kernel_steps')!=120:continue
        if not all((p.parent/n).exists() for n in ('support_indices.npz','predictions.npz','summary.csv')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if len(hits)!=1:raise ValueError(f'Expected one previous E run, found {hits}')
    return hits[0]

@torch.no_grad()
def sample_features(A,D,nets):
    x=project(A,D);sp=sparse_gpu(A,D.device)
    return {'E':x,**{tag:mapped(net,sp,D,x,tag) for tag,net in nets.items()}}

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
    oldsource=find_kernel(args.kernel_root,dataset,args,fp,picked,source)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        j4_source=str(source),kernel_source=str(oldsource),
        note='E0/E2 reproduced old controls. K context-free residual atom map, X context-sensitive atom response modulated by tanh of shared down projection of current reconstruction, V parameter-matched samplewise visual adapter (not the old V1 which mapped class mean directly). All train for same complete epochs with original 8*C batch rule, exact current-map full-base LOO and same CE+relative drift regularization. Different datasets still have different steps per epoch. Each method frozen after training; class bank stores actual transformed support means/norms/noise statistics. R suffix means identical archived E2/E3 noise-floor aggregation, not new calibration. Context effect is interaction within each sample, not explicit query-dependent cross-attention. Archived E1/E3 comparison uses previous 120-step run. No pseudo tasks, no test fitting, no replay, no score ensemble. Seed1 exploration on previously inspected test sets.')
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
    X=project(A,Dt);S=sparse_gpu(A,dev)
    nets={};logs=[]
    for tag in TAGS:
        net,log=train_context(S,X,groups[:base],Dt,args,tag)
        nets[tag]=net;logs.extend(log)
    params={k:sum(p.numel() for p in v.parameters()) for k,v in nets.items()}
    assert len(set(params.values()))==1
    write_csv(out/'training.csv',logs)
    torch.save({k:v.state_dict() for k,v in nets.items()},out/'maps.pt')
    with torch.no_grad():
        base_mom={'E':mean_moments(X,groups[:base])}
        for tag in TAGS:base_mom[tag]=mean_moments(mapped(nets[tag],S,Dt,X,tag),groups[:base])
    del A,S,X
    # All fits complete before any test encoding.
    Q=encode(test_center,'test')
    q={k:strict_unit(v) for k,v in sample_features(Q,Dt,nets).items()}
    del Q
    means={};norms={};dens={}
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    moment_rows=[];pair_rows=[]
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:mom=base_mom
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            mom={k:mean_moments(v,local) for k,v in sample_features(A,Dt,nets).items()}
            del A
        for tag,(m,n,d,diag) in mom.items():
            means[tag]=append(means.get(tag),m);norms[tag]=append(norms.get(tag),n);dens[tag]=append(dens.get(tag),d)
            moment_rows.extend(dict(kernel=tag,class_id=int(c),session=t,group='base' if c<base else 'novel',**r) for c,r in zip(ids,diag))
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        st={}
        for tag in ('E',*TAGS):
            cos=q[tag][ix]@strict_unit(means[tag]).T
            r=cos*(norms[tag]/dens[tag])
            st['E0' if tag=='E' else tag]=cos
            st['E2' if tag=='E' else tag+'_R']=r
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
        parameters_per_map=params,min_reference_agreement=min(r['agreement'] for r in checks))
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
    A=sp.csr_matrix(a.numpy());S=sparse_gpu(A,D.device);x=project(A,D)
    net=ResidualMap(8,3)
    for tag in TAGS:torch.testing.assert_close(mapped(net,S,D,x,tag),x)
    with torch.no_grad():net.up.weight.normal_(std=.1)
    k=mapped(net,S,D,x,'K')
    torch.testing.assert_close(k,a@net(D),atol=3e-6,rtol=3e-6)
    h=a@F.gelu(net.down(D))
    torch.testing.assert_close(mapped(net,S,D,x,'X'),x+net.up(h*(1+torch.tanh(net.down(x)))))
    z=mapped(net,S,D,x,'X')
    y=torch.arange(3).repeat_interleave(4);sums=class_sums(z,y,3)
    own=(sums[y]-z)/3;logits=own_logits(z,sums/4,own,y)
    for i in range(len(z)):
        pp=(sums/4).clone();pp[y[i]]=z[groups[int(y[i])][groups[int(y[i])]!=i]].mean(0)
        torch.testing.assert_close(logits[i],strict_unit(z[i:i+1])[0]@strict_unit(pp).T,atol=3e-6,rtol=3e-6)
    args=argparse.Namespace(seed=1,kernel_width=3,kernel_epochs=2,kernel_lr=.001,kernel_reg=.1,temperature=20.)
    for tag in TAGS:
        model,log=train_context(S,x,groups,D,args,tag)
        assert len(log)==2 and log[-1]['steps']==2
        assert sum(p.numel() for p in model.parameters())==48
        with torch.no_grad():
            m,n,d,_=mean_moments(mapped(model,S,D,x,tag),groups)
            assert (n/d>=1-1e-6).all() and (n/d<=2**.5+1e-6).all()
    print('Identity / explicit context / sparse gradient / exact LOO / matched epochs PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m2_context')
    p.add_argument('--kernel-root',default='output/splice_fscil_m2_kernel')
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
