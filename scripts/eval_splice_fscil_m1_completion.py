"""M1 class concept completion by shared concept-to-text consistency.
K0 archived J4 mean; K1 direct dictionary semantic constraint; K2 learned
visual-to-text decoder composed with dictionary; K3 learned concept-to-text
decoder; K4 shuffled base pairing control. Same J4 and frozen M2 for all.
Only actual novel class prototypes corrected at arrival. No pseudo tasks.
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
from eval_splice_fscil_fixed_dict import load_descriptions,descriptions_for,desc_features

VARIANTS=('K0','K1','K2','K3','K4')
RIDGE_RATIO=.1
SOLVE_TOL=1e-5
SOLVE_STEPS=4000

def source_run(root,dataset,args,fp,picked,dev,dim,vocab):
    candidates=[]
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if m.get('refine_steps')!=REFINE_STEPS:continue
        if not all((p.parent/n).exists() for n in ('J4_map.npz','J4_weights.npz','predictions.npz','support_indices.npz')):continue
        with np.load(p.parent/'support_indices.npz') as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        candidates.append(p.parent)
    if len(candidates)!=1:raise ValueError(f'Expected one matching completed J4 source, found {candidates}')
    p=candidates[0]
    with np.load(p/'J4_map.npz') as z:B=torch.as_tensor(z['B'],device=dev,dtype=torch.float32)
    with np.load(p/'J4_weights.npz') as z:w=torch.as_tensor(z['w'],device=dev,dtype=torch.float32)
    if B.shape!=(dim,dim) or w.shape!=(vocab,) or not torch.isfinite(B).all() or not torch.isfinite(w).all():
        raise ValueError('Invalid J4 parameters')
    return B,w,p

def norm_code(b,D):
    n=(b@D).norm(dim=1,keepdim=True)
    if (n<=1e-12).any():raise ValueError('Zero class prototype')
    return b/n

def kernel_fit(X,T):
    # Actual paired base class means, no episode simulation.
    xm=X.mean(0,keepdim=True);tm=T.mean(0,keepdim=True)
    xx=X-xm;tt=T-tm
    G=xx@xx.T
    rho=RIDGE_RATIO*G.diag().mean().clamp_min(1e-8)
    alpha=torch.linalg.solve(G+rho*torch.eye(len(X),device=X.device,dtype=X.dtype),tt)
    return xx,alpha,xm,tm,rho

def fit_decoder(X,T):
    xx,alpha,xm,tm,rho=kernel_fit(X.double(),T.double())
    E=xx.T@alpha;d=tm-xm@E
    return E.float(),d.float(),float(rho)

def loo_text(X,T,name):
    # Held-out real base classes, only semantic regression validation.
    # No fake incremental classifier or 5-shot resampling.
    X=X.double();T=T.double()
    pred=[];baseline=[]
    for i in range(len(X)):
        ix=torch.arange(len(X),device=X.device)!=i
        xx,alpha,xm,tm,_=kernel_fit(X[ix],T[ix])
        pred.append(((X[i:i+1]-xm)@xx.T@alpha+tm)[0]);baseline.append(tm[0])
    p=torch.stack(pred);b=torch.stack(baseline)
    return dict(model=name,heldout_cos=float(F.cosine_similarity(p,T).mean()),
        mean_text_cos=float(F.cosine_similarity(b,T).mean()),
        heldout_mse=float((p-T).square().sum(1).mean()),
        mean_text_mse=float((b-T).square().sum(1).mean()))

def decoder_lipschitz(D,E):
    dmax=float(torch.linalg.eigvalsh(D.T@D).max().clamp_min(0))
    emax=float(torch.linalg.eigvalsh(E.T@E).max().clamp_min(0))
    return dmax,emax

@torch.no_grad()
def complete(b0,D,E,d,T,n,lip):
    # Solve half the stated objective divided by n. Strong convexity >=1
    # from coefficient distance; KKT subgradient gives a primal error bound.
    n=torch.as_tensor(n,device=D.device,dtype=D.dtype).reshape(-1,1)
    if (n<=0).any():raise ValueError('Invalid support counts')
    L=1.001*(1+lip[0]+lip[1]/float(n.min()))
    def grad(b):
        v=b-b0
        return v+(v@D)@D.T+(((b@E+d-T)/n)@E.T)
    def objective(b):
        v=b-b0
        return .5*(v.square().sum(1)+(v@D).square().sum(1)+(b@E+d-T).square().sum(1)/n[:,0])
    w=b0.clone();v=w.clone();t=1.
    for it in range(1,SOLVE_STEPS+1):
        new=(v-grad(v)/L).clamp_min(0)
        nt=(1+(1+4*t*t)**.5)/2
        v=new+(t-1)/nt*(new-w);w,t=new,nt
        if it%25==0 or it==SOLVE_STEPS:
            g=grad(w)
            residual=torch.where(w>0,g,g.clamp_max(0))
            bound=.5*residual.square().sum(1)
            if float(bound.max())<=SOLVE_TOL:break
    if not torch.isfinite(w).all() or not torch.isfinite(bound).all() or float(bound.max())>SOLVE_TOL:
        raise ValueError(f'Class completion KKT bound {float(bound.max())} exceeds {SOLVE_TOL}')
    if (objective(w)>objective(b0)+1e-6).any():raise ValueError('Objective increased')
    return w,bound,it,objective(b0),objective(w)

def diagnostics(tag,t,ids,b0,b,D,E,d,T,bound,it,old,new):
    p=F.normalize(b0@D,dim=1);q=F.normalize(b@D,dim=1)
    rows=[]
    for j,c in enumerate(ids):
        added=(b0[j]==0)&(b[j]>0)
        rows.append(dict(method=tag,session=t,class_id=int(c),iterations=it,
            kkt_bound=float(bound[j]),objective_before=float(old[j]),objective_after=float(new[j]),
            text_mse_before=float((b0[j]@E+d[0]-T[j]).square().sum()),
            text_mse_after=float((b[j]@E+d[0]-T[j]).square().sum()),
            cosine_to_visual=float((p[j]*q[j]).sum()),
            original_nnz=int((b0[j]>0).sum()),new_nnz=int((b[j]>0).sum()),
            added_nnz=int(added.sum()),added_mass_fraction=float(b[j,added].sum()/b[j].sum().clamp_min(1e-12))))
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
        j4_source=str(source),ridge_ratio=RIDGE_RATIO,solver_tol=SOLVE_TOL,solver_max_iter=SOLVE_STEPS,
        note='Fixed archived J4 per-image concept encoder and M2 weights. K0 original class means. K1 E=D zero intercept. K2 ridge visual-to-text decoder on normalized reconstructed base class means, E=D F. K3 ridge concept-to-text decoder on reconstruction-normalized base class codes. K4 same K3 with cyclically permuted base text pairing (fixed random nonzero rotation). Ridge = .1 mean centered Gram diagonal separately in each input space. Actual base labels and class text only, no fake incremental tasks. Novel classes corrected once on arrival by convex nonnegative class completion with n*visual-change squared + n*coefficient-change squared + semantic squared error. Coefficient term ensures strict convexity and makes solution identifiable; relative weighting assumes equal unit-scale evidence, not calibrated uncertainty. Base bank unchanged. No test fitting, no future class text used before arrival. KKT certificate computed on half objective divided by n. Class code budget not constrained; per-image J4 remains budgeted. M2 frozen, no new training.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    table=load_descriptions(cfg.DATASET.GPT_PATH)
    names=list(dm.class_names)
    from models.bimc import load_clip_to_cpu
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    def text_prior(ids):
        desc=desc_features(model,descriptions_for([names[c] for c in ids],table),args,Path(args.text_cache)/dataset)
        return torch.as_tensor(unit(desc-mt),device=dev,dtype=torch.float32)
    diags={}
    def encode(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        Z=capped_raw(W,x,Dt,B,L,args)
        A,zero=normalize_sparse(Z,D,split)
        if zero.any():raise ValueError('Unexpected zero J4 encoding')
        diags[split]=d
        return A
    A=encode(centered_all[:cuts[base]],'base')
    bbase=base_means(A,groups[:base],dev);del A
    bb=norm_code(bbase,Dt);T=text_prior(tasks[0])
    Ef,df,rf=fit_decoder(bb@Dt,T)
    Ec,dc,rc=fit_decoder(bb,T)
    shift=int(np.random.default_rng(args.seed+701).integers(1,len(T)))
    Es,ds,rs=fit_decoder(bb,torch.roll(T,shift,0))
    decoders={'K1':(Dt,torch.zeros(1,D.shape[1],device=dev)),
              'K2':(Dt@Ef,df),'K3':(Ec,dc),'K4':(Es,ds)}
    lips={k:decoder_lipschitz(Dt,E) for k,(E,d) in decoders.items()}
    logs=[loo_text(bb@Dt,T,'visual'),loo_text(bb,T,'concept')]
    logs[0]['ridge']=rf;logs[1]['ridge']=rc
    write_csv(out/'decoder_validation.csv',logs)
    print(dataset,'decoder validation',logs,flush=True)
    np.savez_compressed(out/'decoder_parameters.npz',**{f'{k}_{nm}':v.cpu().numpy() for k,pair in decoders.items() for nm,v in zip(('E','d'),pair)})
    Q=encode(test_center,'test')
    weights={'E2':torch.ones_like(w),'M2':w}
    qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww)
         for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for m,ww in weights.items()}
    del Q
    rows=[];cohorts=[];preds={};summary=[];proto_rows=[];banks={}
    methods=[tag+'_'+m for tag in VARIANTS for m in weights]
    acc={m:[] for m in methods}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:
            bs={tag:bbase for tag in VARIANTS}
        else:
            A=encode(centered_all[i0:i1],f'session{t}')
            b=base_means(A,local,dev);del A
            b0=norm_code(b,Dt);tc=text_prior(ids)
            bs={'K0':b}
            for tag,(E,d) in decoders.items():
                new,g,it,ob,oa=complete(b0,Dt,E,d,tc,[len(ix) for ix in local],lips[tag])
                bs[tag]=new
                proto_rows.extend(diagnostics(tag,t,ids,b0,new,Dt,E,d,tc,g,it,ob,oa))
            write_csv(out/'completion.csv',proto_rows)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for tag,b in bs.items():
            for m,ww in weights.items():
                name=tag+'_'+m
                p=emb(b,Dt,ww,strict=True)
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
                a=preds[f'K0_{m}_s{t}'];b=old[f'J4_{m}_s{t}']
                checks.append(dict(method='K0_'+m,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
                decoder_validation=logs,shuffle_shift=shift,shuffled_ridge=rs)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    torch.manual_seed(11)
    D=F.normalize(torch.randn(32,8),dim=1)
    b=norm_code(torch.rand(9,32),D)
    T=F.normalize(torch.randn(9,8),dim=1)
    E,d,_=fit_decoder(b,T)
    q,g,it,old,new=complete(b[:3],D,E,d,T[:3],[5,5,5],decoder_lipschitz(D,E))
    assert (q>=0).all() and (g<=SOLVE_TOL).all() and (new<=old+1e-6).all()
    # If the semantic target is already satisfied, b0 is the unique optimum.
    q,g,it,old,new=complete(b[:3],D,E,d,b[:3]@E+d,[5,5,5],decoder_lipschitz(D,E))
    torch.testing.assert_close(q,b[:3],atol=1e-6,rtol=1e-5)
    # Orthogonal visual decoder composition is exact.
    M,dd,_=fit_decoder(b@D,T)
    torch.testing.assert_close(b@(D@M)+dd,(b@D)@M+dd,atol=1e-5,rtol=1e-5)
    logs=loo_text(b,T,'test')
    assert np.isfinite(logs['heldout_mse'])
    print('Class completion: nonnegative KKT bound / objective decrease / fixed point / decoder composition PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_completion')
    p.add_argument('--source-root',default='output/splice_fscil_m1_budget')
    p.add_argument('--text-cache',default='output/splice_task_text_cache')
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
