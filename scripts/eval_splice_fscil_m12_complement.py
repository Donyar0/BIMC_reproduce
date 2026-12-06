"""Visual/text knowledge complementarity under FSCIL.
Raw CLIP, centered CLIP, frozen J0/J4 visual codes and frozen K.
Class name text uses original SpLiCE solver and text centering; never
apply visual-trained J4 to text. Fixed unit-prototype fusion is only
a diagnostic, no score ensemble or new parameter fitting.
Actual arrived supports, no pseudo tasks, replay or test selection.
Test-label missing-mass and oracle union are reporting ONLY.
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
from eval_splice_fscil_m2_context import sparse_gpu,train_context,mapped
from eval_splice_fscil_m2_crossmatch import find_context
from eval_splice_fscil_m12_roles import encode_variant,features_for
from eval_clip_failure import PROMPT
from eval_splice_fscil_m2_context import sparse_gpu,mapped
M1=('J0','J4')
SPACES=('raw','center','J0','J4','J0_K','J4_K')
METHODS=tuple(k+'_'+m for k in SPACES for m in ('V','T','F'))+('J0_R','J4_R','J0_K_R','J4_K_R')

def safe_unit(x):
    n=x.norm(dim=1,keepdim=True)
    if not torch.isfinite(n).all():raise ValueError('Nonfinite text norm')
    return x/n.clamp_min(1e-12),n.squeeze(1)>1e-12

def banks_for(v,t):
    v=strict_unit(v)
    t,valid=safe_unit(t)
    f,fvalid=safe_unit(v+t)
    f=torch.where((valid&fvalid)[:,None],f,v)
    return v,t,f,valid

def find_roles(root,dataset,args,fp,picked,source):
    hits=[]
    keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if Path(m['m1_source']).resolve()!=source.resolve():continue
        if m['args'].get('kernel_epochs')!=2 or m['args'].get('kernel_width')!=args.kernel_width:continue
        if not all((p.parent/n).exists() for n in ('support_indices.npz','predictions.npz','maps.pt','summary.csv')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if len(hits)!=1:raise ValueError(f'Expected unique archived M12 roles run, found {hits}')
    return hits[0]

def class_mean(X,groups):
    return torch.stack([X[ix].mean(0) for ix in groups])

def l1_codes(A):
    s=np.asarray(A.sum(1)).ravel()
    fac=np.zeros_like(s);np.divide(1.,s,out=fac,where=s>0)
    return A.multiply(fac[:,None]).tocsr()

def missing_stats(b,t,Q,y,c):
    # Test labels only for post-hoc descriptive concept mass. Zero in
    # support mean means absent in ALL selected support samples.
    # A missing atom is not necessarily a missing real-world attribute.
    # Other-class comparator is macro mean of the actual seen classes'
    # L1-normalized query concept masses, not a fitted prior.
    missing=(b<=0)
    supplied=missing&(t>0)
    missing_mass=float(Q[c,missing].sum())
    other=(Q.sum(0)-Q[c])/(len(Q)-1)
    target=float(Q[c,supplied].sum())
    rival=float(other[supplied].sum())
    return dict(missing_atoms=int(missing.sum()),text_supplied_atoms=int(supplied.sum()),
        missing_query_mass=missing_mass,text_supplied_query_mass=target,
        text_supplied_other_class_mass=rival,
        text_supplied_mass_contrast=target-rival,
        fraction_missing_mass_supplied=target/missing_mass if missing_mass>0 else None)

def pair_stats(v,t,mask):
    v=v[mask];t=t[mask];n=len(v)
    return dict(n=n,both_correct_pct=float(100*(v&t).mean()),
        visual_only_pct=float(100*(v&~t).mean()),text_only_pct=float(100*(~v&t).mean()),
        neither_pct=float(100*(~v&~t).mean()),oracle_union_pct=float(100*(v|t).mean()),
        text_rescue_of_visual_errors_pct=float(100*(~v&t).sum()/(~v).sum()) if (~v).any() else None)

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
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32));text=unit(z['text'].astype(np.float32));del z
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
    oldsource=find_roles(args.roles_root,dataset,args,fp,picked,source)
    maps={'J0':None,'J4':B}
    states=torch.load(oldsource/'maps.pt',map_location=dev,weights_only=True)
    nets={}
    for tag in M1:
        net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
        net.load_state_dict(states[tag],strict=True);net.eval().requires_grad_(False)
        nets[tag]=net
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        class_names=list(dm.class_names),m1_source=str(source),roles_source=str(oldsource),prompt=PROMPT,
        note='Raw/center visual and class-name text controls; separate image/text centering using original SpLiCE means. J0/J4 visual codes; both use identical original J0 text decomposition (visual-trained J4 is not applied to text). K frozen from each corresponding M1 roles run, applied to both visual and text codes via same mapped atoms. V visual only; T text only; F single unit direction of equal-weight normalized visual/text prototypes, no score ensemble. Invalid zero text vector gets zero T score and visual fallback F, counts reported. R unchanged support-only noise-floor normalization for visual only. No new fit or fusion selection. All new text/support statistics constructed at arrival; cached test and class-label oracle/coverage are reporting only, no feedback. Missing atom is exact absence in selected visual support, not proven semantic absence. Other-class mass macro average of current seen class test code means; not used to classify. Single seed exploratory on repeatedly inspected official tests.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={};recon_rows=[]
    def raw_split(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        diags[split]=d;return W
    def encode(W,x,tag,split):
        A,r=encode_variant(W,x,D,Dt,maps[tag],L,args,tag,split)
        recon_rows.append(r);return A
    q={'raw':torch.as_tensor(test,device=dev),'center':torch.as_tensor(test_center,device=dev)}
    W=raw_split(test_center,'test');Qmass={}
    for tag in M1:
        A=encode(W,test_center,tag,'test')
        f=features_for(A,Dt,nets[tag])
        q[tag]=strict_unit(f['E']);q[tag+'_K']=strict_unit(f['K'])
        # Store only per-class descriptive test statistics. Never use in scoring.
        M=l1_codes(A)
        Qmass[tag]=np.stack([np.asarray(M[y==c].mean(0)).ravel() for c in range(C)])
        del A,M,f
    del W
    vbank={};tbank={};scales={};all_b={};all_t=None
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    complement=[];coverage=[];class_rows=[];moment_rows=[]
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        split='base' if t==0 else f'session{t}'
        xx=centered_all[i0:i1];W=raw_split(xx,split)
        tr=unit(text[ids]-mt)
        Tw=raw_split(tr,'text_'+split)
        T,tzero=normalize_sparse(Tw,D,'text/'+split)
        all_t=append(all_t,dense(T,np.arange(len(ids)),dev))
        t0=project(T,Dt)
        vb={'raw':class_mean(torch.as_tensor(raw[i0:i1],device=dev),local),
            'center':class_mean(torch.as_tensor(xx,device=dev),local)}
        tb={'raw':torch.as_tensor(text[ids],device=dev),'center':torch.as_tensor(tr,device=dev)}
        for tag in M1:
            A=encode(W,xx,tag,split)
            all_b[tag]=append(all_b.get(tag),base_means(A,local,dev))
            f=features_for(A,Dt,nets[tag])
            for key,z in ((tag,f['E']),(tag+'_K',f['K'])):
                m,n,d,diag=mean_moments(z,local)
                vb[key]=m;scales[key]=append(scales.get(key),n/d)
                moment_rows.extend(dict(space=key,class_id=int(c),session=t,**r) for c,r in zip(ids,diag))
            tb[tag]=t0
            with torch.no_grad():tb[tag+'_K']=mapped(nets[tag],sparse_gpu(T,dev),Dt,t0,'K')
            del A,f
        del W,T,Tw
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        st={}
        for k in SPACES:
            vbank[k]=append(vbank.get(k),vb[k]);tbank[k]=append(tbank.get(k),tb[k])
            v,tt,f,valid=banks_for(vbank[k],tbank[k])
            for m,p in (('V',v),('T',tt),('F',f)):
                st[k+'_'+m]=q[k][ix]@p.T
            if k in scales:st[k+'_R']=st[k+'_V']*scales[k]
            for c in range(end):
                class_rows.append(dict(space=k,session=t,class_id=c,group='base' if c<base else 'novel',
                    text_valid=bool(valid[c]),visual_text_cosine=float((v[c]*tt[c]).sum())))
        if any(not torch.isfinite(s).all() for s in st.values()):raise ValueError('Nonfinite scores')
        ss={k:v.cpu().numpy() for k,v in st.items()}
        for k in SPACES:
            v=ss[k+'_V'];tt=ss[k+'_T'];f=ss[k+'_F']
            vok=v.argmax(1)==yy;tok=tt.argmax(1)==yy;fok=f.argmax(1)==yy
            for group,mask in masks.items():
                if not mask.any():continue
                complement.append(dict(space=k,session=t,group=group,
                    **pair_stats(vok,tok,mask),
                    fusion_rescued_pct=float(100*(fok&~vok)[mask].mean()),
                    fusion_harmed_pct=float(100*(~fok&vok)[mask].mean())))
            if end>base:
                mask=yy>=base
                vo=(v[mask,base:].argmax(1)+base)==yy[mask]
                to=(tt[mask,base:].argmax(1)+base)==yy[mask]
                fo=(f[mask,base:].argmax(1)+base)==yy[mask]
                complement.append(dict(space=k,session=t,group='novel_only_candidates',
                    **pair_stats(vo,to,np.ones(len(vo),bool)),
                    fusion_rescued_pct=float(100*(fo&~vo).mean()),
                    fusion_harmed_pct=float(100*(~fo&vo).mean())))
        # Reporting ONLY after scores computed. No classifier consumes Qmass.
        text_np=all_t.cpu().numpy()
        for tag in M1:
            bn=all_b[tag].cpu().numpy()
            for c in range(end):
                coverage.append(dict(variant=tag,session=t,class_id=c,
                    group='base' if c<base else 'novel',
                    **missing_stats(bn[c],text_np[c],Qmass[tag][:end],y,c)))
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
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'complementarity.csv',complement);write_csv(out/'missing_concept_mass.csv',coverage)
        write_csv(out/'class_alignment.csv',class_rows);write_csv(out/'reconstruction.csv',recon_rows)
        write_csv(out/'kernel_moments.csv',moment_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    checks=[]
    with np.load(oldsource/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for tag in M1:
            for name,ref in [(tag+'_V',tag+'_E0'),(tag+'_R',tag+'_E2'),
                (tag+'_K_V',tag+'_K'),(tag+'_K_R',tag+'_K_R')]:
                for t in range(len(tasks)):
                    a=preds[f'{name}_s{t}'];b=old[f'{ref}_s{t}']
                    checks.append(dict(method=name,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Archived visual reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        new_trainable_parameters=0,min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    v=torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
    t=torch.tensor([[0.,1.],[0.,0.],[-1.,0.]])
    vv,tt,f,ok=banks_for(v,t)
    torch.testing.assert_close(f[0],torch.tensor([1.,1.])/2**.5)
    torch.testing.assert_close(f[1:],v[1:])
    assert ok.tolist()==[True,False,True]
    q=np.array([[.2,.3,.5],[.1,.8,.1]])
    r=missing_stats(np.array([1.,0.,0.]),np.array([0.,1.,0.]),q,None,0)
    np.testing.assert_allclose([r['missing_query_mass'],r['text_supplied_query_mass'],
        r['text_supplied_mass_contrast']],[.8,.3,-.5])
    p=pair_stats(np.array([True,False,True,False]),np.array([True,True,False,False]),np.ones(4,bool))
    assert p['oracle_union_pct']==75 and p['text_rescue_of_visual_errors_pct']==50
    assert len(METHODS)==22 and len(set(METHODS))==22
    print('Fusion / zero-text fallback / missing-mass accounting / oracle partition PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m12_complement')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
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
