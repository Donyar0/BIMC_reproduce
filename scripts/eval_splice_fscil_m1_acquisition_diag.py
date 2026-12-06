"""M1 acquisition diagnostics: within-class shot coverage, text extraction
factorial, base priors and direct vs semantic missing-atom completion.
No new training. Frozen J0/J4 for coverage; J0 + archived J0 K for
formal completion. Base-only subsampling is diagnostic, not pseudo training.
Fixed completion mass, no official test selection, no extra novel data.
"""
import argparse,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv,PROMPT
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,normalize_sparse
from eval_splice_fscil_m1_classification import raw_coeff
from eval_splice_fscil_m1_structure import source_run
from eval_splice_fscil_m2_kernel import ResidualMap,strict_unit,project
from eval_splice_fscil_m12_roles import encode_variant
from eval_splice_fscil_m12_complement import find_roles,l1_codes,safe_unit

TEXT=('T_raw','T_image_center','T_text_center','T_both_center','T_restore',
      'T_text_sparse','T_image_sparse','T_both_sparse')
PRIORS=('V','G','BV','BT','TD','TS')
METHODS=TEXT+tuple(k+s for k in PRIORS for s in ('','_K'))

def shot_diagnostic(A,D,groups,args,tag):
    # Fixed disjoint heldout subset from actual base training data.
    # J4 learned on all base rows: heldout only from prototype construction,
    # NOT an independent representation-learning validation set.
    rows=[];mass=l1_codes(A);z=np.asarray(A@D,dtype=np.float32)
    for c,ix in enumerate(groups):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,c,918]))
        order=rng.permutation(ix);nh=max(1,len(ix)//5)
        hold=order[:nh];pool=order[nh:]
        if len(pool)<5:raise ValueError('Insufficient base rows for 5-shot diagnostic')
        h=np.asarray(mass[hold].mean(0)).ravel()
        truth=unit(z[hold].mean(0,keepdims=True))[0]
        for repeat in range(args.coverage_repeats):
            nested=rng.permutation(pool)
            for k in (1,5,10,20,-1):
                n=len(pool) if k==-1 else k
                if n>len(pool):continue
                sub=nested[:n]
                b=np.asarray(A[sub].mean(0)).ravel()
                p=unit((b@D)[None,:])[0]
                missing=b<=0
                rows.append(dict(variant=tag,class_id=c,repeat=repeat,shot='all_pool' if k==-1 else str(k),
                    n_support=n,n_holdout=nh,missing_query_mass=float(h[missing].sum()),
                    observed_atoms=int((~missing).sum()),prototype_cosine_to_holdout=float(p@truth)))
    return rows

def prob(a):
    return a/a.sum(-1,keepdim=True).clamp_min(1e-12)

def restrict(prior,missing):
    return prob(prior.clamp_min(0)*missing)

def complete(b,r,amount):
    # Normalize only the relative coefficient mass. With no eligible
    # missing atoms retain the visual class prototype.
    p=prob(b);r=restrict(r,b<=0)
    valid=r.sum(1,keepdim=True)>1e-12
    return torch.where(valid,(1-amount)*p+amount*r,p)

def matched_text_priors(b,t,D):
    # Direct and indirect compared at identical atom counts, if possible.
    # TS uses positive original dictionary cosine to the text reconstruction,
    # excluding all directly present text and visual atoms. No NxVxV matrix.
    direct=[];semantic=[]
    tr,_=safe_unit(t@D)
    sim=tr@D.T
    for i in range(len(b)):
        missing=b[i]<=0
        d=(t[i]>0)&missing
        e=(t[i]<=0)&missing&(sim[i]>0)
        k=min(int(d.sum()),int(e.sum()))
        x=torch.zeros_like(b[i]);z=torch.zeros_like(b[i])
        if k:
            di=torch.topk(t[i].masked_fill(~d,-torch.inf),k).indices
            si=torch.topk(sim[i].masked_fill(~e,-torch.inf),k).indices
            x[di]=t[i,di];z[si]=sim[i,si]
        direct.append(x);semantic.append(z)
    return torch.stack(direct),torch.stack(semantic)

def candidates(b,t,raw_t,base_b,base_t,D,temperature):
    bp=prob(base_b)
    bv=strict_unit(base_b@D);qv=strict_unit(b@D)
    wv=torch.softmax(temperature*(qv@bv.T),dim=1)
    wt=torch.softmax(temperature*(raw_t@base_t.T),dim=1)
    direct,semantic=matched_text_priors(b,t,D)
    return {'G':bp.mean(0,keepdim=True).expand_as(b),
        'BV':wv@bp,'BT':wt@bp,'TD':direct,'TS':semantic}

def prior_diag(b,prior,query_mass,c,seen):
    r=restrict(prior[None,:],(b<=0)[None,:])[0].cpu().numpy()
    chosen=r>0
    q=query_mass[c];other=(query_mass[:seen].sum(0)-q)/(seen-1)
    return dict(available=bool(chosen.any()),added_atoms=int(chosen.sum()),
        correct_class_mass=float(q[chosen].sum()),other_class_mass=float(other[chosen].sum()),
        mass_contrast=float((q[chosen]-other[chosen]).sum()),
        correct_weighted_overlap=float(q@r),other_weighted_overlap=float(other@r))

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
    state=torch.load(oldsource/'maps.pt',map_location=dev,weights_only=True)
    net=ResidualMap(D.shape[1],args.kernel_width).to(dev)
    net.load_state_dict(state['J0'],strict=True);net.eval().requires_grad_(False)
    with torch.no_grad():DK=net(Dt).detach()
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        class_names=list(dm.class_names),m1_source=str(source),roles_source=str(oldsource),prompt=PROMPT,
        note='D1 nested within-class shot diagnostic using fixed disjoint heldout base training rows, J0 and J4. J4 heldout rows were used in archived representation training, so not independent validation. No subsampling for training or formal FSCIL. D2 text-only 2x2 raw/center controls, sparse text reconstruction with original centered dictionary, one add-back restoration arm; compare centered text before/after sparse projection with centered or sparse image query. D3 base priors: equal-class mean or softmax(20*cos) retrieval from full real base class banks by visual or raw class-name text similarity. D4 direct missing text atoms vs positive semantic cosine to text reconstruction, equal eligible atom count, disjoint atom identities. All priors restricted to exactly absent J0 support atoms, fixed 10 percent relative L1 coefficient mass by default; unavailable prior falls back to original. Base prototypes unchanged, only arrived novel class supports/text used. Frozen J0 K from roles optionally applied to same completed codes; no E2 noise correction because completion changes class estimator. No new fit, no test selection, replay, ensemble, pseudo tasks, external descriptions, extra novel samples or M3. Test labels used only for posthoc prior coverage reporting. This is a diagnostic intervention, not a final estimator.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={};recon=[]
    def raw_split(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        diags[split]=d;return W
    def encode(W,x,tag,split):
        A,r=encode_variant(W,x,D,Dt,B if tag=='J4' else None,L,args,tag,split)
        recon.append(r);return A
    xb=centered_all[:cuts[base]]
    W=raw_split(xb,'base')
    A0=encode(W,xb,'J0','base')
    A4=encode(W,xb,'J4','base')
    shot=shot_diagnostic(A0,D,groups[:base],args,'J0')+shot_diagnostic(A4,D,groups[:base],args,'J4')
    write_csv(out/'shot_coverage.csv',shot)
    shot_summary=[]
    for tag in ('J0','J4'):
        for k in ('1','5','10','20','all_pool'):
            rs=[r for r in shot if r['variant']==tag and r['shot']==k]
            if rs:shot_summary.append(dict(dataset=dataset,variant=tag,shot=k,n_rows=len(rs),
                n_classes=len(set(r['class_id'] for r in rs)),
                missing_query_mass=float(np.mean([r['missing_query_mass'] for r in rs])),
                prototype_cosine_to_holdout=float(np.mean([r['prototype_cosine_to_holdout'] for r in rs])),
                observed_atoms=float(np.mean([r['observed_atoms'] for r in rs]))))
    write_csv(out/'shot_coverage_summary.csv',shot_summary)
    # Class-equal base code prior, using mean of sample L1 probabilities.
    base_prior= torch.as_tensor(np.stack([np.asarray(l1_codes(A0[ix]).mean(0)).ravel() for ix in groups[:base]]),
        dtype=torch.float32,device=dev)
    base_b=torch.as_tensor(np.stack([np.asarray(A0[ix].mean(0)).ravel() for ix in groups[:base]]),
        dtype=torch.float32,device=dev)
    del A4,W
    print(dataset,'shot coverage',shot_summary,flush=True)
    # All shared knowledge now fixed. Test labels only used for evaluation.
    W=raw_split(test_center,'test');Q=encode(W,test_center,'J0','test');del W
    qr=torch.as_tensor(test,device=dev);qc=torch.as_tensor(test_center,device=dev)
    qs=strict_unit(project(Q,Dt));qk=strict_unit(project(Q,DK))
    qm=l1_codes(Q)
    query_mass=np.stack([np.asarray(qm[y==c].mean(0)).ravel() for c in range(C)])
    del qm,Q
    raw_t=torch.as_tensor(text,device=dev)
    banks={};textbanks={};acc={m:[] for m in METHODS}
    rows=[];cohorts=[];preds={};summary=[];prior_rows=[];text_rows=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        if t==0:A=A0
        else:
            xx=centered_all[i0:i1];W=raw_split(xx,f'session{t}')
            A=encode(W,xx,'J0',f'session{t}');del W
        b=base_b if t==0 else torch.as_tensor(np.stack([np.asarray(A[ix].mean(0)).ravel() for ix in local]),dtype=torch.float32,device=dev)
        if t==0:del A0
        del A
        tc_np=unit(text[ids]-mt)
        tc=torch.as_tensor(tc_np,device=dev)
        Tw=raw_split(tc_np,'text_base' if t==0 else f'text_session{t}')
        T,zero=normalize_sparse(Tw,D,'text')
        coeff=dense(T,np.arange(len(ids)),dev)
        ts,valid=safe_unit(project(T,Dt))
        # Restore original text mean and original pre-normalization scale,
        # using UNNORMALIZED sparse reconstruction, not a unit vector.
        scale=torch.as_tensor(np.linalg.norm(text[ids]-mt,axis=1),device=dev)
        restored=project(Tw,Dt)*scale[:,None]+torch.as_tensor(mt,device=dev)
        restored,rv=safe_unit(restored)
        restored=torch.where((valid&rv)[:,None],restored,raw_t[ids])
        for c,v,r in zip(ids,valid,rv):
            text_rows.append(dict(session=t,class_id=int(c),sparse_text_valid=bool(v),restored_valid=bool(v&r)))
        del Tw,T
        for key,v in {'raw':raw_t[ids],'center':tc,'sparse':ts,'restored':restored}.items():
            textbanks[key]=v if t==0 else torch.cat([textbanks[key],v])
        new={'V':b}
        prior={}
        if t:
            # Retrieval weights depend on raw prototype directions, while
            # transferred concept distribution is mean sample probability.
            prior=candidates(b,coeff,raw_t[ids],base_b,raw_t[:base],Dt,args.temperature)
            bv=strict_unit(base_b@Dt);qv=strict_unit(b@Dt)
            prior['G']=base_prior.mean(0,keepdim=True).expand_as(b)
            prior['BV']=torch.softmax(args.temperature*(qv@bv.T),dim=1)@base_prior
            prior['BT']=torch.softmax(args.temperature*(raw_t[ids]@raw_t[:base].T),dim=1)@base_prior
            for name,r in prior.items():new[name]=complete(b,r,args.completion_mass)
        else:
            for name in PRIORS[1:]:new[name]=b
        end=int(ends[t]);prev=int(ends[t-1]) if t else 0
        ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        for name,v in new.items():
            for suffix,dictionary_map in (('',Dt),('_K',DK)):
                p=strict_unit(v@dictionary_map);key=name+suffix
                banks[key]=p if t==0 else torch.cat([banks[key],p])
        st={name:(qk if name.endswith('_K') else qs)[ix]@p.T for name,p in banks.items()}
        tr=textbanks['raw'];ct=textbanks['center'];sp=textbanks['sparse'];rt=textbanks['restored']
        st.update(T_raw=qr[ix]@tr.T,T_image_center=qc[ix]@tr.T,T_text_center=qr[ix]@ct.T,
            T_both_center=qc[ix]@ct.T,T_restore=qr[ix]@rt.T,
            T_text_sparse=qc[ix]@sp.T,T_image_sparse=qs[ix]@ct.T,T_both_sparse=qs[ix]@sp.T)
        if set(st)!=set(METHODS) or any(not torch.isfinite(s).all() for s in st.values()):raise ValueError('Invalid scores')
        # Posthoc only. No scores or prototype construction depend on query_mass.
        for name,r in prior.items():
            for j,c in enumerate(ids):
                prior_rows.append(dict(method=name,session=t,class_id=int(c),
                    **prior_diag(b[j],r[j],query_mass,int(c),end)))
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
            'current':yy>=prev,'previous':yy<prev}
        for name,s in st.items():
            s=s.cpu().numpy()
            pr=s.argmax(1);ok=pr==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
            for group,mask in masks.items():
                if not mask.any():continue
                row=dict(method=name,session=t,group=group,n=int(mask.sum()),accuracy=float(100*ok[mask].mean()),
                    mean_margin=float(margin[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                    within_group_accuracy=None)
                if group=='novel':row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                elif group=='base':row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                rows.append(row)
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'text_validity.csv',text_rows)
        if prior_rows:write_csv(out/'prior_coverage.csv',prior_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary);write_csv(out/'reconstruction.csv',recon)
    checks=[]
    with np.load(oldsource/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for name,ref in [('V','J0_E0'),('V_K','J0_K')]:
            for t in range(len(tasks)):
                a=preds[f'{name}_s{t}'];b=old[f'{ref}_s{t}']
                checks.append(dict(method=name,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Archived visual baseline mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        new_trainable_parameters=0,min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    import scipy.sparse as sp
    D=torch.tensor([[1.,0.],[0.,1.],[.6,.8],[.8,.6],[-1.,0.]])
    b=torch.tensor([[2.,0.,0.,0.,0.],[1.,1.,0.,0.,0.]])
    t=torch.tensor([[0.,1.,0.,0.,0.],[1.,1.,0.,0.,0.]])
    d,s=matched_text_priors(b,t,D)
    assert (d>0).sum(1).tolist()==(s>0).sum(1).tolist()==[1,0]
    assert not ((d>0)&(s>0)).any() and not ((s>0)&(b>0)).any()
    c=complete(b,d,.1)
    torch.testing.assert_close(c[0],torch.tensor([.9,.1,0.,0.,0.]))
    torch.testing.assert_close(c[1],prob(b)[1])
    a=np.tile(np.array([[1.,0.,0.,0.,0.],[0.,1.,0.,0.,0.]],np.float32),(12,1))
    A=sp.csr_matrix(a)
    args=argparse.Namespace(seed=1,coverage_repeats=2)
    r=shot_diagnostic(A,D.numpy(),[np.arange(len(a))],args,'J0')
    assert len(r)==10 and all(0<=v['missing_query_mass']<=1.00001 for v in r)
    assert all(v['n_support']+v['n_holdout']<=len(a) for v in r)
    assert len(METHODS)==20 and len(set(METHODS))==20
    print('Matched missing atoms / fixed mass / zero fallback / disjoint shot diagnostic PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_acquisition_diag')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--coverage-repeats',type=int,default=5)
    p.add_argument('--completion-mass',type=float,default=.1)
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
    if args.coverage_repeats<1 or not 0<args.completion_mass<1:p.error('Invalid diagnostic settings')
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
