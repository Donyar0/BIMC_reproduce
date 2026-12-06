"""M1 joint sparse concept extraction: group sparsity, visual anchor,
and information-preserving residual control. No new learned parameters.
All class estimates at arrival, frozen J0/J4 and their archived K.
No test-based selection, score ensemble, extra novel supports or replay.
"""
import argparse, hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config,features,fingerprint,DATASETS,write_csv,PROMPT
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip
from eval_attribute_foundation import dictionary,unit
from eval_splice_fscil_v0 import support_indices,dense,normalize_sparse
from eval_splice_fscil_m2_base import base_means
from eval_splice_fscil_m1_classification import raw_coeff
from eval_splice_fscil_m1_structure import source_run
from eval_splice_fscil_m2_kernel import ResidualMap,strict_unit,project,mean_moments
from eval_splice_fscil_m12_roles import encode_variant,features_for
from eval_splice_fscil_m2_context import sparse_gpu,mapped
from eval_splice_fscil_m12_complement import safe_unit,banks_for,find_roles,l1_codes,pair_stats,class_mean,missing_stats


from eval_splice_fscil_m1_llm_pilot import (load_knowledge,prompt_bank,text_spaces,
    pool_rows,select_complement,visual_key)

M1=('J0','J4')
SPACES=('J0','J0_K','J4','J4_K')
JOINT=('I','P','G','IA','GA')
# I independent, P pooled before sparse, G joint group penalty,
# IA/GA identical visual anchor with independent/group penalty.
METHODS=tuple(k+'_'+v for k in SPACES for v in ('V','NAME','L5',*JOINT,'GA_R'))+(
    'RAW_V','RAW_L5','RAW_GA_restore','CENTER_L5','CENTER_GA_R')
# 4*9 + 5 = 41 configurations per dataset.

def joint_objective(x,D,penalty,group,anchor=None,max_iter=6000,tol=.01):
    """x shape C x 2 x d, nonnegative a C x 2 x V.
    Fit 0.5 sum_m w_m ||a_m D - target_m||² + alpha * regularizer.
    With anchor, target_v=(x_v+anchor)/2, w_v=2: identical minimizer
    to adding 0.5||a_v D - anchor||² (up to a constant).
    Group penalty is sum_j ||a[:,j]||_2; independent is sum a.
    Uses nonnegative proximal FISTA and weighted Fenchel dual gap.
    All norms/penalty in original centered CLIP dictionary coordinates.
    """
    if x.ndim!=3 or x.shape[1]!=2 or x.shape[-1]!=D.shape[1]:
        raise ValueError('Expected C x 2 x d')
    if not torch.isfinite(x).all():raise ValueError('Nonfinite targets')
    target=x.clone()
    weights=torch.ones((1,2,1),device=x.device,dtype=x.dtype)
    if anchor is not None:
        target[:,0]=(x[:,0]+anchor)/2
        weights[:,0]=2
    alpha=penalty/2
    L=float(torch.linalg.eigvalsh(D.T@D).max())*float(weights.max())*1.001
    a=torch.zeros((*x.shape[:2],D.shape[0]),device=x.device,dtype=x.dtype)
    z=a.clone();t=1.
    for step in range(1,max_iter+1):
        h=(z-(((z@D-target)*weights)@D.T)/L).clamp_min(0)
        if group:
            h=h*(1-alpha/L/h.norm(dim=1,keepdim=True).clamp_min(1e-20)).clamp_min(0)
        else:h=(h-alpha/L).clamp_min(0)
        nt=(1+(1+4*t*t)**.5)/2
        z=h+((t-1)/nt)*(h-a);a=h;t=nt
        if step%25==0 or step==max_iter:
            r=target-a@D
            u=r*weights
            corr=(u@D.T).clamp_min(0)
            norm=corr.norm(dim=1).amax(1) if group else corr.amax(dim=(1,2))
            u=u/(norm/alpha).clamp_min(1)[:,None,None]
            reg=a.norm(dim=1).sum(1) if group else a.sum(dim=(1,2))
            primal=.5*(r.square()*weights).sum(dim=(1,2))+alpha*reg
            dual=(u*target).sum(dim=(1,2))-.5*(u.square()/weights).sum(dim=(1,2))
            gap=(primal-dual).clamp_min(0)/primal.clamp_min(1e-12)
            if not torch.isfinite(gap).all():raise ValueError('Nonfinite joint gap')
            if float(gap.max())<=tol:break
    if float(gap.max())>tol:
        raise ValueError(f'Joint solver did not converge: group={group}, anchor={anchor is not None}, max gap={float(gap.max())}')
    return a,gap,step

def pooled_objective(x,D,penalty,max_iter,tol):
    # Solve the exact same independent objective for two identical pooled
    # targets; only one copy is used. No change in regularization scale.
    p,ok=safe_unit(x.mean(1))
    if not bool(ok.all()):raise ValueError('Zero pooled source')
    a,g,it=joint_objective(p[:,None,:].expand(-1,2,-1),D,penalty,False,
        max_iter=max_iter,tol=tol)
    return a,g,it

def project_pair(a,D):
    return a@D

def pair_proto(z):
    # Equal source weight after normalizing each source, not equal score weight.
    v,ok=safe_unit(z[:,0]);t,tok=safe_unit(z[:,1])
    if not bool(ok.all()):raise ValueError('Zero visual estimate')
    p,pok=safe_unit(v+t)
    return torch.where((tok&pok)[:,None],p,v)

def add_residual(z,x,original):
    # Keep half of original reconstruction residual as a fixed diagnostic.
    # Residual is NOT mapped by K: identity bypass in original coordinates.
    # On unmapped space, full residual (weight 1) would exactly recover x.
    return z+.5*(x-original)

def select_pilot(root,dataset,args,fp,picked,roles,sha):
    p=select_complement(root,dataset,args,fp,picked,roles)
    m=json.loads((p/'metadata.json').read_text())
    if m.get('knowledge_sha256')!=sha:raise ValueError('Pilot knowledge mismatch')
    return p

@torch.no_grad()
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
    knowledge,sha=load_knowledge(args.knowledge_root,dataset,dm.class_names)
    reference=select_pilot(args.pilot_root,dataset,args,fp,picked,oldsource,sha)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(dev)
    DK={tag:nets[tag](Dt).detach() for tag in M1}
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        class_names=list(dm.class_names),m1_source=str(source),roles_source=str(oldsource),
        pilot_source=str(reference),knowledge_sha256=sha,method_count=len(METHODS),new_trainable_parameters=0,
        note='Actual supports only; encode conditioned six LLM prompts plus original class name on arrival. Joint target is unit mean of centered visual support vectors and unit mean of seven individually centered text vectors. I independent nonnegative L1; P unit mean of two targets then independent L1; G joint L2,1 across two source coefficients; IA/GA add fixed visual anchor reconstruction loss with anchor from I, same weight in both. All five use same alpha=penalty/2. Group norm is cheaper for co-active atoms but permits one-source atoms. Joint class banks use same newly estimated codes in J0/J4 query spaces (J4 applies only to visual query; not claimed matched training). K fixed, maps atoms. GA_R adds half original residual to class sources and query in same coordinates (identity bypass, no learned map of residual). CENTER_GA_R uses original centered query and GA half-residual prototypes as a separate cross-representation diagnostic. RAW_GA_restore adds modality means back with original pre-centering scales then unit-source pooling; raw query. V/NAME/L5 exactly reproduce pilot controls. All choices fixed exploratory; no test selection, no new training, score ensemble, extra novel samples, replay or M3. Test-label coverage only posthoc; no semantic validation; repeated official tests and seed1, not final generalization. Offline LLM all names available at generation, no strict unknown-future claim.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    diags={};recon_rows=[]
    def raw_split(x,split):
        W,d=raw_coeff(x,D,args,cache,fp,split);W.eliminate_zeros()
        diags[split]=d;return W
    def encode(W,x,tag,split):
        A,r=encode_variant(W,x,D,Dt,maps[tag],L,args,tag,split)
        recon_rows.append(r);return A
    def encode_prompts(prompts):
        tokens=clip.tokenize(prompts)
        return torch.cat([F.normalize(model.encode_text(x.to(dev)).float(),dim=1).cpu()
            for x in tokens.split(args.batch)]).numpy().astype(np.float32)
    qr=torch.as_tensor(test,device=dev);qc=torch.as_tensor(test_center,device=dev)
    q={};qres={};Qmass={}
    W=raw_split(test_center,'test')
    for tag in M1:
        A=encode(W,test_center,tag,'test')
        f=features_for(A,Dt,nets[tag])
        q[tag]=strict_unit(f['E']);q[tag+'_K']=strict_unit(f['K'])
        # Use raw J0 LASSO residual for both query representations,
        # so the residual is about original evidence rather than J4 target.
        # For J4 residual arm keep actual J4 projected direction and
        # original J0 residual, explicitly a cross-representation control.
        raw_r=project(W,Dt)
        r=qc-raw_r
        # Scale unit sparse query to its original J0 reconstruction norm.
        scale=raw_r.norm(dim=1,keepdim=True)
        qres[tag]=strict_unit(q[tag]*scale+.5*r)
        qres[tag+'_K']=strict_unit(q[tag+'_K']*scale+.5*r)
        M=l1_codes(A)
        Qmass[tag]=np.stack([np.asarray(M[y==c].mean(0)).ravel() for c in range(C)])
        del A,M,f
    del W
    banks={};all_b={};all_codes={}
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    coverage=[];solver_rows=[];pair_rows=[]
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    def solve(x,group,anchor=None):
        chunks=[];gaps=[];its=[]
        for i in range(0,len(x),args.joint_batch):
            a,g,it=joint_objective(x[i:i+args.joint_batch],Dt,args.penalty,group,
                None if anchor is None else anchor[i:i+args.joint_batch],args.max_iter,args.tol)
            chunks.append(a);gaps.append(g);its.extend([it]*len(a))
        return torch.cat(chunks),torch.cat(gaps),its
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        split='base' if t==0 else f'session{t}'
        xx=centered_all[i0:i1];W=raw_split(xx,split)
        raw_v=strict_unit(class_mean(torch.as_tensor(raw[i0:i1],device=dev),local))
        cv=strict_unit(class_mean(torch.as_tensor(xx,device=dev),local))
        vb={}
        for tag in M1:
            A=encode(W,xx,tag,split)
            all_b[tag]=append(all_b.get(tag),base_means(A,local,dev))
            f=features_for(A,Dt,nets[tag])
            vb[tag]=strict_unit(class_mean(f['E'],local))
            vb[tag+'_K']=strict_unit(class_mean(f['K'],local))
            del A,f
        del W
        btext=text[ids];bc=unit(btext-mt)
        Wb=raw_split(bc,'text_'+split)
        base_text,base_code,bzero=text_spaces(btext,Wb,D,Dt,mt,nets,'name/'+split)
        prompts,indices=prompt_bank(knowledge,ids)
        px=encode_prompts(prompts)
        Wp=raw_split(unit(px-mt),'llm_v1_'+split)
        desc_text,desc_code,pzero=text_spaces(px,Wp,D,Dt,mt,nets,'llm/'+split)
        ct=pool_rows(desc_text['center'],base_text['center'],ids,indices,'C_L5')
        raw_t=pool_rows(desc_text['raw'],base_text['raw'],ids,indices,'C_L5')
        x=torch.stack([cv,ct],dim=1)
        # I, G are matched except for regularizer; IA, GA matched except
        # for regularizer with the same fixed independent visual anchor.
        a,g,it=solve(x,False)
        variants={'I':(a,g,it)}
        anchor=project_pair(a,Dt)[:,0].clone()
        variants['G']=solve(x,True)
        variants['IA']=solve(x,False,anchor)
        variants['GA']=solve(x,True,anchor)
        pooled,ok=safe_unit(x.mean(1))
        if not bool(ok.all()):raise ValueError('Zero pooled target')
        variants['P']=solve(pooled[:,None,:].expand(-1,2,-1),False)
        new={}
        new['RAW_V']=raw_v
        new['RAW_L5']=pair_proto(torch.stack([raw_v,raw_t],dim=1))
        new['CENTER_L5']=pair_proto(x)
        for tag in SPACES:
            new[tag+'_V']=vb[tag]
            new[tag+'_NAME']=pair_proto(torch.stack([vb[tag],base_text[tag]],dim=1))
            z=pool_rows(desc_text[tag],base_text[tag],ids,indices,'C_L5')
            new[tag+'_L5']=pair_proto(torch.stack([vb[tag],z],dim=1))
        for name,(a,g,it) in variants.items():
            zr=project_pair(a,Dt)
            target=pooled[:,None,:].expand_as(x) if name=='P' else x
            if name=='P':
                if not torch.allclose(a[:,0],a[:,1],atol=1e-5,rtol=1e-5):
                    raise ValueError('P repeated source mismatch')
            for tag in SPACES:
                d=DK[tag[:-2]] if tag.endswith('_K') else Dt
                z=project_pair(a,d)
                new[tag+'_'+name]=pair_proto(z)
                if name=='GA':
                    new[tag+'_GA_R']=pair_proto(add_residual(z,x,zr))
            if name=='GA':
                new['CENTER_GA_R']=pair_proto(add_residual(zr,x,zr))
                # Restore original means using the norms of raw class
                # directions minus modality means, not unit residuals.
                mi_t=torch.as_tensor(mi,device=dev);mt_t=torch.as_tensor(mt,device=dev)
                scale=torch.stack([(raw_v-mi_t).norm(dim=1),(raw_t-mt_t).norm(dim=1)],dim=1)
                means=torch.stack([mi_t,mt_t],dim=0)
                new['RAW_GA_restore']=pair_proto(zr*scale[:,:,None]+means[None,:,:])
            all_codes[name]=append(all_codes.get(name),a.sum(1))
            for j,c in enumerate(ids):
                av=a[j,0]>0;at=a[j,1]>0
                solver_rows.append(dict(method=name,session=t,class_id=int(c),gap=float(g[j]),iterations=it[j],
                    visual_atoms=int(av.sum()),text_atoms=int(at.sum()),shared_atoms=int((av&at).sum()),
                    visual_only=int((av&~at).sum()),text_only=int((at&~av).sum()),
                    visual_error=float((target[j,0]-zr[j,0]).square().sum()),
                    text_error=float((target[j,1]-zr[j,1]).square().sum()),
                    visual_anchor_drift=float((zr[j,0]-anchor[j]).norm()),
                    source_cosine=float(F.cosine_similarity(zr[j,0],zr[j,1],dim=0))))
        del Wp,Wb,desc_code,base_code,variants
        if set(new)!=set(METHODS):raise ValueError('Method set mismatch')
        for m,p in new.items():banks[m]=append(banks.get(m),p)
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for m in METHODS:
            if m.startswith('RAW_'):query=qr
            elif m.startswith('CENTER_'):query=qc
            else:
                tag=next(k for k in ('J0_K','J4_K','J0','J4') if m.startswith(k+'_'))
                query=qres[tag] if m.endswith('_GA_R') else q[tag]
            s=(query[ix]@banks[m].T).cpu().numpy()
            if not np.isfinite(s).all():raise ValueError('Nonfinite score')
            pr=s.argmax(1);ok=pr==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc[m].append(float(100*ok.mean()));preds[f'{m}_s{t}']=pr.astype(np.int16)
            for group,mask in masks.items():
                if not mask.any():continue
                row=dict(method=m,session=t,group=group,n=int(mask.sum()),accuracy=float(100*ok[mask].mean()),
                    mean_margin=float(margin[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                    within_group_accuracy=None)
                if group=='novel':row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                elif group=='base':row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                rows.append(row)
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=m,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        # Posthoc only: new union support covers atoms absent in old
        # per-image support code. Not a ground-truth attribute metric.
        for name,a in all_codes.items():
            tn=a.cpu().numpy()
            for tag in M1:
                bn=all_b[tag].cpu().numpy()
                for c in range(end):
                    coverage.append(dict(method=name,m1=tag,session=t,class_id=c,
                        group='base' if c<base else 'novel',
                        **missing_stats(bn[c],tn[c],Qmass[tag][:end],y,c)))
        print(dataset,'session',t,{m:round(acc[m][-1],3) for m in METHODS if m.startswith('J0_K_')},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'joint_solver.csv',solver_rows);write_csv(out/'missing_concept_mass.csv',coverage)
        write_csv(out/'reconstruction.csv',recon_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    by={r['method']:r for r in summary};effects=[]
    for tag in SPACES:
        for name,a,b in [('group','G','I'),('anchored_group','GA','IA'),('anchor','GA','G'),
                          ('joint_vs_pool','GA','P'),('joint_vs_pilot','GA','L5'),('residual','GA_R','GA')]:
            effects.append(dict(space=tag,effect=name,a=tag+'_'+a,b=tag+'_'+b,
                delta_avg=by[tag+'_'+a]['avg']-by[tag+'_'+b]['avg'],
                delta_final=by[tag+'_'+a]['final']-by[tag+'_'+b]['final']))
    write_csv(out/'joint_effects.csv',effects)
    checks=[]
    with np.load(reference/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        refs={'RAW_V':'raw_V','RAW_L5':'raw_C_L5_F','CENTER_L5':'center_C_L5_F'}
        for tag in SPACES:
            refs.update({tag+'_V':tag+'_V',tag+'_NAME':tag+'_L0_F',tag+'_L5':tag+'_C_L5_F'})
        for name,ref in refs.items():
            for t in range(len(tasks)):
                a=preds[f'{name}_s{t}'];b=old[f'{ref}_s{t}']
                checks.append(dict(method=name,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Pilot reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        min_reference_agreement=min(r['agreement'] for r in checks),
        max_joint_gap=max(r['gap'] for r in solver_rows))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    D=torch.eye(3);x=torch.tensor([[[1.,.2,0.],[.8,0.,.4]]])
    p=.2;alpha=p/2
    a,g,it=joint_objective(x,D,p,False,tol=1e-5)
    torch.testing.assert_close(a,(x-alpha).clamp_min(0),atol=1e-5,rtol=1e-5)
    b,g,it=joint_objective(x,D,p,True,tol=1e-5)
    expected=x*(1-alpha/x.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp_min(0)
    torch.testing.assert_close(b,expected,atol=1e-5,rtol=1e-5)
    anchor=a[:,0]
    c,g,it=joint_objective(x,D,p,False,anchor,tol=1e-5)
    target=x.clone();target[:,0]=(x[:,0]+anchor)/2
    expected=(target-torch.tensor([[[alpha/2],[alpha]]])).clamp_min(0)
    torch.testing.assert_close(c,expected,atol=1e-5,rtol=1e-5)
    d,g,it=joint_objective(x,D,p,True,anchor,tol=1e-5)
    assert float(g.max())<=1e-5
    assert b[0,1,2]>0 and b[0,0,2]==0
    torch.testing.assert_close(add_residual(a,x,a),.5*(x+a))
    assert len(METHODS)==41 and len(set(METHODS))==41
    print('Independent / group closed forms, weighted anchor dual gap, private atom and residual PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_joint')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--pilot-root',default='output/splice_fscil_m1_llm_pilot')
    p.add_argument('--joint-batch',type=int,default=16)
    p.add_argument('--knowledge-root',default='description/llm_visual_knowledge_v1')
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
    if args.joint_batch<=0:p.error('Invalid joint batch')
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
