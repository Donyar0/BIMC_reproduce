"""Reliability diagnostic for LLM candidate concepts, fixed M1 and K.
No new training or test-driven selection. Equal-size subset controls.
All rankings in raw CLIP, applied unchanged in each evaluated space.
Posthoc leave-one-description-out effects only, never fed into rankings.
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
    pool_rows,pool_codes,select_complement,visual_key,GROUPS,SPACES,M1)

VARIANTS=('R0','R1','R2','R3','R4','R5','RC')
METHODS=tuple(k+'_V' for k in SPACES if k!='restore')+tuple(
    k+'_'+v+'_'+m for k in SPACES for v in VARIANTS for m in ('T','F'))
EVIDENCE=('language','visual_mean','visual_max','base_prior')
POST_SPACES=('raw','J0_K','J4_K')

def transfer_prior(name,base_names,base_v,ids,base_count):
    # Five nearest base class names, own class excluded for base rows.
    sim=name@base_names.T
    for j,c in enumerate(ids):
        if c<base_count:sim[j,int(c)]=-torch.inf
    ii=sim.argsort(dim=1,descending=True,stable=True)[:,:min(5,base_count-1)]
    # Fixed class-equal mean offset: no learned parameters or novel query data.
    p=name+(base_v-base_names)[ii].mean(1)
    p,ok=safe_unit(p)
    return torch.where(ok[:,None],p,name),ii

def evidence_scores(attr,name,support,prior):
    return {'language':attr@name,'visual_mean':(support@attr.T).mean(0),
        'visual_max':(support@attr.T).amax(0),'base_prior':attr@prior}

def rank_subsets(e):
    # Attribute-only evidence avoids ranking based solely on repeated class names;
    # the selected *conditioned* descriptions are used for class representation.
    order=lambda k,desc=True:e[k].argsort(descending=desc,stable=True)
    return {'R0':torch.arange(6,device=e['language'].device),
        'R1':order('language')[:3],'R2':order('visual_mean')[:3],
        'R3':order('visual_max')[:3],'R4':order('base_prior')[:3],
        'R5':order('visual_mean',False)[:3],
        'RC':torch.tensor([0,2,4],device=e['language'].device)}

def fixed_pool(a,base,idx):
    # Retain a total nominal description weight of six and a class-name
    # weight of one. Redistribute among valid selected descriptions.
    a,valid=safe_unit(a[idx])
    a=a[valid]
    if not len(a):return base
    p,ok=safe_unit((6*a.mean(0)+base)[None,:])
    return p[0] if bool(ok[0]) else base

def fixed_code(a,base,idx):
    # Nonnegative coefficient diagnostic; membership only, not scores.
    a=a[idx];a=a[a.sum(1)>0]
    return (6*a.mean(0)+base)/7 if len(a) else base

def rank_correlation(a,b):
    from scipy.stats import rankdata
    x=rankdata(a);y=rankdata(b)
    if np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(x,y)[0,1])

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
    reference=select_complement(args.pilot_root,dataset,args,fp,picked,oldsource)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(dev)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        class_names=list(dm.class_names),m1_source=str(source),roles_source=str(oldsource),
        pilot_source=str(reference),knowledge_sha256=sha,prompt=PROMPT,
        method_count=len(METHODS),new_trainable_parameters=0,
        note='R0 reproduces pilot C_L5. R1-R5/RC select 3 of six class-conditioned descriptions ranked by raw CLIP attribute-only evidence. R1 class-name cosine; R2 mean support cosine; R3 max support cosine; R4 transferred raw visual direction from five nearest base-name prototypes, exclude target base class itself, equal-class mean visual-text offsets; R5 bottom-three mean visual support; RC first of each type. Keep nominal description/name weight 6:1; renormalize among valid selected rows. No learned parameters. Rankings are computed once on arrival, no future labels, no test data in ranking, no new fit, score ensemble, extra novel samples or M3. Max similarity has sample-count bias; comparisons are within class, not absolute cross-class reliability. R0 uses exact pilot pooling (if zeros occur, weights can differ from other arms). Posthoc final-session per-description deletion holding all other R0 class scores fixed, same 6:1 weights among remaining valid rows; margin/win changes and within-class Spearman correlations are evaluation-only, not semantic truth or deployable selection. Offline generated candidate descriptions unverified; repeated test set exploratory. No claim of strict unknown-future-class generation.')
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
    q={'raw':torch.as_tensor(test,device=dev),'center':torch.as_tensor(test_center,device=dev)}
    Qmass={}
    W=raw_split(test_center,'test')
    for tag in M1:
        A=encode(W,test_center,tag,'test')
        f=features_for(A,Dt,nets[tag])
        q[tag]=strict_unit(f['E']);q[tag+'_K']=strict_unit(f['K'])
        M=l1_codes(A)
        Qmass[tag]=np.stack([np.asarray(M[y==c].mean(0)).ravel() for c in range(C)])
        del A,M,f
    del W
    vbank={};tbank={};all_b={};all_t={}
    rows=[];cohorts=[];preds={};summary=[];acc={m:[] for m in METHODS}
    complement=[];coverage=[];alignment=[];prompt_rows=[]
    candidate_store={k:[] for k in POST_SPACES};evidence_store=[]
    base_names=base_v=None
    def append(a,b):return b if a is None else torch.cat([a,b],dim=0)
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        split='base' if t==0 else f'session{t}'
        xx=centered_all[i0:i1];W=raw_split(xx,split)
        vb={'raw':class_mean(torch.as_tensor(raw[i0:i1],device=dev),local),
            'center':class_mean(torch.as_tensor(xx,device=dev),local)}
        for tag in M1:
            A=encode(W,xx,tag,split)
            all_b[tag]=append(all_b.get(tag),base_means(A,local,dev))
            f=features_for(A,Dt,nets[tag])
            vb[tag]=class_mean(f['E'],local);vb[tag+'_K']=class_mean(f['K'],local)
            del A,f
        del W
        for k,v in vb.items():vbank[k]=append(vbank.get(k),strict_unit(v))
        # Class name baseline exactly follows previous decomposition cache.
        btext=text[ids];bc=unit(btext-mt)
        Wb=raw_split(bc,'text_'+split)
        base_text,base_code,bzero=text_spaces(btext,Wb,D,Dt,mt,nets,'name/'+split)
        prompts,indices=prompt_bank(knowledge,ids)
        px=encode_prompts(prompts)
        Wp=raw_split(unit(px-mt),'llm_v1_'+split)
        desc_text,desc_code,pzero=text_spaces(px,Wp,D,Dt,mt,nets,'llm/'+split)
        current_name=torch.as_tensor(btext,device=dev)
        current_raw=torch.as_tensor(raw[i0:i1],device=dev)
        if t==0:
            base_names=current_name.clone()
            base_v=strict_unit(vb['raw']).clone()
        prior,neighbors=transfer_prior(current_name,base_names,base_v,ids,base)
        all_e=[];subsets=[]
        for j,c in enumerate(ids):
            attr=desc_text['raw'][j*12:j*12+6]
            e=evidence_scores(attr,current_name[j],current_raw[local[j]],prior[j])
            if not all(torch.isfinite(v).all() for v in e.values()):raise ValueError('Nonfinite evidence')
            sels=rank_subsets(e);subsets.append(sels)
            record={k:v.cpu().numpy() for k,v in e.items()};all_e.append(record)
            evidence_store.append(record)
            for k in POST_SPACES:
                candidate_store[k].append((desc_text[k][j*12+6:j*12+12].clone(),base_text[k][j].clone()))
            for h in range(6):
                prompt_rows.append(dict(session=t,class_id=int(c),class_name=dm.class_names[c],
                    knowledge_type=GROUPS[h//2],phrase_index=h%2,
                    attribute_prompt=prompts[j*12+h],conditioned_prompt=prompts[j*12+6+h],
                    zero_sparse=bool(pzero[j*12+6+h]),
                    base_neighbors=json.dumps(neighbors[j].cpu().tolist()),
                    **{k:float(v[h]) for k,v in record.items()},
                    **{v+'_selected':int(h in sels[v].cpu().tolist()) for v in VARIANTS}))
        for variant in VARIANTS:
            if variant=='R0':
                code=pool_codes(desc_code,base_code,ids,indices,'C_L5')
            else:
                code=torch.stack([fixed_code(desc_code[j*12+6:j*12+12],base_code[j],subsets[j][variant])
                    for j in range(len(ids))])
            all_t[variant]=append(all_t.get(variant),code)
            for k in SPACES:
                key=(k,variant)
                if variant=='R0':
                    v=pool_rows(desc_text[k],base_text[k],ids,indices,'C_L5')
                else:
                    v=torch.stack([fixed_pool(desc_text[k][j*12+6:j*12+12],base_text[k][j],subsets[j][variant])
                        for j in range(len(ids))])
                tbank[key]=append(tbank.get(key),v)
        del Wb,Wp,desc_text,desc_code,base_text,base_code
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        def report(name,s):
            if not np.isfinite(s).all():raise ValueError('Nonfinite score: '+name)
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
                    within_group_accuracy=None)
                if group=='novel':row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                elif group=='base':row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                rows.append(row)
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
            return ok
        for k in SPACES:
            vk=visual_key(k);query=q[vk][ix];v=vbank[vk]
            vs=(query@v.T).cpu().numpy();vok=vs.argmax(1)==yy
            if k!='restore':report(k+'_V',vs)
            for variant in VARIANTS:
                _,tt,ff,valid=banks_for(v,tbank[k,variant])
                ts=(query@tt.T).cpu().numpy();fs=(query@ff.T).cpu().numpy()
                tok=report(k+'_'+variant+'_T',ts);fok=report(k+'_'+variant+'_F',fs)
                for group,mask in masks.items():
                    if not mask.any():continue
                    complement.append(dict(space=k,variant=variant,session=t,group=group,
                        **pair_stats(vok,tok,mask),
                        fusion_rescued_pct=float(100*(fok&~vok)[mask].mean()),
                        fusion_harmed_pct=float(100*(~fok&vok)[mask].mean())))
                if end>base:
                    mask=yy>=base
                    vo=(vs[mask,base:].argmax(1)+base)==yy[mask]
                    to=(ts[mask,base:].argmax(1)+base)==yy[mask]
                    fo=(fs[mask,base:].argmax(1)+base)==yy[mask]
                    complement.append(dict(space=k,variant=variant,session=t,group='novel_only_candidates',
                        **pair_stats(vo,to,np.ones(len(vo),bool)),
                        fusion_rescued_pct=float(100*(fo&~vo).mean()),
                        fusion_harmed_pct=float(100*(~fo&vo).mean())))
                cs=(v*tt).sum(1).cpu().numpy()
                nv=valid.cpu().numpy()
                for c in range(end):
                    alignment.append(dict(space=k,variant=variant,session=t,class_id=c,
                        group='base' if c<base else 'novel',text_valid=bool(nv[c]),visual_text_cosine=float(cs[c])))
        # Oracle and missing concept statistics are evaluation only.
        for variant in VARIANTS:
            tn=all_t[variant].cpu().numpy()
            for tag in M1:
                bn=all_b[tag].cpu().numpy()
                for c in range(end):
                    coverage.append(dict(variant=variant,m1=tag,session=t,class_id=c,
                        group='base' if c<base else 'novel',
                        **missing_stats(bn[c],tn[c],Qmass[tag][:end],y,c)))
        if any(len(v)!=t+1 for v in acc.values()):raise ValueError('Missing method result')
        print(dataset,'session',t,'Reliability J0_K fusion',
            {v:round(acc['J0_K_'+v+'_F'][-1],3) for v in VARIANTS},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'complementarity.csv',complement);write_csv(out/'missing_concept_mass.csv',coverage)
        write_csv(out/'class_alignment.csv',alignment);write_csv(out/'prompt_diagnostics.csv',prompt_rows)
        write_csv(out/'reconstruction.csv',recon_rows)
    # FINAL-SESSION POSTHOC ONLY: remove one description for one class,
    # leave all other R0 prototypes fixed. Measure strict winning and margin
    # for that class and false wins on other classes. No output feeds scoring.
    effects=[];correlations=[]
    for k in POST_SPACES:
        query=q[k];v=vbank[k];_,tt,ff,_=banks_for(v,tbank[k,'R0'])
        for mode,bank in (('T',tt),('F',ff)):
            full=query@bank.T
            for c,(desc,name) in enumerate(candidate_store[k]):
                mask=torch.as_tensor(y==c,device=dev)
                # Leave all competitors fixed; compare original score and
                # six alternatives differing only in this class prototype.
                keep=torch.arange(C,device=dev)!=c
                rival=full[:,keep].amax(1)
                old=full[:,c]-rival
                allix=torch.arange(6,device=dev)
                p=torch.stack([fixed_pool(desc,name,allix[allix!=h]) for h in range(6)])
                if mode=='F':
                    p,ok=safe_unit(p+v[c])
                    p=torch.where(ok[:,None],p,v[c])
                new=query@p.T-rival[:,None]
                delta=old[:,None]-new
                own=delta[mask].mean(0).cpu().numpy()
                own_win=100*((old[mask,None]>0).float()-(new[mask]>0).float()).mean(0).cpu().numpy()
                false_win=100*((old[~mask,None]>0).float()-(new[~mask]>0).float()).mean(0).cpu().numpy()
                e=evidence_store[c]
                for h in range(6):
                    effects.append(dict(space=k,mode=mode,class_id=c,group='base' if c<base else 'novel',
                        knowledge_type=GROUPS[h//2],phrase_index=h%2,
                        full_minus_deleted_true_margin=float(own[h]),
                        full_minus_deleted_true_win_pp=float(own_win[h]),
                        full_minus_deleted_other_false_win_pp=float(false_win[h]),
                        **{key:float(e[key][h]) for key in EVIDENCE}))
                for key in EVIDENCE:
                    correlations.append(dict(space=k,mode=mode,class_id=c,group='base' if c<base else 'novel',
                        evidence=key,spearman_true_margin=rank_correlation(e[key],own),
                        spearman_true_win=rank_correlation(e[key],own_win),
                        spearman_other_false_win=rank_correlation(e[key],false_win)))
            del full
    write_csv(out/'posthoc_phrase_effects.csv',effects)
    write_csv(out/'posthoc_rank_correlations.csv',correlations)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    by={r['method']:r for r in summary};deltas=[]
    for k in SPACES:
        for variant in VARIANTS[1:]:
            for m in ('T','F'):
                name=k+'_'+variant+'_'+m;ref=k+'_R0_'+m
                deltas.append(dict(space=k,variant=variant,mode=m,method=name,
                    delta_avg=by[name]['avg']-by[ref]['avg'],
                    delta_final=by[name]['final']-by[ref]['final']))
    write_csv(out/'reliability_deltas.csv',deltas)
    checks=[]
    with np.load(reference/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for k in SPACES:
            for m in ('V','T','F'):
                if k=='restore' and m=='V':continue
                name=k+'_V' if m=='V' else k+'_R0_'+m
                ref=k+'_V' if m=='V' else k+'_C_L5_'+m
                for t in range(len(tasks)):
                    a=preds[f'{name}_s{t}'];b=old[f'{ref}_s{t}']
                    checks.append(dict(method=name,reference=ref,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Pilot reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    a=torch.tensor([[1.,0.]]*6);b=torch.tensor([0.,1.])
    idx=torch.tensor([0,2,4])
    torch.testing.assert_close(fixed_pool(a,b,idx),torch.tensor([6.,1.])/37**.5)
    torch.testing.assert_close(fixed_pool(a*0,b,idx),b)
    e={k:torch.arange(6,dtype=torch.float32) for k in EVIDENCE}
    s=rank_subsets(e)
    assert s['R2'].tolist()==[5,4,3] and s['R5'].tolist()==[0,1,2] and s['RC'].tolist()==[0,2,4]
    names=torch.eye(3);p,ii=transfer_prior(names,names,names,[0,1,2],3)
    torch.testing.assert_close(p,names)
    assert all(c not in ii[c].tolist() for c in range(3))
    assert abs(rank_correlation([1,2,3],[3,2,1])+1)<1e-9
    assert rank_correlation([1,1,1],[1,2,3]) is None
    assert len(METHODS)==104 and len(set(METHODS))==104
    print('Fixed mass / rank subsets / base exclusion / rank correlation PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_reliability')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--pilot-root',default='output/splice_fscil_m1_llm_pilot')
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
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
