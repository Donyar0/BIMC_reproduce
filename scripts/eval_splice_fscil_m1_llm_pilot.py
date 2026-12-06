"""LLM candidate visual knowledge pilot: no new training.
Exact class-name/order validation; fixed archived J0/J4 and K.
Each class entry is encoded independently at its actual arrival.
Single text or single fused prototype per class; no score ensemble.
Compare knowledge types, class-name conditioning, count-matched mixed
descriptions and restoration to raw CLIP. Test labels for reporting only.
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

M1=('J0','J4')
SPACES=('raw','center','restore','J0','J4','J0_K','J4_K')
GROUPS=('global','local','variation')
VARIANTS=('L0',)+tuple(template+'_'+name for template in ('A','C')
    for name in ('L1','L2','L3','L4','L4M','L5'))
METHODS=tuple(k+'_V' for k in SPACES if k!='restore')+tuple(
    k+'_'+v+'_'+m for k in SPACES for v in VARIANTS for m in ('T','F'))
# Restore uses raw visual query and prototype, never an extra score branch.
def visual_key(space):return 'raw' if space=='restore' else space

def load_knowledge(root,dataset,names):
    p=Path(root)/(dataset+'.json');payload=p.read_bytes()
    rows=json.loads(payload)
    if not isinstance(rows,list) or [r['class_name'] for r in rows]!=list(names):
        raise ValueError('Knowledge class names/order mismatch: '+str(p))
    for r in rows:
        phrases=[]
        for g in GROUPS:
            v=r[g]
            if not isinstance(v,list) or len(v)!=2 or not all(isinstance(s,str) and s.strip() for s in v):
                raise ValueError('Invalid knowledge schema: '+r['class_name'])
            phrases.extend(s.strip().casefold() for s in v)
        if len(set(phrases))!=6:raise ValueError('Duplicate class phrases: '+r['class_name'])
    digest=hashlib.sha256(payload).hexdigest()
    mp=Path(root)/'metadata.json'
    if mp.exists():
        expected=json.loads(mp.read_text())['datasets'][dataset]['sha256']
        if digest!=expected:raise ValueError('Knowledge checksum mismatch')
    return rows,digest

def prompt_bank(rows,ids):
    prompts=[];indices={}
    for c in ids:
        r=rows[int(c)]
        name=r['class_name'].replace('_',' ').replace('-',' ')
        for tpl in ('A','C'):
            start=len(prompts)
            for g in GROUPS:
                for s in r[g]:
                    s=s.strip().rstrip('.')
                    prompts.append(('a photo showing '+s+'.') if tpl=='A' else
                        ('a photo of a '+name+', showing '+s+'.'))
            ix=list(range(start,start+6))
            # Predetermined two distinct types, rotated by class id.
            # First phrase per selected type; never chosen using scores.
            a=int(c)%3;b=(a+1)%3
            sets={'L1':ix[:2],'L2':ix[2:4],'L3':ix[4:],
                  'L4':ix,'L4M':[ix[2*a],ix[2*b]],'L5':ix}
            for k,v in sets.items():indices[int(c),tpl+'_'+k]=v
    return prompts,indices

def pool_rows(z,base,ids,indices,variant):
    # Every prompt first unit-normalized in its own space. Invalid zeros
    # are excluded; if no valid prompt remains use class-name vector.
    rows=[]
    for j,c in enumerate(ids):
        if variant=='L0':rows.append(base[j]);continue
        a=z[indices[int(c),variant]]
        a,valid=safe_unit(a)
        if variant.endswith('_L5'):
            a=torch.cat([a[valid],base[j:j+1]],dim=0)
        else:a=a[valid]
        pooled=a.mean(0) if len(a) else base[j]
        p,ok=safe_unit(pooled[None,:])
        rows.append(p[0] if bool(ok[0]) else base[j])
    return torch.stack(rows)

def pool_codes(z,base,ids,indices,variant):
    # Diagnostic union of positive atoms across selected independently
    # encoded descriptions; not an actual completion mechanism.
    rows=[]
    for j,c in enumerate(ids):
        if variant=='L0':rows.append(base[j]);continue
        a=z[indices[int(c),variant]]
        if variant.endswith('_L5'):a=torch.cat([a,base[j:j+1]],dim=0)
        m=a.mean(0)
        rows.append(m if bool((m>0).any()) else base[j])
    return torch.stack(rows)

def text_spaces(x,W,D,Dt,mt,nets,tag):
    # Restore the pre-centering magnitude and mean from the unnormalized
    # reconstruction, exactly as in acquisition diagnostic T_restore.
    T,zero=normalize_sparse(W,D,tag)
    tc=unit(x-mt)
    z=project(T,Dt);r=project(W,Dt)
    scale=torch.as_tensor(np.linalg.norm(x-mt,axis=1),device=Dt.device)
    restored,valid=safe_unit(r*scale[:,None]+torch.as_tensor(mt,device=Dt.device))
    raw=torch.as_tensor(x,device=Dt.device)
    good=torch.as_tensor(~zero,device=Dt.device)&valid
    restored=torch.where(good[:,None],restored,raw)
    result={'raw':raw,'center':torch.as_tensor(tc,device=Dt.device),
        'restore':restored,'J0':z,'J4':z}
    S=sparse_gpu(T,Dt.device)
    for tag,net in nets.items():
        result[tag+'_K']=mapped(net,S,Dt,z,'K')
    result={k:safe_unit(v)[0] for k,v in result.items()}
    return result,dense(T,np.arange(len(x)),Dt.device),zero

def select_complement(root,dataset,args,fp,picked,roles):
    hits=[]
    keys=('backbone','vocab_size','penalty','decomp_batch','max_iter','tol','temperature','steps','lr','reg')
    for p in sorted((Path(root)/dataset).glob(f'seed_{args.seed}_*/metadata.json')):
        m=json.loads(p.read_text())
        if not m.get('complete') or m.get('feature_fingerprint')!=fp:continue
        if any(m['args'].get(k)!=getattr(args,k) for k in keys):continue
        if Path(m['roles_source']).resolve()!=roles.resolve():continue
        if not all((p.parent/k).exists() for k in ('support_indices.npz','predictions.npz')):continue
        with np.load(p.parent/'support_indices.npz',allow_pickle=False) as z:
            if not all(np.array_equal(z[f'class_{c}'],ix) for c,ix in enumerate(picked)):continue
        hits.append(p.parent)
    if len(hits)!=1:raise ValueError(f'Expected unique complement reference, got {hits}')
    return hits[0]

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
    reference=select_complement(args.complement_root,dataset,args,fp,picked,oldsource)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(dev)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,complete=False,
        task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        class_names=list(dm.class_names),m1_source=str(source),roles_source=str(oldsource),
        complement_source=str(reference),knowledge_sha256=sha,prompt=PROMPT,
        method_count=len(METHODS),new_trainable_parameters=0,
        note='Offline LLM candidate knowledge from all class names, not strict unknown future generation. Each session only encodes current arrived entries; no use of future class language for fitting. A attribute-only; C class name conditioned. L0 class-name baseline; L1/L2/L3 two descriptions; L4 all six; L4M fixed two different groups by class_id modulo 3, first phrase each; L5 name plus all six. Uniform mean of unit prompt vectors, one unit text prototype; F single unit direction of equal-weight normalized visual and text prototype, no score ensemble. Zero text vectors excluded, fallback to same-space class name; if zero class-name too F falls back to visual. Restore text to raw space via original mean and original pre-centering scale, use raw visual query/support. J4 visual map never applied to text. K from each archived M1 applied to both modalities. No E2 correction on fused prototypes, no new training, LLM API, new dictionary, replay, pseudo tasks, test fitting or M3. Test coverage and oracle are posthoc only. Repeated official tests, single seed; not final generalization evidence. No semantic verification of phrases; miniImageNet CSV order check does not independently verify semantic synset-to-name mapping.')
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
        # Record per-prompt reconstruction and visual agreement using
        # support prototypes only; no per-prompt selection in this pilot.
        pr_raw=project(Wp,Dt).cpu().numpy()
        pc=unit(px-mt)
        for j,c in enumerate(ids):
            for tpl_i,tpl in enumerate(('A','C')):
                for h in range(6):
                    i=j*12+tpl_i*6+h
                    rn=np.linalg.norm(pr_raw[i])
                    prompt_rows.append(dict(session=t,class_id=int(c),class_name=dm.class_names[c],
                        template=tpl,knowledge_type=GROUPS[h//2],phrase_index=h%2,prompt=prompts[i],
                        zero_sparse=bool(pzero[i]),reconstruction_cosine=float(pc[i]@pr_raw[i]/rn) if rn>1e-12 else None,
                        raw_name_cosine=float(px[i]@btext[j]),
                        raw_visual_cosine=float(torch.as_tensor(px[i],device=dev)@strict_unit(vb['raw'])[j])))
        for variant in VARIANTS:
            all_t[variant]=append(all_t.get(variant),pool_codes(desc_code,base_code,ids,indices,variant))
            for k in SPACES:
                key=(k,variant)
                v=pool_rows(desc_text[k],base_text[k],ids,indices,variant)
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
        print(dataset,'session',t,'LLM J0_K fusion',
            {v:round(acc['J0_K_'+v+'_F'][-1],3) for v in VARIANTS},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
        write_csv(out/'complementarity.csv',complement);write_csv(out/'missing_concept_mass.csv',coverage)
        write_csv(out/'class_alignment.csv',alignment);write_csv(out/'prompt_diagnostics.csv',prompt_rows)
        write_csv(out/'reconstruction.csv',recon_rows)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    by={r['method']:r for r in summary};deltas=[]
    for k in SPACES:
        for variant in VARIANTS[1:]:
            for m in ('T','F'):
                name=k+'_'+variant+'_'+m;ref=k+'_L0_'+m
                deltas.append(dict(space=k,variant=variant,mode=m,method=name,
                    delta_avg=by[name]['avg']-by[ref]['avg'],
                    delta_final=by[name]['final']-by[ref]['final']))
    write_csv(out/'llm_deltas.csv',deltas)
    checks=[]
    with np.load(reference/'predictions.npz',allow_pickle=False) as old:
        if not np.array_equal(old['y'],y):raise ValueError('Reference labels mismatch')
        for k in SPACES:
            if k=='restore':continue
            for m in ('V','T','F'):
                name=k+'_V' if m=='V' else k+'_L0_'+m
                for t in range(len(tasks)):
                    a=preds[f'{name}_s{t}'];b=old[f'{k}_{m}_s{t}']
                    checks.append(dict(method=name,reference=k+'_'+m,session=t,agreement=float((a==b).mean())))
    write_csv(out/'reference_agreement.csv',checks)
    if min(r['agreement'] for r in checks)<.999:raise ValueError('Class-name/visual reference mismatch')
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags,
        min_reference_agreement=min(r['agreement'] for r in checks))
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    r=[dict(class_name='bird',global_=['a','b'])]
    rows=[{'class_name':'bird','global':['a','b'],'local':['c','d'],'variation':['e','f']}]
    prompts,ix=prompt_bank(rows,[0])
    assert len(prompts)==12 and ix[0,'A_L4M']==[0,2] and ix[0,'C_L4']==list(range(6,12))
    z=torch.zeros(12,2);z[:,0]=1;base=torch.tensor([[0.,1.]])
    torch.testing.assert_close(pool_rows(z,base,[0],ix,'L0'),base)
    torch.testing.assert_close(pool_rows(z,base,[0],ix,'A_L4'),torch.tensor([[1.,0.]]))
    torch.testing.assert_close(pool_rows(z,base,[0],ix,'A_L5'),torch.tensor([[6.,1.]])/37**.5)
    torch.testing.assert_close(pool_rows(z*0,base,[0],ix,'A_L1'),base)
    assert len(METHODS)==188 and len(set(METHODS))==188
    print('Prompt count / group rotation / single-prototype pooling / fallback PASS')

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
    p.add_argument('--output',default='output/splice_fscil_m1_llm_pilot')
    p.add_argument('--roles-root',default='output/splice_fscil_m12_roles')
    p.add_argument('--complement-root',default='output/splice_fscil_m12_complement')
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
