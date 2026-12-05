"""First-round independent visual concept vocabulary experiment, formal FSCIL.
A0: original SpLiCE, A1: authored task vocabulary, A2: A0 + novel task atoms,
A3: A0 + same number of unused LAION concepts, uniformly sampled once.
Fixed dictionaries and centering; M2-base-LOO only; no old M1 fusion, M3,
pseudo episodes, visual filtering, residual completion or test-based fitting.
"""
import argparse, hashlib, json, re, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit, get_asset
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb
from eval_splice_fscil_m2_base import fit_base, base_means

from eval_splice_fscil_fixed_dict import encode_cached
from eval_splice_fscil_m2_base import self_test as m2_self_test

ROOT=Path(__file__).resolve().parents[1]
VOCAB=ROOT/'description'/'fscil_llm_visual_atoms_v1.json'

def canon(s):
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()

def load_atoms(dataset,base_names,path=VOCAB):
    obj=json.loads(Path(path).read_text(encoding='utf-8'))
    if obj['schema']!=1:raise ValueError('Unsupported vocabulary schema')
    data=obj['datasets'][dataset]
    if list(base_names)!=data['base_names']:
        raise ValueError('Base-class names or ordering changed; regenerate vocabulary without future classes')
    atoms=data['atoms']
    words=[x['phrase'] for x in atoms]
    if len(set(map(canon,words)))!=len(words) or not words or any(not canon(x) for x in words):
        raise ValueError('Empty or duplicate vocabulary')
    if any(canon(x) in set(map(canon,base_names)) for x in words):
        raise ValueError('Exact base class name in vocabulary')
    return words,atoms,obj['provenance']

def additions(original,task,full):
    seen=set(map(canon,original))
    extra=[]
    for x in task:
        k=canon(x)
        if k and k not in seen:
            seen.add(k);extra.append(x)
    # Equal number of genuinely new words from the original external source,
    # excluding task vocabulary. Canonical dedup preserves original spellings.
    blocked=seen|set(map(canon,task));pool=[]
    for x in full:
        k=canon(x)
        if k and k not in blocked:
            pool.append(x);blocked.add(k)
    # Fixed vocabulary RNG independent of FSCIL support seed and test data.
    if len(pool)<len(extra):
        return extra,None,len(pool)
    idx=np.random.default_rng(20261206).choice(len(pool),size=len(extra),replace=False)
    return extra,[pool[i] for i in idx],len(pool)

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL split')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet class mapping mismatch')
    z=features(dm,cfg,args);ty=np.asarray(z['train_y']);y=np.asarray(z['test_y'])
    if not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Feature labels mismatch')
    picked=support_indices(dm,args.seed)
    for c,ix in enumerate(picked):
        if not np.all(ty[ix]==c) or len(ix)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(i) for i in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    raw=unit(z['train'][flat].astype(np.float32));test=unit(z['test'].astype(np.float32));del z
    fp=fingerprint(dm,cfg)
    root=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True)
    np.savez_compressed(root/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    D0,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    names=list(dm.class_names)
    atoms,atom_info,provenance=load_atoms(dataset,names[:base])
    full=[x.strip() for x in get_asset(Path(args.attribute_cache),'vocab/laion.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
    extra,control,pool_count=additions(words,atoms,full)
    if not extra:raise ValueError('No new task atoms after overlap removal')
    if control is None:
        print('WARNING: A3 unavailable: only',pool_count,'unused LAION concepts for',len(extra),'new atoms; skip A3, do not invent a size control',flush=True)
    from models.bimc import load_clip_to_cpu
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    tc=Path(args.text_cache)/dataset
    raw_atoms=encode_cached(model,atoms,args,tc,'llm_atoms_v1')
    Dtask=unit(raw_atoms-mt).astype(np.float32)
    index={a:i for i,a in enumerate(atoms)}
    Dextra=Dtask[[index[a] for a in extra]]
    dictionaries={'A0':(D0,words),'A1':(Dtask,atoms),'A2':(np.concatenate([D0,Dextra]),words+extra)}
    if control is not None:
        Dc=unit(encode_cached(model,control,args,tc,'unused_laion_control')-mt).astype(np.float32)
        dictionaries['A3']=(np.concatenate([D0,Dc]),words+control)
        assert len(dictionaries['A2'][0])==len(dictionaries['A3'][0])
    np.testing.assert_array_equal(dictionaries['A2'][0][:len(D0)],D0)
    (root/'task_atoms.json').write_text(json.dumps(atom_info,indent=2))
    (root/'vocabularies.json').write_text(json.dumps({k:v[1] for k,v in dictionaries.items()},indent=2))
    del model
    if args.device.startswith('cuda'):torch.cuda.empty_cache()
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,class_names=names,task_classes=[t.tolist() for t in tasks],
        support_counts=[len(i) for i in picked],dictionary_sizes={k:len(v[0]) for k,v in dictionaries.items()},
        dictionary_sources={k:sum(a['source']==k for a in atom_info) for k in ('domain','base_discriminative')},
        vocabulary_sha256=hashlib.sha256(VOCAB.read_bytes()).hexdigest(),provenance=provenance,
        added_task_atoms=len(extra),overlap_with_splice=len(atoms)-len(extra),
        unused_laion_pool=pool_count,control_available=control is not None,control_seed=20261206,
        note='Independent authored vocabulary with deterministic combinations. A3 samples unused original LAION vocabulary once, excluding task atoms, at equal added size; if insufficient A3 is explicitly skipped. Original D0 centering fixed for every dictionary. No class-description inputs, visual filtering or residual completion. E2/M2 only; old M1 fusion and M3 disabled. No official test fitting or selection.')
    (root/'metadata.json').write_text(json.dumps(info,indent=2))
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    cache=Path(args.formal_cache)/dataset
    rawbank=np.stack([unit(raw[groups[c]].mean(0,keepdims=True))[0] for c in range(C)])
    e0=test@rawbank.T
    rows=[];cohorts=[];summary=[];preds={};diags={};training=[]
    def record(name,t,s,ix):
        yy=y[ix];pr=s.argmax(1);ok=pr==yy
        ar=np.arange(len(yy));other=s.copy();other[ar,yy]=-np.inf
        margin=s[ar,yy]-other.max(1)
        prev=int(ends[t-1]) if t else 0
        for group,mask in [('all',np.ones(len(yy),bool)),('base',yy<base),('novel',yy>=base),('current',yy>=prev),('previous',yy<prev)]:
            if mask.any():rows.append(dict(method=name,session=t,group=group,n=int(mask.sum()),
                accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None))
        for j in range(t+1):
            mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
            cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        preds[f'{name}_s{t}']=pr.astype(np.int16)
        return float(100*ok.mean())
    def finish(name,acc):
        row=dict(dataset=dataset,seed=args.seed,method=name,final=acc[-1],avg=float(np.mean(acc)),session_acc=json.dumps(acc))
        summary.append(row);print(row,flush=True)
    for name,s in [('E0',e0)]:
        finish(name,[record(name,t,s[y<end,:end],np.flatnonzero(y<end)) for t,end in enumerate(ends)])
    for tag,(D,vocab) in dictionaries.items():
        Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
        # Use exact same feature/solver cache key as V0 for D0.
        A,zero,db=get_coeff(unit(raw[:cuts[base]]-mi),D,args,cache,'base',fp)
        w,logs=fit_base(A,groups[:base],Dt,args,dev,True)
        training.extend(dict(dictionary=tag,**r) for r in logs)
        np.savez_compressed(root/(tag+'_weights.npz'),w=w.cpu().numpy(),D=D,words=np.asarray(vocab))
        Q,qzero,dq=get_coeff(unit(test-mi),D,args,cache,'test',fp)
        diags[tag]={'base':db,'test':dq,'test_zero_count':int(qzero.sum())}
        weights={0:torch.ones(len(D),device=dev),1:w}
        qfeat={m:torch.cat([emb(dense(Q,ix,dev),Dt,ww) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for m,ww in weights.items()}
        # Zero reconstruction is recorded, not dropped; ties receive ordinary argmax.
        # Raw text baseline separately shows information lost in sparse projection.
        recon=np.asarray(Q@D)
        cos=(recon*unit(test-mi)).sum(1)
        diags[tag]['test_reconstruction_cos_mean']=float(cos.mean())
        diags[tag]['test_active_atoms_mean']=float(np.diff(Q.indptr).mean())
        diags[tag]['base_reconstruction_cos_mean']=float((np.asarray(A@D)*unit(raw[:cuts[base]]-mi)).sum(1).mean())
        if tag=='A2':
            diags[tag]['test_new_atom_usage_pct']=float(100*np.mean(np.diff(Q[:,len(D0):].tocsr().indptr)>0))
            diags[tag]['base_new_atom_usage_pct']=float(100*np.mean(np.diff(A[:,len(D0):].tocsr().indptr)>0))
        bank={};acc={k:[] for k in ('E2','M2')}
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
            if t==0:At=A
            else:
                At,zz,dd=get_coeff(unit(raw[i0:i1]-mi),D,args,cache,f'session{t}',fp)
                diags[tag][f'session{t}']=dd
            local=[groups[c]-i0 for c in ids]
            b=base_means(At,local,dev)
            ps={'E2':emb(b,Dt,weights[0],strict=True),'M2':emb(b,Dt,w,strict=True)}
            end=int(ends[t]);ix=np.flatnonzero(y<end)
            for m,p in ps.items():
                bank[m]=torch.cat([bank[m],p]) if t else p
                s=(qfeat[0 if m=='E2' else 1][ix]@bank[m].T).cpu().numpy()
                acc[m].append(record(tag+'_'+m,t,s,ix))
            print(dataset,tag,'session',t,{k:round(v[-1],3) for k,v in acc.items()},flush=True)
            if t==0:del A
            del At
        for m,v in acc.items():finish(tag+'_'+m,v)
        write_csv(root/'summary.csv',summary);write_csv(root/'session.csv',rows)
        write_csv(root/'taskwise.csv',cohorts);write_csv(root/'training.csv',training)
        del Q,qfeat,bank,Dt,w
    np.savez_compressed(root/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags)
    (root/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',root,flush=True)
    return summary

def self_test():
    obj=json.loads(VOCAB.read_text())
    for dataset in DATASETS:
        words,atoms,_=load_atoms(dataset,obj['datasets'][dataset]['base_names'])
        assert len(words)==len(atoms)>100
    a,c,n=additions(['red','blue'],['Red','green','white'],['red','blue','green','white','black','yellow','orange'])
    assert a==['green','white'] and len(c)==2 and len(set(c))==2 and not set(c)&{'red','blue','green','white'}
    assert additions(['red'],['green'],['red'])[1] is None
    m2_self_test()
    print('Independent vocabulary, overlap handling and matched additions: PASS')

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
    p.add_argument('--text-cache',default='output/splice_task_text_cache')
    p.add_argument('--output',default='output/splice_fscil_llm_dict')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.);p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args();args.solver='fista'
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if min(args.steps,args.lr,args.temperature,args.penalty,args.max_iter,args.tol,args.batch,args.decomp_batch)<=0 or args.reg<0:p.error('Invalid hyperparameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
