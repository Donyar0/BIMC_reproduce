"""V2 dictionary comparison: real base holdout, then locked formal FSCIL.
No API calls. Uses the checked-in V1 and V2 vocabulary files.
V2 is chat-authored, not an independent API generation. No pseudo episodes.
Run --phase val --dataset all, then --phase formal --lock <selection.json>.
"""
import argparse, hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from eval_clip_failure import config, features, fingerprint, DATASETS, write_csv, TaskDataset, load_clip_to_cpu
from datasets.data_manager import DatasetManager
from eval_attribute_foundation import dictionary, unit, get_asset
from eval_splice_fscil_v0 import support_indices, get_coeff, dense, emb
from eval_splice_fscil_m2_base import fit_base, base_means
from eval_splice_fscil_fixed_dict import encode_cached
from eval_splice_fscil_llm_dict import load_atoms, canon, VOCAB

ROOT=Path(__file__).resolve().parents[1]
V2=ROOT/'description'/'fscil_llm_visual_atoms_v2.json'
SPLIT_SEED=20261206
CANDIDATES=('A0','V1_hybrid','V2_hybrid')
TAGS=('A0','V1_hybrid','V2_only','V2_hybrid','LAION_match','V1_equal','V2_equal')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def settings(a):
    return {k:getattr(a,k) for k in ('seed','backbone','vocab_size','penalty','max_iter','tol','decomp_batch','steps','lr','temperature','reg')}

def split_base(labels,base):
    fit=[];val=[]
    for c in range(base):
        ix=np.flatnonzero(labels==c)
        if len(ix)<3:raise ValueError('Too few base samples for real holdout')
        rng=np.random.default_rng(np.random.SeedSequence([SPLIT_SEED,c]))
        ix=rng.permutation(ix)
        n=max(1,int(len(ix)*.2))
        fit.append(np.sort(ix[n:]));val.append(np.sort(ix[:n]))
    return fit,val

@torch.inference_mode()
def base_features(dm,cfg,a,fp,idx):
    # Reuse the existing feature cache without loading its test arrays.
    p=Path(a.cache_dir)/cfg.DATASET.NAME.lower()/(fp+'.npz')
    if p.exists() and not a.rebuild_cache:
        with np.load(p,allow_pickle=False) as z:
            if not np.array_equal(z['train_y'],dm.train_targets):raise ValueError('Cache label mismatch')
            return z['train'][idx]
    # If no full cache exists, encode only real base training images.
    p=Path(a.cache_dir)/cfg.DATASET.NAME.lower()/(fp+'_v2_base_only.npz')
    if p.exists() and not a.rebuild_cache:
        with np.load(p,allow_pickle=False) as z:
            if not np.array_equal(z['idx'],idx):raise ValueError('Base cache indices mismatch')
            return z['x']
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(a.device)
    images=[dm.train_data[int(i)] for i in idx]
    ds=TaskDataset(images,np.asarray(dm.train_targets)[idx],dm.test_transform)
    loader=DataLoader(ds,batch_size=a.batch,shuffle=False,num_workers=a.workers,pin_memory=a.device.startswith('cuda'))
    x=[];ys=[]
    for b in loader:
        x.append(F.normalize(model.encode_image(b['image'].to(a.device)).float(),dim=1).cpu().numpy())
        ys.append(b['label'].numpy())
    if not np.array_equal(np.concatenate(ys),np.asarray(dm.train_targets)[idx]):raise ValueError('Base feature order mismatch')
    x=np.concatenate(x);p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,idx=idx,x=x)
    del model
    return x

def novel_words(original,task):
    seen=set(map(canon,original));out=[]
    for x in task:
        k=canon(x)
        if k and k not in seen:out.append(x);seen.add(k)
    return out

def sample_words(words,k,seed=SPLIT_SEED):
    if k>len(words) or k<=0:raise ValueError('Invalid matched vocabulary size')
    ix=np.sort(np.random.default_rng(seed).choice(len(words),k,replace=False))
    return [words[i] for i in ix]

def vocabularies(words,v1,v2,full):
    e1=novel_words(words,v1);e2=novel_words(words,v2)
    blocked=set(map(canon,words+v1+v2))
    pool=[]
    for x in full:
        k=canon(x)
        if k and k not in blocked:pool.append(x);blocked.add(k)
    k=min(len(e1),len(e2))
    if not k or len(pool)<len(e2):raise ValueError('No valid equal-size control')
    return {'A0':words,'V1_hybrid':words+e1,'V2_only':v2,
            'V2_hybrid':words+e2,'LAION_match':words+sample_words(pool,len(e2)),
            'V1_equal':words+sample_words(e1,k),'V2_equal':words+sample_words(e2,k)}

def hash_dict(d,words):
    return hashlib.sha256(d.tobytes()+json.dumps(words,ensure_ascii=False).encode()).hexdigest()

def run(ds,a):
    start=time.monotonic()
    cfg=config(ds,a);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    expected=[100]+[10]*10 if ds=='cub200' else [60]+[5]*8
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL protocol')
    if ds=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet mapping mismatch')
    fp=fingerprint(dm,cfg)
    root=Path(a.output)/a.phase/ds/f'seed_{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True)
    ty=np.asarray(dm.train_targets)
    if a.phase=='val':
        idx=np.flatnonzero(ty<base)
        x=base_features(dm,cfg,a,fp,idx)
        picked,vids=split_base(ty,base)
        flat=np.concatenate(picked);vi=np.concatenate(vids)
        lookup=np.full(len(ty),-1,dtype=int);lookup[idx]=np.arange(len(idx))
        raw=unit(x[lookup[flat]].astype(np.float32))
        query=unit(x[lookup[vi]].astype(np.float32));y=ty[vi]
        C=base;tasks=tasks[:1];ends=ends[:1]
        np.savez_compressed(root/'validation_indices.npz',fit=flat,validation=vi)
        del x
    else:
        z=features(dm,cfg,a);y=np.asarray(z['test_y'])
        if not np.array_equal(z['train_y'],ty) or not np.array_equal(y,dm.test_targets):raise ValueError('Cache label mismatch')
        picked=support_indices(dm,a.seed)
        for c,ix in enumerate(picked):
            if not np.all(ty[ix]==c) or len(ix)!=(int((ty==c).sum()) if c<base else 5):raise ValueError('Support mismatch')
        flat=np.concatenate(picked)
        raw=unit(z['train'][flat].astype(np.float32));query=unit(z['test'].astype(np.float32));del z
    cuts=np.r_[0,np.cumsum([len(x) for x in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    np.savez_compressed(root/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    D0,mi,mt,words=dictionary(cfg,a,Path(a.attribute_cache))
    names=list(dm.class_names)[:base]
    v1,_,prov1=load_atoms(ds,names,VOCAB)
    v2,atom_info,prov2=load_atoms(ds,names,Path(a.v2_vocab))
    full=[x.strip() for x in get_asset(Path(a.attribute_cache),'vocab/laion.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
    voc=vocabularies(words,v1,v2,full)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(a.device)
    tc=Path(a.text_cache)/ds
    def encode(v):
        return unit(encode_cached(model,v,a,tc,'v2_vocabulary')-mt).astype(np.float32)
    dictionaries={'A0':D0}
    for tag in TAGS[1:]:
        v=voc[tag]
        dictionaries[tag]=encode(v) if tag=='V2_only' else np.concatenate([D0,encode(v[len(words):])])
    del model
    if a.device.startswith('cuda'):torch.cuda.empty_cache()
    hashes={k:hash_dict(dictionaries[k],voc[k]) for k in TAGS}
    if a.phase=='formal':
        lock=json.loads(Path(a.lock).read_text(encoding='utf-8'))
        entry=lock['datasets'][ds]
        if entry['hashes']!=hashes or entry['settings']!=settings(a) or entry['fingerprint']!=fp:
            raise ValueError('Locked dictionary/settings/feature identity mismatch')
        selected=lock['selected']
        if selected not in CANDIDATES:raise ValueError('Invalid locked candidate')
    else:selected=None
    dump(root/'vocabularies.json',voc)
    dump(root/'task_atoms.json',atom_info)
    meta={'dataset':ds,'phase':a.phase,'seed':a.seed,'settings':settings(a),'fingerprint':fp,
          'complete':False,'hashes':hashes,'dictionary_sizes':{k:len(v) for k,v in voc.items()},
          'selected':selected,'v2_provenance':prov2,'v1_provenance':prov1,
          'split_seed':SPLIT_SEED,'note':'Val uses only 80/20 stratified real base training images. Formal evaluates all predeclared variants after locking a single shared candidate. No pseudo-incremental training. Original centering, E2 and M2-base-LOO, no M1 fusion/M3. V2 generation was not an independent API call.'}
    dump(root/'metadata.json',meta)
    dev=torch.device(a.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    cache=Path(a.formal_cache)/ds
    rows=[];cohorts=[];summary=[];diags={};training=[];preds={}
    def record(name,t,s,ix):
        yy=y[ix];pr=s.argmax(1);ok=pr==yy
        ar=np.arange(len(yy));other=s.copy();other[ar,yy]=-np.inf
        margin=s[ar,yy]-other.max(1);prev=int(ends[t-1]) if t else 0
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
        row=dict(dataset=ds,phase=a.phase,seed=a.seed,method=name,final=acc[-1],avg=float(np.mean(acc)),session_acc=json.dumps(acc))
        summary.append(row);print(row,flush=True)
    rawbank=np.stack([unit(raw[g].mean(0,keepdims=True))[0] for g in groups])
    rawscore=query@rawbank.T
    finish('E0',[record('E0',t,rawscore[y<end,:end],np.flatnonzero(y<end)) for t,end in enumerate(ends)])
    for tag,D in dictionaries.items():
        Dt=torch.as_tensor(D,device=dev,dtype=torch.float32)
        zbase=unit(raw[:cuts[base]]-mi);zquery=unit(query-mi)
        A,zero,db=get_coeff(zbase,D,a,cache,'base' if a.phase=='formal' else 'v2_val_fit',fp)
        w,logs=fit_base(A,groups[:base],Dt,a,dev,True)
        training.extend(dict(dictionary=tag,**r) for r in logs)
        np.savez_compressed(root/(tag+'_weights.npz'),w=w.cpu().numpy(),words=np.asarray(voc[tag]))
        Q,qzero,dq=get_coeff(zquery,D,a,cache,'test' if a.phase=='formal' else 'v2_val_holdout',fp)
        diags[tag]={'base':db,'query':dq,
            'query_reconstruction_cos_mean':float((np.asarray(Q@D)*zquery).sum(1).mean()),
            'base_reconstruction_cos_mean':float((np.asarray(A@D)*zbase).sum(1).mean()),
            'query_active_atoms_mean':float(np.diff(Q.indptr).mean()),
            'query_zero_count':int(qzero.sum())}
        if tag not in ('A0','V2_only'):
            diags[tag]['query_new_atom_usage_pct']=float(100*np.mean(np.diff(Q[:,len(words):].tocsr().indptr)>0))
        weights={'E2':torch.ones(len(D),device=dev),'M2':w}
        qfeat={k:torch.cat([emb(dense(Q,ix,dev),Dt,ww) for ix in np.array_split(np.arange(len(y)),max(1,(len(y)+511)//512))]) for k,ww in weights.items()}
        bank={};acc={k:[] for k in weights}
        for t,ids in enumerate(tasks):
            i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
            if t==0:At=A
            else:
                At,zz,dd=get_coeff(unit(raw[i0:i1]-mi),D,a,cache,f'session{t}',fp)
                diags[tag][f'session{t}']=dd
            local=[groups[c]-i0 for c in ids]
            b=base_means(At,local,dev)
            end=int(ends[t]);ix=np.flatnonzero(y<end)
            for m,ww in weights.items():
                p=emb(b,Dt,ww)
                diags[tag][f'{m}_s{t}_zero_prototypes']=int((p.norm(dim=1)<=1e-12).sum())
                bank[m]=torch.cat([bank[m],p]) if t else p
                s=(qfeat[m][ix]@bank[m].T).cpu().numpy()
                acc[m].append(record(tag+'_'+m,t,s,ix))
            print(ds,tag,'session',t,{k:round(v[-1],3) for k,v in acc.items()},flush=True)
            if t==0:del A
            del At
        for m,v in acc.items():finish(tag+'_'+m,v)
        write_csv(root/'summary.csv',summary);write_csv(root/'session.csv',rows)
        write_csv(root/'taskwise.csv',cohorts);write_csv(root/'training.csv',training)
        del Q,qfeat,bank,Dt,w
    np.savez_compressed(root/'predictions.npz',y=y,**preds)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start,diagnostics=diags)
    dump(root/'metadata.json',meta)
    print('DONE',root,flush=True)
    return summary,{'hashes':hashes,'settings':settings(a),'fingerprint':fp,'validation_or_formal_run':str(root)}

def self_test():
    y=np.repeat(np.arange(3),10);f,v=split_base(y,3)
    assert sum(map(len,f))==24 and sum(map(len,v))==6
    assert not set(np.concatenate(f))&set(np.concatenate(v))
    assert np.array_equal(np.sort(np.r_[np.concatenate(f),np.concatenate(v)]),np.arange(30))
    voc=vocabularies(['red','blue'],['red','green','yellow'],['blue','green','white','gray'],['red','blue','green','white','gray','yellow','black','orange','purple','pink'])
    assert len(voc['V1_equal'])==len(voc['V2_equal'])
    assert len(voc['V2_hybrid'])==len(voc['LAION_match'])
    o=json.loads(V2.read_text(encoding='utf-8'))
    for ds in DATASETS:
        vv,_,_=load_atoms(ds,o['datasets'][ds]['base_names'],V2)
        assert len(vv)>0
    print('Base split, V2 vocabulary and matched controls: PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['val','formal'],default='val')
    p.add_argument('--lock');p.add_argument('--v2-vocab',default=str(V2))
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root');p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    p.add_argument('--formal-cache',default='output/splice_fscil_cache')
    p.add_argument('--text-cache',default='output/splice_task_text_cache')
    p.add_argument('--output',default='output/splice_fscil_llm_dict_v2')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.025)
    p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=6000)
    p.add_argument('--tol',type=float,default=.01);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--temperature',type=float,default=20.);p.add_argument('--reg',type=float,default=.1)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.solver='fista'
    if a.self_test:self_test();return
    if a.phase=='formal' and not a.lock:p.error('--phase formal requires validation lock')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    if min(a.steps,a.lr,a.temperature,a.penalty,a.max_iter,a.tol,a.batch,a.decomp_batch)<=0 or a.reg<0:p.error('Invalid settings')
    allrows=[];entries={}
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:
        rows,entry=run(ds,a);allrows.extend(rows);entries[ds]=entry
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    write_csv(out/f'{a.phase}_summary_seed{a.seed}_{stamp}.csv',allrows)
    if a.phase=='val' and a.dataset=='all':
        # One shared selection, equal dataset weight; ties favor earlier candidate (A0).
        scores={k:float(np.mean([next(r['final'] for r in allrows if r['dataset']==ds and r['method']==k+'_M2') for ds in DATASETS])) for k in CANDIDATES}
        selected=max(CANDIDATES,key=scores.get)
        lock={'selected':selected,'criterion':'Equal-dataset mean real base holdout M2 accuracy; ties A0 then V1 then V2; no official test scores.',
              'candidate_scores':scores,'datasets':entries}
        path=out/f'selection_seed{a.seed}_{stamp}.json';dump(path,lock)
        print('VALIDATION LOCK:',path,'selected:',selected,'scores:',scores,flush=True)

if __name__=='__main__':main()
