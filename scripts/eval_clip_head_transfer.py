"""Class-isolated transfer of native CLIP visual head contributions.
Train images only; fixed pretrained encoder. No fit on official test.
Uses exact intact-forward visual logit decomposition from HeadReadout.
Head indices are computational components, NOT identified semantic concepts.
Compare base-only ranking, heldout full/5-shot ranking and random controls.
The latter full-support ranking is privileged diagnostic evidence only.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from eval_clip_failure import config,fingerprint,DATASETS,PROMPT,write_csv
from eval_clip_head_failure import HeadReadout,corr
from eval_native_fscil_support_training import partition,FOLDS,REPEATS
from datasets.data_manager import DatasetManager,TaskDataset
from models.bimc import load_clip_to_cpu
import models.clip.clip as clip

def read_arrays(path):
    return tuple(np.load(path/('train_'+k+'.npy'),mmap_mode='r') for k in ('scores','heads','labels','remainder'))

def get_cache(dm,cfg,args,base):
    fp=fingerprint(dm,cfg);folder=Path(args.cache_dir)/cfg.DATASET.NAME.lower()
    if not args.rebuild_cache:
        for dt in ('float32','float16'):
            path=folder/(fp+'_head_readout_v1_'+dt)
            if (path/'complete.json').is_file() and all((path/('train_'+k+'.npy')).is_file() for k in ('scores','heads','labels','remainder')):
                a=read_arrays(path);meta=json.loads((path/'complete.json').read_text())
                if not np.array_equal(a[2],dm.train_targets):raise ValueError('Existing cache label mismatch')
                return a,meta,str(path)
    # Cache only actual base train rows and base class names. No test reads
    # or official novel features are needed for these pseudo-novel folds.
    path=folder/(fp+'_base_train_head_transfer_v1_float16')
    orig=np.flatnonzero(np.asarray(dm.train_targets)<base);labels=np.asarray(dm.train_targets)[orig]
    done=path/'complete.json'
    if done.exists() and not args.rebuild_cache:
        a=read_arrays(path);meta=json.loads(done.read_text())
        if np.array_equal(a[2],labels) and np.array_equal(np.load(path/'original_indices.npy'),orig):return a,meta,str(path)
        raise ValueError('Base cache index/label mismatch')
    path.mkdir(parents=True,exist_ok=True)
    if done.exists():done.unlink()
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    tokens=clip.tokenize([PROMPT.format(c.replace('_',' ').replace('-',' ')) for c in dm.class_names[:base]])
    with torch.no_grad():
        text=torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(),dim=-1) for t in tokens.split(args.batch)])
    data=dm.train_data[orig] if isinstance(dm.train_data,np.ndarray) else [dm.train_data[int(i)] for i in orig]
    loader=DataLoader(TaskDataset(data,labels,dm.test_transform),batch_size=args.batch,shuffle=False,num_workers=args.workers,pin_memory=args.device.startswith('cuda'))
    readout=HeadReadout(model,text)
    n=len(orig);H=readout.n
    hh=np.lib.format.open_memmap(path/'train_heads.npy',mode='w+',dtype='float16',shape=(n,H,base))
    ss=np.lib.format.open_memmap(path/'train_scores.npy',mode='w+',dtype='float32',shape=(n,base))
    rr=np.lib.format.open_memmap(path/'train_remainder.npy',mode='w+',dtype='float32',shape=(n,base))
    pos=0;errors=np.zeros(3);qe=0.
    try:
        for b in tqdm(loader,desc='base train head decomposition'):
            s,h,r,e=readout(b['image'].to(args.device,non_blocking=True))
            end=pos+len(s)
            if not np.array_equal(b['label'].numpy(),labels[pos:end]):raise ValueError('Cache order mismatch')
            a=h.cpu().numpy();stored=a.astype(np.float16)
            qe=max(qe,float(np.max(np.abs(stored.astype(np.float32).sum(1)-a.sum(1)))))
            hh[pos:end]=stored;ss[pos:end]=s.cpu().numpy();rr[pos:end]=r.cpu().numpy()
            errors=np.maximum(errors,e);pos=end
        if pos!=n:raise ValueError('Incomplete cache')
        for a in (hh,ss,rr):a.flush()
    finally:readout.close()
    del hh,ss,rr
    np.save(path/'train_labels.npy',labels);np.save(path/'original_indices.npy',orig)
    meta=dict(n_heads=H,heads_per_layer=readout.heads,layers=len(readout.blocks),dtype='float16',
        max_attention_error=float(errors[0]),max_residual_error=float(errors[1]),max_score_error=float(errors[2]),max_cache_score_sum_error=qe)
    done.write_text(json.dumps(meta,indent=2));return read_arrays(path),meta,str(path)

def rival(scores,ix,y,candidates):
    s=np.array(scores[np.ix_(ix,candidates)],dtype=np.float32)
    mask=candidates[None,:]==y[:,None]
    if not mask.any(1).all():raise ValueError('True label missing')
    s[mask]=-np.inf
    return candidates[s.argmax(1)]

def margins(heads,ix,y,r):
    h=np.arange(heads.shape[1])[None,:]
    return heads[ix[:,None],h,y[:,None]].astype(np.float32)-heads[ix[:,None],h,r[:,None]].astype(np.float32)

def macro(v,y,classes):
    return np.mean([v[y==c].mean(axis=0) for c in classes],axis=0)

def ranking(scores,heads,labels,groups,classes,candidates):
    # Each class equally weighted, regardless of available sample count.
    return np.stack([margins(heads,ix,labels[ix],rival(scores,ix,labels[ix],candidates)).mean(0)
        for ix in groups]).mean(0)

def select(r,k):return np.argsort(r,kind='stable')[:k]

def ablate(scores,heads,ix,candidates,removed,chunk):
    s=np.array(scores[np.ix_(ix,candidates)],dtype=np.float32)
    for j in range(0,len(ix),chunk):
        ids=ix[j:j+chunk]
        for h in removed:
            s[j:j+len(ids)]-=heads[ids[:,None],h,candidates[None,:]].astype(np.float32)
    return s

def metrics(s,y,candidates,seen,unseen,ref):
    p=candidates[s.argmax(1)];ok=p==y
    out=[]
    for name,classes,other in [('seen',seen,unseen),('unseen',unseen,seen)]:
        classes=np.intersect1d(classes,candidates);other=np.intersect1d(other,candidates)
        if not len(classes):continue
        mask=np.isin(y,classes);yy=y[mask];ss=s[mask]
        if not mask.any():continue
        loc=np.searchsorted(candidates,classes)
        within=classes[ss[:,loc].argmax(1)]==yy
        baseok=ref[mask]==yy
        out.append(dict(group=name,n=int(mask.sum()),accuracy=float(100*macro(ok[mask],yy,classes)),
            within_accuracy=float(100*macro(within,yy,classes)),
            cross_group_error=float(100*macro(np.isin(p[mask],other),yy,classes)) if len(other) else None,
            rescued=int((ok[mask]&~baseok).sum()),harmed=int((~ok[mask]&baseok).sum())))
    return out

def run(dataset,args):
    start=time.monotonic();cfg=config(dataset,args);dm=DatasetManager(cfg)
    base=dm.num_init_cls
    if base!=(100 if dataset=='cub200' else 60):raise ValueError('Unexpected base count')
    (scores,heads,labels,rem),meta,cache=get_cache(dm,cfg,args,base)
    H=meta['n_heads'];K=meta['heads_per_layer'];candidates=np.arange(base)
    if heads.shape!=(len(labels),H,scores.shape[1]) or rem.shape!=scores.shape or not 0<args.k<H:
        raise ValueError('Cache shapes or k mismatch')
    orig=np.flatnonzero(labels<base);y=labels[orig]
    blocks,lp,lq=partition(y,base,args.seed)
    pools=[orig[ix] for ix in lp];queries=[orig[ix] for ix in lq];qix=np.concatenate(queries)
    if np.intersect1d(qix,np.concatenate(pools)).size:raise ValueError('Query/support overlap')
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),complete=False,cache=cache,decomposition=meta,
        blocks=blocks.tolist(),note='Train-only class-isolated validation on actual base classes. Seen rank uses only seen full support and seen candidate names. Novel full/5-shot ranks use same candidate set (all pseudo-seen and pseudo-novel names); novel full is privileged diagnostic, not a legal method. Frozen CLIP zero-shot score itself does not depend on shot count; only head relevance estimate does. All interventions are direct logit readout, not network pruning or causal head ablation. No text-side decomposition or semantic concept correspondence claimed. Repeated folds overlap seen classes.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(out/'split_indices.npz',query=qix,blocks=blocks,**{f'pool_{c}':ix for c,ix in enumerate(pools)})
    # Verify stored additive reconstruction on all validation query rows,
    # using chunked reads; quantify float16 accumulation separately.
    error=0.;disagree=0
    for j in range(0,len(qix),args.chunk):
        ix=qix[j:j+args.chunk]
        a=heads[ix,:,:base].astype(np.float32).sum(1)+rem[ix,:base]
        b=scores[ix,:base]
        error=max(error,float(np.max(np.abs(a-b))))
        disagree+=int((a.argmax(1)!=b.argmax(1)).sum())
    if error>meta['max_score_error']+meta['max_cache_score_sum_error']+1e-5:
        raise ValueError('Stored logit reconstruction mismatch')
    rows=[];ranks=[];growth=[];headrows=[]
    for f in FOLDS:
        unseen=np.sort(blocks[f]);seen=np.sort(np.delete(blocks,f,axis=0).ravel())
        seenrank=ranking(scores,heads,labels,[pools[c] for c in seen],seen,seen)
        fullrank=ranking(scores,heads,labels,[pools[c] for c in unseen],unseen,candidates)
        # Same candidate set for this additional offline reference, to
        # distinguish transfer across classes from changed rival pool.
        seen_mixed=ranking(scores,heads,labels,[pools[c] for c in seen],seen,candidates)
        for r in range(REPEATS):
            order=[np.random.default_rng(np.random.SeedSequence([args.seed,1209,r,c])).permutation(p) for c,p in enumerate(pools)]
            fewrank=ranking(scores,heads,labels,[order[c][:5] for c in unseen],unseen,candidates)
            rankmap={'BASE':seenrank,'BASE_MIXED_DIAG':seen_mixed,'NOVEL_5':fewrank,'NOVEL_FULL_DIAG':fullrank}
            refset=set(select(fullrank,args.k))
            for name,rank in rankmap.items():
                ranks.append(dict(fold=f,repeat=r,method=name,spearman_to_novel_full=corr(rank,fullrank),
                    bottom_k_overlap=len(set(select(rank,args.k))&refset)/args.k,
                    sign_agreement=float((np.sign(rank)==np.sign(fullrank)).mean())))
                for h in range(H):
                    headrows.append(dict(fold=f,repeat=r,method=name,head=h,layer=h//K+1,head_in_layer=h%K+1,margin=float(rank[h])))
            methods={'ORIGINAL':np.array([],dtype=int),'BASE_BOTTOM':select(seenrank,args.k),
                'BASE_TOP':select(-seenrank,args.k),'BASE_MIXED_DIAG':select(seen_mixed,args.k),
                'NOVEL_5_BOTTOM':select(fewrank,args.k),'NOVEL_FULL_DIAG':select(fullrank,args.k)}
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,3307,f,r]))
            for j in range(3):methods[f'RANDOM_{j}']=rng.choice(H,args.k,replace=False)
            for mode,cs in [('mixed',candidates),('novel_only',unseen)]:
                ix=qix[np.isin(labels[qix],cs)];yy=labels[ix]
                ref=cs[scores[np.ix_(ix,cs)].argmax(1)]
                for name,removed in methods.items():
                    s=ablate(scores,heads,ix,cs,removed,args.chunk)
                    rows.extend(dict(fold=f,repeat=r,mode=mode,method=name,**m) for m in metrics(s,yy,cs,seen,unseen,ref))
            # Fixed heldout query images, grow rival set with seen classes.
            # Pair changes are measured against original novel-only rival.
            ix=np.concatenate([queries[c] for c in unseen]);yy=labels[ix]
            first=rival(scores,ix,yy,unseen);d0=margins(heads,ix,yy,first)
            perm=np.random.default_rng(np.random.SeedSequence([args.seed,3308,f,r])).permutation(seen)
            for n in (0,len(seen)//4,len(seen)//2,3*len(seen)//4,len(seen)):
                cs=np.sort(np.r_[unseen,perm[:n]])
                rv=rival(scores,ix,yy,cs);d=margins(heads,ix,yy,rv)
                same=rv==first
                fixed=margins(heads,ix,yy,first)
                if not np.array_equal(fixed,d0):raise ValueError('Fixed-pair control failed')
                ss=scores[np.ix_(ix,cs)]
                growth.append(dict(fold=f,repeat=r,seen_rivals=n,candidates=len(cs),
                    accuracy=float(100*macro(cs[ss.argmax(1)]==yy,yy,unseen)),
                    rival_changed_pct=float(100*(~same).mean()),
                    mean_abs_head_margin_change=float(np.abs(d-d0).mean()),
                    head_rank_spearman=corr(d.mean(0),d0.mean(0)),sign_flip_pct=float(100*(d*d0<0).mean())))
        print(dataset,'fold',f,'done',flush=True)
    # Same fold/repeat comparison; report separate random controls.
    lookup={(r['fold'],r['repeat'],r['mode'],r['group']):r for r in rows if r['method']=='ORIGINAL'}
    for r in rows:
        b=lookup[(r['fold'],r['repeat'],r['mode'],r['group'])]
        r['delta_accuracy']=r['accuracy']-b['accuracy']
    summary=[]
    for mode in ('mixed','novel_only'):
        for name in sorted(set(r['method'] for r in rows)):
            for g in ('seen','unseen'):
                a=[r for r in rows if (r['mode'],r['method'],r['group'])==(mode,name,g)]
                if not a:continue
                row=dict(dataset=dataset,mode=mode,method=name,group=g,n_trials=len(a))
                for key in ('accuracy','within_accuracy','cross_group_error','delta_accuracy'):
                    vals=[r[key] for r in a if r[key] is not None]
                    row[key]=float(np.mean(vals)) if vals else None
                row['positive_folds']=sum(np.mean([r['delta_accuracy'] for r in a if r['fold']==f])>0 for f in FOLDS)
                summary.append(row)
    for name,a in [('evaluation',rows),('summary',summary),('rank_transfer',ranks),('head_rankings',headrows),('candidate_growth',growth)]:write_csv(out/(name+'.csv'),a)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,max_reconstruction_error=error,reconstruction_prediction_disagreement=disagree)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True);return summary

def self_test():
    rng=np.random.default_rng(3);y=np.repeat(np.arange(4),8);h=rng.normal(size=(len(y),6,4)).astype(np.float32)
    rem=rng.normal(size=(len(y),4)).astype(np.float32);s=h.sum(1)+rem;cs=np.arange(4);ix=np.arange(len(y))
    r=rival(s,ix,y,cs);d=margins(h,ix,y,r)
    np.testing.assert_allclose(d.sum(1)+rem[ix,y]-rem[ix,r],s[ix,y]-s[ix,r],atol=2e-6)
    np.testing.assert_allclose(ablate(s,h,ix,cs,[1,3],7),s-h[:,1]-h[:,3],atol=2e-6)
    assert (r!=y).all()
    rows=metrics(s,y,cs,np.arange(2),np.arange(2,4),s.argmax(1))
    assert all(a['rescued']==a['harmed']==0 for a in rows)
    print('Additive margin / direct readout / candidate labels / paired metrics PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=16);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--chunk',type=int,default=256)
    p.add_argument('--k',type=int,default=12,choices=[12])
    p.add_argument('--cache-dir',default='output/clip_head_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/clip_head_transfer')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('Single dataset required for --data-root')
        if args.chunk<1 or args.batch<1:p.error('Invalid batch/chunk')
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv',rows)
