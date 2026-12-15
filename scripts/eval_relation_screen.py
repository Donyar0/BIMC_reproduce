"""Paired 5-shot FSCIL probes, not reproductions of CODER/TSS/SGLC.
All sessions use frozen ViT-B/16. R1 compares centered responses with a
whitened text span. R2 projects out the empty-template direction before
renormalizing. R3 selects local prototypes with leave-one-out class
agreement and a rival-class contrast. All comparisons share support IDs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from eval_subspace_e8 import unit, span, save
from eval_relation_e4 import center


def extract(dm,cfg,args):
    import torch
    from eval_clip_failure import fingerprint,load_clip_to_cpu,TaskDataset,clip,PROMPT
    folder=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fingerprint(dm,cfg)+'_grid7_l12_r128_v1')
    folder.mkdir(parents=True,exist_ok=True)
    files=[folder/(k+'.npy') for k in ('train','test','bare','empty')]
    ready=folder/'complete'
    if not ready.exists() or args.rebuild_cache or not all(f.exists() for f in files):
        if ready.exists():
            ready.unlink()
        model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
        # Fixed, data-independent orthogonal compression of raw patch channels.
        w=torch.linalg.qr(torch.randn(768,128,generator=torch.Generator().manual_seed(17))).Q.to(args.device)
        buf=[]
        def hook(module,inputs,out):
            p=out[1:].transpose(0,1).float()
            if p.shape[1:]!=(196,768):
                raise ValueError(p.shape)
            h=(p@w).reshape(len(p),7,2,7,2,128).mean((2,4))
            buf.append(torch.nn.functional.normalize(h.reshape(len(p),49,128),dim=-1).half().cpu().numpy())
        names=[c.replace('_',' ').replace('-',' ') for c in dm.class_names]
        with torch.inference_mode():
            for dest,words in zip(files[2:],[names,[PROMPT.format('')]]):
                feat=torch.cat([model.encode_text(a.to(args.device)).float().cpu()
                                for a in clip.tokenize(words).split(args.batch)])
                np.save(dest,unit(feat.numpy()))
            handle=model.visual.transformer.resblocks[-1].register_forward_hook(hook)
            try:
                for path,split in zip(files,['train','test']):
                    labels=np.asarray(getattr(dm,split+'_targets'))
                    data=TaskDataset(getattr(dm,split+'_data'),labels,dm.test_transform)
                    dst=np.lib.format.open_memmap(path,mode='w+',dtype='float16',shape=(len(labels),49,128))
                    i=0
                    for batch in torch.utils.data.DataLoader(data,batch_size=args.batch,num_workers=args.workers):
                        y=batch['label'].numpy()
                        if not np.array_equal(y,labels[i:i+len(y)]):
                            raise ValueError('Unexpected label order')
                        buf.clear()
                        model.encode_image(batch['image'].to(args.device))
                        if len(buf)!=1 or not np.isfinite(buf[0]).all():
                            raise ValueError('Invalid local features')
                        dst[i:i+len(y)]=buf[0]
                        i+=len(y)
                    if i!=len(labels):
                        raise ValueError('Missing features')
                    dst.flush()
                    del dst
                    print(split,'cached',i,flush=True)
            finally:
                handle.remove()
        ready.write_text(PROMPT.format(''))
    return [np.load(f,mmap_mode='r') for f in files]


def remove_axis(q,t,a):
    a=unit(a.reshape(-1))
    return unit(q-(q@a)[:,None]*a)@unit(t-(t@a)[:,None]*a).T


def build_local(local,ids):
    # One vector per region; class evidence excludes the image being scored.
    means=np.stack([local[i].astype('f').mean((0,1)) for i in ids])
    pooled=[]
    for i,idx in enumerate(ids):
        p=local[idx].astype('f')
        own=unit(len(idx)*means[i]-p.mean(1))
        agreement=np.einsum('ijk,ik->ij',p,own)
        def select(s):
            return p[np.arange(len(p)),s.argmax(1)].mean(0)
        pooled.append([p.mean((0,1)),select(agreement)])
    return means,np.array(pooled)


def region_probes(local,ids,t,means,pooled):
    sim=t@t.T
    np.fill_diagonal(sim,-np.inf)
    rivals=sim.argmax(1)
    result=[]
    for i,j in enumerate(rivals):
        p=local[ids[i]].astype('f')
        own=unit(len(p)*means[i]-p.mean(1))
        pos=np.einsum('ijk,ik->ij',p,own)
        neg=p@unit(means[j])
        k=(pos-neg).argmax(1)
        z=p[np.arange(len(p)),k]
        # A distinct region most similar to the rival is a negative proxy.
        neg[np.arange(len(p)),k]=-np.inf
        hard=p[np.arange(len(p)),neg.argmax(1)]
        other=p[np.arange(len(p)),(k+1+p.shape[1]//2)%p.shape[1]]
        result.append([pooled[i,0],pooled[i,1],z.mean(0),(z-hard).mean(0),(z-other).mean(0)])
    return unit(np.stack(result,axis=0))


def local_match(test,ix,protos):
    # Same average of top 4 regional cosines for every local probe.
    h=protos.reshape(-1,protos.shape[-1])
    chunks=[]
    for start in range(0,len(ix),64):
        a=test[ix[start:start+64]].astype('f')
        scores=(a.reshape(-1,a.shape[-1])@h.T).reshape(len(a),a.shape[1],-1)
        pooled=np.partition(scores,-4,axis=1)[:,-4:].mean(1)
        chunks.append(pooled.reshape(len(a),*protos.shape[:2]))
    return np.concatenate(chunks)


def standard(a):
    return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-7)


def run(z,extra,tasks,base_shot,seed,out):
    x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    lx,lq,bare,empty=extra
    rng=np.random.RandomState(seed)
    b=len(tasks[0])
    ids=[]
    for s,task in enumerate(tasks):
        for c in task:
            pool=np.flatnonzero(ty==c)
            k=5 if s else base_shot
            if c!=len(ids) or len(pool)<(5 if s else 2):
                raise ValueError('Class order or coverage')
            ids.append(pool if k==-1 or k>=len(pool) else rng.choice(pool,k,replace=False))
    # Each summary depends only on that class. Slice to seen prefix before scoring.
    p=np.stack([x[i].mean(0) for i in ids])
    means,pooled=build_local(lx,ids)
    out.mkdir(parents=True,exist_ok=True)
    (out/'supports.json').write_text(json.dumps([a.tolist() for a in ids]))
    rows=[]
    n=0
    for s,task in enumerate(tasks):
        old=n
        n+=len(task)
        ix=np.flatnonzero(y<n)
        truth=y[ix]
        a=q[ix]
        text=t[:n]
        v,_=span(text)
        raw=a@text.T
        visual=a@unit(p[:n]).T
        scores=dict(clip=raw,visual=visual,fusion=raw+visual,
                    span=unit(a@v)@unit(p[:n]@v).T)
        # E4-style per-image normalization, including base supports.
        def profile(axis):
            proto=np.stack([center(x[i]@axis.T).mean(0) for i in ids[:n]])
            return center(a@axis.T)@unit(proto).T
        scores['R1']=profile(text)
        scores['R1_base']=profile(t[:b])
        scores['R2']=remove_axis(a,text,empty)
        scores['R2_bare']=a@bare[:n].T
        scores['R2_mean']=remove_axis(a,text,text.mean(0))
        for j,w in enumerate(np.random.default_rng(123).normal(size=(3,t.shape[1])).astype('f')):
            scores['R2_random'+str(j)]=remove_axis(a,text,w)
        # Subtraction of one shared scalar cannot change class ranking.
        scalar=raw-(a@empty.T)
        if not np.allclose(scalar.max(1),scalar[np.arange(len(a)),raw.argmax(1)],atol=1e-6):
            raise ValueError('Scalar subtraction sanity check')
        proto=region_probes(lx,ids[:n],text,means[:n],pooled[:n])
        regions=local_match(lq,ix,proto)
        for j,key in enumerate(['R3_pool','R3_common','R3_contrast','R3_hard','R3_other']):
            scores[key]=regions[:,:,j]
        # Shared readout: replace one text branch; same visual branch and weights.
        base=standard(visual)
        common=base+standard(raw)
        for key,h in list(scores.items()):
            if key not in ('visual','fusion'):
                scores['mix_'+key]=base+standard(h)
                if key!='clip':
                    scores['add_'+key]=common+standard(h)
        if not all(np.isfinite(h).all() for h in scores.values()):
            raise ValueError('Non-finite score')
        pred={k:h.argmax(1).astype('i2') for k,h in scores.items()}
        np.savez_compressed(out/f's{s}.npz',index=ix,truth=truth,**pred)
        for group,mask in dict(all=truth>=0,base=truth<b,incremental=truth>=b,
                               current=truth>=old,past=(truth>=b)&(truth<old)).items():
            if not mask.any() or (not s and group=='current'):
                continue
            for key,h in pred.items():
                ref='mix_clip' if key.startswith(('mix_','add_')) else 'clip'
                was=pred[ref][mask]==truth[mask]
                ok=h[mask]==truth[mask]
                rows.append(dict(session=s,group=group,n=mask.sum(),method=key,
                    acc=100*ok.mean(),reference=ref,delta_pp=100*(ok.mean()-was.mean()),
                    fixed=(ok&~was).sum(),broken=(~ok&was).sum(),
                    wrong_to_base=((h[mask]<b)&(truth[mask]>=b)).sum()))
        print(out,'session',s,flush=True)
    save(out,'sessions',rows)
    summary=[]
    for group,method in dict.fromkeys((r['group'],r['method']) for r in rows):
        part=[r for r in rows if r['group']==group and r['method']==method and r['session']>0]
        if part:
            summary.append(dict(group=group,method=method,avg=np.mean([r['acc'] for r in part]),
                                final=part[-1]['acc'],delta_avg=np.mean([r['delta_pp'] for r in part])))
    save(out,'summary',summary)
    return rows


def self_test():
    import tempfile
    rng=np.random.default_rng(5)
    def a(*shape):
        return unit(rng.normal(size=shape).astype('f'))
    z=dict(train=a(80,24),train_y=np.repeat(np.arange(10),8),test=a(60,24),
           test_y=np.repeat(np.arange(10),6),text=a(10,24))
    ext=[a(80,49,16),a(60,49,16),a(10,24),a(1,24)]
    with tempfile.TemporaryDirectory() as root:
        tasks=[range(6),range(6,8),range(8,10)]
        rows=run(z,ext,tasks,-1,1,Path(root)/'one')
        assert all(np.isclose(r['delta_pp'],100*(r['fixed']-r['broken'])/r['n']) for r in rows)
        z['text'][8:]*=-1
        z['train'][64:]*=-1
        ext[0][64:]*=-1
        run(z,ext,tasks,-1,1,Path(root)/'two')
        with np.load(Path(root)/'one/s1.npz') as x,np.load(Path(root)/'two/s1.npz') as y:
            assert all(np.array_equal(x[k],y[k]) for k in x.files)
    print('Self-test passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument('--dataset',default='all',choices=['all','cifar100','cub200','miniimagenet'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data-root')
    parser.add_argument('--output',default='output/relation_screen')
    parser.set_defaults(seed=1,backbone='ViT-B/16',batch=32,workers=4,
                        cache_dir='output/representation_cache',rebuild_cache=False)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        raise SystemExit
    from eval_clip_failure import config,features,DatasetManager
    for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
        cfg=config(ds,args)
        dm=DatasetManager(cfg)
        z=features(dm,cfg,args)
        if dm.num_inc_shot!=5 or not all(
                np.array_equal(z[k+'_y'],getattr(dm,k+'_targets')) for k in ('train','test')):
            raise ValueError('Check split and feature order')
        extra=extract(dm,cfg,args)
        for seed in args.seeds:
            folder=Path(args.output)/ds/f'seed_{seed}'
            run(z,extra,dm.class_index_in_task,dm.num_base_shot,seed,folder)
