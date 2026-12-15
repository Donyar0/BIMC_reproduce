"""Systematic confusion audit. Frozen CLIP; no test-based fitting.
Full-shot is an offline control, not a FSCIL result.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import numpy as np


def audit(scores, y, end, rng, trials=100):
    ids = np.flatnonzero(y < end)
    yy = y[ids]
    s = scores[ids, :end]
    pred = s.argmax(1)
    cm = np.bincount(yy * end + pred, minlength=end*end).reshape(end,end)
    counts = cm.sum(1)
    assert np.all(counts > 0)
    err = cm.copy()
    np.fill_diagonal(err, 0)
    margins = np.stack([(s[yy==i, i,None]-s[yy==i]).mean(0) for i in range(end)])
    rows = []
    for i, e in enumerate(err):
        n = int(e.sum())
        if not n:
            continue
        # Conditional uniform-error null, matched error count and candidate count.
        null = rng.multinomial(n, np.ones(end-1)/(end-1), size=trials)
        order = np.sort(e)[::-1]
        row = dict(class_id=i, errors=n, samples=int(counts[i]))
        for k in (1,3,5):
            kk = min(k,end-1)
            obs = order[:kk].sum()/n
            sim = np.sort(null,axis=1)[:,-kk:].sum(1)/n
            row.update({f'ec{k}':float(obs),f'null_ec{k}':float(sim.mean()),
                        f'excess_ec{k}':float(obs-sim.mean())})
        rows.append(row)
    return cm, margins, ids, pred, rows


def compare(a,b,k=3):
    # Compare only common candidates, and only rows with >=k nonzero errors.
    n=min(len(a),len(b))
    vals=[]
    for i in range(n):
        x=a[i,:n].copy(); z=b[i,:n].copy()
        x[i]=z[i]=0
        if min(np.count_nonzero(x),np.count_nonzero(z))<k:
            continue
        # Exclude ambiguous ties at the cutoff.
        sx=np.sort(x); sz=np.sort(z)
        if sx[-k]==sx[-k-1] or sz[-k]==sz[-k-1]:
            continue
        u=set(np.argsort(x)[-k:]); v=set(np.argsort(z)[-k:])
        vals.append(len(u&v)/len(u|v))
    return dict(jaccard=float(np.mean(vals)) if vals else None, eligible_classes=len(vals))


def self_test():
    y=np.repeat(np.arange(4),10)
    s=np.eye(4)[y].copy()
    s[:6,1]=2
    cm,m,ids,p,r=audit(s,y,4,np.random.default_rng(1))
    assert cm[0,1]==6 and cm[0,0]==4 and r[0]['ec1']==1
    assert m[0,1]<0 and len(ids)==40
    assert compare(cm,cm,1)['jaccard']==1
    cm2,*_=audit(s,y,2,np.random.default_rng(1))
    assert cm2.sum()==20
    print('Synthetic audit: PASS')


def run(dataset,args):
    import torch
    from eval_clip_failure import config,features,write_csv,unit,PROMPT
    from datasets.data_manager import DatasetManager
    cfg=config(dataset,args); dm=DatasetManager(cfg)
    tasks=[np.asarray(t) for t in dm.class_index_in_task]
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    ends=np.cumsum(expected); base=expected[0]; c=int(ends[-1])
    assert [len(t) for t in tasks]==expected
    assert np.array_equal(np.concatenate(tasks),np.arange(c))
    assert dm.num_inc_shot==5
    if dataset=='miniimagenet':
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                r=csv.reader(f); next(r)
                return list(dict.fromkeys(row[1] for row in r))
        assert order('train')==order('test'), 'Class mapping mismatch'
    z=features(dm,cfg,args)
    y=z['test_y']; ty=z['train_y']
    assert np.array_equal(y,dm.test_targets) and np.array_equal(ty,dm.train_targets)
    assert np.array_equal(np.unique(y),np.arange(c)) and np.array_equal(np.unique(ty),np.arange(c))
    train=unit(z['train']); test=unit(z['test']); text=unit(z['text'])
    q=torch.from_numpy(test).to(args.device)
    def score(bank):
        return (q@torch.from_numpy(bank).to(args.device).T).cpu().numpy()
    ts=score(text)
    out=Path(args.output)/dataset/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    names=list(dm.class_names)
    meta=dict(args=vars(args),dataset=dataset,class_names=names,session_ends=ends.tolist(),
              prompt=PROMPT,complete=False,note='Frozen prototypes, future candidates masked. Full-shot offline control. Uniform null is descriptive, not a causal test. Fusion is a fixed score baseline, not BiMC ensemble.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    summary=[]; classes=[]; pairs=[]; persistence=[]; matrices={}; artifacts={}
    def evaluate(method,seed,shot,s,bank=None):
        tag=f'{method}_seed{seed}_shot{shot}'
        for session,end in enumerate(ends):
            end=int(end)
            cm,m,ids,p,rows=audit(s,y,end,np.random.default_rng(1234+session),args.null_trials)
            key=f'{tag}_s{session}'
            matrices[method,seed,shot,session]=cm
            artifacts[key+'_cm']=cm; artifacts[key+'_margin']=m
            artifacts[key+'_pred']=p; artifacts[key+'_ids']=ids
            count=cm.sum(1); rates=cm/count[:,None]
            ctx=dict(method=method,seed=seed,shot=shot,session=session)
            summary.append(dict(**ctx,accuracy=100*np.trace(cm)/cm.sum(),
                novel_to_base=float(cm[base:,:base].sum()/count[base:].sum()) if end>base else None,
                base_to_novel=float(cm[:base,base:].sum()/count[:base].sum()),
                **{f'mean_{k}':float(np.mean([r[k] for r in rows])) if rows else None
                   for k in ('ec1','ec3','ec5','excess_ec1','excess_ec3','excess_ec5')}))
            for r in rows:
                classes.append(dict(**ctx,**r,class_name=names[r['class_id']]))
            for i,j in zip(*np.where((cm>0)&~np.eye(end,dtype=bool))):
                pairs.append(dict(**ctx,source=int(i),target=int(j),source_name=names[i],target_name=names[j],
                    errors=int(cm[i,j]),rate=float(rates[i,j]),reverse_rate=float(rates[j,i]),
                    asymmetry=float(rates[i,j]-rates[j,i]),margin=float(m[i,j]),
                    text_cos=float(text[i]@text[j]),
                    visual_cos=float(bank[i]@bank[j]) if bank is not None else None,
                    cross_cos=float(bank[i]@text[j]) if bank is not None else None,
                    reverse_cross_cos=float(bank[j]@text[i]) if bank is not None else None,
                    source_base=int(i<base),target_base=int(j<base)))
        print(dataset,tag,'final',summary[-1]['accuracy'],flush=True)
    evaluate('text',-1,0,ts)
    for seed in range(args.seed,args.seed+args.repeats):
        rng=np.random.RandomState(seed)
        picked=[]
        for i in range(c):
            ids=np.flatnonzero(ty==i)
            assert len(ids)>=5
            picked.append(ids if i<base else rng.choice(ids,5,replace=False))
            artifacts[f'seed{seed}_class{i}_support']=picked[-1]
        for shot in (5,-1):
            if shot==-1 and seed!=args.seed:continue
            bank=unit(np.stack([train[idx if shot==5 else np.flatnonzero(ty==i)].mean(0)
                                for i,idx in enumerate(picked)]))
            vs=score(bank)
            evaluate('visual',seed,shot,vs,bank)
            evaluate('fusion',seed,shot,args.alpha*ts+(1-args.alpha)*vs,bank)
    for (method,seed,shot,s),cm in matrices.items():
        ctx=dict(method=method,seed=seed,shot=shot,session=s)
        refs=[('previous', (method,seed,shot,s-1)),
              ('zero_shot',('text',-1,0,s))]
        if shot==5:
            refs.append(('full_shot',(method,args.seed,-1,s)))
            refs.extend(('other_seed',(method,r,shot,s)) for r in range(args.seed,seed))
        for kind,key in refs:
            if key not in matrices or key==(method,seed,shot,s):continue
            for k in (1,3):
                persistence.append(dict(**ctx,comparison=kind,reference_seed=key[1],k=k,
                                        **compare(cm,matrices[key],k)))
    for name,rows in [('session_metrics',summary),('class_concentration',classes),
                      ('confusion_pairs',pairs),('persistence',persistence)]:
        write_csv(out/(name+'.csv'),rows)
    np.savez_compressed(out/'audit_arrays.npz',labels=y,**artifacts)
    meta['complete']=True
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('DONE',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    datasets=('cifar100','cub200','miniimagenet')
    p.add_argument('--dataset',choices=(*datasets,'all'),default='cub200')
    p.add_argument('--data-root'); p.add_argument('--device',default='cuda:0')
    p.add_argument('--backbone',default='ViT-B/16',choices=['ViT-B/16'])
    p.add_argument('--batch',type=int,default=64); p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--alpha',type=float,default=.5); p.add_argument('--null-trials',type=int,default=100)
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--output',default='output/systematic_misalignment')
    p.add_argument('--rebuild-cache',action='store_true'); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    else:
        if min(a.repeats,a.batch,a.null_trials)<1 or a.seed<0 or not 0<=a.alpha<=1:p.error('Invalid arguments')
        if a.dataset=='all' and a.data_root:p.error('Use one dataset with --data-root')
        for d in datasets if a.dataset=='all' else [a.dataset]:run(d,a)
