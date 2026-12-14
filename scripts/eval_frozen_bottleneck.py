"""Paired final-session diagnostic. Not a sequential method or a test-set oracle.
Default uses the same frozen features as E8, all base supports, nested novel
draws, and an all-shot counterfactual. A successful probe shows decodability
under its supervision, not sufficiency without labels. Failure is inconclusive.
Run from repository root with OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1.
"""
import argparse
from datetime import datetime
from pathlib import Path
import json
import numpy as np
from eval_subspace_e8 import save, span, unit

SHOTS=(1,2,5,10,20)


def standard(a):
    return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-8)


def sufficient(x,groups):
    # Equal total weight for each class, independent of its number of shots.
    ids=np.concatenate(groups)
    counts=np.array(list(map(len,groups)))
    a=x[ids].astype('d')
    means=np.add.reduceat(a,np.r_[0,counts.cumsum()[:-1]],axis=0)/counts[:,None]
    a/=np.repeat(np.sqrt(counts),counts)[:,None]
    return means,a.T@a


def ridge(base,other,test,reg):
    means=np.vstack([base[0],other[0]])
    center=means.mean(0)
    g=base[1]+other[1]-len(means)*np.outer(center,center)
    g.flat[::len(g)+1]+=reg
    weights=np.linalg.solve(g,(means-center).T).astype('f')
    return (test-center.astype('f'))@weights


def evaluate(x,ty,q,y,t,b,out,args):
    c=len(t)
    groups=[np.flatnonzero(ty==i) for i in range(c)]
    if min(map(len,groups[b:]))<20 or not np.array_equal(np.unique(y),np.arange(c)):
        raise ValueError('Check class counts')
    txt=q@t.T
    v,_=span(t)
    base_proto=np.stack([x[i].mean(0) for i in groups[:b]])
    rng=np.random.default_rng(args.seed)
    # Fixed random ReLU map, same for every support and all-shot setting.
    w=rng.standard_normal((x.shape[1],512)).astype('f')
    nonlinear=lambda a:unit(np.maximum(a@w,0))
    probes={'ridge':(x,q),'relu_ridge':(nonlinear(x),nonlinear(q))}
    fixed={m:sufficient(a,groups[:b]) for m,(a,_) in probes.items()}

    def predict(novel):
        proto=np.vstack([base_proto,np.stack([x[i].mean(0) for i in novel])])
        visual=q@unit(proto).T
        scores={'visual':visual,'equal':txt+visual,'scaled':standard(txt)+standard(visual),
                'text75':3*txt+visual,'visual75':txt+3*visual,
                'span':unit(q@v)@unit(proto@v).T}
        for m,(a,h) in probes.items():
            scores[m]=ridge(fixed[m],sufficient(a,novel),h,args.reg)
        if not all(np.isfinite(a).all() for a in scores.values()):
            raise ValueError('Non-finite scores')
        return {m:s.argmax(1).astype('int16') for m,s in scores.items()}

    zero=txt.argmax(1).astype('int16')
    full=predict(groups[b:])
    rows,paired,draws=[],[],[]
    masks={'base':y<b,'incremental':y>=b,'all':y>=0}
    saved={'labels':y,'zero':zero,**{'all_'+m:p for m,p in full.items()}}
    pending={'five_'+m:[] for m in full}
    def report(rep,k,method,pred):
        for group,sel in masks.items():
            truth=y[sel]
            ok=pred[sel]==truth
            was=zero[sel]==truth
            rows.append(dict(repeat=rep,shot=k,method=method,group=group,n=len(ok),
                acc=ok.mean()*100,fixed=int((ok&~was).sum()),broken=int((~ok&was).sum()),
                delta_pp=(ok.mean()-was.mean())*100,
                wrong_group_pct=100*np.mean((pred[sel]<b)!=(truth<b))))
    report(-1,0,'zero',zero)
    for m,p in full.items():
        report(-1,'all',m,p)
    for rep in range(args.repeats):
        if rep==0:
            # Match eval_bimc_what_fails, including RNG consumption on the base split.
            legacy=np.random.RandomState(args.seed)
            if args.base_shot!=-1:
                for a in groups[:b]:
                    legacy.choice(a,args.base_shot,replace=False)
            draw=np.stack([legacy.permutation(a)[:20] for a in groups[b:]])
        else:
            draw=np.stack([rng.permutation(a)[:20] for a in groups[b:]])
        draws.append(draw)
        for k in SHOTS:
            pred=predict(draw[:,:k])
            for m,p in pred.items():
                report(rep,k,m,p)
            if k!=5:
                continue
            for m,p in pred.items():
                pending['five_'+m].append(p)
            for group,sel in masks.items():
                ref=pred['equal'][sel]==y[sel]
                more=full['equal'][sel]==y[sel]
                for m,p in pred.items():
                    change=p[sel]==y[sel]
                    both=full[m][sel]==y[sel]
                    errors=~ref
                    paired.append(dict(repeat=rep,group=group,alternative=m,
                        baseline_errors=int(errors.sum()),
                        change_only=int((errors&change&~more).sum()),
                        more_only=int((errors&~change&more).sum()),
                        either_works=int((errors&change&more).sum()),
                        neither=int((errors&~change&~more).sum()),
                        rescued_by_joint_only=int((errors&~change&~more&both).sum()),
                        broken_by_change=int((ref&~change).sum()),broken_by_more=int((ref&~more).sum()),
                        net_change_pp=100*(change.mean()-ref.mean()),
                        net_more_pp=100*(more.mean()-ref.mean()),
                        more_after_change_pp=100*(both.mean()-change.mean())))
        print(out.name,rep+1,flush=True)
    save(out,'metrics',rows)
    save(out,'paired',paired)
    np.savez_compressed(out/'predictions.npz',**saved,**pending,draws=draws)
    summary=[]
    for k,m,g in dict.fromkeys((r['shot'],r['method'],r['group']) for r in rows):
        block=[r for r in rows if (r['shot'],r['method'],r['group'])==(k,m,g)]
        row=dict(shot=k,method=m,group=g,n=block[0]['n'])
        for field in ('acc','delta_pp','fixed','broken','wrong_group_pct'):
            a=[r[field] for r in block]
            row[field]=np.mean(a)
            row[field+'_sd']=np.std(a,ddof=1) if len(a)>1 else None
        summary.append(row)
    save(out,'summary',summary)
    return paired


def run(ds,out,args):
    from eval_clip_failure import config,features,DatasetManager
    cfg=config(ds,args)
    dm=DatasetManager(cfg)
    z=features(dm,cfg,args)
    assert np.array_equal(z['train_y'],dm.train_targets)
    assert np.array_equal(z['test_y'],dm.test_targets)
    b=len(dm.class_index_in_task[0])
    args.base_shot=int(dm.num_base_shot)
    assert args.base_shot==-1 or np.all(np.bincount(z["train_y"])[:b]==args.base_shot)
    assert dm.num_inc_shot==5 and np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(z['text'])))
    folder=out/ds
    folder.mkdir()
    (folder/'metadata.json').write_text(json.dumps(dict(base=b,names=list(dm.class_names),
        counts=np.bincount(z['train_y']).tolist(),args=vars(args)),default=str))
    evaluate(z['train'],z['train_y'],z['test'],z['test_y'],z['text'],b,folder,args)


def check(args):
    from tempfile import TemporaryDirectory
    rng=np.random.default_rng(7)
    t=unit(rng.normal(size=(8,32))).astype('f')
    y=np.repeat(np.arange(8),25)
    x=unit(t[y]+rng.normal(size=(len(y),32))*.25).astype('f')
    args.repeats=2
    args.base_shot=-1
    with TemporaryDirectory() as d:
        rows=evaluate(x,y,t,np.arange(8),t,4,Path(d),args)
        for r in rows:
            assert r['baseline_errors']==sum(r[k] for k in ('change_only','more_only','either_works','neither'))
        with np.load(Path(d)/'predictions.npz') as a:
            assert a['five_ridge'].shape==(2,8)
            assert np.all(y[a['draws']]==np.arange(4,8)[None,:,None])
            assert np.all(a['zero']==np.arange(8))
    print('Self-test passed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--dataset',default='all',choices=['all','cifar100','cub200','miniimagenet'])
    p.add_argument('--cache-dir',default='output/representation_cache')
    p.add_argument('--output',default='output/frozen_bottleneck')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--reg',type=float,default=1.)
    for key,value in dict(repeats=30,seed=1,batch=32,workers=4).items():
        p.add_argument('--'+key,type=int,default=value)
    p.set_defaults(data_root=None,backbone='ViT-B/16',rebuild_cache=False)
    args=p.parse_args()
    if args.self_test:
        check(args)
    else:
        if args.reg<=0 or args.repeats<2:
            p.error('Use a positive penalty and at least two draws')
        out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True)
        for ds in (['cifar100','cub200','miniimagenet'] if args.dataset=='all' else [args.dataset]):
            run(ds,out,args)
