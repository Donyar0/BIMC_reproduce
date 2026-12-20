"""AREA-inspired PGA ablation on the no-ensemble BiMC matching baseline.
Run python scripts/bimc_area.py --dataset all --reps 10 from the repo root.
No trained AREA scorer, task router or replay. Feature extraction is offline
as in bimc_matching. Only selected supports and class descriptions enter
each novel bank. All scoring is independent across queries and sessions.
"""
import bimc_matching as bm  # sets BLAS threads before numpy import
import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np

METHODS = ('M0', 'V', 'T', 'VT', 'joint', 'wrong_text')
DATASETS = ('cub200', 'cifar100', 'miniimagenet')


def normalize(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-10) or not np.isfinite(n).all():
        raise ValueError('Non-finite or zero feature/mean')
    return x / n


def axes(x, center, k):
    """Spherical log at modality mean, PCA, then parallel transport to BiMC center."""
    x = normalize(np.asarray(x, dtype=np.float64))
    mu = normalize(x.mean(0))
    c = np.clip(x @ mu, -1., 1.)
    tangent = x - c[:, None]*mu
    n = np.linalg.norm(tangent, axis=1)
    tangent *= (np.arctan2(n, c) / np.maximum(n, 1e-12))[:, None]
    # Avoid forming a 512 x 512 covariance matrix for each base class.
    _, s, vh = np.linalg.svd(tangent, full_matrices=False)
    r = min(k, int((s > max(1e-7, s[0]*1e-6)).sum()))
    a = vh[:r]
    center = normalize(center.astype(np.float64))
    denom = 1. + mu @ center
    if denom < 1e-7:
        raise ValueError('Antipodal means: ambiguous transport')
    return a - ((a @ center)/denom)[:, None]*(mu+center)


def shared(v, t, k):
    # Top directions of (P_visual + P_text)/2. No axis index/sign alignment needed.
    if not len(v) or not len(t):
        return v if len(v) else t
    _, s, vh = np.linalg.svd(np.vstack((v,t)), full_matrices=False)
    return vh[:min(k, int((s > 1e-7).sum()))]


def energy(q, banks, k):
    # Rows of each basis are orthonormal. Missing directions contribute zero.
    a = np.stack([np.pad(u, ((0,k-len(u)),(0,0))) for u in banks]).astype('f')
    p = q @ a.reshape(-1, q.shape[1]).T
    return (p*p).reshape(len(q), len(a), k).sum(2)


def block(q, images, desc, centers, k, strength):
    """One arriving task. Negative control permutes descriptions only within it."""
    if len(images) < 2:
        raise ValueError('wrong_text control requires at least two classes per task')
    vs, ts, joint, wrong, stats = [], [], [], [], []
    for i, (x,d,z) in enumerate(zip(images,desc,centers)):
        v,t = axes(x,z,k), axes(d,z,k)
        fake = axes(desc[(i+1) % len(desc)],z,k)
        vs.append(v)
        ts.append(t)
        joint.append(shared(v,t,k))
        wrong.append(shared(v,fake,k))
        stats.append(dict(visual_rank=len(v), text_rank=len(t),
                          overlap=float(np.square(v@t.T).sum()/max(1,min(len(v),len(t))))))
    raw = q @ centers.T
    ev,et = energy(q,vs,k),energy(q,ts,k)
    # -0.5 * squared distance to the affine tangent subspace, plus 1
    # for unit features at strength=1. Zero strength reproduces M0.
    scale = .5*strength
    scores = dict(M0=raw, V=raw+scale*ev, T=raw+scale*et,
                  VT=raw+scale*(ev+et)/2,
                  joint=raw+scale*energy(q,joint,k),
                  wrong_text=raw+scale*energy(q,wrong,k))
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError('Non-finite classification scores')
    return scores, stats


def evaluate(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c = len(names)
    if not (len(pools)==len(descs)==len(text)==c and c>b and (c-b)%step==0
            and min(map(len,pools[b:]))>=5 and min(map(len,descs))>0
            and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Invalid class order, shots, descriptions or labels')
    base = bm.unit(np.stack([x.mean(0) for x in pools[:b]]))
    def centers(v,t):
        return bm.unit((1-beta)*v+beta*t)
    base_scores, base_stats = block(q,pools[:b],descs[:b],centers(base,text[:b]),
                                    args.rank,args.strength)
    bm.write(out/'base_axes.csv',[dict(class_id=i,name=names[i],**r)
                                  for i,r in enumerate(base_stats)])
    rows, classes = [], []
    for rep in range(args.reps):
        rng = np.random.default_rng(seed+rep)
        parts = {m:[base_scores[m]] for m in METHODS}
        for session,end in enumerate(range(b,c+1,step)):
            if session:
                start = end-step
                picks = [rng.choice(len(x),5,replace=False) for x in pools[start:end]]
                support = [x[p] for x,p in zip(pools[start:end],picks)]
                v = bm.unit(np.stack([x.mean(0) for x in support]))
                z = centers(bm.calibrate(v,base,lam,tau),text[start:end])
                chunk, stats = block(q,support,descs[start:end],z,args.rank,args.strength)
                for m in METHODS:
                    parts[m].append(chunk[m])
                for j,r in enumerate(stats):
                    classes.append(dict(repeat=rep,session=session,class_id=start+j,
                        name=names[start+j],support_indices=' '.join(map(str,picks[j])),**r))
            seen = y<end
            labels = y[seen]
            masks = dict(all=labels>=0,base=labels<b)
            if session:
                masks.update(novel=labels>=b,old=labels<end-step,current=labels>=end-step)
            predictions = {}
            for m in METHODS:
                scores = np.column_stack(parts[m])[seen]
                pred,true,rival = bm.measure(scores,labels)
                predictions[m] = pred
                hit = pred==labels
                ref = predictions['M0']==labels
                for group,mask in masks.items():
                    err = ''
                    if session:
                        if group=='base': err = (pred[mask]>=b).mean()*100
                        if group=='novel': err = (pred[mask]<b).mean()*100
                        if group=='current': err = (pred[mask]<end-step).mean()*100
                        if group=='old': err = (pred[mask]>=end-step).mean()*100
                    rows.append(dict(repeat=rep,session=session,method=m,group=group,
                        n=int(mask.sum()),accuracy=100*hit[mask].mean(),
                        fixed=int((mask&hit&~ref).sum()),lost=int((mask&~hit&ref).sum()),
                        margin=float((true-rival)[mask].mean()),cross_group_error_pct=err))
            if end==c:
                np.savez_compressed(out/('pred_%d.npz'%rep),y=labels,**predictions)
        print(out.name,'repeat',rep+1,'/',args.reps,flush=True)
    bm.write(out/'sessions.csv',rows)
    bm.write(out/'novel_axes.csv',classes)
    def last(m,g='all',field='accuracy'):
        return np.array([r[field] for r in rows if r['session']==(c-b)//step
                         and r['method']==m and r['group']==g])
    summary = []
    for m in METHODS:
        acc = last(m)
        delta = acc-last('M0')
        avg = np.mean([r['accuracy'] for r in rows if r['method']==m and r['group']=='all'])
        summary.append(dict(method=m,avg=avg,final=acc.mean(),base=last(m,'base').mean(),
            novel=last(m,'novel').mean(),delta_pp=delta.mean(),sd_delta=delta.std(),
            wins=int((delta>0).sum()),fixed=last(m,field='fixed').mean(),
            lost=last(m,field='lost').mean(),base_to_novel=last(m,'base','cross_group_error_pct').mean(),
            novel_to_base=last(m,'novel','cross_group_error_pct').mean()))
        print('%s Avg %.3f Final %.3f Delta %+.3f'%(m,avg,acc.mean(),delta.mean()),flush=True)
    bm.write(out/'summary.csv',summary)
    contrasts = []
    for other in ('M0','V','T','VT','wrong_text'):
        for group in ('all','base','novel'):
            d = last('joint',group)-last(other,group)
            contrasts.append(dict(contrast='joint-'+other,group=group,delta_pp=d.mean(),
                                  sd=d.std(),wins=int((d>0).sum()),reps=args.reps))
    bm.write(out/'paired.csv',contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=DATASETS+('all',),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--rank',type=int,default=2)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if not 1<=args.rank<=4 or args.reps<1 or not 0<=args.strength<=1:
        p.error('Require rank 1..4, positive reps and strength in [0,1]')
    if args.self_test:
        self_test()
        return
    os.chdir(bm.REPO)
    from main import setup_cfg
    root = Path('output')/datetime.now().strftime('bimc_area_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output:',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(args),indent=2))
    for f in (__file__,bm.__file__):
        shutil.copy2(f,root)
    for ds in DATASETS if args.dataset=='all' else [args.dataset]:
        out = root/ds
        out.mkdir()
        cfg = setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg).DATASET
        prompts = bm.description_path(cfg.GPT_PATH,out)
        evaluate(out,args,*bm.encode(ds,args,out,prompts))
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)


def self_test():
    import tempfile
    import csv
    rng = np.random.default_rng(42)
    def sample(n):
        return bm.unit(rng.normal(size=(n,16)).astype('f'))
    q = sample(40)
    x,d = [sample(9) for _ in range(8)], [sample(6) for _ in range(8)]
    t = sample(8)
    z = t[0]
    a = axes(x[0],z,2)
    assert np.allclose(a@z,0,atol=1e-6) and np.allclose(a@a.T,np.eye(2))
    assert not len(axes(x[0][:1],z,2))
    assert np.allclose(energy(q,[a],2),energy(q,[-a[::-1]],2))
    y = np.arange(40)%8
    opts = argparse.Namespace(rank=2,strength=0.,reps=2)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        evaluate(out,opts,x,4,list('abcdefgh'),t,q,y,.65,.1,16,1,d,.5,2)
        for rep in range(2):
            with np.load(out/('pred_%d.npz'%rep)) as zf:
                assert all(np.array_equal(zf[m],zf['M0']) for m in METHODS)
        opts.strength = 1.
        evaluate(out,opts,x,4,list('abcdefgh'),t,q,y,.65,.1,16,1,d,.5,2)
        with (out/'sessions.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==2*len(METHODS)*(2+5*2)
        for rep in range(2):
            r = np.random.default_rng(1+rep)
            supports = [u[r.choice(len(u),5,replace=False)] for u in x[4:]]
            base = bm.unit(np.stack([u.mean(0) for u in x[:4]]))
            variants,_ = bm.build(base,supports,t,d,.5,.1,16,.02)
            v,txt = variants['M0']
            with np.load(out/('pred_%d.npz'%rep)) as pred:
                assert np.array_equal(pred['M0'],(q@bm.unit(.35*v+.65*txt).T).argmax(1))
    print('Self-test passed')


if __name__=='__main__':
    main()
