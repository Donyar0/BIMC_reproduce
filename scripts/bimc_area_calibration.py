"""G0-G6 paired visual attribute calibration. Run from the BiMC root.
G0 is no-ensemble BiMC, G1 is original VT. G2-G4 shrink trace-normalized
spherical log second moments towards pooled, visual- and text-neighbor
base statistics. G5 mixes projectors onto the novel and common base axes.
G6_ORACLE uses all novel training images for visual axes ONLY.
Do not select strengths using test results. Alpha zero is shared as G1.
"""
import bimc_area as area
from bimc_area import bm, np
from pathlib import Path
from itertools import combinations
from datetime import datetime
import argparse
import json
import os
import shutil
import tempfile

GRID = (.25,.5,.75,.9,1.)
ORACLE = 'G6_ORACLE'


def norm(x):
    return area.normalize(np.asarray(x,dtype=np.float64))


def move(rows,a,b):
    """Parallel transport row vectors from tangent plane a to b."""
    a,b = norm(a),norm(b)
    if 1+a@b<1e-7:
        raise ValueError('Antipodal centers')
    return rows-((rows@b)/(1+a@b))[:,None]*(a+b)


def moment(x,z,anchor):
    # Same log and mean convention as bimc_area.axes. No re-centering:
    # re-centering would change the G1 endpoint. Equal trace per class.
    x = norm(x)
    m = norm(x.mean(0))
    c = np.clip(x@m,-1,1)
    u = x-c[:,None]*m
    r = np.linalg.norm(u,axis=1)
    u *= (np.arctan2(r,c)/np.maximum(r,1e-12))[:,None]
    u = move(move(u,m,z),z,anchor)
    s = np.sum(u*u)
    if s<1e-12:
        raise ValueError('Degenerate class features')
    return (u.T@u)/s


def top(C,k):
    if len(C)<=64:
        return np.linalg.eigh(C)[1][:,-k:].T
    # SciPy optional. Warm-start independent of labels or query data.
    try:
        from scipy.sparse.linalg import eigsh, ArpackNoConvergence
    except ImportError:
        return np.linalg.eigh(C)[1][:,-k:].T
    try:
        return eigsh(C,k=k,which='LA',tol=1e-8,
                     v0=np.random.default_rng(17).normal(size=len(C)))[1].T
    except ArpackNoConvergence:
        return np.linalg.eigh(C)[1][:,-k:].T


def common_axes(base_axes,centers,anchor,k):
    a = np.vstack([move(u,z,anchor) for u,z in zip(base_axes,centers)])
    return top(a.T@a,k)


def g5(v,z,h,anchor,alpha):
    # Equal weight per basis direction. A rotation of either bank leaves
    # the projector invariant. h is the pooled base projector's top-k basis.
    if alpha==0:
        return v
    prior = move(h,anchor,z)
    if alpha==1:
        return prior
    mix = np.vstack([np.sqrt(1-alpha)*v,np.sqrt(alpha)*prior])
    return np.linalg.svd(mix,full_matrices=False)[2][:len(v)]


def overlap(A,B):
    return np.clip(((A@B.swapaxes(-1,-2))**2).sum((-1,-2))/A.shape[-2],0,1)


def geometry(A,ref,base_axes,low):
    # Change in low-sharing direction is a retention proxy, not semantic truth.
    k,d = A.shape[1:]
    dots = A.reshape(-1,d)@base_axes.reshape(-1,d).T
    ov = (dots.reshape(len(A),k,len(base_axes),k)**2).sum((1,3))/k
    return dict(ref_overlap=overlap(A,ref),base_overlap=ov.mean(1),
                low_share_retention=np.square(A@low[:,:,None]).sum((1,2)))


def low_axis(V,B):
    x = V@B.reshape(-1,V.shape[-1]).T
    return (np.linalg.eigh(x@x.swapaxes(1,2))[1].swapaxes(1,2)@V)[:,0]


def consistency(history):
    return np.mean([overlap(a,b) for a,b in combinations(history,2)],axis=0)


def preview(root,grid):
    """G5 geometry only. Requires the extracted F1-F6 archive, no images."""
    for ds in area.DATASETS:
        files = sorted((Path(root)/ds).glob('geometry_*.npz'))
        if not files:
            continue
        if len(files)<2:
            raise ValueError('Two or more draws required')
        hist = {a:[] for a in [0.]+list(grid)}
        ref = []
        for f in files:
            with np.load(f) as z:
                b = int(z['base_count'])
                centers = z['centers']
                B,V = np.split(z['visual'].astype(float),[b])
                anchor = norm(centers[:b].mean(0))
                h = common_axes(B,centers[:b],anchor,V.shape[1])
                ref.append(z['full_novel_ORACLE'].astype(float))
                for a in hist:
                    hist[a].append(np.stack([g5(u,p,h,anchor,a)
                                            for u,p in zip(V,centers[b:])]))
        print(ds,'alpha reference_overlap repeat_overlap')
        for a,bank in hist.items():
            print(a,round(float(overlap(np.stack(bank),np.stack(ref)).mean()),5),
                  round(float(consistency(bank).mean()),5),flush=True)


def bank(x,z,k):
    a = [area.axes(u,p,k) for u,p in zip(x,z)]
    if any(len(u)!=k for u in a):
        raise ValueError('Insufficient rank. Check inputs or reduce --rank.')
    return np.stack(a)


def fit(support,z,V,anchor,H,priors,grid):
    k = V.shape[1]
    sample = [moment(x,p,anchor) for x,p in zip(support,z)]
    for name,P in priors.items():
        for a in grid:
            A = np.stack([move(top((1-a)*s+a*(P if P.ndim==2 else P[j]),k),anchor,p)
                          for j,(s,p) in enumerate(zip(sample,z))])
            yield name,a,A
    for a in grid:
        yield 'G5',a,np.stack([g5(v,p,H,anchor,a) for v,p in zip(V,z)])


def run(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c,k = len(names),args.rank
    if not (len(pools)==len(descs)==len(text)==c and b<c and (c-b)%step==0
            and min(map(len,pools[b:]))>=5 and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Invalid class labels, shot count or session split')
    base = bm.unit(np.stack([x.mean(0) for x in pools[:b]]))
    bz = bm.unit((1-beta)*base+beta*text[:b])
    anchor = norm(bz.mean(0))
    B = bank(pools[:b],bz,k)
    H = common_axes(B,bz,anchor,k)
    br = q@bz.T
    bs = br+.25*(area.energy(q,B,k)+area.energy(q,bank(descs[:b],bz,k),k))
    C = np.stack([moment(x,p,anchor) for x,p in zip(pools[:b],bz)])
    pooled = C.mean(0)
    def borrow(W):
        # W uses pre-calibration visual prototypes or the original text blend.
        a = args.temperature*W
        w = np.exp(a-a.max(1,keepdims=True))
        w /= w.sum(1,keepdims=True)
        return (w@C.reshape(b,-1)).reshape(-1,*pooled.shape),w
    pt,wt = borrow(norm(text[b:])@norm(text[:b]).T)
    rows,draws,classes,history = [],[],[],{}
    for rep in range(args.reps):
        print(out.name,'repeat',rep+1,'/',args.reps,flush=True)
        rng = np.random.default_rng(seed+rep)
        pick = np.stack([rng.choice(len(x),5,replace=False) for x in pools[b:]])
        support = [p[i] for p,i in zip(pools[b:],pick)]
        mu = bm.unit(np.stack([x.mean(0) for x in support]))
        z = bm.unit((1-beta)*bm.calibrate(mu,base,lam,tau)+beta*text[b:])
        V,T = bank(support,z,k),bank(descs[b:],z,k)
        low = low_axis(V,B)
        pv,wv = borrow(mu@base.T)
        priors = dict(G2=pooled,G3=pv,G4=pt)
        slices = [slice(j,j+step) for j in range(0,c-b,step)]
        raw = np.column_stack([q@z[s].T for s in slices])
        te = np.column_stack([area.energy(q,T[s],k) for s in slices])
        def methods():
            yield 'G0',0.,None
            yield 'G1',0.,V
            yield from fit(support,z,V,anchor,H,priors,args.alphas)
            # Only this branch receives additional novel training images.
            yield ORACLE,0.,bank(pools[b:],z,k)
        predictions,axes,baseline = {},{},{}
        for name,a,A in methods():
            tag = name if not a else name+'_'+str(a)
            if A is None:
                scores = np.column_stack([br,raw])
            else:
                ve = np.column_stack([area.energy(q,A[s],k) for s in slices])
                scores = np.column_stack([bs,raw+.25*(ve+te)])
                axes[tag] = A.astype('f')
                history.setdefault(tag,[]).append(axes[tag])
            if not np.isfinite(scores).all():
                raise ValueError('Invalid scores '+tag)
            for session,end in enumerate(range(b,c+1,step)):
                mask = y<end
                labels = y[mask]
                pred = scores[mask,:end].argmax(1)
                hit = pred==labels
                if name=='G1':
                    baseline[end] = hit
                base_mask = labels<b
                def mean(x):
                    return 100*x.mean() if x.size else ''
                row = dict(repeat=rep,method=name,alpha=a,tag=tag,privileged=int(name==ORACLE),
                           session=session,acc=mean(hit),base=mean(hit[base_mask]),
                           novel=mean(hit[~base_mask]),base_to_novel=mean(pred[base_mask]>=b),
                           novel_to_base=mean(pred[~base_mask]<b))
                rows.append(row)
                if end==c:
                    predictions[tag] = pred.astype('i')
                    draws.append(dict(row))
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=pick,y=y,visual_weights=wv,
                            text_weights=wt,**predictions,**{'axis_'+m:v for m,v in axes.items()})
        # Full-data reference is used below for analysis only.
        for r in draws:
            if r['repeat']!=rep:
                continue
            tag = r['tag']
            hit = predictions[tag]==y
            r.update(fixed_vs_G1=int((hit&~baseline[c]).sum()),lost_vs_G1=int((~hit&baseline[c]).sum()))
            if tag=='G0':
                continue
            met = geometry(axes[tag].astype(float),axes[ORACLE].astype(float),B,low)
            for j in range(c-b):
                classes.append(dict(repeat=rep,tag=tag,class_id=b+j,name=names[b+j],
                               acc=100*hit[y==b+j].mean(),**{key:v[j] for key,v in met.items()}))
            r.update({key:v.mean() for key,v in met.items()})
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'classes.csv',classes)
    # All paired metrics compare identical support draws. Stability in deployed coordinates.
    summary = []
    def values(tag,key):
        return np.array([r[key] for r in draws if r['tag']==tag],float)
    for tag in predictions:
        acc = values(tag,'acc')
        delta = acc-values('G1','acc')
        first = next(r for r in draws if r['tag']==tag)
        row = dict(tag=tag,method=first['method'],alpha=first['alpha'],privileged=first['privileged'],
                   avg=np.mean([r['acc'] for r in rows if r['tag']==tag]),final=acc.mean(),
                   delta_G0=(acc-values('G0','acc')).mean(),delta_G1=delta.mean(),
                   sd_delta_G1=delta.std(),wins_G1=int((delta>0).sum()))
        for key in ('base','novel','base_to_novel','novel_to_base','fixed_vs_G1','lost_vs_G1',
                    'ref_overlap','base_overlap','low_share_retention'):
            row[key] = values(tag,key).mean() if key in first else ''
        row['repeat_overlap'] = consistency(history[tag]).mean() if tag in history else ''
        summary.append(row)
        print(out.name,tag,'Final %.3f Avg %.3f Novel %.3f vs G1 %+.3f'%(
              row['final'],row['avg'],row['novel'],row['delta_G1']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary


def test():
    import bimc_area_diagnostics as diag
    rng = np.random.default_rng(13)
    def x(n):
        return bm.unit(rng.normal(size=(n,32)).astype('f'))
    args = argparse.Namespace(rank=2,alphas=GRID,temperature=16.,reps=2)
    inputs = (args,[x(16) for _ in range(8)],4,list('abcdefgh'),x(8),x(80),np.arange(80)%8,
              .65,.1,16,1,[x(8) for _ in range(8)],.5,2)
    for d in [32,128]:
        f = norm(rng.normal(size=(5,d)))
        z,h = norm(rng.normal(size=(2,d)))
        C = moment(f,z,h)
        assert np.isclose(np.trace(C),1)
        a = move(top(C,2),h,z)
        assert np.isclose(overlap(a,area.axes(f,z,2)),1)
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        diag.experiment(out,*inputs)
        results = run(out,*inputs)
        assert len(results)==3+4*len(GRID)
        for i in range(2):
            with np.load(out/('pred_%d.npz'%i)) as old,np.load(out/('rep_%02d.npz'%i)) as new:
                for key,m in [('G0','M0'),('G1','VT'),(ORACLE,diag.ORACLE)]:
                    np.testing.assert_array_equal(new[key],old[m])
                for p in ('visual_weights','text_weights'):
                    np.testing.assert_allclose(new[p].sum(1),1,atol=1e-6)
                for name in new.files:
                    if name.startswith('axis_'):
                        A = new[name]
                        assert np.allclose(A@A.swapaxes(-1,-2),np.eye(2),atol=2e-5)
    print('Self-test passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--rank',type=int,default=2)
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--alphas',nargs='+',type=float,default=GRID)
    p.add_argument('--temperature',type=float,default=16.,help='inverse temperature for G3/G4')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--preview',help='Extracted F1-F6 root, G5 geometry only')
    args = p.parse_args()
    if args.self_test:
        test()
        return
    if (args.reps<2 or not 1<=args.rank<=4 or not all(0<a<=1 for a in args.alphas)
            or len(set(args.alphas))!=len(args.alphas) or not 0<args.temperature<1e4):
        p.error('Require reps>=2, rank 1..4, unique alphas in (0,1] and positive inverse temperature')
    if args.preview:
        preview(args.preview,args.alphas)
        return
    os.chdir(bm.REPO)
    from main import setup_cfg
    root = Path('output')/datetime.now().strftime('bimc_area_calibration_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output:',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(args),indent=2))
    for f in (__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    combined = []
    for ds in area.DATASETS if args.dataset=='all' else [args.dataset]:
        out = root/ds
        out.mkdir()
        cfg = setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg).DATASET
        prompts = bm.description_path(cfg.GPT_PATH,out)
        summary = run(out,args,*bm.encode(ds,args,out,prompts))
        combined.extend(dict(dataset=ds,**r) for r in summary)
        bm.write(root/'all_results.csv',combined)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)


if __name__=='__main__':
    main()
