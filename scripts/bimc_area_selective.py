"""Paired H1-H3 classification experiments on the BiMC G1/G4 protocol.
Run python scripts/bimc_area_selective.py from repo root. Rank=2, 5-shot.
No test-time selection or oracle input. See generated README.txt for estimands.
"""
import bimc_area_calibration as cal
from bimc_area_calibration import area,bm,np,norm,move
from pathlib import Path
from datetime import datetime
import argparse
import os
import json
import shutil
import tempfile

NOTES = """H1 splits each NOVEL visual plane into high and low base-sharing
axes in a common tangent plane. These are relative directions, not ground-truth
shared/private semantics. The split is computed separately for G1 and G4.
high and low keep one visual axis, half uses half of the original two-axis
visual score (expected score of a uniformly random single direction).
none removes novel visual energy. Base VT scores and novel text stay fixed.
H2 uses G1 directions. update_high preserves low exactly and optimizes its
orthogonal complement for the G4 matrix. update_low preserves high. Both
have rank 2. G1 updates neither, G4 updates both. random_fixed preserves a
random unit direction inside G1. Direction retention is projection energy.
H3 changes only assignment of the G4 text weight vector to base moments.
wrong reverses base similarity ranks; random permutations preserve weight
concentration. G2 uses uniform weights. G3 uses visual prototype similarity.
Random trials are scored separately and then metrics are averaged, no ensemble.
G0 is original no-ensemble BiMC. All other methods fix base VT and text.
Stats are percent or percentage points. Avg includes session 0. Final base
and novel refer to initial and all incremental classes, respectively.
paired.csv includes final changes and wins across support draws. In the
random contrasts fixed/lost are averaged over independent random trials.
Final-only per-class results, sample support indices, weights, predictions,
and axes are included. Only five images per novel class enter the methods.
The offline encoder precomputes the training pool solely for paired sampling.
Do not tune on test labels. Compare with G0 as well as G1/G4.
"""


def split(V,B):
    # V and B already in the same tangent plane. Return low then high.
    y = V@B.reshape(-1,V.shape[-1]).T
    val,rot = np.linalg.eigh(y@y.swapaxes(1,2)/len(B))
    return rot.swapaxes(1,2)@V,val


def constrained(C,u):
    # Exact constrained Rayleigh maximizer in u-perp. Keep u unchanged.
    d = C@u
    restricted = C-np.outer(d,u)-np.outer(u,d)+(u@d)*np.outer(u,u)
    v = cal.top(restricted,1)[0]
    v = norm(v-u*(v@u))
    return np.stack([u,v])


def assignments(sim,tau,seed,rep,trials):
    a = tau*sim
    w = np.exp(a-a.max(1,keepdims=True))
    w /= w.sum(1,keepdims=True)
    order = np.argsort(sim,axis=1,kind='stable')
    wrong = np.empty_like(w)
    np.put_along_axis(wrong,order,np.take_along_axis(w,order[:,::-1],axis=1),axis=1)
    out = {'G4':w,'H3_wrong':wrong}
    for j in range(trials):
        rng = np.random.default_rng(np.random.SeedSequence([seed,rep,410,j]))
        out['H3_rand%d'%j] = np.stack([rng.permutation(row) for row in w])
    return out


def softmax(a):
    w = np.exp(a-a.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)


def common(A,Z,anchor):
    return np.stack([move(u,z,anchor) for u,z in zip(A,Z)])


def deploy(A,Z,anchor):
    return np.stack([move(u,anchor,z) for u,z in zip(A,Z)])


def calibrate(support,z,V,B,anchor,C,weights,args,seed,rep):
    lowhigh,values = split(V,B)
    angles = np.random.default_rng(np.random.SeedSequence([seed,rep,615])).uniform(0,np.pi,len(V))
    rand = np.cos(angles[:,None])*lowhigh[:,0]+np.sin(angles[:,None])*lowhigh[:,1]
    # Each weighted base moment depends on only one arriving class.
    sample = np.stack([cal.moment(x,p,anchor) for x,p in zip(support,z)])
    out = {'G1':V}
    for tag,w in weights.items():
        prior = (w@C.reshape(len(C),-1)).reshape(sample.shape)
        cov = (1-args.alpha)*sample+args.alpha*prior
        out[tag] = np.stack([cal.top(m,2) for m in cov])
        if tag=='G4':
            for label,u in [('update_high',lowhigh[:,0]),('update_low',lowhigh[:,1]),
                            ('random_fixed',rand)]:
                out['H2_'+label] = np.stack([constrained(m,r) for m,r in zip(cov,u)])
        del prior,cov
    return out,lowhigh,values


def session_scores(y,b,step,br,bs,raw,te,ve):
    # Streaming top-1 over increasingly large candidate sets. Ties go to
    # the lowest class index, including ties between previous and new tasks.
    base = br if ve is None else bs
    novel = raw if ve is None else raw+.25*(ve+te)
    if not np.isfinite(novel).all() or not np.isfinite(base).all():
        raise ValueError('Nonfinite score')
    pred = base.argmax(1)
    best = base.max(1)
    for session,j in enumerate(range(0,novel.shape[1]+1,step)):
        if j:
            s = novel[:,j-step:j]
            new = s.max(1)
            pred = np.where(new>best,b+j-step+s.argmax(1),pred)
            best = np.maximum(new,best)
        seen = y<b+j
        a,t = pred[seen],y[seen]
        hit = a==t
        old = t<b
        def pct(v):
            return 100*v.mean() if len(v) else ''
        yield dict(session=session,accuracy=pct(hit),base=pct(hit[old]),novel=pct(hit[~old]),
                   base_to_novel=pct(a[old]>=b),novel_to_base=pct(a[~old]<b),
                   novel_to_novel=pct((~hit[~old])&(a[~old]>=b))),pred


def report(out,draws,methods,trials):
    table = []
    randoms = ['H3_rand%d'%i for i in range(trials)]
    def vals(tag,k):
        if tag=='H3_random_mean':
            return np.mean([vals(m,k) for m in randoms],axis=0)
        return np.array([r[k] for r in draws if r['method']==tag])
    for name in methods+['H3_random_mean']:
        row = dict(method=name)
        for k in ('avg','final','base','novel','harmonic','base_to_novel','novel_to_base','novel_to_novel'):
            row[k] = vals(name,k).mean()
        for ref in ['G0','G1','G4']:
            d = vals(name,'final')-vals(ref,'final')
            row['vs_'+ref] = d.mean()
            row['wins_'+ref] = int((d>1e-9).sum())
        table.append(row)
        print(out.name,name,'Avg %.3f Final %.3f Base %.3f Novel %.3f vs_G0 %+.3f'%(
            row['avg'],row['final'],row['base'],row['novel'],row['vs_G0']),flush=True)
    bm.write(out/'summary.csv',table)
    return table


def contrasts():
    pairs = []
    for m in ('G1','G4'):
        h,l,f = ['H1_'+m+'_'+s for s in ('high','low','half')]
        pairs.extend([(m,h),(m,l),(h,l),(h,f),(l,f),(m,'H1_none')])
    for m in ('H2_update_high','H2_update_low'):
        pairs.extend((m,r) for r in ('G1','G4','H2_random_fixed','G0'))
    pairs.extend([('H2_update_high','H2_update_low'),('G4','H3_wrong'),('G4','H3_random_mean'),
                  ('G4','G2'),('G4','G3'),('G4','G1'),('G4','G0')])
    return pairs


def paired(preds,y,b,rep,trials):
    result = []
    for m,r in contrasts():
        refs = [r] if r!='H3_random_mean' else ['H3_rand%d'%i for i in range(trials)]
        a = preds[m][None,:]
        ref = np.stack([preds[key] for key in refs])
        diff = (a==y).astype(int)-(ref==y)
        cross = (a<b)!=(ref<b)
        for group,mask in [('all',y>=0),('base',y<b),('novel',y>=b)]:
            d = diff[:,mask]
            x = cross[:,mask]
            result.append(dict(repeat=rep,method=m,reference=r,group=group,delta_pp=100*d.mean(),
                fixed=(d>0).sum(1).mean(),lost=(d<0).sum(1).mean(),
                cross_pp=100*(d*x).mean(),within_pp=100*(d*~x).mean()))
    return result


def run(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c = len(names)
    if not (len(pools)==len(descs)==len(text)==c and 1<b<c and (c-b)%step==0
            and min(map(len,pools[b:]))>=5 and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Check dataset')
    base = bm.unit(np.stack([x.mean(0) for x in pools[:b]]))
    bz = bm.unit((1-beta)*base+beta*text[:b])
    anchor = norm(bz.mean(0))
    B = cal.bank(pools[:b],bz,2)
    br = q@bz.T
    bs = br+.25*(area.energy(q,B,2)+area.energy(q,cal.bank(descs[:b],bz,2),2))
    B = common(B,bz,anchor)
    C = np.stack([cal.moment(x,p,anchor) for x,p in zip(pools[:b],bz)])
    sim = norm(text[b:])@norm(text[:b]).T
    slices = [slice(j,j+step) for j in range(0,c-b,step)]
    rows,draws,classes,comparisons = [],[],[],[]
    for rep in range(args.reps):
        print(out.name,'repeat',rep+1,'/',args.reps,flush=True)
        rng = np.random.default_rng(seed+rep)
        pick = np.stack([rng.choice(len(x),5,replace=False) for x in pools[b:]])
        support = [p[i] for p,i in zip(pools[b:],pick)]
        mu = bm.unit(np.stack([x.mean(0) for x in support]))
        z = bm.unit((1-beta)*bm.calibrate(mu,base,lam,tau)+beta*text[b:])
        V,T = cal.bank(support,z,2),cal.bank(descs[b:],z,2)
        weights = assignments(sim,args.temperature,seed,rep,args.random_trials)
        weights['G2'] = np.full_like(sim,1/b)
        weights['G3'] = softmax(args.temperature*(mu@base.T))
        axes,D,values = calibrate(support,z,common(V,z,anchor),B,anchor,C,weights,args,seed,rep)
        raw = np.column_stack([q@z[s].T for s in slices])
        def energy(bank):
            return np.column_stack([area.energy(q,bank[s],bank.shape[1]) for s in slices])
        te = energy(T)
        def variants():
            yield 'G0',None
            yield 'H1_none',np.zeros_like(te)
            for tag,A in axes.items():
                e = energy(V if tag=='G1' else deploy(A,z,anchor))
                yield tag,e
                if tag in ('G1','G4'):
                    a = deploy(split(A,B)[0],z,anchor)
                    low,high = energy(a[:,:1]),energy(a[:,1:])
                    if not np.allclose(low+high,e,atol=2e-6):
                        raise ValueError('Projection energy mismatch')
                    yield 'H1_'+tag+'_low',low
                    yield 'H1_'+tag+'_high',high
                    yield 'H1_'+tag+'_half',e*.5
        preds = {}
        for tag,ve in variants():
            acc = []
            for r,p in session_scores(y,b,step,br,bs,raw,te,ve):
                acc.append(r['accuracy'])
                rows.append(dict(repeat=rep,method=tag,**r))
            preds[tag] = p.astype(np.int32)
            h = 2*r['base']*r['novel']/max(1e-12,r['base']+r['novel'])
            draws.append(dict(repeat=rep,method=tag,avg=np.mean(acc),final=acc[-1],harmonic=h,**r))
            retain = None
            if tag in axes:
                retain = np.square(D@axes[tag].swapaxes(1,2)).sum(2)
            hits = np.bincount(y,weights=(p==y))/np.bincount(y)
            for j in range(c-b):
                classes.append(dict(repeat=rep,method=tag,class_id=b+j,name=names[b+j],
                    acc=100*hits[b+j],low_share=values[j,0],high_share=values[j,1],
                    retain_low='' if retain is None else retain[j,0],
                    retain_high='' if retain is None else retain[j,1]))
        comparisons.extend(paired(preds,y,b,rep,args.random_trials))
        np.savez_compressed(out/('rep_%02d.npz'%rep),y=y,support_indices=pick,centers=z,
            anchor=anchor,low_high_anchor=D.astype('f'),**preds,
            **{'weights_'+m:w.astype('f') for m,w in weights.items()},
            **{'axes_anchor_'+m:u.astype('f') for m,u in axes.items()})
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'draws.csv',draws)
        bm.write(out/'classes.csv',classes)
        bm.write(out/'paired_draws.csv',comparisons)
    agg = []
    for m,r in contrasts():
        for group in ('all','base','novel'):
            a = [t for t in comparisons if (t['method'],t['reference'],t['group'])==(m,r,group)]
            d = np.array([t['delta_pp'] for t in a])
            agg.append(dict(method=m,reference=r,group=group,sd=d.std(),wins=int((d>1e-9).sum()),
                            **{k:np.mean([t[k] for t in a]) for k in ('delta_pp','fixed','lost','cross_pp','within_pp')}))
    bm.write(out/'paired.csv',agg)
    return report(out,draws,list(preds),args.random_trials)


def test():
    rng = np.random.default_rng(5)
    def x(n):
        return bm.unit(rng.normal(size=(n,80)).astype('f'))
    args = argparse.Namespace(alpha=.9,reps=2,rank=2,alphas=(.9,),temperature=16.,random_trials=3)
    inputs = args,[x(20) for _ in range(12)],6,list(range(12)),x(12),x(168),np.arange(168)%12,.65,.1,16,1,[x(7) for _ in range(12)],.5,3
    with tempfile.TemporaryDirectory() as tmp:
        old,new = Path(tmp)/'old',Path(tmp)/'new'
        old.mkdir()
        new.mkdir()
        cal.run(old,*inputs)
        run(new,*inputs)
        for rep in range(2):
            with np.load(old/('rep_%02d.npz'%rep)) as a,np.load(new/('rep_%02d.npz'%rep)) as p:
                for key in ('G0','G1','G2','G3','G4'):
                    np.testing.assert_array_equal(a[key if key in ('G0','G1') else key+'_0.9'],p[key])
                for key in ('weights_H3_wrong','weights_H3_rand0','weights_H3_rand1','weights_H3_rand2'):
                    np.testing.assert_array_equal(np.sort(p[key]),np.sort(p['weights_G4']))
                for idx,key in enumerate(('H2_update_high','H2_update_low')):
                    u = p['axes_anchor_'+key]
                    np.testing.assert_allclose(u[:,0],p['low_high_anchor'][:,idx],atol=1e-6)
                    assert np.allclose(u@u.swapaxes(1,2),np.eye(2),atol=1e-6)
        import csv
        with (new/'paired.csv').open() as f:
            for r in csv.DictReader(f):
                assert abs(float(r['delta_pp'])-float(r['within_pp'])-float(r['cross_pp']))<1e-7
    print('Self-test passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--alpha',type=float,default=.9)
    p.add_argument('--temperature',type=float,default=16.,help='inverse temperature')
    p.add_argument('--random_trials',type=int,default=3)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        test()
        return
    if min(args.reps,args.random_trials)<1 or not 0<args.alpha<=1 or not 0<args.temperature<1e4:
        p.error('Check reps, random trials, alpha and inverse temperature')
    os.chdir(bm.REPO)
    from main import setup_cfg
    root = Path('output')/datetime.now().strftime('bimc_area_selective_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output:',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(args),indent=2))
    (root/'README.txt').write_text(NOTES)
    for f in (__file__,cal.__file__,area.__file__,bm.__file__):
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
