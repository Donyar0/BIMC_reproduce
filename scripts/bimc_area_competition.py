"""Competition-aware input calibration for no-ensemble BiMC G4.
Run python scripts/bimc_area_competition.py from the repository root.
Only visual axes are rescaled. No test labels are used to fit weights.
"""
import bimc_area_calibration as cal
from bimc_area_calibration import area,bm,np,norm,move
import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from datetime import datetime

NOTES = """G0: original BiMC. G4: text-weighted base prior, alpha=.9, tau=16.
At each session, B is estimated training response to true-class visual axes
by rank (base: five folds; novel: leave-one-out). Each fold rebuilds center,
log moment and visual axes without its held-out examples. This estimates rank
response, not a causal accuracy gain or a guaranteed match of directions.
R is the equally averaged response to training images from the nearest
opposite-group classes by fused prototype cosine. It is a proxy for risk.
Base competitors see only novel supports so far. Novel competitors use base
second moments. No future or extra novel training examples enter weights.
w = 1 - strength * R/(B+R), with w=1 for B=R=0. Axis u becomes sqrt(w)*u.
G4 score = BiMC + .25*(visual energy + text energy). Only visual energy changes.
C_base, C_novel, C_both apply these weights on the indicated classes.
C_uniform uses the corresponding group mean weights on base only.
C_shuffled permutes base weight pairs; C_class uses each base class mean.
C_uniform_both controls both group means. Mean weights do not ensure equal
mean logits. Identity in session 0. Rank 1 is highest eigenvalue.
Eval percentages and deltas are percentage points. Final = last session.
Avg includes session 0. Novel includes all incremental classes. Damage counts
are per draw. new_lost_to_base: true novel correct under reference, then base;
new_rescued: true novel predicted base under reference, then correct.
Weights, diagnostics and predictions are included. Offline feature extraction
matches bimc_matching, encoding all candidate train draws. No oracle calibration.
The random shuffle is a paired control. Use validation data for model selection.
"""


def fused(mu,text,beta):
    return bm.unit((1-beta)*mu+beta*text)


def components(q,U):
    return np.square(q@U.astype('f').reshape(-1,q.shape[1]).T).reshape(len(q),len(U),2)


def stats_base(pools,text,beta,seed):
    means = bm.unit(np.stack([p.mean(0) for p in pools]))
    z = fused(means,text,beta)
    anchor = norm(z.mean(0))
    V = cal.bank(pools,z,2)
    C = np.stack([cal.moment(x,p,anchor) for x,p in zip(pools,z)])
    Q = np.stack([x.T@x/len(x) for x in pools])
    benefits = []
    for i,x in enumerate(pools):
        if len(x)<5:
            raise ValueError('Base needs at least 5 samples/class')
        perm = np.random.default_rng(np.random.SeedSequence([seed,i,235])).permutation(len(x))
        acc = np.zeros(2)
        for valid in np.array_split(perm,5):
            tr = np.delete(x,valid,axis=0)
            center = fused(bm.unit(tr.mean(0,keepdims=True)),text[i:i+1],beta)[0]
            # The original G4 base bank orders singular values descending.
            # The moment eigensolver avoids a full SVD in every fold.
            mat = cal.moment(tr,center,center)
            u = cal.top(mat,2)[::-1]
            acc += np.square(x[valid]@u.T).sum(0)
        benefits.append(acc/len(x))
    return means,z,anchor,V,C,Q,np.array(benefits)


def novel_fit(x,t,prior,base,anchor,beta,lam,tau):
    def build(train):
        mu = bm.unit(train.mean(0,keepdims=True))
        z = fused(bm.calibrate(mu,base,lam,tau),t[None],beta)[0]
        cov = (1-.9)*cal.moment(train,z,anchor)+.9*prior
        return z,move(cal.top(cov,2)[::-1],anchor,z)
    z,u = build(x)
    B = np.mean([np.square(x[j]@build(np.delete(x,j,axis=0))[1].T) for j in range(5)],0)
    return z,u,B


def policy(B,R,strength):
    return 1-strength*np.divide(R,B+R,out=np.zeros_like(B,dtype=float),where=B+R>1e-14)


def policies(bw,nw,shuffle):
    ob,on = np.ones_like(bw),np.ones_like(nw)
    ub,un = ob*bw.mean(),on*(nw.mean() if nw.size else 1.)
    return dict(C_base=(bw,on),C_novel=(ob,nw),C_both=(bw,nw),
                C_uniform=(ub,on),C_shuffled=(bw[shuffle],on),
                C_class=(ob*bw.mean(1,keepdims=True),on),C_uniform_both=(ub,un))


def diagnostic(y,ref,p,b):
    old,new = ref==y,p==y
    gain = new.astype(int)-old
    cross = (ref<b)!=(p<b)
    return dict(fixed=int((gain==1).sum()),lost=int((gain==-1).sum()),
                new_lost_to_base=int(((y>=b)&old&(p<b)).sum()),
                new_rescued=int(((y>=b)&(ref<b)&new).sum()),
                base_lost_to_new=int(((y<b)&old&(p>=b)).sum()),
                base_rescued=int(((y<b)&(ref>=b)&new).sum()),
                cross_pp=100*(gain*cross).mean(),within_pp=100*(gain*~cross).mean())


def summarize(rows,pairs,methods,reps):
    summary = []
    for name in methods:
        a = [r for r in rows if r['method']==name]
        final = [r for r in a if r['session']==rows[-1]['session']]
        assert len(final)==reps
        d = dict(method=name,avg=np.mean([r['accuracy'] for r in a]),
                 final=np.mean([r['accuracy'] for r in final]))
        for key in ('base','novel','harmonic','novel_to_base','base_to_novel','novel_to_novel'):
            d[key] = np.mean([r[key] for r in final])
        for ref in ('G0','G4'):
            r = [x for x in pairs if x['method']==name and x['reference']==ref]
            delta = np.array([x['delta_pp'] for x in r])
            d['vs_'+ref],d['wins_'+ref] = delta.mean(),int((delta>1e-9).sum())
        summary.append(d)
    agg = []
    for method,ref in dict.fromkeys((r['method'],r['reference']) for r in pairs):
        group = [r for r in pairs if r['method']==method and r['reference']==ref]
        delta = np.array([r['delta_pp'] for r in group])
        agg.append(dict(method=method,reference=ref,wins=int((delta>1e-9).sum()),
            sd_delta=delta.std(),**{k:np.mean([r[k] for r in group]) for k in list(group[0])[3:]}))
    return summary,agg


def run(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c = len(names)
    if not (len(pools)==len(descs)==len(text)==c and 1<b<c and (c-b)%step==0
            and min(map(len,pools[b:]))>=5 and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Invalid class order or splits')
    print(out.name,'base cross-fitting',flush=True)
    base,bz,anchor,U,C,Q,bb = stats_base(pools[:b],text[:b],beta,seed)
    br = q@bz.T
    be = components(q,U)
    bt = area.energy(q,cal.bank(descs[:b],bz,2),2)
    bs = br+.25*(be.sum(2)+bt)
    rows,pairs,weights = [],[],[]
    for rep in range(args.reps):
        rng = np.random.default_rng(seed+rep)
        shuffle = np.random.default_rng(np.random.SeedSequence([seed,rep,1401])).permutation(b)
        picked,nov,nb,nr,base_responses,raw,te,ve = [],[],[],[],[],[],[],[]
        snapshots = {}
        for session,end in enumerate(range(b,c+1,step)):
            if session:
                sl = slice(end-step,end)
                # Row-local priors; prior mass and neighbors involve base classes only.
                sim = 16*(norm(text[sl])@norm(text[:b]).T)
                prob = np.exp(sim-sim.max(1,keepdims=True))
                prob /= prob.sum(1,keepdims=True)
                priors = (prob@C.reshape(b,-1)).reshape(step,*C.shape[1:])
                centers,axes = [],[]
                for pool,t,prior in zip(pools[sl],text[sl],priors):
                    idx = rng.choice(len(pool),5,replace=False)
                    x = pool[idx]
                    z,u,B = novel_fit(x,t,prior,base,anchor,beta,lam,tau)
                    kn = np.argsort(-(bz@z),kind='stable')[:args.neighbors]
                    R = np.maximum(0,((u@Q[kn].mean(0))*u).sum(1))
                    nr.append(R)
                    nb.append(B)
                    base_responses.append(components(x,U).mean(0))
                    nov.append(z)
                    axes.append(u)
                    centers.append(z)
                    picked.append(idx)
                z = np.stack(centers)
                raw.append(q@z.T)
                te.append(area.energy(q,cal.bank(descs[sl],z,2),2))
                ve.append(components(q,np.stack(axes)))
                neighbors = np.argsort(-(bz@np.stack(nov).T),axis=1,kind='stable')[:,:args.neighbors]
                rb = np.stack(base_responses)[neighbors,np.arange(b)[:,None]].mean(1)
                bw = policy(bb,rb,args.strength)
                nw = policy(np.stack(nb),np.stack(nr),args.strength)
                for i,(B,R,w) in enumerate(zip(np.vstack((bb,nb)),np.vstack((rb,nr)),np.vstack((bw,nw)))):
                    for k in range(2):
                        weights.append(dict(repeat=rep,session=session,class_id=i,name=names[i],
                            group='base' if i<b else 'novel',rank=k+1,own=B[k],risk=R[k],weight=w[k]))
            else:
                bw,nw = np.ones((b,2)),np.ones((0,2))
            seen = y<end
            labels = y[seen]
            bm0,base4 = br[seen],bs[seen]
            if session:
                r,t,e = (np.concatenate(x,axis=1)[seen] for x in (raw,te,ve))
                n4 = r+.25*(e.sum(2)+t)
                eb = be[seen]
            def variants():
                yield 'G0',np.column_stack([bm0,r]) if session else bm0
                yield 'G4',np.column_stack([base4,n4]) if session else base4
                for tag,(a,d) in policies(bw,nw,shuffle).items():
                    if not session:
                        yield tag,base4
                        continue
                    # w multiplies squared projection, i.e. sqrt(w) scales each input axis.
                    base_s = base4 if np.all(a==1) else base4+.25*np.einsum('nck,ck->nc',eb,(a-1).astype('f'))
                    novel_s = n4 if np.all(d==1) else n4+.25*np.einsum('nck,ck->nc',e,(d-1).astype('f'))
                    yield tag,np.column_stack([base_s,novel_s])
            preds = {}
            for method,scores in variants():
                if not np.isfinite(scores).all():
                    raise ValueError('Invalid logits '+method)
                p = scores.argmax(1)
                preds[method] = p
                snapshots[method+'_'+str(session)] = p.astype('i')
                h = p==labels
                g = labels<b
                base_acc = 100*h[g].mean()
                n = 100*h[~g].mean() if session else 0.
                rows.append(dict(repeat=rep,method=method,session=session,accuracy=100*h.mean(),
                    base=base_acc,novel=n if session else '',
                    harmonic=2*base_acc*n/max(1e-12,base_acc+n) if session else '',
                    novel_to_base=100*(p[~g]<b).mean() if session else '',
                    base_to_novel=100*(p[g]>=b).mean(),
                    novel_to_novel=100*((~h[~g])&(p[~g]>=b)).mean() if session else ''))
        for method,p in preds.items():
            refs = ['G0','G4']
            if method=='C_base':
                refs += ['C_uniform','C_shuffled','C_class']
            if method=='C_both':
                refs += ['C_uniform_both','C_base']
            for ref in refs:
                prev = preds[ref]
                pairs.append(dict(repeat=rep,method=method,reference=ref,
                    delta_pp=100*((p==y).mean()-(prev==y).mean()),
                    **diagnostic(y,prev,p,b)))
        np.savez_compressed(out/('rep_%02d.npz'%rep),y=y,support_indices=np.stack(picked),
                            permutation=shuffle,**snapshots)
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'paired_draws.csv',pairs)
        bm.write(out/'axis_weights.csv',weights)
        print(out.name,'repeat',rep+1,'/',args.reps,flush=True)
    summary,agg = summarize(rows,pairs,list(preds),args.reps)
    bm.write(out/'summary.csv',summary)
    bm.write(out/'paired.csv',agg)
    for r in summary:
        print(r['method'],'Avg %.3f Final %.3f Base %.3f Novel %.3f vs_G0 %+.3f'%(
            r['avg'],r['final'],r['base'],r['novel'],r['vs_G0']),flush=True)
    return summary


def test():
    rng = np.random.default_rng(12)
    def x(n):
        return bm.unit(rng.normal(size=(n,80)).astype('f'))
    args = argparse.Namespace(neighbors=3,strength=1.,rank=2,reps=2,alphas=(.9,),temperature=16.)
    inputs = args,[x(18) for _ in range(12)],6,list(range(12)),x(12),x(180),np.arange(180)%12,.65,.1,16,1,[x(8) for _ in range(12)],.5,3
    with tempfile.TemporaryDirectory() as tmp:
        a,d = Path(tmp)/'old',Path(tmp)/'new'
        a.mkdir()
        d.mkdir()
        cal.run(a,*inputs)
        run(d,*inputs)
        for i in range(2):
            with np.load(a/('rep_%02d.npz'%i)) as old,np.load(d/('rep_%02d.npz'%i)) as new:
                np.testing.assert_array_equal(old['G0'],new['G0_2'])
                np.testing.assert_array_equal(old['G4_0.9'],new['G4_2'])
                np.testing.assert_array_equal(old['support_indices'],new['support_indices'])
                assert not ((new['C_base_2']<6)&(new['G4_2']>=6)).any()
                assert not ((new['C_novel_2']>=6)&(new['G4_2']<6)).any()
        with (d/'axis_weights.csv').open() as f:
            assert all(0<=float(row['weight'])<=1 for row in csv.DictReader(f))
        with (d/'paired.csv').open() as f:
            for r in csv.DictReader(f):
                assert abs(float(r['delta_pp'])-float(r['cross_pp'])-float(r['within_pp']))<1e-7
        args.strength = 0.
        run(d,*inputs)
        with np.load(d/'rep_00.npz') as f:
            for key in f.files:
                if key.startswith('C_'):
                    np.testing.assert_array_equal(f[key],f['G4_'+key.split('_')[-1]])
    print('Self-test passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    parser.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    parser.add_argument('--reps',type=int,default=10)
    parser.add_argument('--neighbors',type=int,default=3)
    parser.add_argument('--strength',type=float,default=1.)
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        test()
        return
    if min(args.reps,args.neighbors)<1 or not 0<=args.strength<=1:
        parser.error('Need positive reps and neighbors; strength in [0,1]')
    os.chdir(bm.REPO)
    from main import setup_cfg
    root = Path('output')/datetime.now().strftime('bimc_area_competition_%Y%m%d_%H%M%S_%f')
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
