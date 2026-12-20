"""F1-F6: final-session geometry of BiMC + VT. No training or test tuning.
Run python scripts/bimc_area_geometry.py --dataset all --reps 10.
Uses bimc_area and bimc_matching from exp/bimc-area-pga. Extra novel training
images enter only the explicitly privileged full-data reference. The same
frozen features, 5-shot prototypes, text banks and seed order apply throughout.
"""
import bimc_area as area
from bimc_area import bm, np
import argparse
import csv
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from itertools import combinations


def bank(xs,z,k):
    a = [area.axes(x,p,k) for x,p in zip(xs,z)]
    if any(len(u)!=k for u in a):
        raise ValueError('Rank-deficient PGA bank. Inspect descriptions/support or lower --rank.')
    return np.stack(a)


def overlap(a,b):
    # In the ambient CLIP coordinates used by the actual VT scorer.
    # Equal to mean squared cosine of principal angles, invariant to rotation/sign.
    n,k,d = a.shape
    p = a.reshape(-1,d) @ b.reshape(-1,d).T
    return np.clip((p**2).reshape(n,k,len(b),k).sum((1,3))/k,0,1)


def paired(a,b):
    return np.clip(np.square(a@b.transpose(0,2,1)).sum((1,2))/a.shape[1],0,1)


def confusion(y,p,c):
    return np.bincount(y*c+p,minlength=c*c).reshape(c,c)


def rank(x):
    v,idx,count = np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(count)-(count+1)/2)[idx.ravel()]


def rho(x,y):
    a,b = rank(x),rank(y)
    a-=a.mean()
    b-=b.mean()
    n = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/n) if n else ''


def split_ids(c,b):
    return [('base',np.arange(b)),('novel',np.arange(b,c))]


def pair_tables(rep,b,geo,cm,rows,quads,matched):
    c = len(geo['VV'])
    groups = split_ids(c,b)
    # Each source is equally weighted. Candidate sets exclude the correct label.
    for src,I in groups:
        for dst,J in groups:
            js = np.stack([J[J!=i] for i in I])
            ii = I[:,None]
            sub = {k:v[ii,js] for k,v in geo.items()}
            rates = {m:100*h[ii,js]/h[I].sum(1)[:,None] for m,h in cm.items()}
            tags = dict(repeat=rep,source=src,target=dst)
            for metric,x in sub.items():
                # Average each source's highest-overlap decile, fractionally
                # weighting ties at the boundary. Compare to all its rivals.
                k = max(1,int(np.ceil(.1*x.shape[1])))
                cut = np.sort(x,axis=1)[:, -k,None]
                ties = x==cut
                w = (x>cut)+ties*((k-(x>cut).sum(1,keepdims=True))/ties.sum(1,keepdims=True))
                for method,r in rates.items():
                    rows.append(dict(**tags,metric=metric,method=method,
                        mean_all_pairs=x.mean(),mean_confused=(x*r).sum()/r.sum() if r.sum() else '',
                        top10_error_mass_pct=(w*r).sum(1).mean(),
                        expected_uniform_pct=r.sum(1).mean()*k/x.shape[1],
                        error_per_top_pair_pct=(w*r).sum(1).mean()/k,
                        error_per_other_pair_pct=((1-w)*r).sum(1).mean()/(x.shape[1]-k)))
            proto = sub['prototype']
            high_p = proto>np.median(proto,axis=1,keepdims=True)
            # F6: high/low is relative to this source and rival partition.
            order = np.argsort(proto,axis=1,kind='stable')
            m = (order.shape[1]//2)*2
            u,v = order[:,:m:2],order[:,1:m:2]
            def diff(z):
                return np.take_along_axis(z,u,1)-np.take_along_axis(z,v,1)
            for key in ('VV','TT','VT','TV'):
                x = sub[key]
                high_x = x>np.median(x,axis=1,keepdims=True)
                for ph in (False,True):
                    for ah in (False,True):
                        mask = (high_p==ph)&(high_x==ah)
                        if not mask.any():
                            continue
                        quads.append(dict(**tags,metric=key,prototype_high=int(ph),
                            overlap_high=int(ah),pairs=int(mask.sum()),
                            mean_proto=proto[mask].mean(),mean_overlap=x[mask].mean(),
                            M0_error_per_pair_pct=rates['M0'][mask].mean(),
                            VT_error_per_pair_pct=rates['VT'][mask].mean(),
                            delta_pp=(rates['VT']-rates['M0'])[mask].mean()))
                # Adjacent prototype similarity, identical true class and rival group.
                # Report residual mismatch; matching is descriptive, not causal.
                sign = np.sign(diff(x))
                keep = (sign!=0)&(np.abs(diff(proto))<=.01)
                if keep.any():
                    def contrast(z):
                        return (sign*diff(z))[keep].mean()
                    matched.append(dict(**tags,metric=key,matched_pairs=int(keep.sum()),
                        abs_proto_gap=np.abs(diff(proto))[keep].mean(),
                        signed_proto_gap=contrast(proto),overlap_gap=contrast(x),
                        M0_error_gap_pp=contrast(rates['M0']),VT_error_gap_pp=contrast(rates['VT']),
                        extra_error_gap_pp=contrast(rates['VT']-rates['M0'])))


def analyze(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c,k = len(names),args.rank
    if not (3<=b<=c-3 and (c-b)%step==0 and len(pools)==len(descs)==len(text)==c
            and min(map(len,pools))>=5 and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Invalid dataset or incomplete class coverage')
    groups = split_ids(c,b)
    y = y.astype(np.int64)
    base = bm.unit(np.stack([p.mean(0) for p in pools[:b]]))
    def center(v,t):
        return bm.unit((1-beta)*v+beta*t)
    bz = center(base,text[:b])
    bv,bt = bank(pools[:b],bz,k),bank(descs[:b],bz,k)
    rawbase = q@bz.T
    vb,tb = area.energy(q,bv,k),area.energy(q,bt,k)
    rows,quads,matched,classes,history,results = [],[],[],[],[],[]
    for rep in range(args.reps):
        rng = np.random.default_rng(seed+rep)
        pick = np.stack([rng.choice(len(p),5,replace=False) for p in pools[b:]])
        support = [p[j] for p,j in zip(pools[b:],pick)]
        mu = bm.unit(np.stack([x.mean(0) for x in support]))
        nz = center(bm.calibrate(mu,base,lam,tau),text[b:])
        z = np.vstack((bz,nz))
        vn,tn = bank(support,nz,k),bank(descs[b:],nz,k)
        V,T = np.vstack((bv,vn)),np.vstack((bt,tn))
        raw,ev,et = [rawbase],[vb],[tb]
        for j in range(0,c-b,step):
            sl = slice(j,j+step)
            raw.append(q@nz[sl].T)
            ev.append(area.energy(q,vn[sl],k))
            et.append(area.energy(q,tn[sl],k))
        raw,ev,et = map(np.column_stack,(raw,ev,et))
        vt = raw+.5*(ev+et)/2
        preds = dict(M0=raw.argmax(1),VT=vt.argmax(1))
        # Privileged diagnostic only, computed after both FSCIL predictions.
        ref = bank(pools[b:],nz,k)
        full = np.vstack((bv,ref))
        oracle = vt.copy()
        for j in range(0,c-b,step):
            s = slice(b+j,b+j+step)
            oracle[:,s] = raw[:,s]+.25*(area.energy(q,full[s],k)+et[:,s])
        preds['ORACLE'] = oracle.argmax(1)
        cm = {m:confusion(y,p,c) for m,p in preds.items()}
        if not all(np.isfinite(a).all() for a in (vt,raw,oracle)):
            raise ValueError('Non-finite scores')
        cross = overlap(V,T)
        geo = dict(VV=overlap(V,V),TT=overlap(T,T),VT=cross,TV=cross.T,
                   prototype=z@z.T,VV_ORACLE=overlap(full,full))
        geo['VV_change_5_minus_full'] = geo['VV']-geo['VV_ORACLE']
        pair_tables(rep,b,geo,cm,rows,quads,matched)
        f4 = paired(vn,ref)
        np.savez_compressed(out/('geometry_%02d.npz'%rep),y=y,names=np.asarray(names,dtype=str),
            base_count=b,support_indices=pick,centers=z,visual=V.astype('f'),textual=T.astype('f'),
            full_novel_ORACLE=ref.astype('f'),**geo,
            **{'confusion_'+m:a for m,a in cm.items()},**{'pred_'+m:p for m,p in preds.items()})
        acc = {m:100*h.diagonal()/h.sum(1) for m,h in cm.items()}
        for i in range(c):
            rec = dict(repeat=rep,class_id=i,name=names[i],group='base' if i<b else 'novel',
                       M0=acc['M0'][i],VT=acc['VT'][i],delta=acc['VT'][i]-acc['M0'][i],
                       oracle_gain=acc['ORACLE'][i]-acc['VT'][i],own_VT=cross[i,i],
                       F4_error=1-f4[i-b] if i>=b else '')
            for g,J in groups:
                js = J[J!=i]
                for key,a in geo.items():
                    vals = a[i,js]
                    rec[g+'_'+key+'_max'] = vals.max()
                    rec[g+'_'+key+'_mean'] = vals.mean()
            classes.append(rec)
        history.append((pick,vn,nz,preds['VT'],acc['VT']))
        result = dict(repeat=rep,**{m:100*(p==y).mean() for m,p in preds.items()})
        results.append(result)
        print(out.name,result,flush=True)
    stability = []
    for r,s in combinations(range(args.reps),2):
        p,a,x,h,ah = history[r]
        t,d,w,j,aj = history[s]
        st = paired(a,d)
        for l in range(c-b):
            i = b+l
            stability.append(dict(class_id=i,name=names[i],rep1=r,rep2=s,
                common=len(np.intersect1d(p[l],t[l])),axis_change=1-st[l],
                prototype_change=max(0.,1.-float(x[l]@w[l])),
                prediction_flip_pct=100*(h[y==i]!=j[y==i]).mean(),
                abs_acc_gap_pp=abs(ah[i]-aj[i])))
    means,summary = [],[]
    for i in range(c):
        rs = [r for r in classes if r['class_id']==i]
        row = dict(class_id=i,name=names[i],group=rs[0]['group'])
        for key in list(rs[0])[4:]:
            row[key] = np.mean([r[key] for r in rs]) if rs[0][key]!='' else ''
        ss = [r for r in stability if r['class_id']==i]
        for key in ('axis_change','prototype_change','prediction_flip_pct','abs_acc_gap_pp'):
            row[key] = np.mean([r[key] for r in ss]) if ss else ''
        means.append(row)
    for g,I in groups:
        subset = [means[i] for i in I]
        for target in ('VT','M0','delta'):
            a = np.array([r[target] for r in subset])
            order = np.argsort(a,kind='stable')
            n = max(1,len(a)//4)
            for key in list(means[0])[3:]:
                if subset[0][key]=='' or key==target:
                    continue
                x = np.array([r[key] for r in subset])
                summary.append(dict(group=g,rank_by=target,metric=key,classes=len(a),quartile_n=n,
                    bottom=x[order[:n]].mean(),top=x[order[-n:]].mean(),spearman=rho(a,x)))
    for fn,data in [('scores',results),('class_draws',classes),('class_means',means),
                    ('F1_F3_pairs',rows),('F4_F5_class_summary',summary),('F5_draw_pairs',stability),
                    ('F6_quadrants',quads),('F6_matched',matched)]:
        if data:
            bm.write(out/(fn+'.csv'),data)
    print(out.name,'mean Final', {m:np.mean([r[m] for r in results]) for m in preds},flush=True)


NOTES = """Final session. Classes are indexed by class_id. All rates and deltas in percentage points.
scores.csv checks M0, VT and the privileged full-novel-visual ORACLE. Only the latter
uses extra novel training images. Text and 5-shot calibrated prototypes stay fixed.
geometry_XX.npz saves axes [class,rank,dim], prototypes, predictions, counts and
matrices [true class,rival]. support_indices and full_novel_ORACLE start at base_count.
Overlap = squared Frobenius norm of U_i U_j^T / rank, measured in ambient CLIP space.
VV = visual, TT = text, VT = visual i vs text j, TV = text i vs visual j.
VT as a method means BiMC + .25*(visual energy + text energy).
F1_F3_pairs: excludes self. Within each source class and target partition the top
ceil(10%) rivals are compared to random allocation. Confused mean weights by error rate.
F4_F5_class_summary includes F1-F3 per-class mean/max correlations as well. Groups
are split before ranking. Quartiles use class means over draws and break ties by ID.
F4_error = 1-overlap(5,full), both transported to the same 5-shot classifier center.
Full contains the five samples and is a reference, not the true population.
F5_draw_pairs: common = shared supports. axis_change measures deployed subspaces,
including changes of center. Prediction flips can also reflect other competing classes.
Draw pairs are dependent. No inferential p-values. Class associations are descriptive.
F6_quadrants: high means above row median within each rival partition, excludes self.
F6_matched: adjacent rivals by prototype cosine within source and partition,
absolute gap <= .01, ties in overlap excluded. High minus low overlap error rate.
extra_error_gap_pp = VT gap minus M0 gap. Empty matches omitted. Not causal.
"""


def self_test():
    import bimc_area_diagnostics as diag
    rng = np.random.default_rng(7)
    def x(n):
        return bm.unit(rng.standard_normal((n,24)).astype('f'))
    c,b,step = 16,8,4
    pools = [x(12) for _ in range(c)]
    desc = [x(6) for _ in range(c)]
    q,t,y = x(160),x(c),np.arange(160)%c
    args = argparse.Namespace(reps=3,rank=2)
    inputs = args,pools,b,list(map(str,range(c))),t,q,y,.65,.1,16,1,desc,.5,step
    with tempfile.TemporaryDirectory() as tmp:
        a,d = Path(tmp)/'previous',Path(tmp)/'geometry'
        a.mkdir()
        d.mkdir()
        diag.experiment(a,*inputs)
        analyze(d,*inputs)
        for rep in range(3):
            with np.load(d/('geometry_%02d.npz'%rep)) as f,np.load(a/('pred_%d.npz'%rep)) as old:
                for key in ('M0','VT',diag.ORACLE):
                    m = 'ORACLE' if key==diag.ORACLE else key
                    np.testing.assert_array_equal(f['pred_'+m],old[key])
                    assert f['confusion_'+m].sum()==len(y)
                np.testing.assert_allclose(f['VV'].diagonal(),1,atol=1e-6)
                np.testing.assert_allclose(f['TV'],f['VT'].T)
                v = f['visual'].astype(float)
                np.testing.assert_allclose(overlap(-v[:,::-1],v),f['VV'],atol=1e-6)
        with (d/'F5_draw_pairs.csv').open() as h:
            assert len(list(csv.DictReader(h)))==3*(c-b)
        assert abs(rho([1,1,3],[2,2,0])+1)<1e-6
    print('Self-test passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--rank',type=int,default=2)
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.reps<2 or not 1<=args.rank<=4:
        p.error('F5 requires at least two repetitions. Rank must be between 1 and 4.')
    os.chdir(bm.REPO)
    from main import setup_cfg
    root = Path('output')/datetime.now().strftime('bimc_area_geometry_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output:',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(args),indent=2))
    (root/'README.txt').write_text(NOTES)
    for f in (__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    for ds in area.DATASETS if args.dataset=='all' else [args.dataset]:
        out = root/ds
        out.mkdir()
        cfg = setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg).DATASET
        prompts = bm.description_path(cfg.GPT_PATH,out)
        analyze(out,args,*bm.encode(ds,args,out,prompts))
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)


if __name__=='__main__':
    main()
