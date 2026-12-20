"""Paired BiMC VT diagnostics. Run python scripts/bimc_area_diagnostics.py.
E1 reduces only base visual PGA to five. E2 uses every training image for
novel visual PGA ONLY (privileged, not an FSCIL score). E3 isolates groups.
E4 measures attribute energy and competition on fixed M0 candidate pairs.
All text, class centers, sampled novel examples and class order are paired.
The offline encoder reads all training pools. Non-oracle scoring uses only
the five selected examples per novel class. Test labels are metrics only.
"""
import bimc_area as area
from bimc_area import bm, np
import argparse
import os
import json
import shutil
import tempfile
import csv
from pathlib import Path
from datetime import datetime

ORACLE = 'E2_full_novel_ORACLE'
E1, EB, EN = 'E1_base5', 'E3_base_only', 'E3_novel_only'
METHODS = ('M0','VT',E1,ORACLE,EB,EN,'V_half','T_half')


def attr(q, samples, centers, k):
    axes = [area.axes(x,z,k) for x,z in zip(samples,centers)]
    return area.energy(q,axes,k)


def variants(raw,b,v,t,base5,full):
    vt = raw + .5*(v+t)/2
    yield 'M0',raw
    yield 'VT',vt
    yield E1,np.column_stack((raw[:,:b]+.25*(base5+t[:,:b]),vt[:,b:]))
    yield ORACLE,np.column_stack((vt[:,:b],raw[:,b:]+.25*(full+t[:,b:])))
    yield EB,np.column_stack((vt[:,:b],raw[:,b:]))
    yield EN,np.column_stack((raw[:,:b],vt[:,b:]))
    yield 'V_half',raw+.25*v
    yield 'T_half',raw+.25*t


def distribution(out,rep,y,b,raw,v,t,base5,full):
    # Fixed competitors prevent score changes from altering the sampled pairs.
    i = np.arange(len(y))
    gold = raw[i,y].copy()
    z = raw.copy()
    z[i,y] = -np.inf
    rb = z[:,:b].argmax(1)
    rn = b+z[:,b:].argmax(1)
    cross = np.where(y<b,rn,rb)
    within = np.where(y<b,rb,rn)
    actual = raw+.25*(v+t)
    # max scores recomputed after the addition, including possible rival switches.
    gap0 = raw[:,:b].max(1)-raw[:,b:].max(1)
    gap1 = actual[:,:b].max(1)-actual[:,b:].max(1)
    np.savez_compressed(out/('e4_%d.npz'%rep),y=y,base_rival=rb,novel_rival=rn,
                        V_true=v[i,y],T_true=t[i,y],V_cross=v[i,cross],T_cross=t[i,cross],
                        V_within=v[i,within],T_within=t[i,within],
                        gap_M0=gap0,gap_VT=gap1)
    rows = []
    def add(name,metric,x):
        if not np.isfinite(x).all():
            raise ValueError('Invalid score')
        for g,mask in [('base',y<b),('novel',y>=b)]:
            a = x[mask]
            p10,p50,p90 = np.percentile(a,[10,50,90])
            rows.append(dict(repeat=rep,group=g,source=name,metric=metric,n=len(a),
                             mean=a.mean(),sd=a.std(),p10=p10,p50=p50,p90=p90))
    add('M0','true_minus_cross',gold-raw[i,cross])
    add('M0','best_base_minus_best_novel',gap0)
    add('VT','best_base_minus_best_novel',gap1)
    add('VT','change_in_base_advantage',gap1-gap0)
    for name,a in [('V',v),('T',t),('VT',.25*(v+t)),
                   ('E1_visual',np.column_stack((base5,v[:,b:]))),
                   ('E2_visual_ORACLE',np.column_stack((v[:,:b],full)))]:
        val = a[i,y]
        add(name,'true',val)
        add(name,'base_rival',a[i,rb])
        add(name,'novel_rival',a[i,rn])
        add(name,'true_minus_cross',val-a[i,cross])
        add(name,'true_minus_within',val-a[i,within])
    return rows


def experiment(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c,k = len(names),args.rank
    if not (2<=b<c and step>=2 and (c-b)%step==0 and
            len(pools)==len(descs)==len(text)==c and min(map(len,pools))>=5 and
            min(map(len,descs))>0 and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Check class order, shots, descriptions and labels')
    base = bm.unit(np.stack([p.mean(0) for p in pools[:b]]))
    bz = bm.unit((1-beta)*base+beta*text[:b])
    base_raw = q@bz.T
    bv,bt = (attr(q,bank,bz,k) for bank in (pools[:b],descs[:b]))
    rows,stats,draws = [],[],[]
    last = (c-b)//step
    for rep in range(args.reps):
        print(out.name,'repeat',rep+1,'/',args.reps,flush=True)
        # Never advance the previous experiment's novel RNG to draw base examples.
        rng = np.random.default_rng(seed+rep)
        brng = np.random.default_rng(np.random.SeedSequence([seed,rep,98521]))
        def select(bank,start,gen):
            selected = []
            for j,p in enumerate(bank):
                pick = gen.choice(len(p),5,replace=False)
                draws.append(dict(repeat=rep,class_id=start+j,name=names[start+j],
                    pool_size=len(p),support_indices=' '.join(map(str,pick))))
                selected.append(p[pick])
            return selected
        base5 = attr(q,select(pools[:b],0,brng),bz,k)
        rs,vs,ts,ref = [base_raw],[bv],[bt],[]
        for start in range(b,c,step):
            sl = slice(start,start+step)
            x = select(pools[sl],start,rng)
            mu = bm.unit(np.stack([p.mean(0) for p in x]))
            z = bm.unit((1-beta)*bm.calibrate(mu,base,lam,tau)+beta*text[sl])
            rs.append(q@z.T)
            vs.append(attr(q,x,z,k))
            ts.append(attr(q,descs[sl],z,k))
            ref.append(attr(q,pools[sl],z,k))
        raw,v,t,full = map(np.column_stack,(rs,vs,ts,ref))
        stats.extend(distribution(out,rep,y,b,raw,v,t,base5,full))
        preds,baseline = {},{}
        for method,s in variants(raw,b,v,t,base5,full):
            if not np.isfinite(s).all():
                raise ValueError('Nonfinite score: '+method)
            for session,end in enumerate(range(b,c+1,step)):
                seen = y<end
                labels = y[seen]
                pred = s[seen,:end].argmax(1)
                if session==last:
                    preds[method] = pred
                hit = labels==pred
                if method=='M0':
                    baseline[end] = hit
                orig = baseline[end]
                masks = {'all':labels>=0,'base':labels<b}
                if session:
                    masks.update(novel=labels>=b,current=labels>=end-step,old=labels<end-step)
                for g,mask in masks.items():
                    cross = np.where(labels<b,pred>=b,pred<b)
                    rows.append(dict(repeat=rep,method=method,session=session,group=g,
                        n=int(mask.sum()),acc=100*hit[mask].mean(),
                        fixed=int((mask&hit&~orig).sum()),lost=int((mask&~hit&orig).sum()),
                        cross_base_novel_error=100*cross[mask].mean(),
                        within_partition_error=100*(~hit&~cross)[mask].mean()))
        np.savez_compressed(out/('pred_%d.npz'%rep),y=y,**preds)
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'supports.csv',draws)
        bm.write(out/'e4_scores.csv',stats)
    def final(m,g='all',key='acc'):
        return np.array([r[key] for r in rows if r['session']==last and
                         r['method']==m and r['group']==g])
    summary = []
    for m in METHODS:
        acc = final(m)
        avg = np.mean([r['acc'] for r in rows if r['method']==m and r['group']=='all'])
        summary.append(dict(method=m,privileged=int(m==ORACLE),avg=avg,final=acc.mean(),
            base=final(m,'base').mean(),novel=final(m,'novel').mean(),
            base_to_novel=final(m,'base','cross_base_novel_error').mean(),
            novel_to_base=final(m,'novel','cross_base_novel_error').mean(),
            novel_to_novel=final(m,'novel','within_partition_error').mean(),
            delta_M0=(acc-final('M0')).mean(),delta_VT=(acc-final('VT')).mean()))
        print(m,'Final %.3f Base %.3f Novel %.3f'%(acc.mean(),final(m,'base').mean(),
                                                  final(m,'novel').mean()),flush=True)
    bm.write(out/'summary.csv',summary)
    pairs = []
    for m,r in [(E1,'VT'),(ORACLE,'VT'),(EB,'M0'),(EN,'M0'),('VT',EB),('VT',EN),
                ('VT','V_half'),('VT','T_half'),('VT','M0')]:
        for g in ('all','base','novel'):
            d = final(m,g)-final(r,g)
            pairs.append(dict(method=m,reference=r,group=g,delta_pp=d.mean(),
                sd=d.std(),wins=int((d>0).sum()),ties=int((d==0).sum()),reps=len(d),
                cross_error_delta=(final(m,g,'cross_base_novel_error')-
                                   final(r,g,'cross_base_novel_error')).mean()))
    bm.write(out/'paired.csv',pairs)


def self_test():
    rng = np.random.default_rng(4)
    def x(n):
        return bm.unit(rng.normal(size=(n,16)).astype('f'))
    p,d,t,q,y = [x(10) for i in range(8)],[x(6) for i in range(8)],x(8),x(80),np.arange(80)%8
    args = argparse.Namespace(rank=2,reps=2,strength=1.)
    inputs = args,p,4,list('abcdefgh'),t,q,y,.65,.1,16,1,d,.5,2
    with tempfile.TemporaryDirectory() as root:
        a,b = Path(root)/'old',Path(root)/'new'
        a.mkdir()
        b.mkdir()
        area.evaluate(a,*inputs)
        experiment(b,*inputs)
        for rep in range(2):
            with np.load(a/('pred_%d.npz'%rep)) as old,np.load(b/('pred_%d.npz'%rep)) as new:
                for key in ('M0','VT'):
                    np.testing.assert_array_equal(new[key],old[key])
                assert not ((new[EB]>=4)&(new['M0']<4)).any()
                assert not ((new[EN]<4)&(new['M0']>=4)).any()
        with (b/'sessions.csv').open() as f:
            for r in csv.DictReader(f):
                assert abs(sum(float(r[k]) for k in ('acc','cross_base_novel_error',
                           'within_partition_error'))-100)<1e-7
        r,v,h = (x(10) for _ in range(3))
        z = dict(variants(r,4,v,h,v[:,:4],v[:,4:]))
        for key in (E1,ORACLE):
            np.testing.assert_array_equal(z[key],z['VT'])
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
    if args.reps<1 or not 1<=args.rank<=4:
        p.error('Positive repeats and rank in 1..4 required')
    os.chdir(bm.REPO)
    from main import setup_cfg
    root = Path('output')/datetime.now().strftime('bimc_area_diag_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output:',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(args),indent=2))
    for f in (__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    for ds in area.DATASETS if args.dataset=='all' else [args.dataset]:
        out = root/ds
        out.mkdir()
        cfg = setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg).DATASET
        prompts = bm.description_path(cfg.GPT_PATH,out)
        experiment(out,args,*bm.encode(ds,args,out,prompts))
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)


if __name__=='__main__':
    main()
