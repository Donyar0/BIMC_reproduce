"""Directed single-donor transfer among base classes. Run from BiMC root.
Only base train images are encoded. This is a diagnostic, not FSCIL Final.
"""
import bimc_area_calibration as cal
from bimc_area_calibration import area,bm,np,norm,move
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

NOTES = """Rows = donor i; columns = pseudo-novel target j. Diagonal excluded.
Base train images only. Fit, selection (dev) and audit images never overlap.
Each class in turn becomes a five-shot target. Its unused fit examples do not
enter its episode. Other classes use their fit pool. Repeated support draws
share fixed dev and audit queries, so draws are not independent test sets.
All visual second moments have trace one. Their common tangent anchor is
the mean of normalized base text blends (no held-out target images).
G1 uses raw 5-shot PGA. Each edge replaces only j's visual axes by the
leading two directions of (1-alpha) C_j + alpha C_i. Centers, textual axes
and competing class scores stay fixed. Uniform, text and visual mixtures
exclude j. M0 has no attribute terms on any class.
target_pp = change in target accuracy vs G1. others_pp = change in accuracy
of all non-target queries. net_pp = change across the balanced episode.
All deltas are percentage points. fixed/lost count query corrections/damage.
dev_net and dev_target select one donor from mean dev results, breaking ties
by semantic similarity. dev_safe abstains (G1) unless dev net gain > 0.
These selectors need labeled dev examples; they are diagnostic references,
not usable as-is on real five-shot targets. audit_best is retrospective only.
random_expected is the exact mean of single-donor outcomes, not an ensemble.
Text nearest uses the same blend as G4. Visual nearest is recomputed per draw.
Graph arrays average over draws; class order is recorded in plan.json.
No model selection should use audit labels. The graph measures pair effects
under a fixed population of other competitors, not effects of joint updates.
"""


def encode(dataset,args,out):
    import torch
    from main import setup_cfg,set_seed,set_gpu
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg = setup_cfg('configs/datasets/'+dataset+'.yaml',args.train_cfg)
    set_gpu(cfg.DEVICE.GPU_ID)
    set_seed(cfg.SEED)
    dm = DatasetManager(cfg)
    dm.num_base_shot = -1
    ids = np.asarray(dm.class_index_in_task[0])
    if not np.array_equal(ids,np.arange(len(ids))):
        raise ValueError('Expected contiguous base labels')
    names = list(dm.class_names)[:len(ids)]
    model = BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    opts = cfg.TRAINER.BiMC
    if opts.USING_ENSEMBLE or not (opts.TEXT_CALIBRATION and opts.VISION_CALIBRATION):
        raise ValueError('Use calibrated no-ensemble BiMC')
    prompts = bm.description_path(cfg.DATASET.GPT_PATH,out)
    (out/'config.yaml').write_text(cfg.dump())
    X,Y = [],[]
    with torch.no_grad():
        for batch in dm.get_dataloader(0,source='train',mode='test'):
            X.append(bm.unit(model.extract_img_feature(batch['image']).float().cpu().numpy()))
            Y.append(batch['label'].cpu().numpy())
        t,_ = model.inference_text_feature(names,dm.template,0)
        d,l,m = model.inference_all_description_feature(class_names=names,
            gpt_path=str(prompts),cls_begin_index=0)
        text = ((1-opts.LAMBDA_T)*t.float()+opts.LAMBDA_T*m.float()).cpu().numpy()
    X,Y = np.concatenate(X),np.concatenate(Y)
    d,l = d.float().cpu().numpy(),l.cpu().numpy()
    return [X[Y==i] for i in ids],names,text,[bm.unit(d[l==i]) for i in ids],cfg.DATASET.BETA,opts.LAMBDA_I,opts.TAU,cfg.SEED


def partition(pools,seed,cap):
    n = min(map(len,pools))
    h = min(cap,n//5,(n-5)//2)
    if h<1:
        raise ValueError('Need at least seven base train images per class')
    plan = []
    for i,x in enumerate(pools):
        p = np.random.default_rng(np.random.SeedSequence([seed,421,i])).permutation(len(x))
        plan.append(dict(dev=p[:h].tolist(),audit=p[h:2*h].tolist(),fit=p[2*h:].tolist()))
    return plan,h


def soft(a):
    e = np.exp(a-a.max())
    return e/e.sum()


def best_other(score,j):
    s = score.copy()
    s[:,j] = -np.inf
    idx = s.argmax(1)
    return idx,s[np.arange(len(s)),idx]


def hits(values,other,j,y):
    # values has shape [queries, interventions]. Preserve global argmax tie order.
    idx,score = other
    choose = (values>score[:,None]) | ((values==score[:,None]) & (j<idx[:,None]))
    return np.where(choose,j,idx[:,None])==y[:,None]


def metrics(hit,y,j):
    ref = hit[:,0,None]
    target = y==j
    acc = 100*hit.mean(0)
    own = 100*hit[target].mean(0)
    other = 100*hit[~target].mean(0)
    return dict(acc=acc,target_acc=own,target_pp=own-own[0],others_pp=other-other[0],
                net_pp=acc-acc[0],fixed=(hit&~ref).sum(0),lost=(~hit&ref).sum(0))


def pick(v,similarity):
    # tiny floating mean differences should not break ties
    return int(np.lexsort((-similarity,-np.round(v,10)))[0])


def rank(v):
    _,idx,cnt = np.unique(np.round(v,10),return_inverse=True,return_counts=True)
    return (np.cumsum(cnt)-(cnt+1)/2)[idx.ravel()]


def corr(a,b):
    u,v = rank(a),rank(b)
    u -= u.mean()
    v -= v.mean()
    d = np.linalg.norm(u)*np.linalg.norm(v)
    return float(u@v/d) if d else ''


def run(out,args,pools,names,text,descs,beta,lam,tau,seed):
    c = len(pools)
    if c<3 or not len(names)==len(text)==len(descs)==c:
        raise ValueError('Check base classes')
    plan,h = partition(pools,seed,args.query_cap)
    fit = [x[r['fit']] for x,r in zip(pools,plan)]
    q = np.vstack([x[r[key]] for key in ('dev','audit') for x,r in zip(pools,plan)])
    y = np.tile(np.repeat(np.arange(c),h),2)
    mu = bm.unit(np.stack([x.mean(0) for x in fit]))
    centers = bm.unit((1-beta)*mu+beta*text)
    anchor = norm(norm(text).mean(0))
    C = np.stack([cal.moment(x,z,anchor) for x,z in zip(fit,centers)])
    V = cal.bank(fit,centers,2)
    T = cal.bank(descs,centers,2)
    raw = q@centers.T
    regular = raw+.25*(area.energy(q,V,2)+area.energy(q,T,2))
    sim = norm(text)@norm(text).T
    controls = ['G1','M0','uniform_mix','text_mix','visual_mix']
    edges,policies,targets = [],[],[]
    graph = {k:np.full((c,c),np.nan) for k in ('text_similarity','dev_net_pp',
             'audit_net_pp','audit_target_pp','audit_others_pp')}
    print(out.name,c,'classes;',h,'dev and audit images each per class',flush=True)
    for j in range(c):
        ids = np.delete(np.arange(c),j)
        textsim = sim[j,ids]
        # donor j is excluded from moments, neighbors and competitor scores
        textprior = (soft(16*textsim)@C[ids].reshape(c-1,-1)).reshape(C.shape[1:])
        pooled = C[ids].mean(0)
        other,plain = best_other(regular,j),best_other(raw,j)
        draws,vis = [],[]
        plan[j]['supports'] = []
        for rep in range(args.reps):
            gen = np.random.default_rng(np.random.SeedSequence([seed,903,j,rep]))
            sel = gen.choice(len(fit[j]),5,replace=False)
            plan[j]['supports'].append(np.asarray(plan[j]['fit'])[sel].tolist())
            x = fit[j][sel]
            v = bm.unit(x.mean(0,keepdims=True))
            vs = (v@mu[ids].T).ravel()
            vis.append(vs)
            z = bm.unit((1-beta)*bm.calibrate(v,mu[ids],lam,tau)+beta*text[j:j+1])[0]
            sample = cal.moment(x,z,anchor)
            vp = (soft(16*vs)@C[ids].reshape(c-1,-1)).reshape(C.shape[1:])
            def axes(P):
                return move(cal.top((1-args.alpha)*sample+args.alpha*P,2),anchor,z)
            base_axes = area.axes(x,z,2)
            banks = [base_axes,base_axes,axes(pooled),axes(textprior),axes(vp)]
            banks.extend(axes(C[i]) for i in ids)
            t = area.axes(descs[j],z,2)
            if len(t)!=2 or len(base_axes)!=2:
                raise ValueError('Rank two required')
            original = q@z
            attr = area.energy(q,banks,2)
            scores = original[:,None]+.25*(attr+area.energy(q,[t],2))
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite query scores')
            ok = hits(scores,other,j,y)
            ok[:,1] = hits(original[:,None],plain,j,y)[:,0]
            draws.append([metrics(a,l,j) for a,l in zip(np.split(ok,2),np.split(y,2))])
        def pack(index):
            return {key:np.stack([d[index][key] for d in draws]) for key in draws[0][index]}
        dev,audit = pack(0),pack(1)
        start = len(controls)
        net = dev['net_pp'][:,start:].mean(0)
        own = dev['target_pp'][:,start:].mean(0)
        i = pick(net,textsim)
        nearest = int(textsim.argmax())
        chosen = dict(text_nearest=start+nearest,visual_nearest=start+np.argmax(vis,axis=1),
                      dev_net=start+i,dev_safe=start+i if net[i]>1e-9 else 0,
                      dev_target=start+pick(own,textsim))
        # Audit labels below are for reporting only.
        gains = audit['net_pp'][:,start:].mean(0)
        own_gain = audit['target_pp'][:,start:].mean(0)
        chosen['audit_best'] = start+pick(gains,textsim)
        chosen.update({m:i for i,m in enumerate(controls)})
        chosen['random_expected'] = None
        for tag,col in chosen.items():
            def select(v):
                if col is None:
                    return v[:,start:].mean(1)
                if np.isscalar(col):
                    return v[:,col]
                return v[np.arange(len(col)),col]
            policies.append(dict(target=j,target_name=names[j],method=tag,
                source=int(ids[col-start]) if col is not None and np.isscalar(col) and col>=start else '',
                **{k:float(select(v).mean()) for k,v in audit.items()}))
        targets.append(dict(target=j,name=names[j],nearest=int(ids[nearest]),dev_choice=int(ids[i]),
            text_net_rho=corr(textsim,gains),text_target_rho=corr(textsim,own_gain),
            dev_audit_rho=corr(net,gains),nearest_top_tie=int(gains[nearest]>=max(gains)-1e-9),
            nearest_top_unique=int((gains[nearest]>np.delete(gains,nearest).max()+1e-9)),
            all_tied=int(np.ptp(gains)<1e-9),nearest_net=gains[nearest],
            audit_best_net=max(gains),nearest_target=own_gain[nearest]))
        for k,arr in zip(graph,(textsim,net,gains,own_gain,audit['others_pp'][:,start:].mean(0))):
            graph[k][ids,j] = arr
        for l,src in enumerate(ids):
            col = start+l
            edges.append(dict(source=int(src),source_name=names[src],target=j,target_name=names[j],
                text_cos=textsim[l],visual_cos=np.mean(vis,axis=0)[l],dev_net_pp=net[l],
                dev_target_pp=own[l],**{key:float(val[:,col].mean()) for key,val in audit.items()},
                sd_net=audit['net_pp'][:,col].std(),wins=int((audit['net_pp'][:,col]>1e-9).sum())))
        if (j+1)%5==0 or j==c-1:
            print(out.name,'targets',j+1,'/',c,flush=True)
            bm.write(out/'edges.csv',edges)
    np.savez_compressed(out/'graph.npz',**graph)
    (out/'plan.json').write_text(json.dumps(dict(names=list(map(str,names)),split=plan),indent=1))
    bm.write(out/'targets.csv',targets)
    bm.write(out/'policies_by_target.csv',policies)
    summary = []
    for tag in chosen:
        r = [a for a in policies if a['method']==tag]
        row = dict(method=tag,retrospective=int(tag=='audit_best'),
                   targets_helped=sum(a['net_pp']>1e-9 for a in r),
                   targets_harmed=sum(a['net_pp']< -1e-9 for a in r),
                   **{k:np.mean([a[k] for a in r]) for k in audit})
        summary.append(row)
        print(out.name,tag,'net %+.4f target %+.3f others %+.4f'%(
            row['net_pp'],row['target_pp'],row['others_pp']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary


def test():
    import contextlib,io,csv
    gen = np.random.default_rng(88)
    def rand(n):
        return bm.unit(gen.normal(size=(n,32)).astype('f'))
    c = 8
    args = argparse.Namespace(query_cap=5,alpha=.9,reps=3)
    pools = [rand(25) for _ in range(c)]
    names = list('abcdefgh')
    inputs = args,pools,names,rand(c),[rand(7) for _ in range(c)],.65,.1,16.,1
    score = gen.integers(0,5,size=(47,c)).astype(float)
    y = gen.integers(0,c,size=47)
    for j in range(c):
        values = gen.integers(0,5,size=(47,11))
        ok = hits(values,best_other(score,j),j,y)
        for l in range(values.shape[1]):
            test_scores = score.copy()
            test_scores[:,j] = values[:,l]
            np.testing.assert_array_equal(ok[:,l],test_scores.argmax(1)==y)
    with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
        out = Path(tmp)
        run(out,*inputs)
        plan = json.loads((out/'plan.json').read_text())['split']
        for p in plan:
            assert len(set(p['fit']+p['dev']+p['audit']))==25
            assert all(len(set(s))==5 and set(s)<=set(p['fit']) for s in p['supports'])
        g = dict(np.load(out/'graph.npz'))
        assert np.isnan(g['audit_net_pp']).sum()==c
        np.testing.assert_allclose(g['audit_net_pp'],(g['audit_target_pp']+
            (c-1)*g['audit_others_pp'])/c,atol=1e-10)
        with (out/'edges.csv').open() as f:
            r = list(csv.DictReader(f))
        assert len(r)==c*(c-1)
        for a in r:
            assert abs((float(a['fixed'])-float(a['lost']))*100/(5*c)-float(a['net_pp']))<1e-8
        # Changing unused target fit images cannot affect its incoming edges.
        unused = sorted(set(plan[0]['fit'])-set(sum(plan[0]['supports'],[])))
        assert unused
        pools[0][unused] = rand(len(unused))
        run(out,*inputs)
        g2 = dict(np.load(out/'graph.npz'))
        for k in g:
            np.testing.assert_allclose(g[k][:,0],g2[k][:,0])
        # Changing audit queries cannot change selected donor or dev weights.
        for x,p in zip(pools,plan):
            x[p['audit']] = rand(len(p['audit']))
        run(out,*inputs)
        np.testing.assert_allclose(g2['dev_net_pp'],np.load(out/'graph.npz')['dev_net_pp'])
    print('Self-test passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--alpha',type=float,default=.9)
    p.add_argument('--query-cap',type=int,default=50)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        test()
        return
    if min(args.reps,args.query_cap)<1 or not 0<args.alpha<=1:
        p.error('Require positive draws, positive query cap and alpha in (0,1]')
    os.chdir(bm.REPO)
    root = Path('output')/datetime.now().strftime('bimc_transfer_graph_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output:',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(args),indent=2))
    (root/'README.txt').write_text(NOTES)
    for file in (__file__,cal.__file__,area.__file__,bm.__file__):
        shutil.copy2(file,root)
    combined = []
    for ds in area.DATASETS if args.dataset=='all' else [args.dataset]:
        out = root/ds
        out.mkdir()
        print('Encoding base train only:',ds,flush=True)
        summary = run(out,args,*encode(ds,args,out))
        combined.extend(dict(dataset=ds,**r) for r in summary)
        bm.write(root/'all_results.csv',combined)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)


if __name__=='__main__':
    main()
