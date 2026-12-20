"""Matched rank-two attribute selection. Run after bimc_soft_graph.py."""
import bimc_dual_graph as dual
from bimc_dual_graph import prev,bm,area,cal,np,norm,move,Path,datetime
import csv,io,json,os,shutil,argparse,zipfile

NOTES="""G0 = no-ensemble BiMC. G1 = uncalibrated visual and text attributes.
G4 and SoftDynamic retain their original priors and top two directions.
For each prior, keep all stages identical except the two novel visual axes.
Candidates are the top eight eigenvectors of the blended second moment
(.1 novel, .9 base prior), transported into the class tangent space.
Next = 3+4; Mid = 4+5; Lower = 7+8 (not the tail of the full spectrum);
Random = two seeded directions, Mixed = 1+8. Own ranks mean squared
projection on the five supports. All subtracts mean squared projection
on every other seen visual prototype. Rival subtracts that same quantity
weighted by softmax(16*cosine of calibrated centers). Shuffle uses permuted
rival weights. RivalFrozen locks the arrival axes, including their prior.
Rival is dynamic. G4 isolates changes in rival set since its prior is fixed.
Support fit and prototype interference are proxies, not test gains.
Only archived donor weights, support indices and metadata enter decisions.
Selection uses seen classes only. Encoder runs offline as in previous work.
Avg includes session 0. Counts in summary are averaged over final draws.
"""

def archive(path,ds,reps):
    paths=sorted(Path('output').glob('bimc_soft_graph_*'),reverse=True) if path=='auto' else [Path(path)]
    for p in paths:
        keys=[ds+'/'+s for s in ['weights.csv','names.json','config.yaml']+
              ['rep_%02d.npz'%i for i in range(reps)]]
        if p.is_dir() and all((p/k).is_file() for k in keys):
            blobs=[(p/k).read_bytes() for k in keys]
        elif p.is_file() and p.suffix=='.zip':
            with zipfile.ZipFile(p) as z:
                if not set(keys)<=set(z.namelist()): continue
                blobs=[z.read(k) for k in keys]
        else: continue
        weights={}
        for row in csv.DictReader(io.StringIO(blobs[0].decode())):
            key=tuple(int(row[k]) for k in ('repeat','session','target'))
            a=weights.setdefault(key,{})
            src=int(row['source'])
            if src in a: raise ValueError('Duplicate donor')
            a[src]=float(row['soft'])
        picks=[]
        for blob in blobs[3:]:
            with np.load(io.BytesIO(blob),allow_pickle=False) as f:
                picks.append(f['support_indices'])
        return p,weights,json.loads(blobs[1]),blobs[2].decode(),picks
    raise FileNotFoundError('Pass --soft pointing to a complete soft graph directory or zip')

def axes(M,anchor,z):
    if len(M)>64:
        try:
            from scipy.sparse.linalg import eigsh,ArpackNoConvergence
        except ImportError:
            vals,U=np.linalg.eigh(M)
        else:
            try:
                vals,U=eigsh(M,k=8,which='LA',tol=1e-8,
                             v0=np.random.default_rng(17).normal(size=len(M)))
            except ArpackNoConvergence:
                vals,U=np.linalg.eigh(M)
    else:
        vals,U=np.linalg.eigh(M)
    order=np.argsort(-vals)[:8]
    if len(order)!=8 or vals[order[-1]]<1e-10: raise ValueError('Insufficient usable rank')
    return move(U[:,order].T,anchor,z),vals[order]

def select(A,support,V,Z,j,seed,rep):
    keep=np.arange(len(V))!=j
    own=np.square(support@A.T).mean(0)
    energy=np.square(V[keep]@A.T)
    p=prev.soft(16*(Z[keep]@Z[j])[None])[0]
    risk=p@energy
    rng=np.random.default_rng([seed,rep,j,671])
    def top(a): return np.argsort(-a,kind='stable')[:2]
    pairs=dict(Top=[0,1],Next=[2,3],Mid=[3,4],Lower=[6,7],Mixed=[0,7],
               Random=rng.choice(8,2,replace=False),Own=top(own),
               All=top(own-energy.mean(0)),Shuffle=top(own-rng.permutation(p)@energy),
               Rival=top(own-risk))
    return pairs,own,risk

def evaluate(out,reps,data,weights,picks):
    pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step=data
    c=len(names)
    if c<=b or (c-b)%step: raise ValueError('Session split')
    V,Z,anchor,C,B,D=dual.prepare(pools[:b],text[:b],descs[:b],beta)
    raw=q@Z.T
    base=raw+.25*(area.energy(q,B,2)+area.energy(q,D,2))
    flat=C.reshape(b,-1)
    logs,summary=[],[]
    (out/'names.json').write_text(json.dumps(list(map(str,names))))
    for rep in range(reps):
        rng=np.random.default_rng(seed+rep)
        idx=np.stack([rng.choice(len(p),5,replace=False) for p in pools[b:]])
        np.testing.assert_array_equal(idx,picks[rep])
        records,details,locked=[],[],{}
        for session,end in enumerate(range(b,c+1,step)):
            parts={'G0':[raw],'G1':[base]}
            if session:
                for j in range(end-step,end):
                    s=pools[j][idx[j-b]]
                    mu=bm.unit(s.mean(0,keepdims=True))
                    z=bm.unit((1-beta)*bm.calibrate(mu,V,lam,tau)+beta*text[j:j+1])[0]
                    sample=cal.moment(s,z,anchor)
                    wt=prev.soft(16*(norm(text[:b])@norm(text[j]))[None])[0]
                    P=(wt@flat).reshape(sample.shape)
                    fixed=axes((1-.9)*sample+.9*P,anchor,z)
                    original=q@z
                    te=area.energy(q,[area.axes(descs[j],z,2)],2)[:,0]
                    plain=original+.25*(te+area.energy(q,[area.axes(s,z,2)],2)[:,0])
                    records.append((s,mu[0],z,sample,fixed,original,te,plain))
                v=np.vstack([V]+[r[1] for r in records])
                centers=np.vstack([Z]+[r[2] for r in records])
            for i,(s,mu,z,sample,fixed,original,te,plain) in enumerate(records):
                j=b+i
                parts['G0'].append(original)
                parts['G1'].append(plain)
                donors=weights[rep,session,j]
                ids=list(donors)
                w=np.array(list(donors.values()))
                if min(ids)<0 or max(ids)>=b or not np.isclose(w.sum(),1) or min(w)<0:
                    raise ValueError('Invalid weights')
                P=(w@flat[ids]).reshape(sample.shape)
                soft=axes((1-.9)*sample+.9*P,anchor,z)
                for prefix,(A,eigen) in [('G4',fixed),('SoftDynamic',soft)]:
                    pairs,own,risk=select(A,s,v,centers,j,seed,rep)
                    E=np.square(q@A.astype('f').T)
                    for tag,k in pairs.items():
                        method=prefix if tag=='Top' else prefix+'_'+tag
                        pred=original+.25*(te+E[:,k].sum(1))
                        parts.setdefault(method,[base]).append(pred)
                        if tag=='Rival':
                            frozen=locked.setdefault((prefix,j),pred)
                            parts.setdefault(prefix+'_RivalFrozen',[base]).append(frozen)
                    details.append(dict(session=session,target=j,prior=prefix,
                        **{tag:'+'.join(str(int(l)+1) for l in sorted(k)) for tag,k in pairs.items()},
                        **{key+str(n+1):a for key,arr in [('eig',eigen),('own',own),('risk',risk)]
                           for n,a in enumerate(arr)}))
            if not session:
                first={'G0':raw.argmax(1),'G1':base.argmax(1)}
                continue
            mask=y<end
            truth=y[mask]
            old=truth<b
            preds={}
            for m,part in parts.items():
                score=np.column_stack(part)[mask]
                if not np.isfinite(score).all(): raise ValueError(m)
                preds[m]=score.argmax(1)
            if session==1:
                mask0=y<b
                for m in preds:
                    acc0=100*(first['G0' if m=='G0' else 'G1'][mask0]==y[mask0]).mean()
                    logs.append(dict(repeat=rep,session=0,method=m,acc=acc0,
                        base=acc0,novel='',novel_to_base='',base_to_novel=0.))
            for m,pred in preds.items():
                hit=pred==truth
                row=dict(repeat=rep,session=session,method=m,acc=100*hit.mean(),
                    base=100*hit[old].mean(),novel=100*hit[~old].mean(),
                    novel_to_base=100*(pred[~old]<b).mean(),base_to_novel=100*(pred[old]>=b).mean())
                ref=m.split('_')[0]
                for key,ctrl in [('G0','G0'),('Top',ref),('All',ref+'_All'),('Frozen',ref+'_RivalFrozen'),
                                 ('Own',ref+'_Own'),('Shuffle',ref+'_Shuffle')]:
                    if ctrl not in preds:
                        for field in ('fixed_','lost_','to_base_'): row[field+key]=''
                        continue
                    ok=preds[ctrl]==truth
                    row['fixed_'+key]=int((hit&~ok).sum())
                    row['lost_'+key]=int((~hit&ok).sum())
                    row['to_base_'+key]=int((~old&ok&(pred<b)).sum())
                logs.append(row)
        for row in logs:
            if not row['session']:
                for k in logs[-1]: row.setdefault(k,'')
        bm.write(out/'sessions.csv',logs)
        bm.write(out/('directions_%02d.csv'%rep),details)
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=idx,y=y,**preds)
        print(out.name,'draw',rep+1,'/',reps,flush=True)
    for m in preds:
        rows=[r for r in logs if r['method']==m]
        last=[r for r in rows if r['session']==session]
        a=np.array([r['acc'] for r in last])
        row=dict(method=m,avg=np.mean([r['acc'] for r in rows]),final=a.mean(),sd=a.std())
        row.update({k:('' if last[0][k]=='' else np.mean([r[k] for r in last])) for k in last[0] if k not in ('method','session','repeat','acc')})
        for key in ('G0','Top','All','Frozen','Own','Shuffle'):
            if last[0]['fixed_'+key]=='':
                row['delta_'+key]=row['wins_'+key]=''
                continue
            net=np.array([r['fixed_'+key]-r['lost_'+key] for r in last])
            row['delta_'+key]=net.mean()*100/len(y)
            row['wins_'+key]=int((net>0).sum())
        summary.append(row)
        print(out.name,m,'Final %.3f vs Top %+.3f'%(row['final'],row['delta_Top']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--soft',default='auto',help='previous soft graph directory or ZIP')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    a=p.parse_args()
    if a.reps<1: p.error('Positive repetitions required')
    if a.soft!='auto': a.soft=str(Path(a.soft).resolve())
    os.chdir(bm.REPO)
    from main import setup_cfg
    root=Path('output')/datetime.now().strftime('bimc_direction_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print(root,flush=True)
    (root/'README.txt').write_text(NOTES)
    (root/'args.json').write_text(json.dumps(vars(a),indent=2))
    for f in (__file__,dual.__file__,prev.__file__,cal.__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    allrows=[]
    for ds in area.DATASETS if a.dataset=='all' else [a.dataset]:
        out=root/ds
        out.mkdir()
        path,weights,names,config,picks=archive(a.soft,ds,a.reps)
        print(ds,'soft graph from',path,flush=True)
        (out/'soft_source.txt').write_text(str(path))
        cfg=setup_cfg('configs/datasets/'+ds+'.yaml',a.train_cfg)
        if cfg.dump().strip()!=config.strip():
            raise ValueError('Use the same config as the soft graph: '+str(path))
        data=prev.encode(ds,a,out,bm.description_path(cfg.DATASET.GPT_PATH,out))
        if list(map(str,data[2]))!=names: raise ValueError('Class order differs')
        allrows.extend(dict(dataset=ds,**r) for r in evaluate(out,a.reps,data,weights,picks))
        bm.write(root/'all_results.csv',allrows)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)

if __name__=='__main__':
    main()
