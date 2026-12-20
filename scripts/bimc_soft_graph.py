"""Paired single-source vs soft multi-source interventions with frozen dual graphs."""
import bimc_dual_graph as dual
from bimc_dual_graph import prev,bm,area,cal,np,norm,move,Path,datetime
import os,io,zipfile,json,argparse,shutil

NOTES="""G0, G1, G4, Static and Dual reproduce previous controls.
All new rules use alpha=.9 and the same deduplicated union of the top two
text and top two visual donors (2-4 sources). Hard picks maximum predicted
gain minus risk. Soft uses softmax of standardized gain minus risk.
GainSoft omits risk. Uniform averages the same donors. Static locks weights
on arrival. Dynamic recomputes against the entire seen set. No action gate
in matched controls. Mix trace-normalized second moments BEFORE top-2 PCA.
Single-source predicted utilities are proxies, not measured mixture utility.
effective_sources = 1/sum(w^2). turnover = half L1 vs arrival.
Rates and weights come from frozen base-dev heads only. Same paired support
RNG and offline CLIP encoding as the dual graph experiment. Avg includes
base session. Flips count final test images per draw. Compare SoftDynamic
vs HardDynamic, Uniform, GainSoftDynamic, SoftStatic, G4 and G0.
"""

def archive(path,ds):
    if path=='auto':
        paths=sorted(Path('output').glob('bimc_dual_graph_*'),reverse=True)
    else:
        paths=[Path(path)]
    for p in paths:
        keys=[ds+'/'+s for s in ['model.npz','names.json','config.yaml']]
        if p.is_dir() and all((p/k).is_file() for k in keys):
            data=[(p/k).read_bytes() for k in keys]
        elif p.suffix=='.zip' and p.is_file():
            with zipfile.ZipFile(p) as z:
                if not set(keys)<=set(z.namelist()): continue
                data=[z.read(k) for k in keys]
        else: continue
        with np.load(io.BytesIO(data[0]),allow_pickle=False) as f:
            model=tuple(f[k] for k in ('mean','avg','w'))
        return p,model,json.loads(data[1]),data[2].decode()
    raise FileNotFoundError('Pass --dual pointing to a complete dual graph folder or zip for '+ds)

def weights(values):
    z=values-values.mean()
    return prev.soft((z/max(z.std(),1e-8))[None])[0]

def mix(r,sample,prior,anchor,w,q):
    P=(w@prior.reshape(len(w),-1)).reshape(sample.shape)
    A=move(cal.top((1-.9)*sample+.9*P,2),anchor,r[1])
    return (q@r[1])+.25*(area.energy(q,[A],2)[:,0]+area.energy(q,[r[3]],2)[:,0])

def evaluate(out,reps,model,inputs):
    pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step=inputs
    c=len(names)
    mean,avg,w=model
    if c<=b or (c-b)%step or min(map(len,pools[b:]))<5:
        raise ValueError('Invalid session split')
    V,Z,anchor,C,B,D=dual.prepare(pools[:b],text[:b],descs[:b],beta)
    raw=q@Z.T
    base=raw+.25*(area.energy(q,B,2)+area.energy(q,D,2))
    methods=['G0','G1','G4','Static','Dual','Uniform','HardStatic','HardDynamic',
             'SoftStatic','SoftDynamic','GainSoftDynamic']
    logs,choices=[],[]
    (out/'names.json').write_text(json.dumps(list(map(str,names))))
    for rep in range(reps):
        rng=np.random.default_rng(seed+rep)
        records,trial,original,picks,static,samples=[],[],[],[],[],[]
        for session,end in enumerate(range(b,c+1,step)):
            if session:
                for j in range(end-step,end):
                    sel=rng.choice(len(pools[j]),5,replace=False)
                    picks.append(sel)
                    support=pools[j][sel]
                    r=dual.candidate(support,text[j],descs[j],V,text[:b],C,anchor,
                                     beta,lam,tau,np.arange(b))
                    records.append(r)
                    samples.append(cal.moment(support,r[1],anchor))
                    trial.append(dual.scores(q,r))
                    original.append(q@r[1])
            parts={m:[raw if m=='G0' else base] for m in methods}
            if session:
                v=np.vstack([V]+[r[0] for r in records])
                z=np.vstack([Z]+[r[1] for r in records])
                t=norm(text[:end])
            for i,r in enumerate(records):
                j=b+i
                X=dual.features(r,text[j],v,t,z,j)
                rates=np.clip((X-mean)@w+avg,0,1)
                rates[0]=0
                rates[:,j]=0
                if not np.isfinite(rates).all(): raise ValueError('Nonfinite rates')
                sel=dual.decide(rates,b,r[4])
                ix=[a for a,label in enumerate(r[4]) if label.startswith('src') and label.endswith('_0.9')]
                ids=[int(r[4][a].split('_')[0][3:]) for a in ix]
                if len(set(ids))!=len(ids) or len(ids)<2: raise ValueError('Donor pool')
                gain=rates[ix,:,:2].sum((1,2))
                risk=rates[ix,:,2:].sum((1,2))
                net=gain-risk
                soft=weights(net)
                g=weights(gain)
                hard=int(net.argmax())
                prior=C[ids]
                def score(a):
                    return mix(r,samples[i],prior,anchor,a,q)
                cur=score(soft)
                if i==len(static):
                    static.append((sel['Dual'],hard,soft,cur,score(np.full(len(ids),1/len(ids)))))
                locked,first,initial,frozen,uniform=static[i]
                for m,a in [('G1',0),('G4',sel['G4']),('Static',locked),('Dual',sel['Dual']),
                            ('HardStatic',ix[first]),('HardDynamic',ix[hard])]:
                    parts[m].append(trial[i][:,a])
                parts['G0'].append(original[i])
                parts['SoftStatic'].append(frozen)
                parts['SoftDynamic'].append(cur)
                parts['Uniform'].append(uniform)
                parts['GainSoftDynamic'].append(score(g))
                for k,src in enumerate(ids):
                    choices.append(dict(repeat=rep,session=session,target=j,source=src,
                        gain=gain[k],risk=risk[k],net=net[k],soft=soft[k],gain_soft=g[k],
                        initial=initial[k],hard=int(k==hard),initial_hard=int(k==first),
                        effective_sources=1/(soft@soft),turnover=abs(soft-initial).sum()/2))
            mask=y<end
            truth=y[mask]
            old=truth<b
            preds={}
            for m,p in parts.items():
                scores=np.column_stack(p)[mask]
                if not np.isfinite(scores).all(): raise ValueError(m)
                preds[m]=scores.argmax(1)
            for m,pred in preds.items():
                hit=pred==truth
                row=dict(repeat=rep,session=session,method=m,acc=100*hit.mean(),
                         base=100*hit[old].mean(),novel=100*hit[~old].mean() if session else '',
                         novel_to_base=100*(pred[~old]<b).mean() if session else '',
                         base_to_novel=100*(pred[old]>=b).mean())
                for ref in methods:
                    ok=preds[ref]==truth
                    row['fixed_'+ref]=int((hit&~ok).sum())
                    row['lost_'+ref]=int((~hit&ok).sum())
                    row['new_to_base_'+ref]=int((~old&ok&(pred<b)).sum())
                logs.append(row)
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=np.stack(picks),y=y,**preds)
        bm.write(out/'sessions.csv',logs)
        bm.write(out/'weights.csv',choices)
        print(out.name,'draw',rep+1,'/',reps,flush=True)
    summary=[]
    for m in methods:
        rows=[r for r in logs if r['method']==m]
        last=[r for r in rows if r['session']==session]
        a=np.array([r['acc'] for r in last])
        row=dict(method=m,avg=np.mean([r['acc'] for r in rows]),final=a.mean(),sd=a.std())
        row.update({k:np.mean([r[k] for r in last]) for k in last[0] if k not in ('method','session','repeat','acc')})
        for ref in methods:
            delta=a-np.array([r['acc'] for r in logs if r['method']==ref and r['session']==session])
            row['delta_'+ref]=delta.mean()
            row['wins_'+ref]=int((delta>1e-9).sum())
        summary.append(row)
        print(out.name,m,'Final %.3f vs G4 %+.3f'%(row['final'],row['delta_G4']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dual',default='auto',help='previous dual graph directory or ZIP')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    a=p.parse_args()
    if a.reps<1: p.error('Positive repetitions required')
    if a.dual!='auto': a.dual=str(Path(a.dual).resolve())
    os.chdir(bm.REPO)
    from main import setup_cfg
    root=Path('output')/datetime.now().strftime('bimc_soft_graph_%Y%m%d_%H%M%S_%f')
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
        path,model,names,config=archive(a.dual,ds)
        print(ds,'frozen model from',path,flush=True)
        (out/'dual_source.txt').write_text(str(path))
        cfg=setup_cfg('configs/datasets/'+ds+'.yaml',a.train_cfg)
        if cfg.dump().strip()!=config.strip():
            raise ValueError('Use the same config as the frozen model: '+str(path))
        data=prev.encode(ds,a,out,bm.description_path(cfg.DATASET.GPT_PATH,out))
        if list(map(str,data[2]))!=names: raise ValueError('Class order differs')
        np.savez(out/'model.npz',mean=model[0],avg=model[1],w=model[2])
        allrows.extend(dict(dataset=ds,**r) for r in evaluate(out,a.reps,model,data))
        bm.write(root/'all_results.csv',allrows)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)

if __name__=='__main__':
    main()
