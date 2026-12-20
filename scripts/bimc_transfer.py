"""Training-free BiMC transfer ablations. Run from repository root.
python scripts/bimc_transfer.py --reps 10
python scripts/bimc_transfer.py --geometry path/to/geometry.zip
Full-pool mode is diagnostic only. The 5-shot mode samples training data only.
ConCM-inspired joint relevance and QR-Prompt-inspired residuals, not replicas.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import csv
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def variants(v,text,b,lam,tau):
    """Each new row uses only itself and the base bank, never future classes."""
    t=unit(text)
    visual=v[b:]@v[:b].T
    semantic=t[b:]@t[:b].T
    def weights(s):
        a=np.exp(tau*(s-s.max(1,keepdims=True)))
        return a/a.sum(1,keepdims=True)
    def mix(target):
        return np.vstack([v[:b],unit((1-lam)*v[b:]+lam*unit(target))])
    result={'uncalibrated_visual':v}
    for mode,s in [('visual',visual),('joint',(visual+semantic)/2)]:
        w=weights(s)
        result['BiMC' if mode=='visual' else 'joint']=mix(w@v[:b])
        result[mode+'_residual']=mix(t[b:]+w@(v[:b]-t[:b]))
    result['mean_residual']=mix(t[b:]+(v[:b]-t[:b]).mean(0))
    return result


def evaluate(ds,rep,v,text,b,q,y,beta,lam,tau,step,reference=None):
    methods=variants(v,text,b,lam,tau)
    scores={m:q@unit((1-beta)*x+beta*text).T for m,x in methods.items()}
    if reference is not None:
        assert np.max(np.abs(scores['BiMC']-reference))<2e-6
        scores['BiMC']=reference
    rows=[]
    for session,end in enumerate(range(b,len(v)+1,step)):
        seen=y<end
        labels=y[seen]
        pred={m:s[seen,:end].argmax(1) for m,s in scores.items()}
        baseline=pred['BiMC']==labels
        for m,p in pred.items():
            ok=p==labels
            def acc(mask):
                return 100*ok[mask].mean() if mask.any() else ''
            rows.append(dict(dataset=ds,repeat=rep,session=session,method=m,
                accuracy=100*ok.mean(),base=acc(labels<b),novel=acc(labels>=b),
                fixed=int((ok&~baseline).sum()),lost=int((~ok&baseline).sum())))
    assert end==len(v)
    return rows


def cached(path,ds):
    with zipfile.ZipFile(path) as z:
        a=np.load(z.open(ds+'/geometry.npz'),allow_pickle=False)
        v,t,f,q,y=[a[k] for k in ('visual_raw','text','fused','q','y')]
        cfg=z.read(ds+'/config.yaml').decode()
        def field(k):
            return float(next(s.split(':',1)[1] for s in cfg.splitlines() if s.strip().startswith(k+':')))
        beta=field('BETA')
        # Recover original text norm by projecting the blend orthogonal to f.
        # f is the stored training-derived classifier, not a test feature.
        u=t-(t*f).sum(1,keepdims=True)*f
        r=-(a['visual']*u).sum(1,keepdims=True)/(u*u).sum(1,keepdims=True)
        text=t*r*((1-beta)/beta)
        return evaluate(ds,0,v,text,int(a['base_count']),q,y,beta,field('LAMBDA_I'),
                        field('TAU'),int(field('NUM_INC_CLS')),q@f.T)


def live(args,ds,out):
    from probe_aggregation import encode
    from main import setup_cfg
    cfg=setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg)
    pools,b,names,text,q,y,beta,lam,tau,seed=encode(ds,args,out)
    base=unit(np.stack([p.mean(0) for p in pools[:b]]))
    rows=[]
    for rep in range(args.reps):
        rng=np.random.default_rng(seed+rep)
        novel=unit(np.stack([p[rng.choice(len(p),5,replace=False)].mean(0) for p in pools[b:]]))
        rows.extend(evaluate(ds,rep,np.vstack([base,novel]),text,b,q,y,beta,lam,tau,cfg.DATASET.NUM_INC_CLS))
    return rows


def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    datasets=['cub200','cifar100','miniimagenet']
    ap.add_argument('--dataset',choices=datasets+['all'],default='all')
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    ap.add_argument('--reps',type=int,default=10)
    ap.add_argument('--geometry')
    args=ap.parse_args()
    if args.reps<1: ap.error('positive reps required')
    mode='full' if args.geometry else '5shot'
    root=Path('output')/(mode+datetime.now().strftime('_transfer_%Y%m%d_%H%M%S_%f'))
    summary=[]
    for ds in datasets if args.dataset=='all' else [args.dataset]:
        out=root/ds
        out.mkdir(parents=True)
        rows=cached(args.geometry,ds) if args.geometry else live(args,ds,out)
        save(out/'sessions.csv',rows)
        final=max(x['session'] for x in rows)
        ref=np.array([r['accuracy'] for r in rows if r['session']==final and r['method']=='BiMC'])
        for m in dict.fromkeys(r['method'] for r in rows):
            sub=[x for x in rows if x['method']==m]
            last=[x for x in sub if x['session']==final]
            delta=np.array([x['accuracy'] for x in last])-ref
            row=dict(dataset=ds,mode=mode,method=m,reps=len(last),
                     avg=np.mean([x['accuracy'] for x in sub]),
                     **{k:np.mean([x[k] for x in last]) for k in ['accuracy','base','novel','fixed','lost']},
                     delta=delta.mean(),sd_delta=delta.std(),wins=int((delta>0).sum()))
            summary.append(row)
            print(ds,m,*[round(float(row[k]),3) for k in ('accuracy','base','novel','delta')],flush=True)
    save(root/'summary.csv',summary)
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(root))
        for name in ('bimc_transfer.py','probe_aggregation.py'):
            p=Path(__file__).with_name(name)
            if p.exists(): z.write(p,name)
    print(str(root)+'.zip')
