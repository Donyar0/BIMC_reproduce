"""Predict relative single-source transfer gain using base-only directed edges.
Run python scripts/bimc_transfer_predictor.py --graph output/bimc_transfer_graph_...
Supports an extracted directory or zip. --audit-only needs NumPy, no GPU.
"""
import bimc_area_calibration as cal
from bimc_area_calibration import area,bm,np,norm,move
from pathlib import Path
import argparse
import csv
import io
import json
import os
import shutil
import zipfile
from datetime import datetime

NOTES = """Audit: leave out every edge with a given target, train only on other
targets' dev_net_pp. Compare chosen single donors using audit queries only.
Held targets may still occur as sources or competitors. Base audit is diagnostic;
only the incremental evaluation uses truly unseen classes. Queries, source
draws and graph targets are not independent statistical replicates.
Features: per-target standardized text-text and visual-visual cosine and their
quadratic terms. Graph adds source mean gain after centering each target;
source history for a training edge excludes its own target. Directed additionally
uses source vision to target text and source text to target vision. A separate
ridge is fitted per dataset and frozen before any novel episodes. Predictions
are relative rankings, not expected absolute accuracies.
Audit-only consumes archived TT and VV, not cross-modal features absent there.
Full runs reconstruct cross-modal features from base fit/support images and
check TT and VV against the archive. Original graph uses mean of 10 support
draws; novel episodes use only the current 5-shot draw per class.
G0 BiMC, G1 raw VT, G2 uniform, G3 visual blend, G4 text blend, TT1/VV1
single nearest. History1 uses donor history. Relation1 and Graph1 isolate
pair features and history. Directed1 = full single-donor rule, DirectedMix =
softmax of within-target standardized predicted gains, an exploratory extension
because labels are single-source interventions. No oracle, no test selection.
Uses same offline encoding and 5-shot RNG as G0-G4. Only selected novel features
are given to the calibration stage, each class is independent. Avg includes
session 0. Deltas are percentage points. Always report comparisons with G0/G4.
"""

def graph_path(value,ds):
    if value!='auto':
        return Path(value).resolve()
    paths=sorted(Path('output').glob('bimc_transfer_graph_*/'+ds+'/edges.csv'),reverse=True)
    for p in paths:
        if (p.parent/'plan.json').is_file():
            return p.parents[1]
    for p in sorted(Path('output').glob('bimc_transfer_graph_*.zip'),reverse=True):
        with zipfile.ZipFile(p) as z:
            if ds+'/plan.json' in z.namelist():
                return p
    raise FileNotFoundError('Pass --graph pointing to the original graph directory or ZIP')


def load_graph(path,ds):
    def read(name):
        if path.is_dir():
            return (path/name).read_text(encoding='utf8')
        with zipfile.ZipFile(path) as z:
            return z.read(name).decode('utf8')
    cfg=json.loads(read('args.json'))
    if abs(cfg['alpha']-.9)>1e-8:
        raise ValueError('Requires graph alpha=.9')
    plan=json.loads(read(ds+'/plan.json'))
    n=len(plan['names'])
    ids=np.array([np.delete(np.arange(n),j) for j in range(n)])
    cols=('text_cos','visual_cos','dev_net_pp','net_pp')
    mat=np.full((n,n,len(cols)),np.nan)
    for r in csv.DictReader(io.StringIO(read(ds+'/edges.csv'))):
        j,i=int(r['target']),int(r['source'])
        if i==j or np.isfinite(mat[j,i,0]):
            raise ValueError('Invalid directed edge')
        mat[j,i]=[float(r[k]) for k in cols]
    a=mat[np.arange(n)[:,None],ids]
    if not np.isfinite(a).all():
        raise ValueError('Incomplete graph')
    return plan,ids,a[:,:,:2],a[:,:,2],a[:,:,3]


def standard(x):
    return (x-x.mean(axis=1,keepdims=True))/np.maximum(x.std(axis=1,keepdims=True),1e-10)


def design(x):
    z=standard(x)
    p=[z[:,:,i] for i in range(z.shape[2])]
    p+= [p[i]*p[j] for i in range(z.shape[2]) for j in range(i+1)]
    return standard(np.stack(p,axis=2))


def fit(x,ids,dev,n,history):
    # Only relative utility among sources is identifiable within a target.
    y=dev-dev.mean(axis=1,keepdims=True)
    count=np.bincount(ids.ravel(),minlength=n)
    total=np.bincount(ids.ravel(),weights=y.ravel(),minlength=n)
    prior=total/np.maximum(count,1)
    F=design(x)
    if history:
        loo=(total[ids]-y)/np.maximum(count[ids]-1,1)
        F=np.dstack((F,standard(loo)))
    X=F.reshape(-1,F.shape[-1])
    weights=np.linalg.solve(X.T@X+.05*len(X)*np.eye(X.shape[1]),X.T@y.ravel())
    return weights,prior


def train(x,ids,dev,n):
    r,p=fit(x[:,:,:2],ids,dev,n,False)
    g,_=fit(x[:,:,:2],ids,dev,n,True)
    model=dict(Relation1=r,Graph1=g,history=p)
    if x.shape[2]==4:
        model['Directed1']=fit(x,ids,dev,n,True)[0]
    return model


def infer(model,x,ids):
    h=standard(model['history'][ids])
    f=design(x[:,:,:2])
    scores=dict(TT1=x[:,:,0],VV1=x[:,:,1],History1=h,Relation1=f@model['Relation1'],
                Graph1=np.dstack((f,h))@model['Graph1'])
    if 'Directed1' in model:
        scores['Directed1']=np.dstack((design(x),h))@model['Directed1']
    return scores


def audit(out,x,ids,dev,held):
    n=len(x)
    rows=[]
    for j in range(n):
        keep=np.arange(n)!=j
        model=train(x[keep],ids[keep],dev[keep],n)
        scores=infer(model,x[j:j+1],ids[j:j+1])
        for method,s in scores.items():
            col=int(s[0].argmax())
            rows.append(dict(target=j,method=method,source=ids[j,col],net_pp=held[j,col]))
        rows.append(dict(target=j,method='RandomExpected',source='',net_pp=held[j].mean()))
    bm.write(out/'audit_choices.csv',rows)
    methods=list(scores)+['RandomExpected']
    means=[]
    for m in methods:
        v=np.array([r['net_pp'] for r in rows if r['method']==m])
        if m=='TT1':
            text=v
        means.append(dict(method=m,net_pp=v.mean(),vs_text_pp=(v-text).mean(),
                          wins=int((v>text+1e-9).sum()),losses=int((v<text-1e-9).sum())))
        print(out.name,m,round(float(v.mean()),6),flush=True)
    bm.write(out/'audit_summary.csv',means)
    return means


def expanded(plan,ids,x,pools,names,text):
    n=len(ids)
    if list(map(str,names[:n]))!=plan['names']:
        raise ValueError('Graph/base names or order differ')
    t=norm(text[:n])
    src=norm(np.stack([p[r['fit']].mean(0) for p,r in zip(pools,plan['split'])]))
    trg=np.stack([norm(p[np.asarray(r['supports'])].mean(1)).mean(0)
                  for p,r in zip(pools,plan['split'])])
    def pairs(z):
        return np.take_along_axis(z,ids,axis=1)
    for name,a,b in [('TT',pairs(t@t.T),x[:,:,0]),('VV',pairs(trg@src.T),x[:,:,1])]:
        diff=np.max(np.abs(a-b))
        if diff>.002:
            raise ValueError('%s graph mismatch %.5g; check class and image order, features, seed'%(name,diff))
    return np.dstack((x,pairs(t@src.T),pairs(trg@t.T)))


def encode(dataset,args,out,prompts):
    import torch
    from main import setup_cfg, set_seed, set_gpu
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC
    cfg=setup_cfg('configs/datasets/'+dataset+'.yaml',args.train_cfg)
    set_gpu(cfg.DEVICE.GPU_ID)
    set_seed(cfg.SEED)
    dm=DatasetManager(cfg)
    model=BiMC(cfg,dm.template,cfg.DEVICE.DEVICE_NAME).eval()
    opts=cfg.TRAINER.BiMC
    assert not opts.USING_ENSEMBLE and opts.TEXT_CALIBRATION and opts.VISION_CALIBRATION
    (out/'config.yaml').write_text(cfg.dump())
    names=list(dm.class_names)
    ids=np.concatenate(dm.class_index_in_task)
    assert np.array_equal(ids,np.arange(len(names)))
    b=len(dm.class_index_in_task[0])
    # Graph split indices refer to canonical within-class order. The original
    # G0 loader randomly permutes even a full 500-shot base pool.
    dm.num_base_shot=-1
    dm.num_inc_shot=-1
    pools=[]
    def images(loader):
        for batch in loader:
            z=model.extract_img_feature(batch['image']).float().cpu().numpy()
            yield bm.unit(z),batch['label'].numpy()
    with torch.no_grad():
        for i,classes in enumerate(dm.class_index_in_task):
            print(dataset,'encode train',i,flush=True)
            z,y=zip(*images(dm.get_dataloader(i,source='train',mode='test')))
            z,y=np.concatenate(z),np.concatenate(y)
            pools.extend([z[y==c] for c in classes])
        t,_=model.inference_text_feature(names,dm.template,0)
        in_desc,in_labels,desc=model.inference_all_description_feature(class_names=names,
            gpt_path=str(prompts),cls_begin_index=0)
        text=((1-opts.LAMBDA_T)*t.float()+opts.LAMBDA_T*desc.float()).cpu().numpy()
        q,y=zip(*images(dm.get_dataloader(dm.num_tasks-1,source='test',mode='test')))
    ids=in_labels.cpu().numpy()
    all_d=in_desc.float().cpu().numpy()
    descriptions=[bm.unit(all_d[ids==i]) for i in range(len(names))]
    nbase=cfg.DATASET.NUM_BASE_SHOT
    if nbase>0 and any(len(x)!=nbase for x in pools[:b]):
        raise ValueError('Configured baseline must use the full base pool')
    return (pools,b,names,text,np.concatenate(q),np.concatenate(y),cfg.DATASET.BETA,
            opts.LAMBDA_I,opts.TAU,cfg.SEED,descriptions,
            opts.LAMBDA_T,cfg.DATASET.NUM_INC_CLS)



def soft(x):
    a=np.exp(x-x.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True)


def policies(model,base,bt,mu,nt):
    t=norm(nt)@norm(bt).T
    v=mu@base.T
    x=np.stack((t,v,norm(nt)@norm(base).T,norm(mu)@norm(bt).T),axis=2)
    ids=np.broadcast_to(np.arange(len(base)),t.shape)
    s=infer(model,x,ids)
    weights=dict(G2=np.full_like(t,1/len(base)),G3=soft(16*v),G4=soft(16*t))
    for m,a in s.items():
        w=np.zeros_like(t)
        w[np.arange(len(a)),a.argmax(1)]=1.
        weights[m]=w
    weights['DirectedMix']=soft(standard(s['Directed1']))
    return weights,s


def classify(out,args,model,inputs):
    pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step=inputs
    c=len(names)
    if not (c>b and (c-b)%step==0 and min(map(len,pools[b:]))>=5
            and np.array_equal(np.unique(y),np.arange(c))):
        raise ValueError('Check session split, labels and support count')
    base=bm.unit(np.stack([p.mean(0) for p in pools[:b]]))
    bz=bm.unit((1-beta)*base+beta*text[:b])
    anchor=norm(bz.mean(0))
    B=cal.bank(pools[:b],bz,2)
    C=np.stack([cal.moment(x,z,anchor) for x,z in zip(pools[:b],bz)])
    br=q@bz.T
    bs=br+.25*(area.energy(q,B,2)+area.energy(q,cal.bank(descs[:b],bz,2),2))
    rows,choices=[],[]
    for rep in range(args.reps):
        rng=np.random.default_rng(seed+rep)
        picks=[]
        stored={}
        for session,end in enumerate(range(b+step,c+1,step),1):
            sl=slice(end-step,end)
            ids=[rng.choice(len(p),5,replace=False) for p in pools[sl]]
            picks.extend(ids)
            x=[p[i] for p,i in zip(pools[sl],ids)]
            mu=bm.unit(np.stack([p.mean(0) for p in x]))
            z=bm.unit((1-beta)*bm.calibrate(mu,base,lam,tau)+beta*text[sl])
            w,s=policies(model,base,text[:b],mu,text[sl])
            raw=q@z.T
            te=area.energy(q,cal.bank(descs[sl],z,2),2)
            sample=[cal.moment(u,p,anchor) for u,p in zip(x,z)]
            def score(A):
                return raw+.25*(area.energy(q,A,2)+te)
            chunk=dict(G0=raw,G1=score(cal.bank(x,z,2)))
            for method,W in w.items():
                if method in s:
                    P=C[W.argmax(1)]
                else:
                    P=(W@C.reshape(b,-1)).reshape(step,*C.shape[1:])
                A=np.stack([move(cal.top((1-.9)*a+.9*p,2),anchor,u)
                            for a,p,u in zip(sample,P,z)])
                chunk[method]=score(A)
            for i in range(step):
                choices.append(dict(repeat=rep,session=session,target=end-step+i,
                    name=names[end-step+i],**{m:int(a[i].argmax()) for m,a in s.items()}))
            for method,a in chunk.items():
                if not np.isfinite(a).all():
                    raise ValueError('Nonfinite score '+method)
                if session==1:
                    stored[method]=[br if method=='G0' else bs]
                stored[method].append(a)
        final={}
        for session,end in enumerate(range(b,c+1,step)):
            seen=y<end
            t=y[seen]
            mask=t<b
            for method,parts in stored.items():
                pred=np.column_stack(parts[:session+1])[seen].argmax(1)
                hit=pred==t
                ba=100*hit[mask].mean()
                na=100*hit[~mask].mean() if session else 0.
                rows.append(dict(repeat=rep,session=session,method=method,accuracy=100*hit.mean(),
                    base=ba,novel=na if session else '',harmonic=2*ba*na/max(ba+na,1e-10) if session else '',
                    base_to_novel=100*(pred[mask]>=b).mean(),
                    novel_to_base=100*(pred[~mask]<b).mean() if session else ''))
                if end==c:
                    final[method]=pred.astype('i')
        for row in rows[-len(final):]:
            pred=final[row['method']]
            for ref in ('G0','G1','G4'):
                before=final[ref]
                row['fixed_vs_'+ref]=int(((before!=y)&(pred==y)).sum())
                row['lost_vs_'+ref]=int(((before==y)&(pred!=y)).sum())
        np.savez_compressed(out/('rep_%02d.npz'%rep),y=y,support_indices=np.stack(picks),**final)
        for row in rows:
            for ref in ('G0','G1','G4'):
                for key in ('fixed_vs_','lost_vs_'):
                    row.setdefault(key+ref,'')
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'choices.csv',choices)
        print(out.name,'draw',rep+1,'/',args.reps,flush=True)
    def values(m,k='accuracy'):
        return np.array([r[k] for r in rows if r['method']==m and r['session']==(c-b)//step])
    summary=[]
    for m in stored:
        acc=values(m)
        row=dict(method=m,avg=np.mean([r['accuracy'] for r in rows if r['method']==m]),
                 final=acc.mean(),sd=acc.std(),**{k:values(m,k).mean() for k in
                 ('base','novel','harmonic','base_to_novel','novel_to_base')})
        for ref in ('G0','G1','G4'):
            for key in ('fixed_vs_','lost_vs_'):
                row[key+ref]=values(m,key+ref).mean()
        for ref in ('G0','G1','G4','TT1','VV1','Graph1'):
            diff=acc-values(ref)
            row['delta_'+ref]=diff.mean()
            row['wins_'+ref]=int((diff>1e-9).sum())
        summary.append(row)
        print(out.name,m,'Final %.3f Avg %.3f vs G4 %+.3f'%(row['final'],row['avg'],row['delta_G4']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary


def run(out,args,path,ds):
    plan,ids,x,dev,held=load_graph(path,ds)
    (out/'graph_source.txt').write_text(str(path))
    if args.audit_only:
        return audit(out,x,ids,dev,held)
    from main import setup_cfg
    cfg=setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg).DATASET
    inputs=encode(ds,args,out,bm.description_path(cfg.GPT_PATH,out))
    pools,b,names,text=inputs[:4]
    if b!=len(ids):
        raise ValueError('Base split differs from the transfer graph')
    x=expanded(plan,ids,x,pools[:b],names,text[:b])
    model=train(x,ids,dev,b)
    np.savez(out/'predictor.npz',**model)
    audit(out,x,ids,dev,held)
    return classify(out,args,model,inputs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',default='auto',help='transfer graph output directory or zip')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    if a.reps<1:
        p.error('Need positive repetitions')
    if a.graph!='auto':
        a.graph=str(Path(a.graph).resolve())
    os.chdir(bm.REPO)
    root=Path('output')/datetime.now().strftime('bimc_predictor_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Output',root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(a),indent=2))
    (root/'README.txt').write_text(NOTES)
    for f in (__file__,cal.__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    combined=[]
    for ds in area.DATASETS if a.dataset=='all' else [a.dataset]:
        out=root/ds
        out.mkdir()
        path=graph_path(a.graph,ds)
        print(ds,path,flush=True)
        results=run(out,a,path,ds)
        combined.extend(dict(dataset=ds,**row) for row in results)
        bm.write(root/'all_results.csv',combined)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)


if __name__=='__main__':
    main()
