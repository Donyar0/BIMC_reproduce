"""Full-training reference, not FSCIL accuracy. Same test image, fixed rival.
For errors rival=original BiMC prediction, otherwise strongest wrong class.
Positive gap = correct class outscores rival. Pair tables use ALL images of
each true class against the same rival, including images predicted elsewhere.
No test labels used in prototype fitting or global predictions.
"""
from test_class_weights import prototypes
from reference_aggregation import write
import zipfile
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def encode(dataset,args,out):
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
    dm.num_inc_shot=-1
    pools=[]
    def images(loader):
        for batch in loader:
            z=model.extract_img_feature(batch['image']).float().cpu().numpy()
            yield unit(z),batch['label'].numpy()
    with torch.no_grad():
        for i,classes in enumerate(dm.class_index_in_task):
            print(dataset,'encode train',i,flush=True)
            z,y=zip(*images(dm.get_dataloader(i,source='train',mode='test')))
            z,y=np.concatenate(z),np.concatenate(y)
            pools.extend([z[y==c] for c in classes])
        t,_=model.inference_text_feature(names,dm.template,0)
        _,_,desc=model.inference_all_description_feature(class_names=names,
            gpt_path=cfg.DATASET.GPT_PATH,cls_begin_index=0)
        text=((1-opts.LAMBDA_T)*t.float()+opts.LAMBDA_T*desc.float()).cpu().numpy()
        q,y=zip(*images(dm.get_dataloader(dm.num_tasks-1,source='test',mode='test')))
    return (pools,b,names,text,np.concatenate(q),np.concatenate(y),cfg.DATASET.BETA,
            opts.LAMBDA_I,opts.TAU,t.float().cpu().numpy())



def analyze(out,pools,b,names,text,q,y,beta,lam,tau,prompt):
    c=len(names)
    assert min(map(len,pools))>=5 and np.array_equal(np.unique(y),np.arange(c))
    v0=unit(np.stack([x.mean(0) for x in pools]))
    v1=prototypes(pools,b,lam,tau)
    def fuse(v,t):
        return unit((1-beta)*v+beta*t)
    bases=dict(visual_raw=v0,visual=v1,prompt=unit(prompt),text=unit(text),
               neither=fuse(v0,prompt),visual_only_cal=fuse(v1,prompt),
               text_only_cal=fuse(v0,text),fused=fuse(v1,text))
    scores={m:q@p.T for m,p in bases.items()}
    # A diagnostic local classifier. Compute against training data only.
    local=np.empty((len(y),c),np.float32)
    for j,x in enumerate(pools):
        for start in range(0,len(q),1024):
            sl=slice(start,start+1024)
            local[sl,j]=np.partition(q[sl]@x.T,-5,axis=1)[:,-5:].mean(1)
    scores['top5_mean']=local
    assert all(np.isfinite(s).all() for s in scores.values())
    preds={m:s.argmax(1) for m,s in scores.items()}
    i=np.arange(len(y))
    other=scores['fused'].copy()
    other[i,y]=-np.inf
    rival=other.argmax(1)
    err=preds['fused']!=y
    assert np.array_equal(rival[err],preds['fused'][err])
    summary=[]
    for group,mask in [('all',y>=0),('base',y<b),('novel',y>=b)]:
        for m,p in preds.items():
            ok=p==y
            summary.append(dict(group=group,method=m,n=int(mask.sum()),
                accuracy=100*ok[mask].mean(),correct_when_fused_wrong=int((mask&ok&err).sum()),
                wrong_when_fused_correct=int((mask&~ok&~err).sum())))
    write(out/'summary.csv',summary)
    rows=[]
    for h,(a,j) in enumerate(zip(y,rival)):
        row=dict(index=h,label=a,name=names[a],group='base' if a<b else 'novel',
                 rival=names[j],fused_wrong=int(err[h]))
        for m,s in scores.items():
            row[m+'_pred']=preds[m][h]
            row[m+'_true']=s[h,a]
            row[m+'_rival']=s[h,j]
            row[m+'_gap']=s[h,a]-s[h,j]
        rows.append(row)
    write(out/'samples.csv',rows)
    pairs=[]
    for a in range(c):
        use=y==a
        for j in np.unique(preds['fused'][use&err]):
            wrong=use&(preds['fused']==j)
            right=use&~err
            row=dict(actual=names[a],rival=names[j],n=int(use.sum()),errors=int(wrong.sum()),
                     correct=int(right.sum()),reverse=int(((y==j)&(preds['fused']==a)).sum()))
            for m,s in scores.items():
                gap=s[:,a]-s[:,j]
                row[m+'_wins_on_errors']=int((wrong&(gap>0)).sum())
                row[m+'_correct_on_errors']=int((wrong&(preds[m]==a)).sum())
                row[m+'_error_gap']=gap[wrong].mean()
                row[m+'_correct_gap']=gap[right].mean() if right.any() else ''
                row[m+'_all_gap']=gap[use].mean()
                if m in bases:
                    row[m+'_proto_cos']=bases[m][a]@bases[m][j]
            pairs.append(row)
    if pairs:
        write(out/'pairs.csv',sorted(pairs,key=lambda r:-r['errors']))
    # Compact original-space directions for follow-up projection/score checks.
    np.savez_compressed(out/'geometry.npz',q=q,y=y,names=np.asarray(names,dtype=str),
                        base_count=b,**bases,top5_mean=local)
    print(out,[(r['method'],round(r['accuracy'],2)) for r in summary if r['group']=='all'],flush=True)


if __name__=='__main__':
    ds=['cub200','cifar100','miniimagenet']
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=ds+['all'],default='all')
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    args=ap.parse_args()
    root=Path('output')/datetime.now().strftime('geometry_%Y%m%d_%H%M%S_%f')
    for dataset in ds if args.dataset=='all' else [args.dataset]:
        out=root/dataset
        out.mkdir(parents=True)
        analyze(out,*encode(dataset,args,out))
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in root.glob('*/*'):
            z.write(p,p.relative_to(root))
        for name in [Path(__file__).name,'probe_aggregation.py','reference_aggregation.py','test_class_weights.py']:
            z.write(Path(__file__).with_name(name),name)
    print('Results:',str(root)+'.zip')
