"""Exploratory final-session E3/E4. Never use test sweeps to select benchmark weights.
Run python scripts/probe_aggregation.py --dataset all. Only training images enter
prototypes. Each repeat samples nested supports. beta weights text. In interventions
'own' updates only the true class from text to fusion, 'others' only rivals.
These label-aware diagnostics are not deployable classifiers. Counts are per class.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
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
            opts.LAMBDA_I,opts.TAU,cfg.SEED)


def probe(out,reps,shots,pools,b,names,text,q,y,beta,lam,tau,seed):
    if min(map(len,pools[b:]))<max(shots):
        raise ValueError('Not enough train images, reduce --shots')
    base=unit(np.stack([x.mean(0) for x in pools[:b]]))
    tq=q@text.T
    tn=unit(text)
    st=q@tn.T
    pt=st.argmax(1)
    ix=np.arange(len(y))
    rows=[np.flatnonzero(y==c) for c in range(len(names))]
    def rival(s):
        tmp=s.copy()
        tmp[ix,y]=-np.inf
        return tmp.max(1)
    rt=rival(st)
    with (out/'classes.csv').open('w',newline='') as f, (out/'pairs.csv').open('w',newline='') as g:
        w,p=csv.writer(f),csv.writer(g)
        w.writerow('repeat shots beta class_id name group n text_ok fused_ok rescued lost own_ok others_ok own_score_delta rival_score_delta'.split())
        p.writerow('repeat shots actual predicted text_errors fused_errors lost_to_rival'.split())
        for rep in range(reps):
            rng=np.random.default_rng(seed+rep)
            samples=[x[rng.choice(len(x),max(shots),replace=False)] for x in pools[b:]]
            for k in shots:
                v=unit(np.stack([x[:k].mean(0) for x in samples]))
                a=tau*(v@base.T)
                a=np.exp(a-a.max(1,keepdims=True))
                v=np.vstack([base,unit((1-lam)*v+lam*unit(a@base))])
                vq=q@v.T
                for t in sorted(set([float(beta)]+[j/10 for j in range(11)])):
                    norm=np.linalg.norm((1-t)*v+t*text,axis=1)
                    s=st if t==1 else ((1-t)*vq+t*tq)/norm
                    if not np.isfinite(s).all():
                        raise ValueError('Nonfinite scores')
                    pred=s.argmax(1)
                    rs=rival(s)
                    for c,r in enumerate(rows):
                        hit=pred[r]==c
                        good=pt[r]==c
                        own=s[r,c]
                        ref=st[r,c]
                        w.writerow([rep,k,t,c,names[c],'base' if c<b else 'novel',len(r),
                            good.sum(),hit.sum(),(hit&~good).sum(),(good&~hit).sum(),
                            (own>rt[r]).sum(),(ref>rs[r]).sum(),
                            (own-ref).mean(),(rs[r]-rt[r]).mean()])
                        if t==beta:
                            for j in np.union1d(pred[r],pt[r]):
                                if j!=c:
                                    wrong=pred[r]==j
                                    p.writerow([rep,k,names[c],names[j],(pt[r]==j).sum(),
                                                wrong.sum(),(wrong&good).sum()])
            f.flush()
            g.flush()
            print('repeat',rep+1,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    datasets=['miniimagenet','cub200','cifar100']
    ap.add_argument('--dataset',choices=datasets+['all'],default='miniimagenet')
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    ap.add_argument('--reps',type=int,default=10)
    ap.add_argument('--shots',type=int,nargs='+',default=[1,3,5,10])
    args=ap.parse_args()
    if args.reps<1 or min(args.shots)<1:
        ap.error('positive repeats and shots required')
    for ds in datasets if args.dataset=='all' else [args.dataset]:
        out=Path('output/aggregation_probe')/ds/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True)
        probe(out,args.reps,sorted(set(args.shots)),*encode(ds,args,out))
