"""BiMC 5-shot paired ablation, no ensemble. Run python scripts/bimc_matching.py.
M0 original; M1 image-guided descriptions; M2 description-guided support;
M3 both. Inspired by local matching, not a reproduction of SGLC.
Only current-class support and its descriptions enter transport. Base stays fixed.
The full train pool is encoded once to reproduce draws and compute reference
distances only. Never use reference or test metrics to choose weights.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import subprocess
import json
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


REPO=Path(__file__).resolve().parents[1]


def description_path(configured,out):
    path=Path(configured)
    if path.is_absolute():
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if (REPO/path).is_file():
        return REPO/path
    # Read a tracked file without touching the user's working tree.
    data=subprocess.run(['git','show','HEAD:'+path.as_posix()],cwd=REPO,
                        stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if data.returncode:
        raise FileNotFoundError(f'{REPO/path} also missing from HEAD: {data.stderr.decode()}')
    json.loads(data.stdout)
    copy=out/'recovered'/path.name
    copy.parent.mkdir(exist_ok=True)
    copy.write_bytes(data.stdout)
    print('Using Git copy:',copy,flush=True)
    return copy


def choose_run(args):
    old=vars(args).copy()
    resume=old.pop('resume')
    if resume:
        candidates=sorted(Path('output').glob('bimc_matching_*/args.json'),reverse=True) if resume=='latest' else [Path(resume)/'args.json']
        for p in candidates:
            if p.is_file() and json.loads(p.read_text())==old and not Path(str(p.parent)+'.zip').exists():
                return p.parent
        raise SystemExit('No unfinished matching run with these arguments. Omit --resume for a fresh run.')
    root=Path('output')/datetime.now().strftime('bimc_matching_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    (root/'args.json').write_text(json.dumps(old,indent=2))
    return root


def complete(out,reps,sessions):
    expected={'summary':4,'classes':4*reps*sessions[0],
              'sessions':4*reps*(2+5*sessions[1])}
    for name,count in expected.items():
        p=out/(name+'.csv')
        if not p.is_file():
            return False
        with p.open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=count or any(None in r.values() for r in rows):
            return False
    return True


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
        in_desc,in_labels,desc=model.inference_all_description_feature(class_names=names,
            gpt_path=str(prompts),cls_begin_index=0)
        text=((1-opts.LAMBDA_T)*t.float()+opts.LAMBDA_T*desc.float()).cpu().numpy()
        q,y=zip(*images(dm.get_dataloader(dm.num_tasks-1,source='test',mode='test')))
    ids=in_labels.cpu().numpy()
    all_d=in_desc.float().cpu().numpy()
    descriptions=[unit(all_d[ids==i]) for i in range(len(names))]
    return (pools,b,names,text,np.concatenate(q),np.concatenate(y),cfg.DATASET.BETA,
            opts.LAMBDA_I,opts.TAU,cfg.SEED,descriptions,
            opts.LAMBDA_T,cfg.DATASET.NUM_INC_CLS)



def transport(x,d,temp):
    # KL-relaxed Sinkhorn, marginal penalty = entropy temperature.
    # Balanced OT would give constant marginals and reproduce mean pooling.
    sim=x.astype(np.float64)@d.astype(np.float64).T
    K=np.exp(np.clip((sim-sim.max())/temp,-80,0))
    v=np.ones(len(d))
    for _ in range(32):
        u=(1/(len(x)*(K@v)))**.5
        v=(1/(len(d)*(K.T@u)))**.5
    plan=u[:,None]*K*v[None,:]
    plan/=plan.sum()
    return plan.sum(1).astype('f'),plan.sum(0).astype('f')


def calibrate(v,base,lam,tau):
    a=tau*(v@base.T)
    a=np.exp(a-a.max(1,keepdims=True))
    return unit((1-lam)*v+lam*unit(a@base))


def build(base,support,text,descs,lt,lam,tau,temp):
    b=len(base)
    weights=[transport(x,d,temp) for x,d in zip(support,descs[b:])]
    vx=unit(np.stack([x.mean(0) for x in support]))
    wx=unit(np.stack([w@x for (w,_),x in zip(weights,support)]))
    # Add only the reweighting delta to the original FP16-derived text
    # blend. Uniform transport leaves the M0 text exactly unchanged.
    mean=unit(np.stack([d.mean(0) for d in descs[b:]]))
    wd=unit(np.stack([w@d for (_,w),d in zip(weights,descs[b:])]))
    guided=text.copy()
    guided[b:]+=lt*(wd-mean)
    raw=np.vstack([base,calibrate(vx,base,lam,tau)])
    weighted=np.vstack([base,calibrate(wx,base,lam,tau)])
    return dict(M0=(raw,text),M1=(raw,guided),M2=(weighted,text),M3=(weighted,guided)),weights


def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measure(scores,y):
    pred=scores.argmax(1)
    i=np.arange(len(y))
    true=scores[i,y].copy()
    scores[i,y]=-np.inf
    competitor=scores.max(1)
    return pred,true,competitor


def run(out,args,pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step):
    c=len(names)
    assert len(descs)==len(pools)==c and (c-b)%step==0
    assert min(map(len,pools[b:]))>=5 and all(len(d)>0 for d in descs)
    assert np.array_equal(np.unique(y),np.arange(c))
    base=unit(np.stack([p.mean(0) for p in pools[:b]]))
    reference=unit(np.stack([p.mean(0) for p in pools[b:]]))
    sessions,classes,summary=[],[],[]
    frozen=q@unit((1-beta)*base+beta*text[:b]).T
    for rep in range(args.reps):
        rng=np.random.default_rng(seed+rep)
        picks=[rng.choice(len(p),5,replace=False) for p in pools[b:]]
        support=[p[k] for p,k in zip(pools[b:],picks)]
        variants,weights=build(base,support,text,descs,lt,lam,tau,args.temp)
        new={m:q@unit((1-beta)*v[b:]+beta*t[b:]).T for m,(v,t) in variants.items()}
        assert all(np.isfinite(x).all() for x in new.values())
        for session,end in enumerate(range(b,c+1,step)):
            seen=y<end
            labels=y[seen]
            groups=dict(all=labels>=0,base=labels<b,novel=labels>=b)
            if session:
                groups.update(old=labels<end-step,current=labels>=end-step)
            for m,novel in new.items():
                p,true,other=measure(np.column_stack((frozen[seen],novel[seen,:end-b])),labels)
                hit=p==labels
                if m=='M0':
                    baseline=hit
                for group,mask in groups.items():
                    if not mask.any():
                        continue
                    row=dict(repeat=rep,session=session,method=m,group=group,n=int(mask.sum()),
                             accuracy=100*hit[mask].mean(),true_score=true[mask].mean(),
                             rival_score=other[mask].mean(),margin=(true-other)[mask].mean(),
                             fixed=int((mask&hit&~baseline).sum()),lost=int((mask&~hit&baseline).sum()),
                             base_to_novel_pct='',novel_to_base_pct='',old_to_current_pct='',current_to_old_pct='')
                    if session and group=='base': row['base_to_novel_pct']=100*(p[mask]>=b).mean()
                    if group=='novel': row['novel_to_base_pct']=100*(p[mask]<b).mean()
                    if group=='old': row['old_to_current_pct']=100*(p[mask]>=end-step).mean()
                    if group=='current': row['current_to_old_pct']=100*(p[mask]<end-step).mean()
                    sessions.append(row)
                if end==c:
                    v,t=variants[m]
                    for j,(iw,dw) in enumerate(weights):
                        k=b+j
                        mask=labels==k
                        classes.append(dict(repeat=rep,method=m,class_id=k,name=names[k],
                            support_indices=' '.join(map(str,picks[j])),
                            plan_image_weights=' '.join(map(str,iw)),plan_description_weights=' '.join(map(str,dw)),
                            visual_error=float(1-v[k]@reference[j]),
                            text_shift=float(1-unit(t[k:k+1])[0]@unit(text[k:k+1])[0]),
                            accuracy=100*hit[mask].mean(),margin=(true-other)[mask].mean()))
        print(out.name,'repeat',rep+1,flush=True)
    final=(c-b)//step
    for m in variants:
        a=[r for r in sessions if r['method']==m]
        last=[r for r in a if r['session']==final]
        def values(g,k):
            return np.array([r[k] for r in last if r['group']==g])
        acc=values('all','accuracy')
        if m=='M0': ref=acc
        delta=acc-ref
        row=dict(method=m,avg=np.mean([r['accuracy'] for r in a if r['group']=='all']),
                 final=acc.mean(),base=values('base','accuracy').mean(),novel=values('novel','accuracy').mean(),
                 delta=delta.mean(),sd_delta=delta.std(),wins=int((delta>0).sum()),
                 visual_error=np.mean([r['visual_error'] for r in classes if r['method']==m]),
                 novel_margin=values('novel','margin').mean(),base_margin=values('base','margin').mean(),
                 base_to_novel_pct=values('base','base_to_novel_pct').mean(),
                 novel_to_base_pct=values('novel','novel_to_base_pct').mean())
        summary.append(row)
        print(m,'Final %.3f Base %.3f Novel %.3f Delta %+.3f'%(row['final'],row['base'],row['novel'],row['delta']))
    for name,rows in [('sessions',sessions),('classes',classes),('summary',summary)]:
        write(out/(name+'.csv'),rows)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    datasets=['cub200','cifar100','miniimagenet']
    ap.add_argument('--dataset',choices=datasets+['all'],default='all')
    ap.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    ap.add_argument('--reps',type=int,default=10)
    ap.add_argument('--temp',type=float,default=.02)
    ap.add_argument('--resume',help='latest or a previous run directory with matching options')
    args=ap.parse_args()
    if args.reps<1 or not np.isfinite(args.temp) or args.temp<=0:
        ap.error('positive reps and temperature required')
    apath=Path(args.train_cfg).resolve()
    if not apath.exists():
        apath=REPO/args.train_cfg
    os.chdir(REPO)
    root=choose_run(args)
    args.train_cfg=str(apath)
    print('Run directory:',root,flush=True)
    from main import setup_cfg
    pending=[]
    for ds in datasets if args.dataset=='all' else [args.dataset]:
        out=root/ds
        cfg=setup_cfg('configs/datasets/'+ds+'.yaml',args.train_cfg).DATASET
        n=cfg.NUM_CLASSES-cfg.NUM_INIT_CLS
        if complete(out,args.reps,(n,n//cfg.NUM_INC_CLS)):
            print('Already complete:',ds,flush=True)
            continue
        out.mkdir(exist_ok=True)
        prompts=description_path(cfg.GPT_PATH,out)
        pending.append((ds,out,prompts))
    for ds,out,prompts in pending:
        run(out,args,*encode(ds,args,out,prompts))
    with zipfile.ZipFile(str(root)+'.partial','w',zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(root))
        z.write(__file__,Path(__file__).name)
    os.replace(str(root)+'.partial',str(root)+'.zip')
    print('Results:',str(root)+'.zip')
