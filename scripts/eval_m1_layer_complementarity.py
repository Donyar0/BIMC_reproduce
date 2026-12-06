"""Frozen CLIP intermediate layer complementarity diagnostic U0-U8.
Fixed layers 6,9,11,12, final LN and projection applied to each CLS.
Same single matrix and actual base LOO objective for all trained variants.
No score ensemble, external knowledge, pseudo tasks or test fitting.
"""
import argparse,hashlib,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager,TaskDataset
from models.bimc import load_clip_to_cpu
from eval_splice_fscil_v0 import support_indices
from eval_m1_native_readout import normalize,representation,train_adapter
from eval_splice_fscil_m1_classification import TRAIN_EPOCHS,TRAIN_BATCH,TRAIN_LR

LAYERS=(6,9,11,12)
VARIANTS=tuple('U'+str(i) for i in range(9))
CACHE_VERSION='native-projected-cls-6-9-11-12-v1'

@torch.no_grad()
def readouts(visual,image,verify=False,layers=LAYERS):
    out=visual(image,all_layer_outputs=True)
    if len(out)!=max(layers):raise ValueError('Unexpected visual depth')
    z=torch.stack([normalize(out[l-1].float()) for l in layers],dim=1)
    if verify:
        torch.testing.assert_close(z[:,-1],normalize(visual(image).float()),rtol=2e-4,atol=2e-5)
        print('Native final CLS equivalence PASS',flush=True)
    return z

def cache_features(dm,cfg,args,flat,fp):
    key=hashlib.sha256((fp+CACHE_VERSION).encode()+np.asarray(flat,dtype=np.int64).tobytes()).hexdigest()[:24]
    folder=Path(args.layer_cache)/cfg.DATASET.NAME.lower();folder.mkdir(parents=True,exist_ok=True)
    path=folder/(key+'.npz')
    ty=np.asarray(dm.train_targets)[flat];y=np.asarray(dm.test_targets)
    if path.exists() and not args.rebuild_cache:
        with np.load(path,allow_pickle=False) as z:payload={k:z[k] for k in z.files}
        if not np.array_equal(payload['flat'],flat) or not np.array_equal(payload['train_y'],ty) or not np.array_equal(payload['test_y'],y) or not np.array_equal(payload['layers'],LAYERS):
            raise ValueError('Layer cache labels/support/layers mismatch')
        for split,labels in [('train',ty),('test',y)]:
            a=payload[split+'_layers']
            if a.shape!=(len(labels),len(LAYERS),512) or not np.isfinite(a).all():raise ValueError('Invalid layer cache')
        print('Loaded',path,flush=True)
        return payload,str(path)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    @torch.no_grad()
    def encode(data,labels,tag):
        ds=TaskDataset(data,labels,dm.test_transform)
        dl=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'))
        chunks=[];ys=[]
        for i,b in enumerate(tqdm(dl,desc=tag)):
            z=readouts(model.visual,b['image'].to(args.device,non_blocking=True).type(model.dtype),verify=i==0)
            chunks.append(z.cpu().numpy());ys.append(b['label'].numpy())
        yy=np.concatenate(ys)
        if not np.array_equal(yy,labels):raise ValueError('Feature/label ordering mismatch')
        return {tag+'_layers':np.concatenate(chunks),tag+'_y':yy}
    train_data=dm.train_data[flat] if isinstance(dm.train_data,np.ndarray) else [dm.train_data[int(i)] for i in flat]
    payload={'flat':np.asarray(flat,dtype=np.int64),'layers':np.asarray(LAYERS,dtype=np.int64)}
    payload.update(encode(train_data,ty,'train'));payload.update(encode(dm.test_data,y,'test'))
    tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**payload);tmp.replace(path)
    print('Saved',path,flush=True)
    return payload,str(path)

def prepare(z,mean):
    a=normalize(z-mean)
    return {str(l):a[:,i,:].contiguous() for i,l in enumerate(LAYERS)}

def sources(a):
    return {'U4':a['12'],'U5':a['6'],'U6':a['9'],'U7':a['11'],
            'U8':normalize((a['6']+a['9']+a['11'])/3)}

@torch.no_grad()
def reps(a,models):
    g=a['12'];src=sources(a)
    r=dict(U0=g,U1=a['6'],U2=a['9'],U3=a['11'])
    r.update({tag:representation(g,x,models[tag]) for tag,x in src.items()})
    return r

def run(dataset,args):
    start=time.monotonic()
    cfg=config(dataset,args);dm=DatasetManager(cfg)
    tasks=[np.asarray(t,dtype=int) for t in dm.class_index_in_task]
    C=len(dm.class_names);base=len(tasks[0]);ends=np.cumsum([len(t) for t in tasks])
    expected=[100]+[10]*10 if dataset=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(C)):
        raise ValueError('Unexpected FSCIL protocol')
    if dataset=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                reader=csv.reader(f);next(reader)
                return list(dict.fromkeys(row[1] for row in reader))
        if order('train')!=order('test'):raise ValueError('MiniImageNet class mapping mismatch')
    picked=support_indices(dm,args.seed)
    ty=np.asarray(dm.train_targets);y=np.asarray(dm.test_targets)
    for c,ids in enumerate(picked):
        if not np.all(ty[ids]==c) or len(ids)!=(int((ty==c).sum()) if c<base else 5):
            raise ValueError('Support mismatch')
    flat=np.concatenate(picked);cuts=np.r_[0,np.cumsum([len(ix) for ix in picked])]
    groups=[np.arange(cuts[c],cuts[c+1]) for c in range(C)]
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    fp=fingerprint(dm,cfg)
    out=Path(args.output)/dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':ix for c,ix in enumerate(picked)})
    info=dict(dataset=dataset,seed=args.seed,args=vars(args),feature_fingerprint=fp,
        complete=False,task_classes=[t.tolist() for t in tasks],support_counts=[len(ix) for ix in picked],
        layers=LAYERS,
        note='Original CLIP forward. Final LN and projection reused on intermediate CLS; negative results only test this readout. Fixed layers 6,9,11,12. All layer means fitted on actual base only. U0-U3 centered layer12/6/9/11; U4-U7 residual adapter source layer12/6/9/11; U8 normalized mean of centered layers6/9/11. Same trainable parameter count, training steps, seed, objective and zero initialization. Frozen encoder and maps, new prototypes on arrival. No score ensemble, external knowledge, pseudo tasks or test fitting. Paired and oracle diagnostics are evaluation-only, not model selection.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    z,path=cache_features(dm,cfg,args,flat,fp)
    train=torch.as_tensor(z['train_layers'],device=dev,dtype=torch.float32)
    test=torch.as_tensor(z['test_layers'],device=dev,dtype=torch.float32)
    ng=cuts[base];mean=train[:ng].mean(0,keepdim=True)
    a=prepare(train,mean);b=prepare(test,mean)
    del z,train,test
    models={};logs=[]
    for tag,v in sources(a).items():
        M,log=train_adapter(a['12'][:ng],v[:ng],groups[:base],args,tag)
        models[tag]=M;logs.extend(log)
    write_csv(out/'train.csv',logs)
    np.savez_compressed(out/'layer_parameters.npz',mean=mean.cpu().numpy(),
                        layers=np.asarray(LAYERS),**{k:v.cpu().numpy() for k,v in models.items()})
    qfeat=reps(b,models)
    diagnostics=[]
    for split,features,labels in [('train',a,ty[flat]),('test',b,y)]:
        for layer in ('6','9','11'):
            sim=(features[layer]*features['12']).sum(1)
            for group,mask in [('base',labels<base),('novel',labels>=base)]:
                if mask.any():diagnostics.append(dict(split=split,group=group,layer=layer,n=int(mask.sum()),cos_to_final=float(sim[mask].mean())))
    write_csv(out/'layer_diagnostics.csv',diagnostics)
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in VARIANTS}
    paired=[];oracle=[]
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        rf=reps({k:v[i0:i1] for k,v in a.items()},models)
        ps={name:normalize(torch.stack([R[ix].mean(0) for ix in local])) for name,R in rf.items()}
        end=int(ends[t]);ix=np.flatnonzero(y<end);yy=y[ix];ar=np.arange(len(ix))
        prev=int(ends[t-1]) if t else 0
        masks={'all':np.ones(len(ix),bool),'base':yy<base,'novel':yy>=base,
               'current':yy>=prev,'previous':yy<prev}
        for name,p in ps.items():
            banks[name]=torch.cat([banks[name],p]) if t else p
            s=(qfeat[name][ix]@banks[name].T).cpu().numpy()
            pr=s.argmax(1);ok=pr==yy
            other=s.copy();other[ar,yy]=-np.inf
            margin=s[ar,yy]-other.max(1)
            acc[name].append(float(100*ok.mean()));preds[f'{name}_s{t}']=pr.astype(np.int16)
            for group,mask in masks.items():
                if not mask.any():continue
                row=dict(method=name,session=t,group=group,n=int(mask.sum()),
                    accuracy=float(100*ok[mask].mean()),mean_margin=float(margin[mask].mean()),
                    novel_to_base_pct=float(100*(pr[mask]<base).mean()) if group=='novel' else None,
                    base_to_novel_pct=float(100*(pr[mask]>=base).mean()) if group=='base' else None,
                    within_group_accuracy=None,cross_group_margin=None)
                if group=='novel':
                    row['within_group_accuracy']=float(100*((s[mask,base:].argmax(1)+base)==yy[mask]).mean())
                    row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,:base].max(1)).mean())
                elif group=='base':
                    row['within_group_accuracy']=float(100*(s[mask,:base].argmax(1)==yy[mask]).mean())
                    if end>base:row['cross_group_margin']=float((s[ar,yy][mask]-s[mask,base:].max(1)).mean())
                rows.append(row)
            for j in range(t+1):
                mask=(yy>=(ends[j-1] if j else 0))&(yy<ends[j])
                cohorts.append(dict(method=name,session=t,cohort=j,accuracy=float(100*ok[mask].mean())))
        for ref,others in [('U0',('U1','U2','U3')),('U4',('U5','U6','U7','U8'))]:
            ok0=preds[f'{ref}_s{t}']==yy
            union=ok0.copy()
            for tag in others:
                ok1=preds[f'{tag}_s{t}']==yy;union|=ok1
                for group in ('all','base','novel'):
                    mask=masks[group]
                    if not mask.any():continue
                    paired.append(dict(session=t,method=tag,reference=ref,group=group,n=int(mask.sum()),
                        rescued=int((ok1&~ok0&mask).sum()),harmed=int((~ok1&ok0&mask).sum()),
                        accuracy_delta=float(100*(ok1[mask].mean()-ok0[mask].mean()))))
            for group in ('all','base','novel'):
                mask=masks[group]
                if mask.any():oracle.append(dict(session=t,reference=ref,group=group,n=int(mask.sum()),
                    oracle_union_acc=float(100*union[mask].mean()),oracle_extra_pp=float(100*(union[mask].mean()-ok0[mask].mean()))))
        write_csv(out/'paired_effects.csv',paired)
        write_csv(out/'oracle_diagnostic.csv',oracle)
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,layer_cache=path,
        train_epochs=TRAIN_EPOCHS,train_batch=TRAIN_BATCH,train_lr=TRAIN_LR)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    from models.clip.model import VisionTransformer
    torch.manual_seed(11)
    model=VisionTransformer(32,8,64,4,4,32).float().eval().requires_grad_(False)
    image=torch.randn(4,3,32,32)
    z=readouts(model,image,verify=True,layers=(1,2,3,4))
    assert z.shape==(4,4,32)
    torch.testing.assert_close(z.norm(dim=-1),torch.ones(4,4),atol=2e-6,rtol=2e-6)
    a=prepare(z,z.mean(0,keepdim=True))
    maps={tag:torch.zeros(32,32) for tag in sources(a)}
    rr=reps(a,maps)
    for tag in maps:torch.testing.assert_close(rr[tag],a['12'],atol=2e-6,rtol=2e-6)
    print('Native CLS equivalence / unit normalization / zero-init residual PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--layer-cache',default='output/native_layer_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/m1_layer_complementarity')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:self_test()
    else:
        if args.dataset=='all' and args.data_root:p.error('--data-root requires one dataset')
        if args.batch<1 or args.workers<0 or args.temperature<=0:p.error('Invalid parameters')
        results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]:results.extend(run(ds,args))
        path=Path(args.output)/f'summary_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
        write_csv(path,results);print('Combined summary:',path,flush=True)
