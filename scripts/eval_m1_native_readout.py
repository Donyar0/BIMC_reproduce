"""Native visual readout diagnostic for M1 (P0-P5).
No dictionary, text, LLM, M2, pseudo tasks, replay, or test fitting.
Freeze CLIP. Counterfactual last-block CLS attention preserves each head's
CLS mass and redistributes patch mass uniformly. Use exact native residual,
MLP, LN and projection. Compare equal-parameter global vs complementary
readout adapters trained on actual base samples only.
"""
import argparse,hashlib,json,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from eval_clip_failure import config,fingerprint,DATASETS,write_csv
from datasets.data_manager import DatasetManager,TaskDataset
from models.bimc import load_clip_to_cpu
from eval_splice_fscil_v0 import support_indices
from eval_splice_fscil_m1_classification import prototype_logits,TRAIN_EPOCHS,TRAIN_BATCH,TRAIN_LR

VARIANTS=('P0','P1','P2','P3','P4','P5')
CACHE_VERSION='native-cls-mass-v1'

def normalize(x):
    if not torch.isfinite(x).all() or (x.norm(dim=-1)<=1e-12).any():
        raise ValueError('Invalid or zero feature')
    return F.normalize(x,dim=-1)

@torch.no_grad()
def readouts(visual,image,verify=False):
    # Reproduce the repository's actual VisionTransformer.forward through
    # the penultimate block. No new backbone passes for the alternative.
    x=visual.conv1(image)
    x=x.reshape(x.shape[0],x.shape[1],-1).permute(0,2,1)
    x=torch.cat([visual.class_embedding.to(x.dtype).expand(len(x),1,-1),x],dim=1)
    x=visual.ln_pre(x+visual.positional_embedding.to(x.dtype)).permute(1,0,2)
    blocks=visual.transformer.resblocks
    for block in list(blocks)[:-1]:x=block(x)
    block=blocks[-1];attn=block.attn
    if block.attn_mask is not None or attn.bias_k is not None or attn.bias_v is not None or attn.add_zero_attn:
        raise ValueError('Unsupported attention layout')
    T,N,C=x.shape;H=attn.num_heads;dh=C//H
    if T<2 or C%H:raise ValueError('Unsupported token/head count')
    q,k,v=F.linear(block.ln_1(x),attn.in_proj_weight,attn.in_proj_bias).chunk(3,dim=-1)
    q=q[0].reshape(N,H,dh)
    k=k.permute(1,0,2).reshape(N,T,H,dh).transpose(1,2)
    v=v.permute(1,0,2).reshape(N,T,H,dh).transpose(1,2)
    a=((q[:,:,None,:]*k).sum(-1)*dh**(-.5)).softmax(-1)
    native=(a[:,:,:,None]*v).sum(2)
    # Exact algebra: a0*v0 + patch_mass*mean(v_patch).
    patch_mass=a[:,:,1:].sum(2,keepdim=True)
    uniform=a[:,:,0,None]*v[:,:,0,:]+patch_mass*v[:,:,1:,:].mean(2)
    def finish(h):
        z=x[0]+F.linear(h.reshape(N,C),attn.out_proj.weight,attn.out_proj.bias)
        z=z+block.mlp(block.ln_2(z))
        z=visual.ln_post(z)
        return z@visual.proj if visual.proj is not None else z
    g=finish(native);h=finish(uniform)
    if verify:
        ref=visual.ln_post(block(x)[0])
        if visual.proj is not None:ref=ref@visual.proj
        torch.testing.assert_close(g,ref,rtol=2e-4,atol=2e-4)
        torch.testing.assert_close(normalize(g),normalize(ref),rtol=2e-4,atol=2e-5)
        print('Native CLS readout equivalence PASS',flush=True)
    # Head-wise CLS mass and normalized patch entropy, aggregated per image.
    p=a[:,:,1:]/patch_mass.clamp_min(1e-12)
    entropy=-(p*p.clamp_min(1e-12).log()).sum(2)/np.log(T-1)
    stats=torch.stack((a[:,:,0].mean(1),entropy.mean(1),
                       F.cosine_similarity(g,h,dim=1)),dim=1)
    return normalize(g),normalize(h),stats

def cache_features(dm,cfg,args,flat,fp):
    # Cache only true base and sampled novel train supports (no unused novel
    # training images) plus test features for evaluation. Future support
    # representations are precomputed offline; they are never used for fit.
    key=hashlib.sha256((fp+CACHE_VERSION).encode()+np.asarray(flat,dtype=np.int64).tobytes()).hexdigest()[:24]
    folder=Path(args.readout_cache)/cfg.DATASET.NAME.lower();folder.mkdir(parents=True,exist_ok=True)
    path=folder/(key+'.npz')
    ty=np.asarray(dm.train_targets)[flat];y=np.asarray(dm.test_targets)
    if path.exists() and not args.rebuild_cache:
        with np.load(path,allow_pickle=False) as z:payload={k:z[k] for k in z.files}
        if not np.array_equal(payload['flat'],flat) or not np.array_equal(payload['train_y'],ty) or not np.array_equal(payload['test_y'],y):
            raise ValueError('Readout cache labels/support mismatch')
        for split,labels in [('train',ty),('test',y)]:
            for name in ('g','h'):
                a=payload[split+'_'+name]
                if a.shape!=(len(labels),512) or not np.isfinite(a).all():
                    raise ValueError('Invalid cached readout')
        print('Loaded',path,flush=True)
        return payload,str(path)
    clip=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    @torch.no_grad()
    def encode(data,labels,tag):
        ds=TaskDataset(data,labels,dm.test_transform)
        dl=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'))
        gs=[];hs=[];ss=[];ys=[]
        for i,b in enumerate(tqdm(dl,desc=tag)):
            g,h,s=readouts(clip.visual,b['image'].to(args.device,non_blocking=True),verify=i==0)
            gs.append(g.cpu().numpy());hs.append(h.cpu().numpy())
            ss.append(s.cpu().numpy());ys.append(b['label'].numpy())
        yy=np.concatenate(ys)
        if not np.array_equal(yy,labels):raise ValueError('Feature label ordering mismatch')
        return {tag+'_g':np.concatenate(gs),tag+'_h':np.concatenate(hs),
                tag+'_stats':np.concatenate(ss),tag+'_y':yy}
    train_data=dm.train_data[flat] if isinstance(dm.train_data,np.ndarray) else [dm.train_data[int(i)] for i in flat]
    payload={'flat':np.asarray(flat,dtype=np.int64)}
    payload.update(encode(train_data,ty,'train'))
    payload.update(encode(dm.test_data,y,'test'))
    tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**payload);tmp.replace(path)
    print('Saved',path,flush=True)
    return payload,str(path)

def source_delta(g,h):
    d=h-g
    # Exact equality is permitted for degenerate images; do not invent
    # a direction when the two readouts coincide.
    return F.normalize(d,dim=1,eps=1e-8)

def representation(g,x,B):
    return normalize(g+x@B)

def train_adapter(g,x,groups,args,tag):
    # Same single 512x512 matrix, zero init, seed, steps, fidelity and CE
    # across P3/P4/P5. All real base rows; no episodic sampling.
    yy=torch.as_tensor(np.concatenate([np.full(len(ix),c,dtype=np.int64) for c,ix in enumerate(groups)]),device=g.device)
    B=torch.zeros(g.shape[1],g.shape[1],device=g.device,requires_grad=True)
    opt=torch.optim.Adam([B],lr=TRAIN_LR);rng=np.random.default_rng(args.seed)
    logs=[]
    for epoch in range(TRAIN_EPOCHS+1):
        with torch.no_grad():
            R=representation(g,x,B)
            sums=torch.stack([R[ix].sum(0) for ix in groups])
            logits=prototype_logits(R,yy,R,sums)
            own=logits.gather(1,yy[:,None])[:,0]
            rival=logits.clone();rival.scatter_(1,yy[:,None],-torch.inf)
            row=dict(method=tag,epoch=epoch,loo_ce=float(F.cross_entropy(args.temperature*logits,yy)),
                loo_accuracy=float(100*(logits.argmax(1)==yy).float().mean()),
                loo_margin=float((own-rival.max(1).values).mean()),
                shift_norm=float((x@B).norm(dim=1).mean()),map_norm=float(B.norm()))
            logs.append(row);print(row,flush=True)
        if epoch==TRAIN_EPOCHS:break
        order=rng.permutation(len(g))
        for i in range(0,len(g),TRAIN_BATCH):
            ix=order[i:i+TRAIN_BATCH]
            shift=x[ix]@B
            logits=prototype_logits(g[ix]+shift,yy[ix],R[ix],sums)
            loss=shift.square().sum(1).mean()+F.cross_entropy(args.temperature*logits,yy[ix])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if not torch.isfinite(B).all():raise ValueError('Nonfinite adapter')
    return B.detach(),logs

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
        note='P0 native global raw; P1 native global base-centered; P2 counterfactual uniform-patch CLS readout base-centered; P3 g+gB; P4 g+hB; P5 g+normalize(h-g)B, where g,h are separately centered on actual base means and unit-normalized. Each of P3-P5 trains exactly one D x D matrix using same actual base LOO prototype CE + squared residual, same schedule, seed and zero init. All outputs single normalized embedding, single cosine prototype bank, no score fusion, no text/dictionary, no M2. P5 normalized difference is a diagnostic source, not proof of independent new information. Fixed CLIP and base-fitted matrices; novel class means constructed on arrival. Offline precomputation only. Native reproduction verified on first batch of each uncached split. No pseudo episodes or test fitting.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    z,path=cache_features(dm,cfg,args,flat,fp)
    g0=torch.from_numpy(z['train_g']).to(dev);h0=torch.from_numpy(z['train_h']).to(dev)
    q0=torch.from_numpy(z['test_g']).to(dev);k0=torch.from_numpy(z['test_h']).to(dev)
    ng=cuts[base]
    mg=g0[:ng].mean(0,keepdim=True);mh=h0[:ng].mean(0,keepdim=True)
    g=normalize(g0-mg);h=normalize(h0-mh)
    q=normalize(q0-mg);k=normalize(k0-mh)
    d=source_delta(g,h);dq=source_delta(q,k)
    models={};logs=[]
    for tag,x in [('P3',g),('P4',h),('P5',d)]:
        B,log=train_adapter(g[:ng],x[:ng],groups[:base],args,tag)
        models[tag]=B;logs.extend(log)
    write_csv(out/'train.csv',logs)
    np.savez_compressed(out/'readout_parameters.npz',mg=mg.cpu().numpy(),mh=mh.cpu().numpy(),
                        **{tag:v.cpu().numpy() for tag,v in models.items()})
    @torch.no_grad()
    def reps(raw,gg,hh,dd):
        return dict(P0=raw,P1=gg,P2=hh,P3=representation(gg,gg,models['P3']),
            P4=representation(gg,hh,models['P4']),P5=representation(gg,dd,models['P5']))
    qfeat=reps(q0,q,k,dq)
    # Readout diagnostics are descriptive only, never used in fitting.
    diags=[]
    for split,stat,labels in [('train',z['train_stats'],ty[flat]),('test',z['test_stats'],y)]:
        for group,mask in [('base',labels<base),('novel',labels>=base)]:
            if mask.any():
                v=stat[mask]
                diags.append(dict(split=split,group=group,n=int(mask.sum()),cls_mass=float(v[:,0].mean()),
                    patch_entropy=float(v[:,1].mean()),native_uniform_cos=float(v[:,2].mean())))
    write_csv(out/'readout_diagnostics.csv',diags)
    del z
    rows=[];cohorts=[];preds={};summary=[];banks={};acc={m:[] for m in VARIANTS}
    for t,ids in enumerate(tasks):
        i0=cuts[ids[0]];i1=cuts[ids[-1]+1]
        local=[groups[c]-i0 for c in ids]
        rf=reps(g0[i0:i1],g[i0:i1],h[i0:i1],d[i0:i1])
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
        print(dataset,'session',t,{m:round(v[-1],3) for m,v in acc.items()},flush=True)
        write_csv(out/'session.csv',rows);write_csv(out/'taskwise.csv',cohorts)
    for m,v in acc.items():
        summary.append(dict(dataset=dataset,seed=args.seed,method=m,final=v[-1],avg=float(np.mean(v)),session_acc=json.dumps(v)))
    write_csv(out/'summary.csv',summary)
    np.savez_compressed(out/'predictions.npz',y=y,**preds)
    info.update(complete=True,elapsed_seconds=time.monotonic()-start,readout_cache=path,
        train_epochs=TRAIN_EPOCHS,train_batch=TRAIN_BATCH,train_lr=TRAIN_LR)
    (out/'metadata.json').write_text(json.dumps(info,indent=2))
    print('DONE',out,flush=True)
    return summary

def self_test():
    from models.clip.model import VisionTransformer
    torch.manual_seed(11)
    model=VisionTransformer(32,8,64,2,4,32).float().eval().requires_grad_(False)
    image=torch.randn(3,3,32,32)
    g,h,s=readouts(model,image,verify=True)
    torch.testing.assert_close(g,normalize(model(image)),rtol=2e-4,atol=2e-5)
    assert g.shape==h.shape==(3,32) and s.shape==(3,3)
    assert torch.isfinite(s).all()
    torch.testing.assert_close(representation(g,h,torch.zeros(32,32)),g,rtol=1e-5,atol=1e-6)
    assert torch.isfinite(source_delta(g,g)).all()
    assert not source_delta(g,g).any()
    # Uniform attention is identical to native when all patch weights equal.
    v=torch.randn(2,4,5,8);a=torch.tensor([.4,.15,.15,.15,.15])
    torch.testing.assert_close((v*a[None,None,:,None]).sum(2),
        .4*v[:,:,0,:]+.6*v[:,:,1:,:].mean(2),rtol=1e-5,atol=1e-6)
    print('Native readout / equal-weight limit / zero-initialized adapter PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=20.)
    p.add_argument('--readout-cache',default='output/native_readout_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/m1_native_readout')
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
