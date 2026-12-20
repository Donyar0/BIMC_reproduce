"""Class-name anchors and boundary-trained attribute masks for no-ensemble BiMC."""
from bimc_area_calibration import area,bm,np,norm,move
import argparse,json,os,shutil
from pathlib import Path
from datetime import datetime

NOTES="""name uses exactly 'a photo of a {}.' and never needs description files.
template uses the existing class-name templates. desc uses BiMC text blend
for the classifier and template names for the semantic geometry.
Raw = no-ensemble prototype classifier. Local and Residual add 2 local
visual axes; VT adds 2 local text axes to Local (desc only).
Donors = top three base classes by mean VV, TT, VT and TV, excluding self.
Every target also supplies its own axes. Original visual PGA and anchor-
orthogonal centered residual PCA each supply 2 directions per source.
desc adds 2 description directions. All axes are transported to target.
Sharedness uses projections onto the opposite modality subspace, not
a claim of semantic uniqueness. Each direction receives a sigmoid mask.
Scores = Raw + .25 * sum(mask * squared projection) / source count.
Fixed uses .5 gates. Learned models use CE. Margin adds a hinge on
true-vs-best-wrong logits. Full also protects previously correct margins.
Retain locks the two original local visual axes at unit weight and learns
only the extra gates. Its protection reference is Local.
NoResidual, NoTextAxes, NoDonor, NoCross, NoRival, NoDiff ablate Full.
NoCross also changes donor shortlist to mean VV and TT. NoRival removes
both competitor and difference features. NoDiff keeps other rival cues.
Frozen locks Full masks at arrival. Dynamic variants update all masks
using only seen rivals. Donors and classifier centers do not change.
Base training episodes use separate query images. No test selection.
Avg includes session 0. Final flips are counts per support draw vs Raw.
"""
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
        modes={}
        def encode_text(templates):
            return model.inference_text_feature(names,templates,0)[0].float()
        if args.mode in ('all','name'):
            single=encode_text(['a photo of a {}.']).cpu().numpy()
            modes['name']=(single,single,None)
        if args.mode in ('all','desc','template'):
            t=encode_text(dm.template)
            if args.mode!='desc':
                modes['template']=(t.cpu().numpy(),t.cpu().numpy(),None)
            if args.mode!='template':
                prompts=bm.description_path(cfg.DATASET.GPT_PATH,out)
                d,l,mean=model.inference_all_description_feature(class_names=names,
                    gpt_path=str(prompts),cls_begin_index=0)
                blend=((1-opts.LAMBDA_T)*t+opts.LAMBDA_T*mean.float()).cpu().numpy()
                d,l=d.float().cpu().numpy(),l.cpu().numpy()
                modes['desc']=(blend,t.cpu().numpy(),[bm.unit(d[l==i]) for i in range(len(names))])
        q,y=zip(*images(dm.get_dataloader(dm.num_tasks-1,source='test',mode='test')))
    if cfg.DATASET.NUM_BASE_SHOT>0 and any(len(p)!=cfg.DATASET.NUM_BASE_SHOT for p in pools[:b]):
        raise ValueError('Expected full base pools')
    return pools,b,names,modes,np.concatenate(q),np.concatenate(y),(
        cfg.DATASET.BETA,opts.LAMBDA_I,opts.TAU),cfg.SEED,cfg.DATASET.NUM_INC_CLS

def summarize(pools,b,info,hp):
    # No per-example images or embeddings are retained in the graph.
    text,T,desc=info
    beta,lam,tau=hp
    V=bm.unit(np.stack([s.mean(0) for s in pools]))
    U=V.copy()
    if b<len(V): U[b:]=bm.calibrate(V[b:],V[:b],lam,tau)
    Z=bm.unit((1-beta)*U+beta*text)
    return V,norm(T),Z,banks_for(pools,T,desc,Z)

def banks_for(pools,T,desc,Z):
    banks=[]
    for j,s in enumerate(pools):
        v=area.axes(s,Z[j],2)
        a=norm(T[j])
        x=s-s.mean(0)
        x=x-(x@a)[:,None]*a
        _,sv,R=np.linalg.svd(x,full_matrices=False)
        if len(v)!=2 or sv[1]<1e-8: raise ValueError('Rank below two')
        # Rotate the residual frame from the name tangent to the class tangent.
        r=move(R[:2],a,Z[j])
        blocks=[v,r]
        if desc is not None:
            blocks.append(area.axes(desc[j],Z[j],2))
        banks.append(np.stack(blocks))
    return np.stack(banks)

def graph(state,b,c,cross=True):
    V,T,Z,B=[x[:c] for x in state]
    vv,tt,vt,tv=V@V.T,T@T.T,V@T.T,T@V.T
    sim=(vv+tt+vt+tv)/4 if cross else (vv+tt)/2
    np.fill_diagonal(sim,-np.inf)
    ids=np.column_stack([np.arange(c),np.argsort(-sim[:,:b],axis=1)[:,:3]])
    if b<4: raise ValueError('Need >=4 base classes')
    R=Z@Z.T
    np.fill_diagonal(R,-np.inf)
    rivals=np.argsort(-R,axis=1)[:,:min(5,c-1)]
    banks,features=[],[]
    for j,src in enumerate(ids):
        k=rivals[j]
        w=np.exp(16*(R[j,k]-R[j,k].max()))
        w/=w.sum()
        # Each row is one source x modality x direction.
        A=np.stack([move(B[i].reshape(-1,V.shape[1]),Z[i],Z[j]) for i in src])
        A=A.reshape(-1,V.shape[1])
        m=B.shape[1]
        kind=np.tile(np.repeat(np.arange(m),2),len(src))
        donor=np.repeat(src,2*m)
        def overlap(block):
            return np.square(A@B[j,block].T).sum(1)
        f=[donor==j,kind==0,kind==1,kind==2,np.arange(len(A))%2,
           vv[j,donor],tt[j,donor],vt[j,donor],tv[j,donor],
           abs(A@V[j]),abs(A@T[j]),overlap(0),overlap(1),
           overlap(2) if m==3 else np.zeros(len(A))]
        ev=np.square(A@V[k].T)
        diff=T[j]-T[k]
        diff/=np.maximum(np.linalg.norm(diff,axis=1,keepdims=True),1e-8)
        align=abs(A@diff.T)
        f.extend([ev@w,ev.max(1),abs(A@T[k].T)@w,np.full(len(A),R[j,k[0]]),
                  align@w,align.max(1)])
        features.append(np.column_stack(f))
        banks.append(A)
    return np.array(banks,dtype='f'),np.array(features),ids

def variants(desc):
    return ['CE','Margin','Full','Retain','NoResidual','NoDonor','NoCross','NoRival','NoDiff']+(
        ['NoTextAxes'] if desc else [])

def design(F,key):
    X=F.copy()
    valid=np.ones(F.shape[:2])
    if key=='Retain': valid[:,:2]=0
    if key=='NoResidual':
        valid*=F[:,:,2]==0
        X[:,:,12]=0
    if key=='NoTextAxes':
        valid*=F[:,:,3]==0
        X[:,:,13]=0
    if key=='NoDonor': valid*=F[:,:,0]
    if key=='NoCross': X[:,:,7:9]=0
    if key=='NoRival': X[:,:,14:]=0
    if key=='NoDiff': X[:,:,18:]=0
    return X,valid/(1 if key=='NoDonor' else 4)

def energy(q,A):
    return np.square(q@A.reshape(-1,A.shape[-1]).T).reshape(len(q),*A.shape[:2])

def logits(raw,E,M):
    return raw+.25*np.einsum('nck,ck->nc',E,M)

def objective(S,raw,y,key):
    # Logits scaled by 32. Unit hinge margin; protect at most one logit.
    L=32*S
    i=np.arange(len(y))
    a=L-L.max(1,keepdims=True)
    p=np.exp(a)
    loss=np.log(p.sum(1))-a[i,y]
    g=p/p.sum(1,keepdims=True)
    g[i,y]-=1
    if key!='CE':
        def gap(x):
            v=x.copy()
            v[i,y]=-np.inf
            k=v.argmax(1)
            return x[i,y]-x[i,k],k
        d,k=gap(L)
        penalty=.3*(d<1.)
        loss+=.3*np.maximum(1.-d,0)
        if key!='Margin':
            old,_=gap(32*raw)
            cap=np.minimum(old,1.)
            penalty+=1.*((old>0)&(d<cap))
            loss+=(old>0)*np.maximum(cap-d,0)
        g[i,y]-=penalty
        g[i,k]+=penalty
    return loss.mean(),32*g/len(y)

def forward(params,X):
    W,b,v,a=params
    h=np.tanh(X@W+b)
    p=1/(1+np.exp(-np.clip(h@v+a,-40,40)))
    return h,p

def episode(pools,info,hp,seed,e):
    rng=np.random.default_rng([seed,809,e])
    c=min(24,len(pools))
    b=max(4,c*2//3)
    ids=rng.choice(len(pools),c,replace=False)
    sub=tuple(None if v is None else [v[i] for i in ids] if isinstance(v,list)
              else v[ids] for v in info)
    fit,q=[],[]
    for j,i in enumerate(ids):
        p=pools[i]
        ix=rng.permutation(len(p))
        if len(p)<10: raise ValueError('Need 10 base images per class')
        q.append(p[ix[:5]])
        fit.append(p[ix[5:10 if j>=b else 69]])
    return summarize(fit,b,sub,hp),b,np.vstack(q),np.repeat(np.arange(c),5)

def train(out,pools,info,hp,seed,episodes):
    keys=variants(info[2] is not None)
    rng=np.random.default_rng([seed,853])
    init=[rng.normal(0,.18,(20,24)),np.zeros(24),rng.normal(0,.1,24),np.zeros(1)]
    params={k:[a.copy() for a in init] for k in keys}
    moments={k:[(np.zeros_like(a),np.zeros_like(a)) for a in init] for k in keys}
    stats={}
    history=[]
    for e in range(episodes):
        state,b,q,y=episode(pools,info,hp,seed,e)
        raw=q@state[2].T
        for cross in (True,False):
            A,F,_=graph(state,b,len(state[0]),cross)
            E=energy(q,A)
            for k in keys:
                if (k!='NoCross')!=cross: continue
                X,weight=design(F,k)
                if e==0:
                    z=X[weight>0]
                    stats[k]=(z.mean(0),np.maximum(z.std(0),.005))
                mu,sd=stats[k]
                X=np.clip((X-mu)/sd,-5,5)
                h,p=forward(params[k],X)
                reference=raw+.25*E[:,:,:2].sum(2) if k=='Retain' else raw
                S=logits(reference,E,p*weight)
                loss,g=objective(S,reference,y,k)
                if not np.isfinite(loss): raise ValueError(k)
                d=.25*np.einsum('nc,nck->ck',g,E)*weight*p*(1-p)
                dh=d[:,:,None]*params[k][2]*(1-h*h)
                grads=[np.einsum('cki,ckj->ij',X,dh),dh.sum((0,1)),
                       (d[:,:,None]*h).sum((0,1)),np.array([d.sum()])]
                for a,grad,(m,v) in zip(params[k],grads,moments[k]):
                    m*=.9
                    m+=.1*grad
                    v*=.999
                    v+=.001*grad**2
                    a-=.01*(m/(1-.9**(e+1)))/(np.sqrt(v/(1-.999**(e+1)))+1e-8)
                history.append(dict(episode=e,method=k,loss=loss,gate=p[weight>0].mean()))
        if (e+1)%25==0: print(out.name,'episodes',e+1,flush=True)
    bm.write(out/'train.csv',history)
    np.savez(out/'masks.npz',**{k+'_'+str(i):x for k in keys
                               for i,x in enumerate(params[k]+list(stats[k]))})
    return params,stats

def masks(F,key,model):
    params,stats=model
    X,weight=design(F,key)
    mu,sd=stats[key]
    M=forward(params[key],np.clip((X-mu)/sd,-5,5))[1]*weight
    if key=='Retain': M[:,:2]=1.
    return M

def subset(info,sl):
    return tuple(None if x is None else x[sl] for x in info)

def evaluate(out,pools,b,info,q,y,hp,seed,step,reps,model):
    c=len(pools)
    if (c-b)%step or b>=c or not np.array_equal(np.unique(y),np.arange(c)):
        raise ValueError('Check class order and session split')
    base=summarize(pools[:b],b,subset(info,slice(b)),hp)
    desc=info[2] is not None
    methods=['Raw','Local','Residual']+(['VT'] if desc else [])+['Fixed']+variants(desc)+['Frozen']
    rows,gate_rows=[],[]
    for rep in range(reps):
        rng=np.random.default_rng(seed+rep)
        picks=[]
        state=base
        frozen=None
        cache={}
        for session,end in enumerate(range(b,c+1,step)):
            if session:
                sl=slice(end-step,end)
                ix=[rng.choice(len(p),5,replace=False) for p in pools[sl]]
                picks.extend(ix)
                supports=[p[i] for p,i in zip(pools[sl],ix)]
                # Compute novel centers with base-only visual calibration.
                t,T,d=subset(info,sl)
                beta,lam,tau=hp
                v=bm.unit(np.stack([s.mean(0) for s in supports]))
                z=bm.unit((1-beta)*bm.calibrate(v,base[0],lam,tau)+beta*t)
                new=banks_for(supports,T,d,z)
                state=tuple(np.concatenate((x,u)) for x,u in zip(state,(v,norm(T),z,new)))
            seen=y<end
            truth=y[seen]
            old=truth<b
            raw=q[seen]@state[2].T
            pred={'Raw':raw.argmax(1)}
            for cross in (True,False):
                A,F,ids=graph(state,b,end,cross)
                # Source sets depend only on the base bank and the recipient.
                # Cache query projections only for evaluation, never for graph decisions.
                if session==0 and rep:
                    E=base_cache[cross]
                elif not session:
                    if cross: base_cache={}
                    E=energy(q,A)
                    base_cache[cross]=E
                else:
                    E=np.concatenate([cache[cross],energy(q,A[-step:])],axis=1)
                cache[cross]=E
                H=E[seen]
                gates={}
                if cross:
                    gates['Fixed']=np.full(F.shape[:2],.5/4)
                    pred['Local']=(raw+.25*H[:,:,:2].sum(2)).argmax(1)
                    pred['Residual']=(raw+.25*H[:,:,2:4].sum(2)).argmax(1)
                    if desc:
                        pred['VT']=(raw+.25*(H[:,:,:2].sum(2)+H[:,:,4:6].sum(2))).argmax(1)
                for key in variants(desc):
                    if (key!='NoCross')==cross:
                        gates[key]=masks(F,key,model)
                if cross:
                    full=gates['Full']
                    frozen=full.copy() if session==0 else np.vstack([frozen,full[-step:]])
                    gates['Frozen']=frozen
                    if session:
                        for j in range(b,end):
                            a=full[j].reshape(4,-1)*4
                            gate_rows.append(dict(repeat=rep,session=session,target=j,
                                donors=' '.join(map(str,ids[j,1:])),local=a[0].mean(),
                                borrowed=a[1:].mean(),visual=a[:,:2].mean(),residual=a[:,2:4].mean(),
                                text=a[:,4:].mean() if desc else '',
                                drift=np.abs(full[j]-frozen[j]).mean()*4))
                for k,G in gates.items():
                    score=logits(raw,H,G)
                    if not np.isfinite(score).all(): raise ValueError(k)
                    pred[k]=score.argmax(1)
            for k in methods:
                hit=pred[k]==truth
                row=dict(repeat=rep,session=session,method=k,acc=100*hit.mean(),
                         base=100*hit[old].mean(),novel=100*hit[~old].mean() if session else '',
                         novel_to_base=100*(pred[k][~old]<b).mean() if session else '',
                         base_to_novel=100*(pred[k][old]>=b).mean())
                for ref in ('Raw','Local','Fixed','Full'):
                    ok=pred[ref]==truth
                    row['fixed_'+ref]=int((hit&~ok).sum())
                    row['lost_'+ref]=int((~hit&ok).sum())
                    row['to_base_'+ref]=int((~old&ok&(pred[k]<b)).sum())
                rows.append(row)
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=np.stack(picks),y=y,**pred)
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'gates.csv',gate_rows)
        print(out.name,'draw',rep+1,'/',reps,flush=True)
    summary=[]
    for k in methods:
        group=[r for r in rows if r['method']==k]
        last=[r for r in group if r['session']==session]
        a=np.array([r['acc'] for r in last])
        row=dict(method=k,avg=np.mean([r['acc'] for r in group]),final=a.mean(),sd=a.std())
        row.update({f:np.mean([r[f] for r in last]) for f in last[0]
                    if f not in ('repeat','session','method','acc')})
        for ref in ('Raw','Local','Fixed','Full'):
            diff=np.array([r['fixed_'+ref]-r['lost_'+ref] for r in last])
            row['delta_'+ref]=100*diff.mean()/len(y)
            row['wins_'+ref]=int((diff>0).sum())
        summary.append(row)
        print(out.name,k,'Final %.3f vs Raw %+.3f'%(row['final'],row['delta_Raw']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--mode',choices=('name','template','desc','all'),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--episodes',type=int,default=150)
    p.add_argument('--reps',type=int,default=10)
    a=p.parse_args()
    if min(a.episodes,a.reps)<1: p.error('Positive counts required')
    os.chdir(bm.REPO)
    root=Path('output')/datetime.now().strftime('bimc_anchor_mask_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print(root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(a),indent=2))
    (root/'README.txt').write_text(NOTES)
    import bimc_area_calibration as cal
    for f in (__file__,cal.__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    allrows=[]
    for ds in area.DATASETS if a.dataset=='all' else [a.dataset]:
        path=root/ds
        path.mkdir()
        pools,b,names,modes,q,y,hp,seed,step=encode(ds,a,path)
        (path/'names.json').write_text(json.dumps(list(map(str,names))))
        for mode,info in modes.items():
            out=path/mode
            out.mkdir()
            model=train(out,pools[:b],subset(info,slice(b)),hp,seed,a.episodes)
            results=evaluate(out,pools,b,info,q,y,hp,seed,step,a.reps,model)
            allrows.extend(dict(dataset=ds,mode=mode,**r) for r in results)
            bm.write(root/'all_results.csv',allrows)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)

if __name__=='__main__':
    main()
