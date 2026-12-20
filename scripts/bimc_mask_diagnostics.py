"""Paired attribute-strength, deletion and protection experiments."""
import bimc_anchor_mask as core
from bimc_anchor_mask import np,bm,area,Path,datetime,subset,summarize,banks_for,norm
import argparse,json,shutil,os

NOTES="""No ensemble. Identical 5-shot draws and base episodes across arms.
Raw is zero. Fixed025, Fixed, Fixed075, Fixed100 use gates .25,.5,.75,1
before the original source divisor 4 and residual score multiplier .25.
Drop* zeroes a block under Fixed without retraining. EqualMass* spreads
the original total coefficient over remaining axes (may exceed unit gates).
These are coefficient controls, not equal logit or energy guarantees.
DropText removes description axes, not the description blend in Raw.
CE uses cross entropy. Margin adds the original .3 margin hinge.
ProtectOnly adds the original protection hinge to CE without margin.
Protect025, Full and Protect2 add .25, 1 or 2 times protection to Margin.
FullUniform uses each class's learned mean on all its axes. FullMass
preserves relative learned weights but restores Fixed total per class.
Only training queries of held-out base images supply gradients. Eval uses
frozen heads, seen rivals, and the same offline encoding as anchor_mask.
No hyperparameters selected on test. Final counts are means over draws.
Avg includes session zero. Positive novel_to_base deltas mean more errors.
gates.csv averages unscaled gates per class group (base or novel).
"""

LOSSES={'CE':(0,0),'Margin':(1,0),'ProtectOnly':(0,1),
        'Protect025':(1,.25),'Full':(1,1),'Protect2':(1,2)}

def loss_grad(S,raw,y,key):
    if key in ('CE','Margin','Full'):
        return core.objective(S,raw,y,key)
    margin,protect=LOSSES[key]
    base,g=core.objective(S,raw,y,'CE')
    m,gm=core.objective(S,raw,y,'Margin')
    f,gf=core.objective(S,raw,y,'Full')
    return (base+margin*(m-base)+protect*(f-m),
            g+margin*(gm-g)+protect*(gf-gm))

def train(out,pools,info,hp,seed,episodes):
    rng=np.random.default_rng([seed,853])
    init=[rng.normal(0,.18,(20,24)),np.zeros(24),rng.normal(0,.1,24),np.zeros(1)]
    params={k:[a.copy() for a in init] for k in LOSSES}
    moments={k:[(np.zeros_like(a),np.zeros_like(a)) for a in init] for k in LOSSES}
    history=[]
    for e in range(episodes):
        state,b,q,y=core.episode(pools,info,hp,seed,e)
        raw=q@state[2].T
        A,F,_=core.graph(state,b,len(state[0]))
        E=core.energy(q,A)
        X,weight=core.design(F,'Full')
        if e==0:
            z=X[weight>0]
            mu,sd=z.mean(0),np.maximum(z.std(0),.005)
        X=np.clip((X-mu)/sd,-5,5)
        for k in LOSSES:
            h,p=core.forward(params[k],X)
            S=core.logits(raw,E,p*weight)
            loss,g=loss_grad(S,raw,y,k)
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
            history.append(dict(episode=e,method=k,loss=loss,gate=p.mean(),
                local=p[F[:,:,0]==1].mean(),borrowed=p[F[:,:,0]==0].mean()))
        if (e+1)%25==0: print(out.name,'episodes',e+1,flush=True)
    bm.write(out/'train.csv',history)
    np.savez(out/'masks.npz',**{k+'_'+str(i):x for k in LOSSES
                               for i,x in enumerate(params[k]+[mu,sd])})
    return params,{k:(mu,sd) for k in LOSSES}

def treatments(F,model):
    G={k:np.full(F.shape[:2],v/4) for k,v in
       [('Fixed025',.25),('Fixed',.5),('Fixed075',.75),('Fixed100',1.)]}
    blocks=dict(Visual=F[:,:,1],Residual=F[:,:,2],Donor=1-F[:,:,0])
    if F[:,:,3].any(): blocks['Text']=F[:,:,3]
    for name,block in blocks.items():
        kept=G['Fixed']*(1-block)
        G['Drop'+name]=kept
        G['EqualMass'+name]=kept*(.125/kept.mean(1,keepdims=True))
    for k in LOSSES:
        # Identical input features for every training objective.
        params,stats=model
        X,w=core.design(F,'Full')
        mu,sd=stats[k]
        G[k]=core.forward(params[k],np.clip((X-mu)/sd,-5,5))[1]*w
    mean=G['Full'].mean(1,keepdims=True)
    G['FullUniform']=np.broadcast_to(mean,G['Full'].shape)
    G['FullMass']=G['Full']*(.125/mean)
    return G

def gate_log(F,G,b,rep,s):
    for k in LOSSES:
        for label,sl in [('base',slice(0,b)),('novel',slice(b,None))]:
            p=G[k][sl]*4
            if not len(p): continue
            x=F[sl]
            def avg(mask):
                return p[mask].mean() if mask.any() else ''
            yield dict(repeat=rep,session=s,group=label,method=k,mean=p.mean(),
                local=avg(x[:,:,0]==1),borrowed=avg(x[:,:,0]==0),
                visual=avg(x[:,:,1]==1),residual=avg(x[:,:,2]==1),text=avg(x[:,:,3]==1))

def evaluate(out,pools,b,info,q,y,hp,seed,step,reps,model):
    c=len(pools)
    if (c-b)%step or b>=c or not np.array_equal(np.unique(y),np.arange(c)):
        raise ValueError('Check class order and session split')
    base=summarize(pools[:b],b,subset(info,slice(b)),hp)
    rows,gate_rows=[],[]
    for rep in range(reps):
        rng=np.random.default_rng(seed+rep)
        picks=[]
        state=base
        oldids=None
        cache=None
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
            A,F,ids=core.graph(state,b,end)
            G=treatments(F,model)
            gate_rows.extend(gate_log(F,G,b,rep,session))
            if not session:
                if not rep: base_E=core.energy(q,A)
                cache=base_E
            elif np.array_equal(oldids,ids[:-step]):
                cache=np.concatenate([cache,core.energy(q,A[-step:])],axis=1)
            else:
                cache=core.energy(q,A)
            oldids=ids
            E=cache[seen]
            pred={'Raw':raw.argmax(1)}
            for k,M in G.items():
                S=core.logits(raw,E,M)
                if not np.isfinite(S).all(): raise ValueError(k)
                pred[k]=S.argmax(1)
            for k,p in pred.items():
                hit=p==truth
                row=dict(repeat=rep,session=session,method=k,acc=100*hit.mean(),
                    base=100*hit[old].mean(),novel=100*hit[~old].mean() if session else '',
                    novel_to_base=100*(p[~old]<b).mean() if session else '',
                    base_to_novel=100*(p[old]>=b).mean())
                for ref in ('Raw','Fixed','Full','Margin'):
                    ok=pred[ref]==truth
                    row['fixed_'+ref]=int((hit&~ok).sum())
                    row['lost_'+ref]=int((~hit&ok).sum())
                    row['to_base_'+ref]=int((~old&ok&(p<b)).sum())
                rows.append(row)
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=np.stack(picks),y=y,**pred)
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'gates.csv',gate_rows)
        print(out.name,'draw',rep+1,'/',reps,flush=True)
    summary=[]
    for k in pred:
        group=[r for r in rows if r['method']==k]
        last=[r for r in group if r['session']==session]
        a=np.array([r['acc'] for r in last])
        row=dict(method=k,avg=np.mean([r['acc'] for r in group]),final=a.mean(),sd=a.std())
        row.update({f:np.mean([r[f] for r in last]) for f in last[0]
                    if f not in ('repeat','session','method','acc')})
        for ref in ('Raw','Fixed','Full','Margin'):
            diff=np.array([r['fixed_'+ref]-r['lost_'+ref] for r in last])
            row['delta_'+ref]=100*diff.mean()/len(y)
            row['wins_'+ref]=int((diff>0).sum())
        summary.append(row)
        print(out.name,k,'Final %.3f vs Fixed %+.3f'%(row['final'],row['delta_Fixed']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary
def self_test():
    import tempfile
    rng=np.random.default_rng(47)
    def x(n): return bm.unit(rng.normal(size=(n,512)).astype('f'))
    b,c=8,12
    pools=[x(20) for _ in range(c)]
    t=x(c)
    q,y=x(240),np.arange(240)%c
    hp=(.65,.1,16.)
    for key in LOSSES:
        S=x(10)[:,:8].astype(float)
        R=S.copy()+rng.normal(0,.01,S.shape)
        labels=np.arange(10)%8
        f,g=loss_grad(S,R,labels,key)
        for i in np.ndindex(S.shape):
            z=S.copy()
            z[i]+=1e-7
            np.testing.assert_allclose((loss_grad(z,R,labels,key)[0]-f)/1e-7,g[i],atol=1e-5)
    with tempfile.TemporaryDirectory() as tmp:
        old,out=Path(tmp)/'old',Path(tmp)/'new'
        old.mkdir()
        out.mkdir()
        for info in [(t,t,None),(.5*t+.5*x(c),t,[x(8) for _ in range(c)])]:
            args=pools[:b],subset(info,slice(b)),hp,1,5
            reference=core.train(old,*args)
            model=train(out,*args)
            for key in ('CE','Margin','Full'):
                for p,u in zip(reference[0][key],model[0][key]):
                    np.testing.assert_allclose(p,u,atol=1e-10)
            state=core.summarize(args[0],b,args[1],hp)
            _,F,_=core.graph(state,b,b)
            G=treatments(F,model)
            for k,m in G.items():
                if k.startswith('EqualMass') or k=='FullMass':
                    np.testing.assert_allclose(m.mean(1),.125)
            for k,block in [('Visual',1),('Residual',2),('Text',3)]:
                if F[:,:,block].any():
                    assert not G['Drop'+k][F[:,:,block]==1].any()
            assert not G['DropDonor'][F[:,:,0]==0].any()
            data=pools,b,info,q,y,hp,1,2,2
            core.evaluate(old,*data,reference)
            evaluate(out,*data,model)
            for rep in range(2):
                f='rep_%02d.npz'%rep
                with np.load(old/f) as a,np.load(out/f) as d:
                    for k in ['support_indices','Raw','Fixed','CE','Margin','Full']:
                        np.testing.assert_array_equal(a[k],d[k])
    print('PASS: gradients, coefficient controls and paired predictions')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    p.add_argument('--mode',choices=('name','template','desc','all'),default='all')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--episodes',type=int,default=150)
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: return self_test()
    if min(a.episodes,a.reps)<1: p.error('Positive counts required')
    os.chdir(bm.REPO)
    root=Path('output')/datetime.now().strftime('bimc_mask_diag_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print(root,flush=True)
    (root/'args.json').write_text(json.dumps(vars(a),indent=2))
    (root/'README.txt').write_text(NOTES)
    import bimc_area_calibration as cal
    for f in (__file__,core.__file__,cal.__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    allrows=[]
    for ds in area.DATASETS if a.dataset=='all' else [a.dataset]:
        path=root/ds
        path.mkdir()
        pools,b,names,modes,q,y,hp,seed,step=core.encode(ds,a,path)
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
