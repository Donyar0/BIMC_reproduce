"""Learn a scalar attribute strength per seen class on base-only episodes."""
import bimc_anchor_mask as core
from bimc_anchor_mask import np,bm,area,Path,datetime,subset,summarize,banks_for,norm
import argparse,json,shutil,os

NOTES="""All methods share the original candidate bank (local plus three base
donors) and uniform per-axis coefficients. Score = Raw + alpha_c * D,
where D = .25 * sum of squared projections / 4, exactly Fixed100.
Raw/Fixed025/Fixed/Fixed075/Fixed100 are alpha=0/.25/.5/.75/1.
Learned controls: Global (one scalar), Group (base vs incremental),
Local (group plus support coherence, vision/text and source agreement),
Adaptive (Local plus current rivals and bidirectional attribute responses).
All use a regularized sigmoid-linear head trained on held-out base queries
with class-balanced cross entropy plus balanced opposite-group soft margin.
AdaptiveCE removes the group loss. No test samples or labels enter alpha.
Frozen locks Adaptive strength at arrival. Permuted shuffles Adaptive
strength within group, preserving its distribution. GroupMean substitutes
each group's mean Adaptive strength. All incremental classes count as novel.
First session lacks novel rivals. Every later session reconsiders all seen
classes using only prototypes and attributes, never old images for updates.
strengths.csv records per-class scores and diagnostic features by session.
Final counts are per draw, deltas in percentage points. Avg includes base.
"""

FEATURES=('bias','incremental','coherence','visual_text','donor_agreement',
          'nearest','rival_margin','own_response','interference','rival_response')
HEADS={'Global':1,'Group':2,'Local':5,'AdaptiveCE':len(FEATURES),'Adaptive':len(FEATURES)}
REFS=('Raw','Fixed','Fixed075','Fixed100','Group','Adaptive','Frozen','GroupMean')

def coherence(pools):
    # Mean off-diagonal pair cosine, corrected for support count.
    return np.array([(np.square(p.sum(0,dtype=float)).sum()-np.square(p).sum())/
                     (len(p)*(len(p)-1)) for p in pools])

def features(state,A,ids,b,quality):
    V,T,Z,_=state
    n=len(V)
    i=np.arange(n)
    # Prototypes, never evaluation queries, stand in for potential competitors.
    sim=Z@Z.T
    np.fill_diagonal(sim,-np.inf)
    rival=np.argsort(-sim,axis=1)[:,:min(5,n-1)]
    near=sim[i[:,None],rival]
    w=np.exp(16*(near-near[:,:1]))
    w/=w.sum(1,keepdims=True)
    raw=V@Z.T
    D=core.energy(V,A).sum(2,dtype=np.float64)/16
    donors=ids[:,1:]
    agreement=((V@V.T+T@T.T)[i[:,None],donors]/2).mean(1)
    # D[k,j] is the extra score of recipient j on competitor k.
    return np.column_stack((np.ones(n),i>=b,quality,(V*T).sum(1),agreement,
            near[:,0],raw[i,i]-(w*raw[i[:,None],rival]).sum(1),D[i,i],
            (w*D[rival,i[:,None]]).sum(1),(w*D[i[:,None],rival]).sum(1)))

def episode(pools,info,hp,seed,e):
    rng=np.random.default_rng([seed,809,e])
    c=min(24,len(pools))
    b=max(4,c*2//3)
    if c<=b: raise ValueError('Need at least five base classes')
    ids=rng.choice(len(pools),c,replace=False)
    sub=tuple(None if v is None else [v[i] for i in ids] if isinstance(v,list)
              else v[ids] for v in info)
    fit,q=[],[]
    for j,i in enumerate(ids):
        p=pools[i]
        ix=rng.permutation(len(p))
        if len(p)<10: raise ValueError('Need ten base images per class')
        q.append(p[ix[:5]])
        fit.append(p[ix[5:10 if j>=b else 69]])
    state=summarize(fit,b,sub,hp)
    A,_,donors=core.graph(state,b,c)
    X=features(state,A,donors,b,coherence(fit))
    q=np.vstack(q)
    return X,q@state[2].T,core.energy(q,A).sum(2,dtype=np.float64)/16,np.repeat(np.arange(c),5),b

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))

def objective(theta,X,raw,D,y,b,group_loss):
    alpha=sigmoid(X@theta)
    L=64*(raw+alpha*D)
    i=np.arange(len(y))
    a=L-L.max(1,keepdims=True)
    p=np.exp(a)
    loss=(np.log(p.sum(1))-a[i,y]).mean()
    g=p/p.sum(1,keepdims=True)
    g[i,y]-=1
    g/=len(y)
    if group_loss:
        opposite=np.where((y[:,None]<b)!=(np.arange(len(X))[None,:]<b),L,-np.inf)
        k=opposite.argmax(1)
        gap=L[i,k]-L[i,y]
        # Each direction accounts for half the cross-group term.
        wt=.25/np.where(y<b,(y<b).sum(),(y>=b).sum())
        loss+=wt@np.logaddexp(0,gap)
        grad=wt*sigmoid(gap)
        g[i,k]+=grad
        g[i,y]-=grad
    penalty=.001
    return (loss+penalty*(theta@theta)/2,
            X.T@(64*(g*D).sum(0)*alpha*(1-alpha))+penalty*theta)

def transform(X,mu,sd):
    return np.clip((X-mu)/sd,-3,3)

def train(out,pools,info,hp,seed,episodes):
    data=[episode(pools,info,hp,seed,e) for e in range(episodes)]
    allx=np.vstack([x[0] for x in data])
    mu,sd=allx.mean(0),np.maximum(allx.std(0),1e-5)
    mu[:2],sd[:2]=0,1
    params={k:np.zeros(n) for k,n in HEADS.items()}
    moments={k:(np.zeros(n),np.zeros(n)) for k,n in HEADS.items()}
    history=[]
    for e,(X,raw,D,y,b) in enumerate(data):
        x=transform(X,mu,sd)
        for key,t in params.items():
            f=x[:,:len(t)]
            loss,g=objective(t,f,raw,D,y,b,key!='AdaptiveCE')
            m,v=moments[key]
            m*=.9
            m+=.1*g
            v*=.999
            v+=.001*g*g
            t-=.04*(m/(1-.9**(e+1)))/(np.sqrt(v/(1-.999**(e+1)))+1e-8)
            if not np.isfinite(t).all(): raise ValueError(key)
            a=sigmoid(f@t)
            history.append(dict(episode=e,method=key,loss=loss,
                                base_strength=a[:b].mean(),novel_strength=a[b:].mean()))
    bm.write(out/'train.csv',history)
    np.savez(out/'heads.npz',mu=mu,sd=sd,features=np.array(FEATURES),**params)
    return mu,sd,params

def predict(model,X,b,frozen,seed,rep):
    mu,sd,params=model
    f=transform(X,mu,sd)
    result={k:np.full(len(X),v) for k,v in
            [('Fixed025',.25),('Fixed',.5),('Fixed075',.75),('Fixed100',1.)]}
    result.update({k:sigmoid(f[:,:len(t)]@t) for k,t in params.items()})
    a=result['Adaptive']
    result['Frozen']=np.r_[frozen,a[len(frozen):]]
    perm,avg=a.copy(),a.copy()
    rng=np.random.default_rng([seed,rep,615])
    for sl in (slice(0,b),slice(b,None)):
        if a[sl].size:
            perm[sl]=rng.permutation(a[sl])
            avg[sl]=a[sl].mean()
    result.update(Permuted=perm,GroupMean=avg)
    return result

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
        quality=coherence(pools[:b])
        frozen=np.empty(0)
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
                quality=np.r_[quality,coherence(supports)]
                new=banks_for(supports,T,d,z)
                state=tuple(np.concatenate((x,u)) for x,u in zip(state,(v,norm(T),z,new)))
            seen=y<end
            truth=y[seen]
            old=truth<b
            raw=q[seen]@state[2].T
            A,F,ids=core.graph(state,b,end)
            X=features(state,A,ids,b,quality)
            G=predict(model,X,b,frozen,seed,rep)
            frozen=G['Frozen']
            for j in range(end):
                gate_rows.append(dict(repeat=rep,session=session,target=j,
                    **dict(zip(FEATURES,X[j])),**{key:v[j] for key,v in G.items() if key in HEADS or key in ('Frozen','GroupMean','Permuted')}))
            if not session:
                if not rep: base_E=core.energy(q,A).sum(2,dtype=np.float64)/16
                cache=base_E
            elif np.array_equal(oldids,ids[:-step]):
                cache=np.concatenate([cache,core.energy(q,A[-step:]).sum(2,dtype=np.float64)/16],axis=1)
            else:
                cache=core.energy(q,A).sum(2,dtype=np.float64)/16
            oldids=ids
            E=cache[seen]
            pred={'Raw':raw.argmax(1)}
            for k,M in G.items():
                S=raw+E*M
                if not np.isfinite(S).all(): raise ValueError(k)
                pred[k]=S.argmax(1)
            for k,p in pred.items():
                hit=p==truth
                row=dict(repeat=rep,session=session,method=k,acc=100*hit.mean(),
                    base=100*hit[old].mean(),novel=100*hit[~old].mean() if session else '',
                    novel_to_base=100*(p[~old]<b).mean() if session else '',
                    base_to_novel=100*(p[old]>=b).mean())
                strengths=G.get(k,np.zeros(end))
                row.update(base_alpha=strengths[:b].mean(),novel_alpha=strengths[b:].mean() if session else '',
                           sd_base=strengths[:b].std(),sd_novel=strengths[b:].std() if session else '')
                for ref in REFS:
                    ok=pred[ref]==truth
                    row['fixed_'+ref]=int((hit&~ok).sum())
                    row['lost_'+ref]=int((~hit&ok).sum())
                    row['from_base_'+ref]=int((~old&hit&(pred[ref]<b)).sum())
                    row['to_base_'+ref]=int((~old&ok&(p<b)).sum())
                rows.append(row)
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=np.stack(picks),y=y,**pred)
        bm.write(out/'sessions.csv',rows)
        bm.write(out/'strengths.csv',gate_rows)
        print(out.name,'draw',rep+1,'/',reps,flush=True)
    summary=[]
    for k in pred:
        group=[r for r in rows if r['method']==k]
        last=[r for r in group if r['session']==session]
        a=np.array([r['acc'] for r in last])
        row=dict(method=k,avg=np.mean([r['acc'] for r in group]),final=a.mean(),sd=a.std())
        row.update({f:np.mean([r[f] for r in last]) for f in last[0]
                    if f not in ('repeat','session','method','acc')})
        for ref in REFS:
            diff=np.array([r['fixed_'+ref]-r['lost_'+ref] for r in last])
            row['delta_'+ref]=100*diff.mean()/len(y)
            row['wins_'+ref]=int((diff>0).sum())
        summary.append(row)
        print(out.name,k,'Final %.3f vs Fixed %+.3f'%(row['final'],row['delta_Fixed']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary

def self_test():
    import tempfile,csv
    rng=np.random.default_rng(7)
    def x(n): return bm.unit(rng.normal(size=(n,512)).astype('f'))
    b,c=8,12
    pools=[x(22) for _ in range(c)]
    t=x(c)
    q,y=x(240),np.arange(240)%c
    hp=(.65,.1,16.)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        for info in [(t,t,None),(.5*t+.5*x(c),t,[x(8) for _ in range(c)])]:
            args=pools[:b],subset(info,slice(b)),hp,1
            X,R,D,L,n=episode(*args,0)
            theta=rng.normal(0,.1,len(FEATURES))
            for flag in (True,False):
                f,g=objective(theta,X,R,D,L,n,flag)
                for i in range(len(theta)):
                    u=theta.copy()
                    u[i]+=1e-6
                    delta=objective(u,X,R,D,L,n,flag)[0]-f
                    np.testing.assert_allclose(g[i],delta/1e-6,atol=2e-6)
            model=train(out,*args,6)
            def run():
                evaluate(out,pools,b,info,q,y,hp,1,2,2,model)
                with open(out/'strengths.csv') as f:
                    return [r for r in csv.DictReader(f) if int(r['session'])<2]
            before=run()
            for rep in range(2):
                with np.load(out/('rep_%02d.npz'%rep)) as d:
                    novel=[p[i] for p,i in zip(pools[b:],d['support_indices'])]
                    state=summarize(pools[:b]+novel,b,info,hp)
                    bank,_,donors=core.graph(state,b,c)
                    E=core.energy(q,bank)
                    raw=q@state[2].T
                    np.testing.assert_array_equal(d['Raw'],raw.argmax(1))
                    for key,val in [('Fixed',.5),('Fixed075',.75),('Fixed100',1.)]:
                        ref=core.logits(raw,E,np.full(E.shape[1:],val/4))
                        np.testing.assert_array_equal(d[key],ref.argmax(1))
                    f=features(state,bank,donors,b,coherence(pools[:b]+novel))
                    G=predict(model,f,b,np.empty(0),1,rep)
                    assert np.all((G['Adaptive']>=0)&(G['Adaptive']<=1))
                    np.testing.assert_array_equal(d['Adaptive'],(raw+E.sum(2,dtype=np.float64)/16*G['Adaptive']).argmax(1))
            pools[-1]=x(22)
            assert before==run()
    print('PASS: gradients, controls, adaptive scores and prefix isolation')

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
    root=Path('output')/datetime.now().strftime('bimc_adaptive_strength_%Y%m%d_%H%M%S_%f')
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
