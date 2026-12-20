"""Dynamic benefit and competition graphs for 5-shot BiMC. No query adaptation."""
import bimc_transfer_predictor as prev
from bimc_transfer_predictor import bm,area,cal,np,norm,move
import argparse,json,os,shutil
from pathlib import Path
from datetime import datetime

NOTES="""Rows j are classes receiving a candidate calibration. Columns k are
competing classes. For each candidate action a on j we predict four rates
per class: fixes on j against k, fixes on k against j, losses on j to k,
losses on k to j. Only changes in top-1 correctness count. Sum the first
two to get benefit and the last two to get risk. Labels come from base
dev examples only, with j simulated as 5-shot and other classes fixed.
Actions use top two text and visual donors separately or a text/visual
mixture, alpha .45 or .9. Action 0 = keep G1. G0 = no ensemble BiMC.
BenefitOnly ignores losses, BaseOnly ignores incremental rivals, Static
locks decisions on arrival, Dual updates all seen novel classes each
session, Protect doubles the cost of novel-to-base losses on j.
Independent single-action predictions are proxies for joint decisions.
Rates use equal class weights. Relative competitor shares use softmax
over the current rival set for calibrated centers, images and texts.
Training uses a base-text anchor to exclude pseudo-target images.
Deployment uses the original G4 calibrated base anchor. Graphs are predicted, not observed flips.
graphs_NN.npz keys sX contain [novel recipients, seen competitors, 4]
rates for the Dual decisions at session X, columns in class-ID order.
choices.csv includes donor IDs (mix names identify softmax weights with
inverse temperature 16). The base graph plan supplies training indices.
No audit or test label is used to select actions. Frozen CLIP features
are encoded offline like the previous script. Only 5 images per novel
class enter decisions. Final fixes and losses are counts per draw.
"""

def prepare(pools,t,d,beta):
    v=bm.unit(np.stack([x.mean(0) for x in pools]))
    z=bm.unit((1-beta)*v+beta*t)
    anchor=norm(z.mean(0))
    C=np.stack([cal.moment(x,u,anchor) for x,u in zip(pools,z)])
    return v,z,anchor,C,cal.bank(pools,z,2),cal.bank(d,z,2)

def candidate(s,t,d,base,bt,C,anchor,beta,lam,tau,ids):
    v=bm.unit(s.mean(0,keepdims=True))
    z=bm.unit((1-beta)*bm.calibrate(v,base,lam,tau)+beta*t[None])[0]
    A=[area.axes(s,z,2)]
    labels=['G1']
    details=[(0.,0.,0.,0.,0.)]
    sample=cal.moment(s,z,anchor)
    tt=norm(bt)@norm(t)
    vv=(base@v.T).ravel()
    vt=base@norm(t)
    tv=norm(bt)@v[0]
    weights={}
    for key,sim in [('G4',tt),('G3',vv)]:
        weights[key]=prev.soft(16*sim[None])[0]
        for i in np.argsort(-sim)[:2]:
            weights['src'+str(ids[i])]=(np.arange(len(ids))==i).astype(float)
    for key,w in weights.items():
        P=(w@C.reshape(len(C),-1)).reshape(sample.shape) if key.startswith('G') else C[w.argmax()]
        for alpha in (.45,.9):
            A.append(move(cal.top((1-alpha)*sample+alpha*P,2),anchor,z))
            labels.append(key+'_'+str(alpha))
            details.append((alpha,w@tt,w@vv,w@vt,w@tv))
    return v[0],z,np.stack(A),area.axes(d,z,2),labels,np.array(details)

def scores(q,r):
    return (q@r[1])[:,None]+.25*(area.energy(q,r[2],2)+area.energy(q,[r[3]],2))

def features(r,t,V,T,Z,self_id=None):
    v,z,A,_,_,details=r
    n,m=len(A),len(V)
    def rows(x): return np.broadcast_to(x,(n,m))
    a,b,c,d=[rows(x) for x in (Z@z,V@v,T@norm(t),V@norm(t))]
    e=rows(T@v)
    # How the proposed axes change the recipient score at each rival prototype.
    ev=area.energy(V,A,2).T
    et=area.energy(T,A,2).T
    dv,dt=ev-ev[:1],et-et[:1]
    f=[a,b,c,d,e,a*a,b*b,c*c,a*b,a*c,ev,et,dv,dt,abs(dv),abs(dt),
       a*dv,a*dt,np.maximum(dv,0),np.maximum(dt,0)]
    # Rival shares over the seen set, excluding the recipient. Recompute
    # even for old pairs when another rival arrives.
    for sim in (a,b,c):
        logits=16*sim[:1].copy()
        if self_id is not None:
            logits[:,self_id]=-np.inf
        share=rows(prev.soft(logits)[0])
        f.extend([share,share*dv,share*dt,share*abs(dv)])
    for x in details.T:
        f.extend([rows(x[:,None]),a*x[:,None]])
    return np.stack(f,axis=-1)

def flips(other,trial,y,j,ids,h):
    # Column k is the best non-j score. Resolve ties by smaller global ID.
    k=other.argmax(1)
    mx=other[np.arange(len(y)),k,None]
    win=(trial>mx)|((trial==mx)&(j<ids[k,None]))
    own=(y==j)[:,None]
    correct=np.where(win,own,(ids[k]==y)[:,None])
    fix=correct&~correct[:,:1]
    lost=~correct&correct[:,:1]
    result=np.zeros((trial.shape[1],len(ids),4))
    for i,mask in enumerate((fix&own,fix&~own,lost&own,lost&~own)):
        np.add.at(result[:,:,i].T,k,mask)
    return result/h

def learn(out,plan,pools,text,descs,beta,lam,tau,draws):
    split=plan['split']
    n=len(split)
    fit=[p[r['fit']] for p,r in zip(pools,split)]
    dev=[p[r['dev']] for p,r in zip(pools,split)]
    h=len(dev[0])
    assert h>0 and all(len(q)==h for q in dev)
    for r in split:
        assert not set(r['dev'])&set(r['fit']) and len(r['supports'])>=draws
        assert all(len(set(u))==5 and set(u)<=set(r['fit']) for u in r['supports'][:draws])
    q=np.vstack(dev)
    y=np.repeat(np.arange(n),h)
    V,Z,_,C,B,D=prepare(fit,text,descs,beta)
    # Constant text anchor prevents a pseudo-target's extra images entering the prior.
    anchor=norm(norm(text).mean(0))
    C=np.stack([cal.moment(p,z,anchor) for p,z in zip(fit,Z)])
    regular=q@Z.T+.25*(area.energy(q,B,2)+area.energy(q,D,2))
    T=norm(text)
    xx=xy=None
    for j in range(n):
        idx=np.delete(np.arange(n),j)
        other=regular[:,idx]
        bank=C[idx]
        for sel in split[j]['supports'][:draws]:
            r=candidate(pools[j][sel],text[j],descs[j],V[idx],text[idx],bank,anchor,beta,lam,tau,idx)
            X=features(r,text[j],V[idx],T[idx],Z[idx])[1:]
            Y=flips(other,scores(q,r),y,j,idx,h)[1:]
            X=X.reshape(-1,X.shape[-1])
            X=np.column_stack((np.ones(len(X)),X))
            Y=Y.reshape(-1,4)
            if xx is None:
                xx=X.T@X
                xy=X.T@Y
            else:
                xx+=X.T@X
                xy+=X.T@Y
        if (j+1)%10==0: print(out.name,'base targets',j+1,'/',n,flush=True)
    count=xx[0,0]
    mean=xx[0,1:]/count
    avg=xy[0]/count
    cov=xx[1:,1:]/count-np.outer(mean,mean)
    w=np.linalg.solve(cov+.01*np.diag(np.maximum(cov.diagonal(),1e-10)),
                      xy[1:]/count-np.outer(mean,avg))
    np.savez(out/'model.npz',mean=mean,avg=avg,w=w,count=count)
    return mean,avg,w

def decide(rates,b,labels):
    gain=rates[:,:,:2].sum(2)
    risk=rates[:,:,2:].sum(2)
    net=gain-risk
    return dict(G1=0,G3=labels.index('G3_0.9'),G4=labels.index('G4_0.9'),
                BenefitOnly=int(gain.sum(1).argmax()),
                BaseOnly=int(net[:,:b].sum(1).argmax()),
                Dual=int(net.sum(1).argmax()),
                Protect=int((net.sum(1)-rates[:,:b,2].sum(1)).argmax()))

def evaluate(out,reps,model,inputs):
    pools,b,names,text,q,y,beta,lam,tau,seed,descs,lt,step=inputs
    c=len(names)
    mean,avg,w=model
    assert (c-b)%step==0 and c>b and min(map(len,pools[b:]))>=5
    V,Z,anchor,C,B,D=prepare(pools[:b],text[:b],descs[:b],beta)
    raw=q@Z.T
    base=raw+.25*(area.energy(q,B,2)+area.energy(q,D,2))
    methods=['G0','G1','G3','G4','BenefitOnly','BaseOnly','Static','Dual','Protect']
    logs,choices=[],[]
    (out/'names.json').write_text(json.dumps(list(map(str,names))))
    for rep in range(reps):
        rng=np.random.default_rng(seed+rep)
        records,trial,original,picks,static=[],[],[],[],[]
        graphs={}
        for session,end in enumerate(range(b,c+1,step)):
            if session:
                for j in range(end-step,end):
                    sel=rng.choice(len(pools[j]),5,replace=False)
                    picks.append(sel)
                    r=candidate(pools[j][sel],text[j],descs[j],V,text[:b],C,anchor,
                                beta,lam,tau,np.arange(b))
                    records.append(r)
                    trial.append(scores(q,r))
                    original.append(q@r[1])
            parts={m:[raw if m=='G0' else base] for m in methods}
            edges=[]
            if session:
                v=np.vstack([V]+[r[0] for r in records])
                z=np.vstack([Z]+[r[1] for r in records])
                t=norm(text[:end])
            for i,r in enumerate(records):
                j=b+i
                X=features(r,text[j],v,t,z,j)
                rates=np.clip((X-mean)@w+avg,0,1)
                rates[0]=0
                rates[:,j]=0
                if not np.isfinite(rates).all(): raise ValueError('Nonfinite rates')
                sel=decide(rates,b,r[4])
                if i==len(static): static.append(sel['Dual'])
                sel['Static']=static[i]
                parts['G0'].append(original[i])
                for m,a in sel.items():
                    parts[m].append(trial[i][:,a])
                e=rates[sel['Dual']]
                edges.append(e.astype('f'))
                choices.append(dict(repeat=rep,session=session,target=j,
                    gain=e[:,:2].sum(),risk=e[:,2:].sum(),to_base=e[:b,2].sum(),
                    **{m:r[4][a] for m,a in sel.items()}))
            if session: graphs['s%d'%session]=np.stack(edges)
            mask=y<end
            truth=y[mask]
            old=truth<b
            preds={m:np.column_stack(p)[mask].argmax(1) for m,p in parts.items()}
            for m,pred in preds.items():
                hit=pred==truth
                row=dict(repeat=rep,session=session,method=m,acc=100*hit.mean(),
                         base=100*hit[old].mean(),novel=100*hit[~old].mean() if session else '',
                         novel_to_base=100*(pred[~old]<b).mean() if session else '',
                         base_to_novel=100*(pred[old]>=b).mean())
                for ref in ['G0','G1','G4','Static','BenefitOnly']:
                    ok=preds[ref]==truth
                    row['fixed_'+ref]=int((hit&~ok).sum())
                    row['lost_'+ref]=int((~hit&ok).sum())
                    row['new_to_base_'+ref]=int((~old&ok&(pred<b)).sum())
                logs.append(row)
        np.savez_compressed(out/('graphs_%02d.npz'%rep),**graphs)
        np.savez_compressed(out/('rep_%02d.npz'%rep),support_indices=np.stack(picks),y=y,**preds)
        bm.write(out/'sessions.csv',logs)
        bm.write(out/'choices.csv',choices)
        print(out.name,'draw',rep+1,'/',reps,flush=True)
    summary=[]
    for m in methods:
        rows=[r for r in logs if r['method']==m]
        last=[r for r in rows if r['session']==session]
        a=np.array([r['acc'] for r in last])
        row=dict(method=m,avg=np.mean([r['acc'] for r in rows]),final=a.mean(),sd=a.std())
        row.update({k:np.mean([r[k] for r in last]) for k in last[0] if k not in ('method','session','repeat','acc')})
        for ref in ('G0','G4','Static','BenefitOnly','BaseOnly'):
            delta=a-np.array([r['acc'] for r in logs if r['method']==ref and r['session']==session])
            row['delta_'+ref]=delta.mean()
            row['wins_'+ref]=int((delta>1e-9).sum())
        summary.append(row)
        print(out.name,m,'Final %.3f vs G4 %+.3f'%(row['final'],row['delta_G4']),flush=True)
    bm.write(out/'summary.csv',summary)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',default='auto')
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--reps',type=int,default=10)
    p.add_argument('--draws',type=int,default=10,help='base support draws per target')
    p.add_argument('--dataset',choices=area.DATASETS+('all',),default='all')
    a=p.parse_args()
    if min(a.reps,a.draws)<1: p.error('Positive counts required')
    if a.graph!='auto': a.graph=str(Path(a.graph).resolve())
    os.chdir(bm.REPO)
    from main import setup_cfg
    root=Path('output')/datetime.now().strftime('bimc_dual_graph_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print(root,flush=True)
    (root/'README.txt').write_text(NOTES)
    (root/'args.json').write_text(json.dumps(vars(a),indent=2))
    for f in (__file__,prev.__file__,cal.__file__,area.__file__,bm.__file__):
        shutil.copy2(f,root)
    allrows=[]
    for ds in area.DATASETS if a.dataset=='all' else [a.dataset]:
        out=root/ds
        out.mkdir()
        path=prev.graph_path(a.graph,ds)
        plan,ids,x,_,_=prev.load_graph(path,ds)
        (out/'graph_source.txt').write_text(str(path))
        cfg=setup_cfg('configs/datasets/'+ds+'.yaml',a.train_cfg).DATASET
        data=prev.encode(ds,a,out,bm.description_path(cfg.GPT_PATH,out))
        pools,b,names,text,_,_,beta,lam,tau,_,descs,_,_=data
        if len(ids)!=b: raise ValueError('Wrong base count')
        prev.expanded(plan,ids,x,pools[:b],names,text[:b])
        model=learn(out,plan,pools[:b],text[:b],descs[:b],beta,lam,tau,a.draws)
        allrows.extend(dict(dataset=ds,**r) for r in evaluate(out,a.reps,model,data))
        bm.write(root/'all_results.csv',allrows)
    print('Results:',shutil.make_archive(str(root),'zip',root),flush=True)

if __name__=='__main__':
    main()
