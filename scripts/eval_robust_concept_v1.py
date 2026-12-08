"""Real FSCIL: shared concept scores and robust evidence-constrained adaptation.
Base scoring common; relation adaptation starts at first real increment.
No simulated tasks, historical support replay or test-time fitting.
"""
import argparse, csv, hashlib, json, math, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_language_refiner_v1 import unit, add_residual, fit_text
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
METHODS=('E0','E1_MEAN','E2_ROBUST','E3_REL_MEAN','E4_REL_ROBUST','E5_FIXED_EVIDENCE','REF_K2_FUSED')
ARMS=METHODS[1:6]

class Score(nn.Module):
    def __init__(self,d,r):
        super().__init__(); self.u=nn.Linear(d,r,bias=False); self.v=nn.Linear(r,d,bias=False)
        nn.init.zeros_(self.v.weight)
    def project(self,x): return x+self.v(self.u(x))
    def forward(self,x,q): return (self.project(x)@q.T).tanh()

def enhance(x,r,args): return add_residual(x,r/args.denom,args.residual_radius)

def stats(x,y,c):
    sums=x.new_zeros(c,x.shape[-1]).index_add_(0,y,x); counts=torch.bincount(y,minlength=c)
    if (counts<2).any(): raise ValueError('Each class needs >=2 support samples for LOO')
    return sums,counts

def margins(s,y,temp):
    return s.gather(1,y[:,None])[:,0]-temp*torch.logsumexp(s.scatter(1,y[:,None],-torch.inf)/temp,1)

def tail_value(v,y,c,robust):
    return torch.stack([v[y==j].sort().values[:max(1,math.floor(.8*int((y==j).sum())) )].mean() if robust else v[y==j].mean() for j in range(c)]).mean()

@torch.no_grad()
def evidence(patches,q,y,args):
    # Use directions of K5 projected local contributions, not independent images.
    out=[]
    for i in range(0,len(y),args.train_batch):
        z=unit(torch.as_tensor(patches[i:i+args.train_batch],device=q.device,dtype=q.dtype)); k=q[y[i:i+len(z)]]
        a=(torch.einsum('nkd,npd->nkp',k,z)/args.att_temp).softmax(-1)
        out.append(torch.einsum('nkp,npd->nkd',a-1/z.shape[1],z))
    return torch.cat(out)

@torch.no_grad()
def evidence_banks(g,y,q,counts):
    c,k,d=q.shape; sums=g.new_zeros(c,k,d).index_add_(0,y,g)
    full=sums/counts[:,None,None]
    # For support row i, remove i only from its true class evidence bank.
    mask=F.one_hot(y,c).to(g.dtype); den=counts[None]-mask
    loo=(sums[None]-mask[:,:,None,None]*g[:,None])/den[:,:,None,None]
    idx=torch.stack([torch.cat([torch.arange(j),torch.arange(j+1,k)]) for j in range(k)]).to(q.device)
    def tangent(z):
        h=z[:,:,idx,:]; return h-(h*q[None,:,:,None,:]).sum(-1,keepdim=True)*q[None,:,:,None,:]
    return tangent(full[None]),tangent(loo)

def fit_base(x,y,t,q,mu,sums,counts,sv,st,args):
    opt=torch.optim.AdamW(list(sv.parameters())+list(st.parameters()),lr=args.score_lr,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(args.seed+819); q=q.flatten(0,1); logs=[]
    for ep in range(args.epochs):
        total=0.
        for ids in torch.randperm(len(x),generator=gen).split(args.train_batch):
            ids=ids.to(x.device); v=x[ids]; yy=y[ids]
            vv=enhance(v,sv(v,q)@q,args); tt=enhance(t,st(t,q)@q,args)
            pp=unit(tt+mu); s=vv@pp.T
            loo=unit(sums[yy]-v); pos=(vv*unit(tt[yy]+loo)).sum(-1)
            s=s.scatter(1,yy[:,None],pos[:,None]); loss=F.cross_entropy(args.scale*s,yy)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite base loss')
            opt.zero_grad(); loss.backward(); opt.step(); total+=float(loss.detach())*len(ids)
        logs.append(dict(epoch=ep+1,loss=total/len(x))); print('BASE SCORE',logs[-1],flush=True)
    sv.eval().requires_grad_(False); st.eval().requires_grad_(False); return logs

def old_residual(x,sc,state):
    r=sc(x,state['q'])@state['d']
    if len(state['eq']): r=r+sc(x,state['eq'])@state['ed']
    return r

def apply_state(x,sv,state,args): return enhance(x,old_residual(x,sv,state),args)

def problem(x,t,q,state,sv,st,mu,H,args):
    # H and mu have leading dimension 1 (full evidence) or N (LOO).
    n=len(x); c,k,d=q.shape; flat=q.flatten(0,1); dev=x.device
    a=sv(x,flat).reshape(n,c,k); b=st(t,flat).reshape(c,c,k)
    xv=old_residual(x,sv,state); tv=old_residual(t,st,state)
    eye=torch.eye(c,device=dev,dtype=x.dtype); oldp=state['p']
    def calc(delta,eta,kind,features=False):
        bn=b+eye[:,:,None]*delta[:,None,:]; dn=q[None]; h=H
        if kind=='relation': dn=unit(dn+(h*eta[None,:,:,:,None]).sum(-2))
        rv=xv+torch.einsum('nck,nckd->nd',a,dn.expand(n,-1,-1,-1))
        rt=tv[None]+torch.einsum('cjk,njkd->ncd',bn,dn)
        if kind=='fixed':
            e=h.reshape(h.shape[0],-1,d); eq=unit(e); ed=e*eta.flatten()[None,:,None]
            ar=torch.einsum('nd,nmd->nm',sv.project(x),eq.expand(n,-1,-1)).tanh()
            br=torch.einsum('cd,nmd->ncm',st.project(t),eq).tanh()
            rv=rv+torch.einsum('nm,nmd->nd',ar,ed.expand(n,-1,-1))
            rt=rt+torch.einsum('ncm,nmd->ncd',br,ed)
        vv=enhance(x,rv,args); tt=enhance(t[None],rt,args); p=unit(tt+mu)
        s=torch.cat([vv@oldp.T,torch.einsum('nd,ncd->nc',vv,p.expand(n,-1,-1))],1)
        return (s,vv,p) if features else s
    return calc

def solve_linear(G,old,y,c,robust,radius):
    # SOCP epigraph solved numerically by SLSQP; analytic derivatives.
    from scipy.optimize import minimize
    G=G.detach().double().cpu().numpy(); old=old.detach().double().cpu().numpy(); y=y.cpu().numpy(); p=G.shape[1]
    blocks=[]; scale=max(np.linalg.norm(G,axis=1).max(),np.linalg.norm(old),1e-9); G/=scale; old/=scale
    for j in range(c):
        g=G[y==j]; m=len(g)
        if robust:
            if m!=5: raise ValueError('Expected real 5-shot increment')
            blocks.extend((np.r_[row,-np.eye(c)[j]] for row in (g.sum(0)-g)/4))
        else: blocks.append(np.r_[g.mean(0),-np.eye(c)[j]])
    A=np.stack(blocks+[np.r_[old,np.zeros(c)]]); obj=np.r_[np.zeros(p),-np.ones(c)/c]
    con=[dict(type='ineq',fun=lambda z:A@z,jac=lambda z:A),dict(type='ineq',fun=lambda z:radius**2-z[:p]@z[:p],jac=lambda z:np.r_[-2*z[:p],np.zeros(c)])]
    z=minimize(lambda z:obj@z,np.zeros(p+c),jac=lambda z:obj,constraints=con,method='SLSQP',options=dict(maxiter=150,ftol=1e-10))
    ok=np.isfinite(z.x).all() and (A@z.x).min()>=-1e-7 and np.linalg.norm(z.x[:p])<=radius+1e-7 and obj@z.x<=1e-8
    return z.x[:p] if ok else np.zeros(p),dict(solver_success=bool(z.success),solver_feasible=bool(ok),solver_message=str(z.message))

def adapt(cur,old,yy,oy,local,delta,eta,kind,robust,args):
    c=len(delta); is_response=kind=='response'; mode='relation' if is_response else kind
    w=(delta if is_response else eta).detach().clone().requires_grad_(True)
    def get(fun,w,feat=False): return fun(w if is_response else delta,eta if is_response else w,mode,feat)
    with torch.no_grad():
        s0,v0,p0=get(cur,w,True); o0,ov0,op0=get(old,w,True)
        m0=margins(s0,yy,args.margin_temp); om0=margins(o0,oy,args.margin_temp)
    m=margins(get(cur,w),yy,args.margin_temp); om=margins(get(old,w),oy,args.margin_temp)
    G=torch.stack([torch.autograd.grad(v,w,retain_graph=True)[0].flatten() for v in m]); og=torch.autograd.grad(om.mean(),w)[0].flatten()
    step,info=solve_linear(G,og,local,c,robust,args.param_radius); step=torch.as_tensor(step,device=w.device,dtype=w.dtype).reshape_as(w)
    if not torch.isfinite(step).all(): raise RuntimeError('Nonfinite update')
    accepted=0.; gain=0.; oldgain=0.; shift=0.; result=w.detach(); predicted=float(tail_value(G@step.flatten(),local,c,robust))
    with torch.no_grad():
        for alpha in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001953125,.0009765625):
            if step.norm()<1e-9: break
            cand=w+alpha*step; s,v,p=get(cur,cand,True); o,ov,op=get(old,cand,True)
            gn=float(tail_value(margins(s,yy,args.margin_temp)-m0,local,c,robust)); go=float((margins(o,oy,args.margin_temp)-om0).mean())
            sh=max(float((a-b).norm(dim=-1).max()) for a,b in [(v,v0),(p,p0),(ov,ov0),(op,op0)])
            if gn>1e-7 and go>=-1e-6 and sh<=args.step_radius+1e-7:
                result=cand.detach(); accepted=alpha; gain=gn; oldgain=go; shift=sh; break
    return result,dict(stage=kind,robust=robust,accepted=accepted,predicted_gain=predicted,actual_gain=gain,old_proxy_gain=oldgain,feature_shift=shift,param_norm=float((result-w.detach()).norm()),**info)

@torch.no_grad()
def append_state(state,t,q,mu,H,delta,eta,kind,st,args):
    c,k,d=q.shape; flat=q.flatten(0,1); dn=q
    if kind=='relation' and eta.abs().max()>0: dn=unit(q+(H[0]*eta[:,:,:,None]).sum(-2))
    b=st(t,flat).reshape(c,c,k)+torch.eye(c,device=t.device)[:,:,None]*delta[:,None,:]
    r=old_residual(t,st,state)+b.reshape(c,-1)@dn.reshape(-1,d)
    eq=state['eq']; ed=state['ed']
    if kind=='fixed':
        e=H[0].reshape(-1,d); eqn=unit(e); edn=e*eta.flatten()[:,None]; r=r+st(t,eqn)@edn; eq=torch.cat([eq,eqn]); ed=torch.cat([ed,edn])
    p=unit(enhance(t,r,args)+mu); gram=dn.reshape(-1,d)@dn.reshape(-1,d).T-flat@flat.T
    cross=state['d']@(dn.reshape(-1,d)-flat).T
    change=float((gram.square().sum()+2*cross.square().sum()).sqrt())
    return dict(q=torch.cat([state['q'],flat]),d=torch.cat([state['d'],dn.reshape(-1,d)]),p=torch.cat([state['p'],p]),eq=eq,ed=ed),change

@torch.no_grad()
def base_state(t,q,mu,st,args):
    flat=q.flatten(0,1); p=unit(enhance(t,st(t,flat)@flat,args)+mu); empty=flat[:0]
    return dict(q=flat,d=flat,p=p,eq=empty,ed=empty)

def current_step(state,x,y,t,q,mu,sums,counts,H,Hloo,history,sv,st,arm,args):
    c,k,d=q.shape; lo=len(state['p']); local=y-lo
    mask=F.one_hot(local,c).to(x.dtype); loo_mu=unit(sums[None]-mask[:,:,None]*x[:,None])
    cur=problem(x,t,q,state,sv,st,loo_mu,Hloo,args); old=problem(history,t,q,state,sv,st,mu[None],H,args)
    oy=torch.arange(lo,device=x.device); delta=x.new_zeros(c,k); eta=x.new_zeros(c,k,k-1)
    delta,log=adapt(cur,old,y,oy,local,delta,eta,'response',arm!='E1_MEAN',args); logs=[log]
    kind='relation'
    if arm in ('E3_REL_MEAN','E4_REL_ROBUST','E5_FIXED_EVIDENCE'):
        kind='fixed' if arm=='E5_FIXED_EVIDENCE' else 'relation'
        eta,log=adapt(cur,old,y,oy,local,delta,eta,kind,arm!='E3_REL_MEAN',args); logs.append(log)
    new,change=append_state(state,t,q,mu,H,delta,eta,kind,st,args)
    with torch.no_grad():
        full=problem(x,t,q,state,sv,st,mu[None],H,args)(delta,eta,kind)
        torch.testing.assert_close(full,apply_state(x,sv,new,args)@new['p'].T,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(new['p'][:lo],state['p'],atol=0,rtol=0)
    logs[-1]['gram_change_original_bank']=change
    return new,logs

@torch.no_grad()
def load_support(cache,tag,ids,labels,args,local=False):
    from eval_m1_v1 import visual_cache
    _,x,y=visual_cache(cache,tag,ids,labels,args); y=torch.as_tensor(y,device=x.device,dtype=torch.long); patches=None
    if local:
        key=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:20]
        with np.load(cache/(tag+'_'+key+'.npz'),allow_pickle=False) as f: patches=f['c']
    return x,y,patches

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(10); torch.set_num_threads(2)
    a=SimpleNamespace(denom=math.sqrt(6),residual_radius=.25,margin_temp=.05,param_radius=.5,step_radius=.05,att_temp=.1,train_batch=16,scale=20.,epochs=1,score_lr=.001,seed=1)
    d=16; c=2; k=3; x=unit(torch.randn(10,d)); y=torch.arange(c).repeat_interleave(5); t=unit(torch.randn(c,d)); q=unit(torch.randn(c,k,d)); sums,counts=stats(x,y,c); mu=unit(sums)
    sv=Score(d,4); st=Score(d,4); fit_base(x,y,t,q,mu,sums,counts,sv,st,a); state=base_state(t,q,mu,st,a)
    # Interface fixtures, not simulated incremental training or performance evidence.
    xx=unit(torch.randn(10,d)); tt=unit(torch.randn(c,d)); qq=unit(torch.randn(c,k,d)); ss,nnn=stats(xx,y,c); mm=unit(ss); g=evidence(torch.randn(10,7,d).numpy(),qq,y,a); H,HL=evidence_banks(g,y,qq,nnn)
    torch.testing.assert_close((H*qq[None,:,:,None]).sum(-1),torch.zeros_like(H[...,0]),atol=1e-6,rtol=0)
    assert H.shape==(1,c,k,k-1,d) and HL.shape==(10,c,k,k-1,d)
    G=torch.tensor([[.5,0.],[-.05,.03],[-.05,.03],[-.05,.03],[-.05,.03]]); step,info=solve_linear(G,torch.zeros(2),torch.zeros(5,dtype=torch.long),1,True,.5); assert info['solver_feasible'] and step[1]>0
    for m in ARMS:
        st2,logs=current_step(state,xx,y+c,tt,qq,mm,ss,nnn,H,HL,mu,sv,st,m,a)
        assert torch.isfinite(st2['p']).all() and len(st2['p'])==2*c and all(r['old_proxy_gain']>=-1e-6 for r in logs)
        print('PASS',m,logs)
    # Nonzero updates verify both inference paths independently of solver acceptance.
    delta=torch.randn(c,k)*.05; eta=torch.randn(c,k,k-1)*.2
    for kind in ('relation','fixed'):
        state2,change=append_state(state,tt,qq,mm,H,delta,eta,kind,st,a)
        score=problem(xx,tt,qq,state,sv,st,mm[None],H,a)(delta,eta,kind)
        torch.testing.assert_close(score,apply_state(xx,sv,state2,a)@state2['p'].T,atol=2e-5,rtol=2e-5)
        if kind=='relation':
            assert change>1e-4
            gram=state2['d']@state2['d'].T
            torch.testing.assert_close(gram.diag(),torch.ones(len(gram)),atol=1e-6,rtol=0)
            torch.testing.assert_close(state2['d'][:len(state['d'])],state['d'],atol=0,rtol=0)
            torch.testing.assert_close(gram[:len(state['d']),:len(state['d'])],state['d']@state['d'].T,atol=1e-6,rtol=1e-6)
    print('PASS: scorer, LOO evidence, SOCP constraints, all arms, nonzero-update inference equivalence and frozen old classifiers')

def run(ds,args):
    from eval_clip_failure import config,fingerprint,write_csv
    from eval_m1_v1 import text_for,read_knowledge,split_ids,fixed
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    cfg=config(ds,args); dm=DatasetManager(cfg); ends=[int(np.max(x))+1 for x in dm.class_index_in_task]; base=ends[0]
    expected=[100]+[10]*10 if ds=='cub200' else [60]+[5]*8
    if [len(x) for x in dm.class_index_in_task]!=expected or not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))): raise ValueError('Unexpected FSCIL schedule')
    if ds=='miniimagenet':
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                r=csv.reader(f); next(r); return list(dict.fromkeys(x[1] for x in r))
        if order('train')!=order('test'): raise ValueError('MiniImageNet label order mismatch')
    knowledge,khash=read_knowledge(Path(args.knowledge_root)/(ds+'.json'),dm.class_names); indices=split_ids(dm,cfg,args)
    cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+'_k5_last_contrib_sum2_v1'); model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f'{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True); start=time.monotonic()
    args.denom=math.sqrt(base*6)
    meta=dict(dataset=ds,args=vars(args).copy(),ends=ends,git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),knowledge_sha256=khash,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),complete=False,note='Base M1 common, M2 incremental only. E2 text anchor shared across arms. LOO visual prototype/evidence, not LOO text fit or independent validation. Old mean proxy constraint relative to the current zero-update classifier, tolerance 1e-6; not a guarantee across sessions. No old support replay. Fixed-evidence control equal parameter count and same max feature-shift cap, not guaranteed equal actual shifts. Original Gram change is not attribution of total logits. Descriptions encoded on arrival, preauthored with class names available.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); states={}; hist=None; pure=None; refs={}; rows=[]; logs=[]; queries=[]; qy=[]; qids=[]; preds={}
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0; c=end-lo; ids=np.concatenate([indices[f'support_{j}'] for j in range(lo,end)])
        x,y,patches=load_support(cache,f'support_s{session}',ids,dm.train_targets,args,session>0); local=y-lo; sums,counts=stats(x,local,c); mu=unit(sums)
        if session and not (counts==5).all(): raise ValueError('Increment must be 5-shot per class')
        with torch.no_grad(): t,desc=text_for(model,dm,knowledge,lo,end,args); q=unit(desc-t[:,None]);
        if q.shape[1]!=6 or not torch.isfinite(q).all() or (q.norm(dim=-1)<.99).any(): raise ValueError('Invalid concept query bank')
        p,_,_=fit_text(x,y,t,desc,pure,args,session); pure=p if pure is None else torch.cat([pure,p]); basep=unit(p+mu); refp=unit(fixed(t,desc,args.k5_radius)+mu)
        for name,pp in [('E0',basep),('REF_K2_FUSED',refp)]: refs[name]=pp if session==0 else torch.cat([refs[name],pp])
        if session==0:
            args.denom=math.sqrt(base*q.shape[1]); torch.manual_seed(args.seed+819); sv=Score(x.shape[1],args.rank).to(x.device); st=Score(x.shape[1],args.rank).to(x.device)
            write_csv(out/'base_training.csv',fit_base(x,y,p,q,mu,sums,counts,sv,st,args)); initial=base_state(p,q,mu,st,args); states={m:initial for m in ARMS}; torch.save(dict(sv=sv.state_dict(),st=st.state_dict()),out/'scorers.pt')
        else:
            g=evidence(patches,q,local,args); del patches; H,HL=evidence_banks(g,local,q,counts)
            for m in ARMS:
                states[m],rr=current_step(states[m],x,y,p,q,mu,sums,counts,H,HL,hist,sv,st,m,args)
                for r in rr: logs.append(dict(session=session,method=m,**r)); print(ds,session,m,r,flush=True)
        hist=mu if hist is None else torch.cat([hist,mu]); del x,y
        if args.split=='dev': ids=np.concatenate([indices[f'query_{j}'] for j in range(lo,end)]); labels=dm.train_targets
        else: labels=np.asarray(dm.test_targets); ids=np.flatnonzero((labels>=lo)&(labels<end))
        x,y,_=load_support(cache,f'{args.split}_query_s{session}',ids,labels,args); queries.append(x.cpu()); qy.append(y.cpu()); qids.append(ids); del x,y
        with torch.no_grad():
            x=torch.cat(queries).to(args.device); yy=torch.cat(qy).to(args.device)
            for m in METHODS:
                s=x@refs[m].T if m in refs else torch.cat([apply_state(v,sv,states[m],args)@states[m]['p'].T for v in x.split(args.train_batch)])
                row,pred=metrics(s,yy,base,lo,m,session); rows.append(row); preds[f'{m}_s{session}']=pred.cpu().numpy()
            preds[f'y_s{session}']=yy.cpu().numpy(); preds[f'index_s{session}']=np.concatenate(qids)
        del x,yy
        write_csv(out/'session.csv',rows); write_csv(out/'adaptation.csv',logs)
        torch.save(dict(states={m:{k:v.cpu() for k,v in state.items()} for m,state in states.items()},refs={m:v.cpu() for m,v in refs.items()},history=hist.cpu()),out/f'state_s{session}.pt')
        print(ds,session,{r['method']:round(r['acc'],3) for r in rows if r['session']==session},flush=True)
        if args.preflight and session==1:
            meta.update(preflight_pass=True); (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('PASS REAL PREFLIGHT',ds,flush=True); return []
    summary=[]
    for m in METHODS:
        rr=[r for r in rows if r['method']==m]; last=rr[-1]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,avg=float(np.mean([r['acc'] for r in rr])),final=last['acc'],final_base=last['base_acc'],final_novel=last['novel_acc'],final_base_to_novel=last['base_to_novel_pct'],final_novel_to_base=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary); np.savez_compressed(out/'predictions.npz',**preds); np.savez_compressed(out/'indices.npz',**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start); (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('DONE',out,flush=True); return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['all','cifar100','cub200','miniimagenet'],default='all'); p.add_argument('--split',choices=['dev','test'],default='dev'); p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu'); p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16'); p.add_argument('--data-root'); p.add_argument('--seed',type=int,default=1); p.add_argument('--batch',type=int,default=64); p.add_argument('--workers',type=int,default=4); p.add_argument('--dev-queries',type=int,default=30); p.add_argument('--train-batch',type=int,default=256)
    p.add_argument('--cache-dir',default='output/k5_cache'); p.add_argument('--output',default='output/robust_concept_v1'); p.add_argument('--knowledge-root',default=str(ROOT/'description'/'llm_visual_knowledge_v1'))
    p.add_argument('--rank',type=int,default=16); p.add_argument('--epochs',type=int,default=10); p.add_argument('--score-lr',type=float,default=.001); p.add_argument('--att-temp',type=float,default=.1); p.add_argument('--margin-temp',type=float,default=.05); p.add_argument('--param-radius',type=float,default=.5); p.add_argument('--step-radius',type=float,default=.05); p.add_argument('--residual-radius',type=float,default=.25)
    p.add_argument('--k5-radius',type=float,default=.25); p.add_argument('--response-radius',type=float,default=.5); p.add_argument('--scale',type=float,default=20.); p.add_argument('--prior',type=float,default=20.); p.add_argument('--lr',type=float,default=.03); p.add_argument('--base-steps',type=int,default=80); p.add_argument('--inc-steps',type=int,default=60); p.add_argument('--self-test',action='store_true'); p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    if a.dataset=='all' and a.data_root: p.error('Single dataset required for data-root')
    if min(a.rank,a.epochs,a.score_lr,a.att_temp,a.margin_temp,a.param_radius,a.step_radius,a.residual_radius,a.train_batch,a.batch,a.k5_radius,a.response_radius,a.scale,a.lr,a.base_steps,a.inc_steps)<=0 or a.prior<0: p.error('Invalid settings')
    if a.self_test: self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if torch.cuda.is_available(): torch.backends.cuda.matmul.allow_tf32=False
        torch.manual_seed(a.seed); results=[]
        for ds in DATASETS if a.dataset=='all' else [a.dataset]: results.extend(run(ds,a))
        if not a.preflight: write_csv(Path(a.output)/f'summary_{a.split}_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv',results)
