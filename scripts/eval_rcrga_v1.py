"""RCRGA v1: real FSCIL, frozen CLIP, no episodic training.
Run from repository root. Offline frozen feature cache is an input provider;
only current support rows and current text rows enter adaptation.
"""
import argparse, json, time, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from eval_clip_failure import config, features, DATASETS, write_csv
from eval_attribute_foundation import dictionary
from eval_splice_fscil_v0 import support_indices

def norm(x):
    return F.normalize(x, dim=-1, eps=1e-12)

@torch.no_grad()
def encode(x, D, p):
    # D is M x d. Signed Lasso with global spectral Lipschitz bound.
    out=[]
    for xx in x.split(p.decomp_batch):
        ids=(xx@D.T).abs().topk(min(p.topk,len(D)),dim=1).indices
        atoms=D[ids]
        w=torch.zeros_like(ids,dtype=xx.dtype); z=w.clone(); t=1.
        L=torch.full((len(xx),1),float(ids.shape[1]),device=xx.device)
        # Exact local spectral bound via global dictionary spectral norm.
        L.fill_(float(p.lipschitz))
        for it in range(p.max_iter):
            residual=torch.bmm(z[:,None,:],atoms).squeeze(1)-xx
            grad=torch.bmm(atoms,residual[:,:,None]).squeeze(2)
            q=z-grad/L
            new=q.sign()*(q.abs()-p.lasso/L).clamp_min(0)
            nt=(1+(1+4*t*t)**.5)/2
            z=new+(t-1)/nt*(new-w); w=new; t=nt
            if (it+1)%25==0 or it+1==p.max_iter:
                r=xx-torch.bmm(w[:,None,:],atoms).squeeze(1)
                corr=torch.bmm(atoms,r[:,:,None]).squeeze(2).abs().amax(1)
                dual_r=r/(corr/p.lasso).clamp_min(1)[:,None]
                primal=.5*r.square().sum(1)+p.lasso*w.abs().sum(1)
                dual=(xx*dual_r).sum(1)-.5*dual_r.square().sum(1)
                gap=((primal-dual).clamp_min(0)/primal.clamp_min(1e-12))
                if gap.max()<=p.tol: break
        if not torch.isfinite(gap).all() or gap.max()>p.tol:
            raise RuntimeError(f'Local Lasso failed: gap={gap.max().item():.5g}; increase --max-iter')
        a=torch.zeros((len(xx),len(D)),device=xx.device).scatter_(1,ids,w)
        n=(a@D).norm(dim=1,keepdim=True)
        if (n<1e-10).any(): raise RuntimeError('Zero concept reconstruction')
        out.append(sp.csr_matrix((a/n).cpu().numpy()))
    return sp.vstack(out,format='csr')

def tensor(a,dev):
    return torch.as_tensor(a.toarray() if sp.issparse(a) else a,device=dev,dtype=torch.float32)

def stats(a,y,classes,dev):
    means=[]; variances=[]; counts=[]
    for c in classes:
        q=tensor(a[y==c],dev)
        means.append(q.mean(0)); variances.append(q.var(0,unbiased=True)); counts.append(len(q))
    return torch.stack(means),torch.stack(variances),torch.tensor(counts,device=dev)[:,None]

def prior(mu,var,n,b):
    v=(var*(n-1)).sum(0)/(n-1).sum()
    diff=mu-b
    offset=diff.mean(0)
    loo=(diff.sum(0)-diff)/(len(diff)-1)
    tau=((diff-loo).square().mean(0)-v*(1/n).mean()).clamp_min(0)
    def stabilize(x): return (.9*x+.1*x.mean()).clamp_min(1e-9)
    return offset,stabilize(v),stabilize(tau)

def posterior(mu,var,n,b,pr,p):
    off,v,tau=pr
    noise=((n-1)*var+p.nu*v)/(n-1+p.nu)/n
    w=tau/(tau+noise)
    return (1-w)*(b+off)+w*mu, (tau*noise/(tau+noise)).clamp_min(1e-9)

def bankcat(old,new):
    return torch.cat([old,new]) if old is not None else new

def batches(a,y,old_mu,p,dev):
    # Full current supports; one aggregate per old class. Class-balanced CE.
    rng=np.random.default_rng(p.seed)
    for epoch in range(p.epochs):
        for ix in np.array_split(rng.permutation(len(y)),max(1,(len(y)+p.train_batch-1)//p.train_batch)):
            x=tensor(a[ix],dev); lab=torch.as_tensor(y[ix],device=dev)
            if old_mu is not None:
                x=torch.cat([x,old_mu]); lab=torch.cat([lab,torch.arange(len(old_mu),device=dev)])
                weights=torch.cat([torch.full((len(ix),),.5/len(ix),device=dev),
                                   torch.full((len(old_mu),),.5/len(old_mu),device=dev)])
            else: weights=torch.full((len(ix),),1/len(ix),device=dev)
            yield x,lab,weights

def ce(x,b,D,y,w,p):
    return (F.cross_entropy(p.temperature*(norm(x@D)@norm(b@D).T),y,reduction='none')*w).sum()

def response(a,y,old_mu,old_b,center,u,D,p):
    delta=torch.zeros_like(center,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=p.response_lr)
    for x,lab,w in batches(a,y,old_mu,p,D.device):
        b=bankcat(old_b,center+delta)
        loss=ce(x,b,D,lab,w,p)+p.response_reg*(delta.square()/u).mean()
        opt.zero_grad();loss.backward();opt.step()
    return (center+delta).detach()

def geometry(a,y,old_mu,b,D,state,p):
    d=D.shape[1]; dev=D.device
    if state is None:
        U=torch.randn(d,p.rank,device=dev)*.01; V=torch.zeros_like(U)
    else: U,V=[q.clone() for q in state]
    U.requires_grad_();V.requires_grad_()
    eye=torch.eye(d,device=dev)
    prev=(eye+U@V.T).detach()
    def transform(W):
        return norm(D@W.T) if p.column_norm else D@W.T
    oldD=transform(prev)
    nold=0 if old_mu is None else len(old_mu)
    target=None if not nold else (norm(old_mu@oldD)@norm(b[:nold]@oldD).T).detach()
    opt=torch.optim.Adam([U,V],lr=p.geometry_lr)
    for x,lab,w in batches(a,y,old_mu,p,dev):
        W=eye+U@V.T; DD=transform(W)
        loss=ce(x,b,DD,lab,w,p)+p.geometry_reg*(W-prev).square().sum()
        if nold:
            s=norm(old_mu@DD)@norm(b[:nold]@DD).T
            loss=loss+p.old_reg*(s-target).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return transform(eye+U.detach()@V.detach().T), (U.detach(),V.detach())

@torch.no_grad()
def evaluate(q,b,D,y,base,session,name,rows,predictions):
    B=b/(b@D).norm(dim=1,keepdim=True).clamp_min(1e-12)
    scores=[]; direct=[]
    for i in range(0,len(y),256):
        a=tensor(q[i:i+256],D.device)
        a=a/(a@D).norm(dim=1,keepdim=True).clamp_min(1e-12)
        scores.append(((a@D)@(B@D).T).cpu().numpy())
        direct.append((a@B.T).cpu().numpy())
    s=np.concatenate(scores); m=np.concatenate(direct)
    if not np.isfinite(s).all(): raise RuntimeError('Nonfinite scores')
    pred=s.argmax(1); ar=np.arange(len(y)); other=s.copy();other[ar,y]=-np.inf
    rival=other.argmax(1); margin=s[ar,y]-s[ar,rival]; same=m[ar,y]-m[ar,rival]
    predictions[f'{name}_s{session}']=pred
    for group,mask in [('all',np.ones(len(y),bool)),('base',y<base),('novel',y>=base)]:
        if mask.any():
            rows.append(dict(method=name,session=session,group=group,n=int(mask.sum()),
                accuracy=100*float((pred[mask]==y[mask]).mean()),margin=float(margin[mask].mean()),
                same_margin=float(same[mask].mean()) if name.startswith('A') and name not in ('A0','A0-V','A5-R','A5-G') else None,
                cross_margin=float((margin-same)[mask].mean()) if name in ('A1','A2-P','A2','A3','A4') else None,
                novel_to_base_pct=100*float((pred[mask]<base).mean()) if group=='novel' else None,
                base_to_novel_pct=100*float((pred[mask]>=base).mean()) if group=='base' else None))

def run(ds,p):
    from datasets.data_manager import DatasetManager
    start=time.monotonic(); torch.manual_seed(p.seed)
    cfg=config(ds,p); dm=DatasetManager(cfg); tasks=dm.class_index_in_task
    expected=[100]+[10]*10 if ds=='cub200' else [60]+[5]*8
    if [len(t) for t in tasks]!=expected or dm.num_inc_shot!=5 or not np.array_equal(np.concatenate(tasks),np.arange(sum(expected))):
        raise RuntimeError('Unexpected FSCIL split')
    if ds=='miniimagenet':
        import csv
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                r=csv.reader(f);next(r);return list(dict.fromkeys(row[1] for row in r))
        if order('train')!=order('test'):raise RuntimeError('Class mapping mismatch')
    z=features(dm,cfg,p); dev=torch.device(p.device)
    if not np.array_equal(z['train_y'],dm.train_targets) or not np.array_equal(z['test_y'],dm.test_targets):raise RuntimeError('Cache labels mismatch')
    picks=support_indices(dm,p.seed); base=expected[0]
    if any(len(i)!=5 for i in picks[base:]) or any(len(i)!=int((z['train_y']==c).sum()) for c,i in enumerate(picks[:base])):raise RuntimeError('Support counts mismatch')
    # Reuse official vocabulary; recover raw unit text directions by encoding
    # the words directly (centered dictionary is NOT used in this experiment).
    _,_,_,words=dictionary(cfg,p,Path(p.attribute_cache))
    from models.bimc import load_clip_to_cpu
    import models.clip.clip as clip
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(dev)
    with torch.no_grad():
        D=torch.cat([norm(model.encode_text(clip.tokenize(words[i:i+p.batch]).to(dev)).float()) for i in range(0,len(words),p.batch)])
    del model
    p.lipschitz=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    I=torch.eye(D.shape[1],device=dev)
    out=Path(p.output)/ds/f'seed_{p.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}';out.mkdir(parents=True)
    np.savez_compressed(out/'support_indices.npz',**{f'class_{c}':i for c,i in enumerate(picks)})
    rows=[];pred={};banks={};states={};old_mu=None;old_raw=None;pr=None;pr_raw=None
    def cached(x,tag):
        key=hashlib.sha256(D.cpu().numpy().tobytes()+x.cpu().numpy().tobytes()+str((p.topk,p.lasso,p.max_iter,p.tol,'signed-v1')).encode()).hexdigest()[:24]
        folder=Path(p.concept_cache)/ds;folder.mkdir(parents=True,exist_ok=True)
        path=folder/(key+'.npz')
        if path.exists():return sp.load_npz(path)
        print('Decompose',ds,tag,len(x),flush=True)
        a=encode(x,D,p);sp.save_npz(path,a);return a
    # Test encoding is independent per image; no test features enter fitting.
    raw_test=norm(tensor(z['test'],dev)); q=cached(raw_test,'test')
    for session,classes in enumerate(tasks):
        classes=np.asarray(classes); end=int(classes[-1])+1
        ids=np.concatenate([picks[c] for c in classes]); y=z['train_y'][ids]
        raw=norm(tensor(z['train'][ids],dev)); txt=norm(tensor(z['text'][classes],dev))
        a=cached(raw,f'support{session}'); b=tensor(cached(txt,f'text{session}'),dev)
        ra=raw.cpu().numpy()
        mu,var,n=stats(a,y,classes,dev); rm,rv,rn=stats(ra,y,classes,dev)
        if session==0:pr=prior(mu,var,n,b);pr_raw=prior(rm,rv,rn,txt)
        center,u=posterior(mu,var,n,b,pr,p); rc,ru=posterior(rm,rv,rn,txt,pr_raw,p)
        new={'A0':txt,'A0-V':rm,'A1':b,'A2-P':center}
        new['A2']=response(a,y,old_mu,banks.get('A2'),center,u,D,p)
        # A4 response is independently fitted with original D, not adapted D.
        new['A4']=response(a,y,old_mu,banks.get('A4'),center,u,D,p)
        new['A3']=b
        new['A5-R']=response(ra,y,old_raw,banks.get('A5-R'),rc,ru,I,p)
        new['A5-G']=txt
        for name,value in new.items():banks[name]=bankcat(banks.get(name),value)
        ix=np.flatnonzero(z['test_y']<end); yy=z['test_y'][ix]
        for name in new:
            native=name in ('A0','A0-V','A5-R','A5-G')
            DD=I if native else D
            if name in ('A3','A4','A5-G'):
                DD,states[name]=geometry(ra if native else a,y,old_raw if native else old_mu,banks[name],DD,states.get(name),p)
            evaluate(raw_test[ix].cpu().numpy() if native else q[ix],banks[name],DD,yy,base,session,name,rows,pred)
        old_mu=bankcat(old_mu,mu);old_raw=bankcat(old_raw,rm)
        print(ds,session,{r['method']:round(r['accuracy'],2) for r in rows if r['session']==session and r['group']=='all'},flush=True)
        write_csv(out/'session.csv',rows)
        np.savez_compressed(out/'predictions.npz',**pred)
        del a,raw,ra
    summary=[]
    for name in banks:
        acc=[r['accuracy'] for r in rows if r['method']==name and r['group']=='all']
        summary.append(dict(dataset=ds,method=name,avg=float(np.mean(acc)),final=acc[-1],session_acc=json.dumps(acc)))
    write_csv(out/'summary.csv',summary)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(p),elapsed=time.monotonic()-start,complete=True,notes='Signed raw dictionary; independent fixed-D response fitting; offline frozen cache; no replay or simulated episodes'),indent=2))
    return summary

def self_test(p):
    torch.manual_seed(1);D=norm(torch.randn(20,8));x=norm(torch.randn(12,8))
    p.lipschitz=float(torch.linalg.eigvalsh(D.T@D).max())*1.001
    a=encode(x,D,p);y=np.repeat(np.arange(3),4)
    mu,var,n=stats(a,y,np.arange(3),D.device);b=tensor(a[::4],D.device)
    c,u=posterior(mu,var,n,b,prior(mu,var,n,b),p)
    bb=response(a,y,None,None,c,u,D,p)
    DD,_=geometry(a,y,None,bb,D,None,p)
    assert torch.isfinite(bb).all() and torch.isfinite(DD).all()
    aa=tensor(a,D.device); aa=aa/(aa@DD).norm(dim=1,keepdim=True)
    bb=bb/(bb@DD).norm(dim=1,keepdim=True)
    G=DD@DD.T
    torch.testing.assert_close((aa@DD)@(bb@DD).T,aa@bb.T+aa@(G-torch.eye(len(D)))@bb.T,atol=1e-5,rtol=1e-5)
    print('Self-test PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--backbone',default='ViT-B/16')
    ap.add_argument('--data-root',default=None);ap.add_argument('--cache-dir',default='output/clip_failure_cache')
    ap.add_argument('--attribute-cache',default='output/attribute_foundation_cache')
    ap.add_argument('--concept-cache',default='output/rcrga_cache');ap.add_argument('--output',default='output/rcrga_v1')
    ap.add_argument('--rebuild-cache',action='store_true');ap.add_argument('--self-test',action='store_true')
    for k,v in dict(seed=1,batch=64,workers=4,vocab_size=10000,topk=2048,decomp_batch=16,max_iter=2000,train_batch=256,epochs=5,rank=4).items():ap.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lasso=.0125,tol=.01,nu=10.,temperature=20.,response_lr=.0001,response_reg=.1,geometry_lr=.001,geometry_reg=.1,old_reg=10.).items():ap.add_argument('--'+k.replace('_','-'),type=float,default=v)
    p=ap.parse_args();p.column_norm=True
    if p.self_test:self_test(p)
    else:
        if p.dataset=='all' and p.data_root:ap.error('--data-root requires one dataset')
        results=[]
        for ds in DATASETS if p.dataset=='all' else [p.dataset]:results.extend(run(ds,p))
        write_csv(Path(p.output)/f'summary_seed{p.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv',results)
