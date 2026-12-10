"""E0-E5 exploratory dictionary selection; no test fitting or future class training.
Class-name prompts paired with base images (weak pairs, not CC3M captions).
Bias-free SAE to isolate dictionary geometry; aligned variant inspired by MGSAE.
"""
import argparse, json, math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class SAE(nn.Module):
    def __init__(self,d,p,k):
        super().__init__()
        self.enc=nn.Linear(d,p)
        self.dec=nn.Parameter(F.normalize(torch.randn(p,d),dim=1))
        self.k=k
    def code(self,x,mask=None):
        h=self.enc(x).relu()
        if mask is not None: h=h*mask
        v,i=h.topk(self.k,dim=1)
        return torch.zeros_like(h).scatter(1,i,v)
    def decode(self,z):
        return z@F.normalize(self.dec,dim=1)

def fit(x,t,y,args,mode):
    torch.manual_seed(args.seed)
    p=args.atoms
    d=x.shape[1]
    models=[SAE(d,p//2,args.k).to(x.device) for _ in range(2)] if mode=='dual' else [SAE(d,p,args.k).to(x.device)]
    a,b=models[0],models[-1]
    opt=torch.optim.Adam([p for m in models for p in m.parameters()],lr=args.lr)
    for step in range(args.steps):
        ix=torch.randint(len(x),(args.fit_batch,),device=x.device)
        v,w=x[ix],t[y[ix]]
        mask=None
        if mode=='aligned':
            mask=(torch.rand((len(ix),p),device=x.device)>=args.mask)
        z,h=a.code(v,mask),b.code(w,mask)
        loss=(a.decode(z)-v).square().sum(1).mean()+(b.decode(h)-w).square().sum(1).mean()
        if mode=='aligned':
            loss=loss+args.group_lambda*torch.sqrt(z.square()+h.square()+1e-12).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%max(1,args.steps//5)==0:
            print(mode,step+1,float(loss.detach()),flush=True)
    return a.eval(),b.eval()

@torch.no_grad()
def readout(model,x):
    codes=[];recon=[]
    for chunk in x.split(256):
        z=model.code(chunk)
        codes.append(z.cpu());recon.append(model.decode(z).cpu())
    return torch.cat(codes),torch.cat(recon)

def evaluate(scores,ref,y,ends,base,name):
    rows=[]
    for s,end in enumerate(ends):
        ix=y<end
        yy=y[ix];q=scores[ix,:end];r=ref[ix,:end]
        pred=q.argmax(1);other=q.clone();other[torch.arange(len(yy)),yy]=-torch.inf
        margin=q[torch.arange(len(yy)),yy]-other.max(1).values
        for group,mask in [('all',torch.ones_like(yy,dtype=torch.bool)),('base',yy<base),('novel',yy>=base)]:
            if not mask.any():continue
            rows.append(dict(method=name,session=s,group=group,n=int(mask.sum()),
                accuracy=float((pred[mask]==yy[mask]).float().mean()*100),
                score_mse=float((q[mask]-r[mask]).square().mean()),
                margin=float(margin[mask].mean()),
                agreement=float((pred[mask]==r[mask].argmax(1)).float().mean()*100)))
    return rows

def main(args):
    from eval_clip_failure import config,features,fingerprint,write_csv
    from datasets.data_manager import DatasetManager
    cfg=config(args.dataset,args);dm=DatasetManager(cfg)
    tasks=dm.class_index_in_task
    ends=np.cumsum([len(t) for t in tasks]).tolist();base=ends[0]
    assert np.array_equal(np.concatenate(tasks),np.arange(ends[-1]))
    z=features(dm,cfg,args)
    assert np.array_equal(z['train_y'],dm.train_targets)
    assert np.array_equal(z['test_y'],dm.test_targets)
    if args.protocol=='full':
        base=ends[-1];ends=[base]
    keep=z['train_y']<base
    x=torch.tensor(z['train'][keep],device=args.device,dtype=torch.float32)
    labels=torch.tensor(z['train_y'][keep],device=args.device,dtype=torch.long)
    t=torch.tensor(z['text'],device=args.device,dtype=torch.float32)
    q=torch.tensor(z['test'],dtype=torch.float32)
    y=torch.tensor(z['test_y'],dtype=torch.long)
    del z
    out=Path(args.output if args.protocol=='base' else args.output+'_full')/args.dataset/f'seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    meta=dict(args=vars(args),fingerprint=fingerprint(dm,cfg),base=base,ends=ends,complete=False,
        note=f'Protocol {args.protocol}, training classes {base}, class-name weak pairs, bias-free SAE, equal total dictionary atoms (dual split equally), same per-input top-k. All-class evaluation offline only; no support adaptation yet. Raw reconstructed dot products, no renormalization. Direct code scores have different scale; score MSE not scale invariant.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    ref=q@t.cpu().T
    rows=evaluate(ref,ref,y,ends,base,'E0')
    diags=[];scores={'E0':ref.numpy()};parts=[]
    for mode,names in [('shared',('E1','E2')),('dual',('E3',)),('aligned',('E4','E5'))]:
        a,b=fit(x,t[:base],labels,args,mode)
        aq,v=readout(a,q.to(args.device));bt,w=readout(b,t)
        for group,mask in [('base',y<base),('novel',y>=base)]:
            if mask.any():
                diags.append(dict(mode=mode,modality='image',group=group,
                    mse=float((v[mask]-q[mask]).square().sum(1).mean()),
                    cosine=float(F.cosine_similarity(v[mask],q[mask]).mean())))
        for group,sl in [('base',slice(0,base)),('novel',slice(base,None))]:
            if len(w[sl]):
                diags.append(dict(mode=mode,modality='text',group=group,
                    mse=float((w[sl]-t.cpu()[sl]).square().sum(1).mean()),
                    cosine=float(F.cosine_similarity(w[sl],t.cpu()[sl]).mean())))
        # Reconstructed dot product equals a^T Uv^T Ut b without materializing Gram.
        geom=v@w.T
        variants={names[-1]:geom}
        if args.protocol=='full':
            variants[names[-1]+'_norm']=F.normalize(v,dim=1)@F.normalize(w,dim=1).T
        if mode!='dual':
            variants[names[0]]=aq@bt.T
            if args.protocol=='full':
                direct=variants[names[0]];cross=geom-direct
                rival=geom.clone();rival[torch.arange(len(y)),y]=-torch.inf
                k=rival.argmax(1);ix=torch.arange(len(y))
                md=direct[ix,y]-direct[ix,k];mc=cross[ix,y]-cross[ix,k]
                parts.append(dict(mode=mode,matching_margin=float(md.mean()),association_margin=float(mc.mean()),total_margin=float((md+mc).mean()),association_rescue_pct=float(((md<=0)&(md+mc>0)).float().mean()*100),association_harm_pct=float(((md>0)&(md+mc<=0)).float().mean()*100)))
                variants[names[0]+'_norm']=F.normalize(aq,dim=1)@F.normalize(bt,dim=1).T
            diags.append(dict(mode=mode,modality='paired_codes',group='base_test',
                overlap=float(((aq[y<base]>0)&(bt[y[y<base]]>0)).sum(1).float().mean())))
        for name,s in variants.items():
            rows.extend(evaluate(s,ref,y,ends,base,name));scores[name]=s.numpy()
            print(name,[round(r['accuracy'],2) for r in rows if r['method']==name and r['group']=='all'],flush=True)
        torch.save({'visual':a.state_dict(),'text':b.state_dict()},out/(mode+'.pt'))
        del aq,bt,v,w,a,b
        write_csv(out/'session.csv',rows);write_csv(out/'reconstruction.csv',diags)
    summary=[]
    for name in scores:
        rr=[r for r in rows if r['method']==name and r['group']=='all']
        summary.append(dict(method=name,final=rr[-1]['accuracy'],avg=float(np.mean([r['accuracy'] for r in rr])),base=rr[0]['accuracy']))
    write_csv(out/'summary.csv',summary)
    if parts:write_csv(out/'margin_components.csv',parts)
    np.savez_compressed(out/'scores.npz',y=y.numpy(),**scores)
    meta['complete']=True
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('DONE',out,flush=True)

def self_test():
    torch.manual_seed(1)
    a,b=SAE(8,12,3),SAE(8,10,3)
    x,t=torch.randn(5,8),torch.randn(4,8)
    z,h=a.code(x),b.code(t)
    g=F.normalize(a.dec,dim=1)@F.normalize(b.dec,dim=1).T
    torch.testing.assert_close(a.decode(z)@b.decode(h).T,z@g@h.T)
    assert (z.count_nonzero(1)<=3).all()
    print('Geometry identity and sparsity PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',choices=['base','full'],default='base')
    p.add_argument('--dataset',choices=['cifar100','cub200','miniimagenet'],default='cifar100')
    p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/concept_dictionary_selection')
    p.add_argument('--atoms',type=int,default=2048)
    p.add_argument('--k',type=int,default=32)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--fit-batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--group-lambda',type=float,default=.01)
    p.add_argument('--mask',type=float,default=.2)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.atoms%2 or not 0<args.k<=args.atoms//2 or min(args.steps,args.fit_batch,args.lr)<=0 or not 0<=args.mask<1 or args.group_lambda<0:p.error('Invalid hyperparameters')
    if args.self_test:self_test()
    else:main(args)
