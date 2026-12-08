"""LDM-inspired language refiner + ACAM-inspired intervention, real FSCIL.
Not a reproduction of either paper. Fixed base attribute bank, no query labels,
no caption generator, no old training features, no simulated increments.
"""
import argparse, csv, hashlib, json, math, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ('E0', 'E1_VIS', 'E2_LANG', 'E3_LANG_CF', 'REF_K2_FUSED')


def unit(x):
    return F.normalize(x, dim=-1)


def add_residual(x, delta, radius):
    delta = delta - (delta * x).sum(-1, keepdim=True) * x
    delta = delta * (radius / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
    return unit(x + delta)


class Refiner(nn.Module):
    def __init__(self, dim, hidden, radius, bank=None):
        super().__init__()
        self.radius = radius
        self.register_buffer('bank', None if bank is None else unit(bank.detach()))
        if bank is None:
            self.vis = nn.Linear(dim, 2 * hidden, bias=False)
            self.out = nn.Linear(2 * hidden, dim, bias=False)
        else:
            self.q = nn.Linear(dim, hidden, bias=False)
            self.k = nn.Linear(dim, hidden, bias=False)
            self.v = nn.Linear(dim, hidden, bias=False)
            self.out = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, intervention=False, generator=None):
        if self.bank is None:
            return add_residual(x, self.out(F.gelu(self.vis(x))), self.radius), None, None
        # Multiple keys; cosine-temperature selection avoids singleton softmax.
        att = (10. * unit(self.q(x)) @ unit(self.k(self.bank)).T).softmax(-1)
        values = self.v(self.bank)
        z = add_residual(x, self.out(att @ values), self.radius)
        wrong = None
        if intervention:
            # Permute attention weights, not the original image or class label.
            perm = torch.randperm(att.shape[-1], generator=generator, device='cpu').to(x.device)
            wrong = add_residual(x, self.out(att[:, perm] @ values), self.radius)
        return z, wrong, att


def fit_text(x, y, t, desc, old, args, session):
    # Same E2 objective and tangent constraint as eval_m1_v1.py, no history term.
    diff = desc - t[:, None]
    w = nn.Parameter(t.new_zeros(diff.shape[:2]))
    opt = torch.optim.Adam([w], lr=args.lr)
    steps = args.base_steps if session == 0 else args.inc_steps
    for step in range(steps + 1):
        p = add_residual(t, (diff * w[:, :, None]).sum(1), args.response_radius)
        bank = p if old is None else torch.cat([old, p])
        ce = F.cross_entropy(args.scale * (x @ bank.T), y)
        loss = ce + args.prior * (p-t).square().sum() / (2*len(x))
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite text loss')
        if step == steps: break
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([w], 5.); opt.step()
    return p.detach(), w.detach(), float(loss.detach())


def fit_visual(net, x, y, text, args, cf=False):
    opt = torch.optim.AdamW(net.parameters(), lr=args.visual_lr, weight_decay=1e-4)
    order = torch.Generator().manual_seed(args.seed+731)
    inter = torch.Generator().manual_seed(args.seed+732)
    logs = []
    for epoch in range(args.epochs):
        net.train(); total = np.zeros(5); count = 0
        for ix in torch.randperm(len(x), generator=order).split(args.train_batch):
            ix = ix.to(x.device); v = x[ix]; labels = y[ix]
            z, wrong, att = net(v, cf, inter)
            scores = args.scale * (z @ text.T)
            ce = F.cross_entropy(scores, labels)
            # Adaptation of ACAM Eq. (6): stop-grad counterfactual prevents
            # directly optimizing wrong predictions to be worse.
            cl = ce.new_zeros(()) if wrong is None else F.cross_entropy(scores - (args.scale * (wrong @ text.T)).detach(), labels)
            loss = ce + args.cf_weight * cl
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite visual loss')
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step()
            with torch.no_grad():
                ent = 0. if att is None else float(-(att * att.clamp_min(1e-12).log()).sum(1).mean())
                gap = 0. if wrong is None else float((z-wrong).norm(dim=-1).mean())
                total += len(ix)*np.array([float(ce),float(cl),float((z-v).norm(dim=-1).mean()),ent,gap]); count += len(ix)
        logs.append(dict(epoch=epoch+1, **dict(zip(('ce','cf_loss','visual_shift','attention_entropy','counterfactual_shift'),total/count))))
    net.eval().requires_grad_(False)
    return logs


@torch.no_grad()
def transform(net, x, batch):
    return x if net is None else torch.cat([net(v)[0] for v in x.split(batch)])


def self_test():
    # Numeric/API test only, not simulated FSCIL training or a benchmark.
    a = argparse.Namespace(radius=.25, response_radius=.5, lr=.03, prior=20., scale=20., base_steps=3, inc_steps=3,
                           visual_lr=.001, epochs=2, seed=1, train_batch=7, cf_weight=.5)
    torch.manual_seed(8); x=unit(torch.randn(24,32)); t=unit(torch.randn(4,32)); desc=unit(torch.randn(4,6,32)); y=torch.arange(4).repeat_interleave(6)
    p,w,loss=fit_text(x,y,t,desc,None,a,0); assert torch.isfinite(p).all()
    # Exercise nonempty classifier-bank API on tensor fixtures only.
    p2,_,_=fit_text(x[12:],y[12:],t[2:],desc[2:],p[:2],a,1); assert p2.shape==(2,32)
    bank=unit((desc-t[:,None]).flatten(0,1)); counts=[]
    for name in METHODS[1:4]:
        torch.manual_seed(9); net=Refiner(32,8,a.radius,None if name=='E1_VIS' else bank)
        counts.append(sum(v.numel() for v in net.parameters()))
        z,_,_=net(x); torch.testing.assert_close(z,x,atol=1e-6,rtol=1e-6)
        logs=fit_visual(net,x,y,p,a,name=='E3_LANG_CF'); z=transform(net,x,7)
        assert torch.isfinite(z).all() and (z-x).norm()>0 and all(not v.requires_grad for v in net.parameters())
        torch.testing.assert_close(z.norm(dim=-1),torch.ones(len(x)),atol=1e-6,rtol=1e-6)
        assert float((z*x).sum(-1).min())>=1/math.sqrt(1+a.radius**2)-1e-6
        if name!='E1_VIS':
            z,wrong,att=net(x,True,torch.Generator().manual_seed(10)); torch.testing.assert_close(att.sum(-1),torch.ones(len(x)))
            assert att.shape==(len(x),len(bank)) and (z-wrong).norm()>0
        print('PASS',name,logs[-1])
    assert len(set(counts))==1
    print('PASS text fit, visual fit, equal parameter counts, intervention, unit features and frozen inference')


def run(ds,args):
    # Imports are confined to actual project execution; standalone math/API test
    # needs only torch/numpy. Reuse the actual K5 cache and split implementation.
    from eval_clip_failure import config, fingerprint, write_csv
    from eval_m1_v1 import visual_cache, text_for, read_knowledge, split_ids, fixed, means
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    start=time.monotonic(); cfg=config(ds,args); dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task]; base=ends[0]
    expected=[100]+[10]*10 if ds=='cub200' else [60]+[5]*8
    if [len(x) for x in dm.class_index_in_task]!=expected or not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))): raise ValueError('Unexpected FSCIL class schedule')
    if ds=='miniimagenet':
        def order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv'),newline='') as f:
                r=csv.reader(f); next(r); return list(dict.fromkeys(x[1] for x in r))
        if order('train')!=order('test'): raise ValueError('MiniImageNet label order mismatch')
    knowledge,khash=read_knowledge(Path(args.knowledge_root)/(ds+'.json'),dm.class_names)
    indices=split_ids(dm,cfg,args); cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+'_k5_last_contrib_sum2_v1')
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f'{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True)
    try: git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path.cwd(),text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,knowledge_sha256=khash,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),complete=False,
              note='LDM/ACAM inspired, not reproduction. Fixed base-only attribute-difference bank; no caption model, no target labels at inference. All arms same E2 text adaptation; visual networks fit on actual base then frozen. No simulated increments. Class descriptions previously authored with known names, used on arrival, not independently future-blind.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    nets={'E0':None,'REF_K2_FUSED':None}; text={}; query=[]; qy=[]; qid=[]; rows=[]; logs=[]; textlogs=[]; preds={}
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        ids=np.concatenate([indices[f'support_{j}'] for j in range(lo,end)])
        _,x,y=visual_cache(cache,f'support_s{session}',ids,dm.train_targets,args); y=torch.as_tensor(y,device=x.device,dtype=torch.long)
        with torch.no_grad(): t,desc=text_for(model,dm,knowledge,lo,end,args)
        if session==0:
            # E0 base prototype is the identical anchor for all visual arms.
            anchor,_,_=fit_text(x,y,t,desc,None,args,0)
            bank=unit((desc-t[:,None]).flatten(0,1)); bank=bank[bank.norm(dim=-1)>1e-6]
            if len(bank)<2: raise ValueError('Need multiple nonzero attribute keys')
            for m in METHODS[1:4]:
                torch.manual_seed(args.seed+730)
                net=Refiner(x.shape[1],args.hidden,args.radius,None if m=='E1_VIS' else bank).to(args.device)
                for r in fit_visual(net,x,y,anchor,args,m=='E3_LANG_CF'): logs.append(dict(method=m,**r)); print(ds,m,r,flush=True)
                nets[m]=net; torch.save(net.state_dict(),out/f'{m}.pt')
            torch.save(bank.cpu(),out/'base_attribute_bank.pt')
        for m in METHODS:
            if m=='REF_K2_FUSED': p=unit(fixed(t,desc,args.k5_radius)+unit(means(x,y-lo,end-lo)))
            else:
                vx=transform(nets[m],x,args.train_batch)
                p,w,loss=fit_text(vx,y,t,desc,text.get(m),args,session)
                textlogs.append(dict(method=m,session=session,loss=loss,mean_shift=float((p-t).norm(dim=-1).mean())))
                torch.save(w.cpu(),out/f'{m}_text_s{session}.pt'); del vx
            text[m]=p if m not in text else torch.cat([text[m],p])
        del x,y
        if args.split=='dev': ids=np.concatenate([indices[f'query_{j}'] for j in range(lo,end)]); labels=dm.train_targets
        else: labels=np.asarray(dm.test_targets); ids=np.flatnonzero((labels>=lo)&(labels<end))
        _,x,y=visual_cache(cache,f'{args.split}_query_s{session}',ids,labels,args)
        query.append(x.cpu()); qy.append(y); qid.append(ids); del x
        with torch.no_grad():
            x=torch.cat(query).to(args.device); yy=torch.as_tensor(np.concatenate(qy),device=x.device,dtype=torch.long)
            for m in METHODS:
                z=transform(nets[m],x,args.train_batch); r,pred=metrics(z@text[m].T,yy,base,lo,m,session)
                rows.append(r); preds[f'{m}_s{session}']=pred.cpu().numpy()
            preds[f'y_s{session}']=yy.cpu().numpy(); preds[f'index_s{session}']=np.concatenate(qid)
        del x,yy,z
        write_csv(out/'session.csv',rows); write_csv(out/'visual_training.csv',logs); write_csv(out/'text_training.csv',textlogs)
        print(ds,session,{r['method']:round(r['acc'],3) for r in rows if r['session']==session},flush=True)
        torch.save({m:p.cpu() for m,p in text.items()},out/f'classifiers_s{session}.pt')
    summary=[]
    for m in METHODS:
        rr=[r for r in rows if r['method']==m]; last=rr[-1]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,avg=float(np.mean([r['acc'] for r in rr])),final=last['acc'],final_base=last['base_acc'],final_novel=last['novel_acc'],final_base_to_novel=last['base_to_novel_pct'],final_novel_to_base=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary); np.savez_compressed(out/'predictions.npz',**preds); np.savez_compressed(out/'indices.npz',**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start); (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('DONE',out,flush=True); return summary


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['all','cifar100','cub200','miniimagenet'],default='all'); p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu'); p.add_argument('--backbone',default='ViT-B/16',choices=['ViT-B/16']); p.add_argument('--data-root')
    p.add_argument('--seed',type=int,default=1); p.add_argument('--batch',type=int,default=64); p.add_argument('--workers',type=int,default=4); p.add_argument('--dev-queries',type=int,default=30)
    p.add_argument('--cache-dir',default='output/k5_cache'); p.add_argument('--output',default='output/language_refiner_v1'); p.add_argument('--knowledge-root',default=str(ROOT/'description'/'llm_visual_knowledge_v1'))
    p.add_argument('--train-batch',type=int,default=256); p.add_argument('--hidden',type=int,default=64); p.add_argument('--epochs',type=int,default=10); p.add_argument('--visual-lr',type=float,default=.001)
    p.add_argument('--cf-weight',type=float,default=.5); p.add_argument('--radius',type=float,default=.25); p.add_argument('--k5-radius',type=float,default=.25); p.add_argument('--response-radius',type=float,default=.5)
    p.add_argument('--scale',type=float,default=20.); p.add_argument('--prior',type=float,default=20.); p.add_argument('--lr',type=float,default=.03); p.add_argument('--base-steps',type=int,default=80); p.add_argument('--inc-steps',type=int,default=60); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.dataset=='all' and a.data_root: p.error('Single dataset required for data-root')
    if min(a.batch,a.train_batch,a.hidden,a.epochs,a.visual_lr,a.radius,a.k5_radius,a.response_radius,a.scale,a.lr,a.base_steps,a.inc_steps)<=0 or min(a.prior,a.cf_weight)<0: p.error('Invalid settings')
    return a

if __name__=='__main__':
    args=parse_args()
    if args.self_test: self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if torch.cuda.is_available(): torch.backends.cuda.matmul.allow_tf32=False
        torch.manual_seed(args.seed); results=[]
        for ds in DATASETS if args.dataset=='all' else [args.dataset]: results.extend(run(ds,args))
        write_csv(Path(args.output)/f'summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv',results)
