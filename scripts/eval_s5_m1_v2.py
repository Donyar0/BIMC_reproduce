"""S5-M1-V2: bounded selection of existing local knowledge, paired stochastic KL.
E0 native fusion, E1 fixed pooling, E2 original V1 beta=0,
E3 V2 selector without KL, E4 same selector with KL.
Real base supervised training, epoch-start LOO visual references, frozen
incremental inference. No episodic training, no old data replay, no M2.
"""
import argparse,json,subprocess,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_s5_m1 import (ROOT,unit,read_knowledge,split_ids,extract,text_for,
                        means,batch_tensors,fixed,fit as fit_v1)
METHODS=("E0","E1","E2","E3","E4")

class Selector(nn.Module):
    def __init__(self,d,h,eta,sigma):
        super().__init__()
        self.query=nn.Linear(d,h,bias=False)
        self.key=nn.Linear(d,h,bias=False)
        self.eta=eta
        self.sigma=sigma
        self.h=h
    def forward(self,v,k,radius,noise=None):
        # Softmax is invariant to common logit shifts: remove the mean
        # so KL does not penalize a useless degree of freedom.
        mu=(self.query(v)[:,None,:]*self.key(k)).sum(-1)/self.h**.5
        mu=mu-mu.mean(1,keepdim=True)
        logits=mu if noise is None else mu+self.sigma*noise
        w=logits.softmax(1)
        # Exactly reproduce V1 E1 at uniform weights, including zero mean.
        r0=(radius/2)*unit(k.mean(1))
        delta=((w-1/k.shape[1])[:,:,None]*k).sum(1)
        z=r0+self.eta*delta
        out=unit(v+z)
        # Full-vector Gaussian KL, normalized by number of logits for
        # comparable per-coordinate regularization of 49 and 6 tokens.
        # Multiplication by token count recovers the full MI upper bound.
        kl=mu.square().sum(1)/(2*self.sigma**2)
        return out,kl,z.norm(dim=1),w

@torch.no_grad()
def snapshot(vn,g,k,y,n,args):
    out=[]
    for ix in np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/args.train_batch)))):
        x,p=batch_tensors(g,k,ix,args.device)
        out.append(vn(x,p,args.radius)[0])
    bank=torch.cat(out)
    labels=torch.as_tensor(y,device=args.device,dtype=torch.long)
    count=torch.bincount(labels,minlength=n)
    if (count<2).any():raise ValueError("LOO requires at least two per class")
    sums=bank.new_zeros(n,bank.shape[-1]);sums.index_add_(0,labels,bank)
    return bank,sums,count

def loo_proto(te,sums,bank,yy,ix,count):
    p=unit(te+unit(sums/count[:,None]))
    own=unit(te[yy]+unit((sums[yy]-bank[ix])/(count[yy,None]-1)))
    return p,own

def fit_selector(g,k,y,t,desc,args,beta):
    torch.manual_seed(args.seed+621)
    dev=t.device;d=t.shape[-1]
    vn=Selector(d,args.hidden,args.eta,args.sigma).to(dev)
    tn=Selector(d,args.hidden,args.eta,args.sigma).to(dev)
    params=list(vn.parameters())+list(tn.parameters())
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=args.weight_decay)
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,622]))
    gen=torch.Generator(device=dev).manual_seed(args.seed+623)
    logs=[]
    for epoch in range(args.epochs):
        bank,sums,count=snapshot(vn,g,k,y,len(t),args)
        order=rng.permutation(len(g));total=np.zeros(7,dtype=np.float64)
        for ix in np.array_split(order,max(1,int(np.ceil(len(order)/args.train_batch)))):
            x,p=batch_tensors(g,k,ix,dev)
            yy=torch.as_tensor(y[ix],device=dev,dtype=torch.long)
            ii=torch.as_tensor(ix,device=dev,dtype=torch.long)
            nv=torch.randn(len(x),p.shape[1],device=dev,generator=gen)
            nt=torch.randn(len(t),desc.shape[1],device=dev,generator=gen)
            ve,kv,dv,_=vn(x,p,args.radius,nv)
            te,kt,dt,_=tn(t,desc,args.radius,nt)
            proto,own=loo_proto(te,sums,bank,yy,ii,count)
            s=ve@proto.T
            s=s.scatter(1,yy[:,None],(ve*own).sum(1,keepdim=True))
            ce=F.cross_entropy(args.scale*s,yy)
            kl=(kv.mean()/p.shape[1]+kt.mean()/desc.shape[1])/2
            loss=ce+beta*kl
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(params,5.);opt.step()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite V2 loss")
            total+=len(ix)*np.array([float(z.detach()) for z in (loss,ce,kl,dv.mean(),dt.mean(),kv.mean(),kt.mean())])
        vals=total/len(g)
        logs.append(dict(epoch=epoch+1,loss=vals[0],ce=vals[1],kl_per_token=vals[2],
            visual_delta=vals[3],text_delta=vals[4],visual_full_kl=vals[5],text_full_kl=vals[6]))
        print("V2 beta",beta,"epoch",epoch+1,logs[-1],flush=True)
    return vn.eval().requires_grad_(False),tn.eval().requires_grad_(False),logs

@torch.no_grad()
def transform(g,k,nets,args):
    chunks={m:[] for m in METHODS};diagnostics={m:[] for m in nets}
    for ix in np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/args.train_batch)))):
        x,p=batch_tensors(g,k,ix,args.device)
        ref=fixed(x,p,args.radius)
        chunks["E0"].append(x);chunks["E1"].append(ref)
        for m,(vn,tn) in nets.items():
            ve,kl,delta,w=vn(x,p,args.radius)
            chunks[m].append(ve)
            diagnostics[m].append(torch.stack([kl,delta,-(w*w.clamp_min(1e-8).log()).sum(1),
                (ve-ref).norm(dim=1)],1))
    return {m:torch.cat(v) for m,v in chunks.items()},{m:torch.cat(v).mean(0).cpu().tolist() for m,v in diagnostics.items()}

def run(ds,args):
    from eval_clip_failure import config,fingerprint,write_csv
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    import csv
    start=time.monotonic();cfg=config(ds,args);dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task];base=ends[0]
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):raise ValueError("Noncontiguous class IDs")
    if ds=="miniimagenet":
        def order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                r=csv.reader(f);next(r);return list(dict.fromkeys(x[1] for x in r))
        if order("train")!=order("test"):raise ValueError("MiniImageNet label order mismatch")
    knowledge,digest=read_knowledge(Path(args.knowledge_root)/(ds+".json"),dm.class_names)
    indices=split_ids(dm,cfg,args)
    cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+"_last_patch_pool2_v1")
    cache.mkdir(parents=True,exist_ok=True)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    try:git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except Exception:git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,knowledge_sha256=digest,complete=False,
        note="Real FSCIL, identical S5-V1 cache and splits. E2 reproduces V1 beta=0; E3/E4 paired V2 selector training with epoch-start detached LOO fused prototypes. Fixed E1 path preserved; no decoder in V2. KL is an upper bound for stochastic selection logits, not entire representation or deterministic inference. No simulated increment, no M2.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    nets={};banks={};rows=[];logs=[];preds={};diag=[];query_bank={m:[] for m in METHODS};query_y=[];query_ids=[]
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        support=np.concatenate([indices[f"support_{c}"] for c in range(lo,end)])
        g,k,y=extract(model,dm,dm.train_data,dm.train_targets,support,args,cache,f"support_s{session}")
        t,desc=text_for(model,dm,knowledge,lo,end,args)
        if session==0:
            for m,beta in (("E2",0.),("E3",0.),("E4",args.beta)):
                trainer=fit_v1 if m=="E2" else fit_selector
                vn,tn,ls=trainer(g,k,y,t,desc,args,beta);nets[m]=(vn,tn)
                logs.extend(dict(method=m,**r) for r in ls)
                torch.save(dict(visual=vn.state_dict(),text=tn.state_dict()),out/(m+"_aggregators.pt"))
            write_csv(out/"training.csv",logs)
        transformed,sd=transform(g,k,nets,args)
        yy=torch.as_tensor(y-lo,device=args.device,dtype=torch.long)
        with torch.no_grad():
            txt={"E0":t,"E1":fixed(t,desc,args.radius)}
            for m,(vn,tn) in nets.items():
                te,kl,delta,a=tn(t,desc,args.radius)
                txt[m]=te
                diag.append(dict(session=session,method=m,group="support",kl=sd[m][0],delta=sd[m][1],entropy=sd[m][2],shift=sd[m][3],
                    text_kl=float(kl.mean()),text_delta=float(delta.mean()),text_shift=float((te-fixed(t,desc,args.radius)).norm(dim=1).mean())))
            for m in METHODS:
                v=unit(means(transformed[m],yy,end-lo))
                new=unit(txt[m]+v)
                banks[m]=new if session==0 else torch.cat([banks[m],new])
        del g,k,y,transformed
        # Only new query cohort needs encoding; older transformed query features
        # are evaluation-only cache, never read by fit or prototype construction.
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{c}"] for c in range(lo,end)])
            data,labels=dm.train_data,dm.train_targets
        else:
            labels=np.asarray(dm.test_targets);ids=np.flatnonzero((labels>=lo)&(labels<end));data=dm.test_data
        g,k,y=extract(model,dm,data,labels,ids,args,cache,f"{args.split}_query_s{session}")
        transformed,qd=transform(g,k,nets,args)
        for m in METHODS:query_bank[m].append(transformed[m].cpu())
        query_y.append(y);query_ids.append(ids)
        for m in nets:diag.append(dict(session=session,method=m,group="query",kl=qd[m][0],delta=qd[m][1],entropy=qd[m][2],shift=qd[m][3]))
        del g,k,transformed
        yy=torch.as_tensor(np.concatenate(query_y),device=args.device,dtype=torch.long)
        with torch.no_grad():
            for m in METHODS:
                q=torch.cat(query_bank[m]).to(args.device)
                r,p=metrics(q@banks[m].T,yy,base,lo,m,session);rows.append(r);preds[f"{m}_s{session}"]=p.cpu().numpy()
            preds[f"y_s{session}"]=yy.cpu().numpy();preds[f"index_s{session}"]=np.concatenate(query_ids)
        write_csv(out/"session.csv",rows);write_csv(out/"branch_diagnostics.csv",diag)
        print(ds,session,{r["method"]:round(r["acc"],3) for r in rows if r["session"]==session},flush=True)
    summary=[]
    for m in METHODS:
        r=[x for x in rows if x["method"]==m]
        summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=m,
            avg=float(np.mean([x["acc"] for x in r])),final=r[-1]["acc"],session_acc=json.dumps([x["acc"] for x in r])))
    write_csv(out/"summary.csv",summary)
    torch.save({m:b.cpu() for m,b in banks.items()},out/"classifiers.pt")
    np.savez_compressed(out/"predictions.npz",**preds);np.savez_compressed(out/"indices.npz",**indices)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True);return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(7)
    g=unit(torch.randn(12,16));k=unit(torch.randn(12,7,16))
    t=unit(torch.randn(3,16));desc=unit(torch.randn(3,6,16));y=np.repeat(np.arange(3),4)
    args=SimpleNamespace(seed=1,hidden=8,latent=4,lr=.001,weight_decay=.0001,epochs=2,train_batch=6,radius=.25,eta=.0625,sigma=.5,scale=20.,device="cpu")
    s=Selector(16,8,args.eta,args.sigma)
    with torch.no_grad():s.query.weight.zero_()
    o,kl,delta,w=s(g,k,args.radius)
    torch.testing.assert_close(o,fixed(g,k,args.radius),atol=1e-6,rtol=1e-6)
    assert float(kl.max())<1e-8
    bank,sums,count=snapshot(s,g.numpy(),k.numpy(),y,3,args)
    ii=torch.arange(len(g));yy=torch.as_tensor(y)
    p,own=loo_proto(t,sums,bank,yy,ii,count)
    for i in range(len(g)):
        mask=(yy==yy[i])&(ii!=i)
        torch.testing.assert_close(own[i],unit(t[yy[i]]+unit(bank[mask].mean(0))),atol=1e-6,rtol=1e-6)
    nets={}
    for m,beta in (("E2",0.),("E3",0.),("E4",.01)):
        fn=fit_v1 if m=="E2" else fit_selector
        vn,tn,ls=fn(g.numpy(),k.numpy(),y,t,desc,args,beta);nets[m]=(vn,tn)
        o,kl,delta,w=vn(g,k,args.radius)
        assert torch.isfinite(o).all() and float(kl.min())>=-1e-5 and float(delta.max())<=args.radius+1e-6
        torch.testing.assert_close(o.norm(dim=1),torch.ones(len(g)),atol=1e-6,rtol=1e-6)
        assert not any(p.requires_grad for p in vn.parameters())
    z,diag=transform(g.numpy(),k.numpy(),nets,args)
    assert set(z)==set(METHODS)
    print("PASS: E1 identity, exact snapshot LOO, paired V2 training, bounded residual, frozen inference")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/s5_local_cache");p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/s5_m1_v2");p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--train-batch",type=int,default=128)
    p.add_argument("--hidden",type=int,default=128);p.add_argument("--latent",type=int,default=64)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--weight-decay",type=float,default=.0001)
    p.add_argument("--radius",type=float,default=.25);p.add_argument("--scale",type=float,default=20.)
    p.add_argument("--eta",type=float,default=.0625);p.add_argument("--sigma",type=float,default=.5)
    p.add_argument("--beta",type=float,default=.01);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.train_batch,args.hidden,args.latent,args.lr,args.scale,args.beta,args.dev_queries)<=0 or not 0<args.radius<1 or args.weight_decay<0 or args.sigma<=0 or not 0<args.eta<=args.radius/4:p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if args.dataset=="all" and args.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
