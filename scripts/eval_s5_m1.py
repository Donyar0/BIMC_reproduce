"""S5-M1: conditional information-capacity constrained local knowledge.
Real FSCIL, no simulated increment, no old support replay, no M2.
E0 native fusion; E1 fixed local pooling; E2 stochastic aggregator;
E3 identical aggregator + conditional KL. All trainable parameters freeze
after ordinary base supervised training. Evaluation uses posterior means.
"""
import argparse,hashlib,json,subprocess,time,sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_s3_v1 import ROOT,unit,read_knowledge,encode_descriptions
METHODS=("E0","E1","E2","E3")

def clip_tokens(model,x):
    # Match repository VisionTransformer.forward without altering the model.
    m=model.visual
    x=m.conv1(x.to(m.conv1.weight.dtype)).flatten(2).transpose(1,2)
    cls=m.class_embedding.to(x.dtype).view(1,1,-1).expand(len(x),1,-1)
    x=m.ln_pre(torch.cat([cls,x],1)+m.positional_embedding.to(x.dtype))
    x=m.transformer(x.transpose(0,1)).transpose(0,1)
    x=m.ln_post(x)
    if m.proj is not None:x=x@m.proj
    g=unit(x[:,0].float())
    p=x[:,1:].float()
    side=int(p.shape[1]**.5)
    if side*side!=p.shape[1] or side%2:raise ValueError("Expected even square patch grid")
    p=F.avg_pool2d(p.transpose(1,2).reshape(len(p),p.shape[-1],side,side),2,2)
    return g,unit(p.flatten(2).transpose(1,2))

def residual(v,z,radius):
    # Smooth bounded residual, no trainable output scale.
    z=radius*z/(1+z.norm(dim=-1,keepdim=True))
    return unit(v+z),z

def fixed(v,k,radius):
    return residual(v,unit(k.mean(1)),radius)[0]

class Aggregator(nn.Module):
    def __init__(self,d,h,latent):
        super().__init__()
        self.query=nn.Linear(d,h,bias=False)
        self.key=nn.Linear(d,h,bias=False)
        self.post=nn.Sequential(nn.Linear(2*d,h),nn.GELU(),nn.Linear(h,2*latent))
        self.prior=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,2*latent))
        self.decode=nn.Linear(latent,d,bias=False)
        self.h=h
    def dist(self,v,k):
        a=((self.query(v)[:,None,:]*self.key(k)).sum(-1)/self.h**.5).softmax(1)
        pooled=(a[:,:,None]*k).sum(1)
        mu,ls=self.post(torch.cat([v,pooled],1)).chunk(2,1)
        pm,ps=self.prior(v).chunk(2,1)
        return mu,ls.clamp(-5,2),pm,ps.clamp(-5,2),a
    def forward(self,v,k,radius,noise=None):
        mu,ls,pm,ps,a=self.dist(v,k)
        z=mu if noise is None else mu+ls.exp()*noise
        out,delta=residual(v,self.decode(z),radius)
        kl=(ps-ls+.5*((2*(ls-ps)).exp()+(mu-pm).square()*(-2*ps).exp()-1)).sum(1)
        return out,kl,delta.norm(dim=1),a

def split_ids(dm,cfg,args):
    out={}
    for c in range(len(dm.class_names)):
        ids=np.flatnonzero(np.asarray(dm.train_targets)==c)
        ids=np.random.default_rng(np.random.SeedSequence([args.seed,c])).permutation(ids)
        if args.split=="dev":
            nq=min(args.dev_queries,max(1,len(ids)//5))
            out[f"query_{c}"]=ids[-nq:];ids=ids[:-nq]
        n=cfg.DATASET.NUM_BASE_SHOT if c<len(dm.class_index_in_task[0]) else 5
        ix=ids if n is None or n==-1 else ids[:n]
        if len(ix)<2 or (c>=len(dm.class_index_in_task[0]) and len(ix)!=5):
            raise ValueError(f"Insufficient support {c}")
        out[f"support_{c}"]=ix
    return out

@torch.no_grad()
def extract(model,dm,data,labels,ids,args,cache,tag):
    from datasets.data_manager import TaskDataset
    from torch.utils.data import DataLoader
    h=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:20]
    path=cache/(tag+"_"+h+".npz")
    if path.exists() and not args.rebuild_cache:
        with np.load(path,allow_pickle=False) as f:
            if not np.array_equal(f["ids"],ids) or not np.array_equal(f["y"],np.asarray(labels)[ids]):
                raise ValueError("Stale local cache")
            return f["g"],f["k"],f["y"]
    ds=TaskDataset(np.asarray(data)[ids],np.asarray(labels)[ids],dm.test_transform)
    loader=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,
                      pin_memory=args.device.startswith("cuda"))
    gs=[];ks=[];ys=[]
    for i,b in enumerate(loader):
        x=b["image"].to(args.device,non_blocking=True)
        g,k=clip_tokens(model,x)
        if i==0:
            ref=unit(model.encode_image(x).float())
            torch.testing.assert_close(g,ref,atol=2e-5,rtol=2e-5)
        gs.append(g.cpu().numpy());ks.append(k.half().cpu().numpy());ys.append(b["label"].numpy())
        if i%100==0:print("Extract",tag,i,len(loader),flush=True)
    g=np.concatenate(gs);k=np.concatenate(ks);y=np.concatenate(ys)
    if not np.array_equal(y,np.asarray(labels)[ids]):raise ValueError("Ordering mismatch")
    tmp=path.with_suffix(".tmp.npz");np.savez(tmp,g=g,k=k,y=y,ids=ids);tmp.replace(path)
    return g,k,y

@torch.no_grad()
def text_for(model,dm,knowledge,lo,end,args):
    import models.clip.clip as clip
    from eval_clip_failure import PROMPT
    prompts=[PROMPT.format(c.replace("_"," ").replace("-"," ")) for c in dm.class_names[lo:end]]
    tokens=clip.tokenize(prompts).to(args.device)
    t=unit(model.encode_text(tokens).float())
    desc=encode_descriptions(model,knowledge,lo,end,args)
    return t,desc

def means(g,y,n):
    sums=g.new_zeros(n,g.shape[-1]);sums.index_add_(0,y,g)
    counts=torch.bincount(y,minlength=n).to(g.dtype)
    return sums/counts[:,None].clamp_min(1)

def batch_tensors(g,k,ix,device):
    return (torch.as_tensor(g[ix],device=device,dtype=torch.float32),
            unit(torch.as_tensor(k[ix],device=device,dtype=torch.float32)))

def fit(g,k,y,t,desc,args,beta):
    # Ordinary supervised base batches; text-side classifiers use description
    # features only, no current image in its positive classifier.
    # The final visual-support fusion is used identically at inference.
    torch.manual_seed(args.seed+521)
    dev=t.device;d=t.shape[-1]
    vnet=Aggregator(d,args.hidden,args.latent).to(dev)
    tnet=Aggregator(d,args.hidden,args.latent).to(dev)
    opt=torch.optim.AdamW(list(vnet.parameters())+list(tnet.parameters()),lr=args.lr,weight_decay=args.weight_decay)
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,522]))
    gen=torch.Generator(device=dev).manual_seed(args.seed+523)
    logs=[]
    for epoch in range(args.epochs):
        order=rng.permutation(len(g))
        total=np.zeros(5,dtype=np.float64)
        for ix in np.array_split(order,max(1,int(np.ceil(len(order)/args.train_batch)))):
            x,p=batch_tensors(g,k,ix,dev)
            yy=torch.as_tensor(y[ix],device=dev,dtype=torch.long)
            nv=torch.randn(len(x),args.latent,device=dev,generator=gen)
            nt=torch.randn(len(t),args.latent,device=dev,generator=gen)
            ve,kv,dv,_=vnet(x,p,args.radius,nv)
            te,kt,dt,_=tnet(t,desc,args.radius,nt)
            ce=F.cross_entropy(args.scale*ve@te.T,yy)
            kl=(kv.mean()+kt.mean())/2
            loss=ce+beta*kl
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(list(vnet.parameters())+list(tnet.parameters()),5.)
            opt.step()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
            total+=len(ix)*np.array([float(z.detach()) for z in (loss,ce,kl,dv.mean(),dt.mean())])
        vals=total/len(g)
        logs.append(dict(epoch=epoch+1,loss=vals[0],ce=vals[1],kl=vals[2],visual_delta=vals[3],text_delta=vals[4]))
        print("beta",beta,"epoch",epoch+1,logs[-1],flush=True)
    return vnet.eval().requires_grad_(False),tnet.eval().requires_grad_(False),logs

@torch.no_grad()
def transform(g,k,nets,args):
    chunks={m:[] for m in METHODS};diagnostics={m:[] for m in ("E2","E3")}
    for ix in np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/args.train_batch)))):
        x,p=batch_tensors(g,k,ix,args.device)
        chunks["E0"].append(x);chunks["E1"].append(fixed(x,p,args.radius))
        for m,(vn,tn) in nets.items():
            ve,kl,delta,a=vn(x,p,args.radius)
            chunks[m].append(ve)
            diagnostics[m].append(torch.stack([kl,delta,-(a*a.clamp_min(1e-8).log()).sum(1)],1))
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
        note="Real FSCIL. Same S1/S3 support and dev split. Frozen global CLIP and projected last-layer patches pooled 2x2, not proven concepts. Trainable stochastic aggregation on actual base examples, text-only supervised objective; inference mean plus same visual support fusion for all methods. Conditional KL bounds branch capacity on base distribution, not guarantee of additional information or transfer. E2/E3 identical architecture/noise/batches. No M2. Cached supports accessed only in arrival session; transformed evaluation features are not used for fitting.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    nets={};banks={};rows=[];logs=[];preds={};diag=[];query_bank={m:[] for m in METHODS};query_y=[];query_ids=[]
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        support=np.concatenate([indices[f"support_{c}"] for c in range(lo,end)])
        g,k,y=extract(model,dm,dm.train_data,dm.train_targets,support,args,cache,f"support_s{session}")
        t,desc=text_for(model,dm,knowledge,lo,end,args)
        if session==0:
            for m,beta in (("E2",0.),("E3",args.beta)):
                vn,tn,ls=fit(g,k,y,t,desc,args,beta);nets[m]=(vn,tn)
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
                diag.append(dict(session=session,method=m,group="support",kl=sd[m][0],delta=sd[m][1],entropy=sd[m][2],
                    text_kl=float(kl.mean()),text_delta=float(delta.mean())))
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
        for m in nets:diag.append(dict(session=session,method=m,group="query",kl=qd[m][0],delta=qd[m][1],entropy=qd[m][2]))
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
    torch.manual_seed(3)
    d=16;g=unit(torch.randn(12,d));k=unit(torch.randn(12,7,d));t=unit(torch.randn(3,d));desc=unit(torch.randn(3,6,d))
    y=np.repeat(np.arange(3),4)
    args=SimpleNamespace(seed=1,hidden=8,latent=4,lr=.001,weight_decay=.0001,epochs=2,train_batch=6,radius=.25,scale=20.,device="cpu")
    nets={}
    for m,beta in (("E2",0.),("E3",.01)):
        vn,tn,logs=fit(g.numpy(),k.numpy(),y,t,desc,args,beta);nets[m]=(vn,tn)
        o,kl,delta,a=vn(g,k,args.radius)
        assert torch.isfinite(o).all() and float(kl.min())>=-1e-5 and float(delta.max())<=args.radius
        torch.testing.assert_close(o.norm(dim=1),torch.ones(len(g)),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(a.sum(1),torch.ones(len(g)))
    result,diag=transform(g.numpy(),k.numpy(),nets,args)
    assert set(result)==set(METHODS) and result["E3"].shape==g.shape
    print("PASS: paired stochastic training, conditional KL, bounded residual, frozen aggregation")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/s5_local_cache");p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/s5_m1");p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--train-batch",type=int,default=128)
    p.add_argument("--hidden",type=int,default=128);p.add_argument("--latent",type=int,default=64)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--weight-decay",type=float,default=.0001)
    p.add_argument("--radius",type=float,default=.25);p.add_argument("--scale",type=float,default=20.)
    p.add_argument("--beta",type=float,default=.01);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.train_batch,args.hidden,args.latent,args.lr,args.scale,args.beta,args.dev_queries)<=0 or not 0<args.radius<1 or args.weight_decay<0:p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if args.dataset=="all" and args.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
