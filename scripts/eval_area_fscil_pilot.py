"""AREA-inspired spherical subspace aggregation, class-isolated FSCIL pilot.
Not an exact AREA reproduction: fixed rank 4, base-only shared scorer, no
replay/GDA/router, class-name-only text views (or explicitly supplied
class-only descriptions). Official test arrays never used for scoring.
"""
import argparse, json, time, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_clip_failure import config, fingerprint, DATASETS, write_csv, load_clip_to_cpu
from eval_native_fscil_support_training import partition, FOLDS, REPEATS
from eval_clip_head_transfer import metrics
from datasets.data_manager import DatasetManager
import models.clip.clip as clip

K = 4
VIEWS = ("a photo of a {}.", "a close-up photo of a {}.",
         "a photo showing the shape of a {}.", "a photo showing the surface of a {}.",
         "a photo showing the color of a {}.", "a photo showing the details of a {}.",
         "a side view of a {}.", "a front view of a {}.")
METHODS = ("TEXT", "VISUAL", "RESIDUAL", "AREA_V", "AREA_T", "AREA_VT", "PROJECT_VT")

def unit(x):
    if not torch.isfinite(x).all() or (x.norm(dim=-1)<1e-10).any():
        raise ValueError("Invalid embedding")
    return F.normalize(x, dim=-1)

def basis(x):
    x=unit(x.float())
    mu=unit(x.mean(0,keepdim=True))
    co=(x@mu.T).clamp(-1,1)
    tangent=x-co*mu
    sn=tangent.norm(dim=1,keepdim=True)
    u=tangent*(torch.atan2(sn,co)/sn.clamp_min(1e-8))
    _,s,vh=torch.linalg.svd(u,full_matrices=False)
    rank=min(K,len(x)-1,int((s>max(float(s[0])*1e-5,1e-7)).sum()))
    b=x.new_zeros((x.shape[1],K))
    if rank:
        v=vh[:rank].T
        sign=v.gather(0,v.abs().argmax(0,keepdim=True)).sign()
        b[:,:rank]=v*sign
    return b,rank

class Aggregator(nn.Module):
    def __init__(self,d,visual,textual):
        super().__init__()
        self.rv=nn.Linear(d,d,bias=False)
        self.rt=nn.Linear(d,d,bias=False)
        self.sv=nn.Linear(d,K,bias=False) if visual else None
        self.st=nn.Linear(d,K,bias=False) if textual else None
        with torch.no_grad():
            self.rv.weight.copy_(torch.eye(d))
            self.rt.weight.copy_(torch.eye(d))
            for m in (self.sv,self.st):
                if m is not None: m.weight.zero_()
    def forward(self,q,t,vb,tb):
        a=self.rv(q)[:,None,:]
        b=self.rt(t)
        if self.sv is not None:
            a=a+torch.einsum("ckd,bk->bcd",vb.transpose(1,2),self.sv(q))
        if self.st is not None:
            b=b+torch.einsum("cdk,ck->cd",tb,self.st(t))
        return (F.normalize(a,dim=-1)*F.normalize(b,dim=-1)[None]).sum(-1)

def projection(q,t,vb,tb):
    # Coordinate-free projection control: invariant to sign/order/rotation
    # within each subspace. No fitted scorer or additional parameters.
    av=q[:,None,:]+torch.einsum("cdk,bck->bcd",vb,torch.einsum("bd,cdk->bck",q,vb))
    bt=t+torch.einsum("cdk,ck->cd",tb,torch.einsum("cd,cdk->ck",t,tb))
    return (F.normalize(av,dim=-1)*F.normalize(bt,dim=-1)[None]).sum(-1)

def banks(X,support):
    pairs=[basis(X[ix]) for ix in support]
    return torch.stack([p[0] for p in pairs]),[p[1] for p in pairs]

@torch.no_grad()
def text_bank(dm,cfg,args,base):
    names=[c.replace("_"," ").replace("-"," ") for c in dm.class_names[:base]]
    descriptions=None
    if args.descriptions:
        descriptions=json.loads(Path(args.descriptions).read_text())[cfg.DATASET.NAME.lower()]
    views=[]
    for name in names:
        lines=[v.format(name) for v in VIEWS] if descriptions is None else descriptions[name]
        if len(lines)<K+1 or any(not isinstance(v,str) or not v.strip() or "\t" in v for v in lines):
            raise ValueError("Need >=5 class-only descriptions: "+name)
        views.append(lines)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    def enc(lines):
        tokens=clip.tokenize(lines,truncate=True)
        return unit(torch.cat([model.encode_text(z.to(args.device)).float() for z in tokens.split(args.batch)]))
    t=enc([VIEWS[0].format(n) for n in names])
    pairs=[basis(enc(lines)) for lines in views]
    del model
    return t,torch.stack([p[0] for p in pairs]),[p[1] for p in pairs],views

def train(X,pools,seen,t,tb,args):
    # Same fixed disjoint episode support/query across all learned arms.
    d=X.shape[1]
    models={m:Aggregator(d,v,w).to(X.device) for m,v,w in
            [("RESIDUAL",False,False),("AREA_V",True,False),("AREA_T",False,True),("AREA_VT",True,True)]}
    opts={m:torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01) for m,net in models.items()}
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,1208]))
    logs=[]
    target=torch.arange(len(seen),device=X.device).repeat_interleave(8)
    # Fixed fitting-only split of seen pools for basis estimation and CE.
    # No heldout classes or validation query rows enter training.
    split=[rng.permutation(pools[c]) for c in seen]
    support=[ids[:max(5,len(ids)//2)] for ids in split]
    query=[ids[max(5,len(ids)//2):] for ids in split]
    if min(map(len,query))<8:raise ValueError("Insufficient fitting query rows")
    vb,_=banks(X,support)
    for step in range(1,args.steps+1):
        ids=np.concatenate([rng.choice(p,8,replace=False) for p in query])
        q=X[ids]
        for m,net in models.items():
            s=net(q,t[seen],vb,tb[seen])
            loss=F.cross_entropy(20*s,target)
            loss=loss+.1*((net.rv(q)-q).square().sum(1).mean()+
                           (net.rt(t[seen])-t[seen]).square().sum(1).mean())
            opts[m].zero_grad(set_to_none=True);loss.backward();opts[m].step()
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
            if step==1 or step%20==0 or step==args.steps:
                logs.append(dict(method=m,step=step,loss=float(loss.detach()),accuracy=float(100*(s.argmax(1)==target).float().mean())))
    return models,logs

@torch.no_grad()
def evaluate(X,q,t,p,vb,tb,models,chunk):
    result={m:[] for m in METHODS}
    for a in q.split(chunk):
        scores={"TEXT":a@t.T,"VISUAL":a@p.T,"PROJECT_VT":projection(a,t,vb,tb)}
        scores.update({m:net(a,t,vb,tb) for m,net in models.items()})
        for m,s in scores.items():
            if not torch.isfinite(s).all():raise ValueError("Nonfinite score "+m)
            result[m].append(s.cpu().numpy())
    return {m:np.concatenate(s) for m,s in result.items()}

def run(ds,args):
    start=time.monotonic()
    cfg=config(ds,args);dm=DatasetManager(cfg);base=len(dm.class_index_in_task[0])
    if base!=(100 if ds=="cub200" else 60) or not np.array_equal(dm.class_index_in_task[0],np.arange(base)):
        raise ValueError("Unexpected base protocol")
    fp=fingerprint(dm,cfg)
    path=Path(args.cache_dir)/cfg.DATASET.NAME.lower()/(fp+".npz")
    with np.load(path,allow_pickle=False) as z:
        y=np.asarray(z["train_y"]);raw=z["train"]
        if not np.array_equal(y,dm.train_targets):raise ValueError("Cache labels mismatch")
        cached_text=z["text"][:base]
    orig=np.flatnonzero(y<base);y=y[orig]
    X=unit(torch.as_tensor(raw[orig],device=args.device,dtype=torch.float32));del raw
    blocks,pools,queries=partition(y,base,args.seed)
    qix=np.concatenate(queries);q=X[qix];yy=y[qix];cs=np.arange(base)
    assert not np.intersect1d(qix,np.concatenate(pools)).size
    t,tb,tr,views=text_bank(dm,cfg,args,base)
    # Original text baseline must agree with existing frozen cache.
    np.testing.assert_allclose(t.cpu().numpy(),cached_text,atol=2e-4,rtol=2e-4)
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,args=vars(args),complete=False,fingerprint=fp,blocks=blocks.tolist(),
              text_rank=tr,text_views=views,rank_cap=K,
              note="AREA-inspired not exact AREA. Fixed base-only learned scores, no routing or replay/GDA. Text views are class-name prompts by default, not verified semantic attributes. Class-only external descriptions must be independently audited. Full support is only privileged diagnostic. Train-only evaluation; shared folds overlap. SVD sign canonicalization does not establish semantic correspondence.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    np.savez_compressed(out/"split_indices.npz",query=orig[qix],blocks=blocks,**{f"pool_{c}":orig[ix] for c,ix in enumerate(pools)})
    rows=[];logs=[];ranks=[];pred={}
    for f in FOLDS:
        unseen=np.sort(blocks[f]);seen=np.sort(np.delete(blocks,f,axis=0).ravel())
        models,log=train(X,pools,seen,t,tb,args)
        logs.extend(dict(fold=f,**r) for r in log)
        torch.save({m:{k:v.cpu() for k,v in net.state_dict().items()} for m,net in models.items()},out/f"models_fold{f}.pt")
        for r in range(REPEATS):
            orders=[np.random.default_rng(np.random.SeedSequence([args.seed,1209,r,c])).permutation(p) for c,p in enumerate(pools)]
            for mode in ("mixed5","matched5","full_DIAG"):
                support=[pools[c] if mode=="full_DIAG" or (mode=="mixed5" and c in seen) else orders[c][:5] for c in cs]
                vb,vr=banks(X,support)
                p=unit(torch.stack([X[ix].mean(0) for ix in support]))
                scores=evaluate(X,q,t,p,vb,tb,models,args.chunk)
                for c in cs:ranks.append(dict(fold=f,repeat=r,mode=mode,class_id=int(c),n_support=len(support[c]),visual_rank=vr[c],text_rank=tr[c]))
                ref=scores["TEXT"].argmax(1)
                for m,s in scores.items():
                    rows.extend(dict(fold=f,repeat=r,mode=mode,method=m,**a) for a in metrics(s,yy,cs,seen,unseen,ref))
                    pred[f"f{f}_r{r}_{mode}_{m}"]=s.argmax(1).astype(np.int16)
        print(ds,"fold",f,"done",flush=True)
    summary=[]
    for mode in ("mixed5","matched5","full_DIAG"):
        for m in METHODS:
            for group in ("seen","unseen"):
                a=[r for r in rows if (r["mode"],r["method"],r["group"])==(mode,m,group)]
                b=[r for r in rows if (r["mode"],r["method"],r["group"])==(mode,"RESIDUAL",group)]
                assert len(a)==len(b)==len(FOLDS)*REPEATS
                row=dict(dataset=ds,mode=mode,method=m,group=group,n_trials=len(a))
                for k in ("accuracy","within_accuracy","cross_group_error"):
                    row[k]=float(np.mean([r[k] for r in a]))
                    row[k+"_delta_residual"]=row[k]-float(np.mean([r[k] for r in b]))
                row["positive_folds"]=sum(np.mean([r["accuracy"] for r in a if r["fold"]==f])>np.mean([r["accuracy"] for r in b if r["fold"]==f]) for f in FOLDS)
                summary.append(row)
    for name,data in [("summary",summary),("evaluation",rows),("training",logs),("ranks",ranks)]:write_csv(out/(name+".csv"),data)
    np.savez_compressed(out/"predictions.npz",y=yy,query_train_indices=orig[qix],**pred)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True)
    return summary

def self_test():
    torch.manual_seed(1)
    x=unit(torch.randn(5,12));b,r=basis(x)
    assert r<=4 and torch.allclose(b.T@b,torch.eye(4),atol=1e-5)
    q=unit(torch.randn(7,12));t=unit(torch.randn(3,12));vb=torch.stack([b]*3);tb=vb.clone()
    net=Aggregator(12,True,True)
    assert torch.allclose(net(q,t,vb,tb),q@t.T,atol=1e-6)
    net(q,t,vb,tb).sum().backward()
    assert net.sv.weight.grad.abs().sum()>0
    assert torch.allclose(projection(q,t,vb,tb),projection(q,t,-vb,-tb),atol=1e-6)
    print("Rank / zero-init cosine / gradients / projection invariance PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--steps",type=int,default=120)
    p.add_argument("--chunk",type=int,default=128);p.add_argument("--descriptions")
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--output",default="output/area_fscil_pilot")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if min(a.batch,a.steps,a.chunk)<1:p.error("Invalid settings")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required for --data-root")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if a.dataset=="all" else [a.dataset]:rows.extend(run(ds,a))
        write_csv(Path(a.output)/f"summary_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv",rows)
