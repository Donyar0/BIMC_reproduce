"""K5-V1: last-block CLIP native contribution response adaptation.
E0 native fusion; E1 S5 fixed pooling; E2 ordinary patch directions,
E3 native contribution directions with uniform amplitude, E4 native
directions and amplitudes. E2/E3/E4 matched total mass, shared scalar
gate structure and training protocol. No simulation, replay, KL or M2.
"""
import argparse,hashlib,json,subprocess,time,sys
from pathlib import Path
from datetime import datetime

# Direct execution sets sys.path[0] to scripts/, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_s5_m1 import ROOT,unit,read_knowledge,split_ids,text_for,means,fixed
from eval_s5_m1_v2 import loo_proto
METHODS=("E0","E1","E2","E3","E4")

def pool2(x,do_sum=False):
    n,p,d=x.shape;side=int(p**.5)
    if side*side!=p or side%2:raise ValueError("Expected even square patch grid")
    a=F.avg_pool2d(x.transpose(1,2).reshape(n,d,side,side),2,2)
    return a.flatten(2).transpose(1,2)*(4 if do_sum else 1)

def check_close(a,b,label):
    if not torch.allclose(a,b,atol=3e-5,rtol=3e-5):
        raise RuntimeError(label+" max abs error "+str(float((a-b).abs().max())))

@torch.no_grad()
def decompose(model,img,check=True):
    m=model.visual
    x=m.conv1(img.to(m.conv1.weight.dtype)).flatten(2).transpose(1,2)
    cls=m.class_embedding.to(x.dtype).view(1,1,-1).expand(len(x),1,-1)
    x=m.ln_pre(torch.cat([cls,x],1)+m.positional_embedding.to(x.dtype)).transpose(0,1)
    blocks=m.transformer.resblocks
    for block in list(blocks)[:-1]:x=block(x)
    last=blocks[-1];att=last.attn
    if last.attn_mask is not None or att.bias_k is not None or att.bias_v is not None or att.add_zero_attn:
        raise ValueError("Unsupported attention options")
    h=last.ln_1(x).transpose(0,1)
    n,l,d=h.shape;nh=att.num_heads;dh=d//nh
    q,k,v=F.linear(h,att.in_proj_weight,att.in_proj_bias).chunk(3,-1)
    q,k,v=[z.reshape(n,l,nh,dh).transpose(1,2) for z in (q,k,v)]
    w=((q[:,:,:1]@k.transpose(-1,-2))/dh**.5).softmax(-1)
    # Concatenate per-head weighted values, then apply output projection
    # independently to each source token. Output bias is not duplicated.
    weighted=(w.transpose(-1,-2)*v).transpose(1,2).reshape(n,l,d)
    c=F.linear(weighted,att.out_proj.weight,None)
    ao=last.attention(last.ln_1(x))
    bias=att.out_proj.bias
    if bias is None:bias=c.new_zeros(d)
    if check:check_close(c.sum(1)+bias,ao[0],"attention reconstruction")
    mid=x+ao;mlp=last.mlp(last.ln_2(mid));last_out=(mid+mlp).transpose(0,1)
    h=last_out[:,0].float()
    norm=m.ln_post
    denom=(h.var(-1,unbiased=False,keepdim=True)+norm.eps).sqrt()
    def linear(z):
        z=z.float();z=(z-z.mean(-1,keepdim=True))/denom[:,None,:]
        if norm.weight is not None:z=z*norm.weight.float()
        return z@m.proj.float() if m.proj is not None else z
    # Independently reconstruct residual path, not f minus contributions.
    rest=x[0]+c[:,0]+bias+mlp[0]
    r=linear(rest[:,None,:])[:,0]
    if norm.bias is not None:
        b=norm.bias.float()
        r=r+(b@m.proj.float() if m.proj is not None else b)
    e=linear(c[:,1:])
    projected=norm(last_out)
    if m.proj is not None:projected=projected@m.proj
    f=projected[:,0].float()
    if check:
        check_close(r+e.sum(1),f,"feature reconstruction")
        check_close(f,model.encode_image(img).float(),"native CLIP")
    contrib=pool2(e,True)
    if check:check_close(contrib.sum(1),e.sum(1),"pooled contribution sum")
    return unit(f),unit(pool2(projected[:,1:].float())),contrib/f.norm(dim=-1,keepdim=True)[:,None,:].clamp_min(1e-8)

@torch.no_grad()
def extract_k5(model,dm,data,labels,ids,args,cache,tag):
    from datasets.data_manager import TaskDataset
    from torch.utils.data import DataLoader
    h=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:20]
    path=cache/(tag+"_"+h+".npz")
    if path.exists() and not args.rebuild_cache:
        with np.load(path,allow_pickle=False) as f:
            if not np.array_equal(f["ids"],ids) or not np.array_equal(f["y"],np.asarray(labels)[ids]):
                raise ValueError("Cache mismatch")
            return f["g"],f["k"],f["c"],f["y"]
    ds=TaskDataset(np.asarray(data)[ids],np.asarray(labels)[ids],dm.test_transform)
    loader=DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=args.workers,pin_memory=args.device.startswith("cuda"))
    gs=[];ks=[];cs=[];ys=[]
    for i,b in enumerate(loader):
        img=b["image"].to(args.device,non_blocking=True)
        g,k,c=decompose(model,img,check=(i==0))
        if i==0:print("PASS native contribution reconstruction",tag,flush=True)
        gs.append(g.cpu().numpy());ks.append(k.half().cpu().numpy());cs.append(c.half().cpu().numpy());ys.append(b["label"].numpy())
        if i%100==0:print("Extract",tag,i,len(loader),flush=True)
    g=np.concatenate(gs);k=np.concatenate(ks);c=np.concatenate(cs);y=np.concatenate(ys)
    if not np.array_equal(y,np.asarray(labels)[ids]):raise ValueError("Ordering mismatch")
    tmp=path.with_suffix(".tmp.npz");np.savez(tmp,g=g,k=k,c=c,y=y,ids=ids);tmp.replace(path)
    return g,k,c,y

def batch(g,k,c,ix,device):
    return (torch.as_tensor(g[ix],device=device,dtype=torch.float32),
            unit(torch.as_tensor(k[ix],device=device,dtype=torch.float32)),
            torch.as_tensor(c[ix],device=device,dtype=torch.float32))

def carrier(k,c,method):
    a=c.norm(dim=-1,keepdim=True)
    # Uniform mass on valid contribution locations, identical support
    # in E2/E3 so zero vectors do not masquerade as directions.
    valid=a>1e-8
    uniform=a.sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
    if method=="E2":return k*uniform*valid
    if method=="E3":return unit(c)*uniform*valid
    if method=="E4":return c
    raise ValueError(method)

class Gate(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,h),nn.Tanh(),nn.Linear(h,1))
        # Exact zero adaptation at initialization.
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,v,g,rho):
        a=g.norm(dim=-1)
        cos=(unit(g)*v[:,None,:]).sum(-1).clamp(-1,1)
        # Log1p rescales very large amplitudes without changing invariance.
        delta=self.net(torch.stack([torch.log1p(a),cos],-1)).squeeze(-1).tanh()
        raw=(g*delta[:,:,None]).sum(1)
        mag=raw.norm(dim=-1,keepdim=True)
        z=raw*(rho/mag.clamp_min(1e-12)).clamp(max=1)
        return unit(v+z),z.norm(dim=-1),delta,mag.squeeze(-1)

@torch.no_grad()
def snapshot(net,g,k,c,y,n,args,method):
    out=[]
    for ix in np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/args.train_batch)))):
        v,p,q=batch(g,k,c,ix,args.device)
        out.append(net(v,carrier(p,q,method),args.radius)[0])
    bank=torch.cat(out)
    labels=torch.as_tensor(y,device=args.device,dtype=torch.long)
    counts=torch.bincount(labels,minlength=n)
    if (counts<2).any():raise ValueError("LOO requires at least two samples")
    sums=bank.new_zeros(n,bank.shape[-1]);sums.index_add_(0,labels,bank)
    return bank,sums,counts

def fit_gate(g,k,c,y,t,args,method):
    torch.manual_seed(args.seed+751)
    net=Gate(args.hidden).to(args.device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,752]))
    logs=[]
    for epoch in range(args.epochs):
        bank,sums,count=snapshot(net,g,k,c,y,len(t),args,method)
        order=rng.permutation(len(g));total=np.zeros(5)
        for ix in np.array_split(order,max(1,int(np.ceil(len(order)/args.train_batch)))):
            v,p,q=batch(g,k,c,ix,args.device)
            yy=torch.as_tensor(y[ix],device=args.device,dtype=torch.long)
            ii=torch.as_tensor(ix,device=args.device,dtype=torch.long)
            ve,shift,delta,raw=net(v,carrier(p,q,method),args.radius)
            proto,own=loo_proto(t,sums,bank,yy,ii,count)
            logits=(ve@proto.T).scatter(1,yy[:,None],(ve*own).sum(1,keepdim=True))
            loss=F.cross_entropy(args.scale*logits,yy)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
            total+=len(ix)*np.array([float(z.detach()) for z in (loss,shift.mean(),delta.abs().mean(),raw.mean(),(raw>args.radius).float().mean())])
        vals=total/len(g)
        logs.append(dict(epoch=epoch+1,ce=vals[0],residual=vals[1],abs_gate=vals[2],raw_norm=vals[3],cap_fraction=vals[4]))
        print(method,"epoch",epoch+1,logs[-1],flush=True)
    return net.eval().requires_grad_(False),logs

@torch.no_grad()
def transform(g,k,c,nets,args):
    chunks={m:[] for m in METHODS};diag={m:[] for m in nets}
    names=("residual","abs_gate","raw_norm","cap_fraction","feature_shift","mass","tangent_mass")
    for ix in np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/args.train_batch)))):
        v,p,q=batch(g,k,c,ix,args.device)
        chunks["E0"].append(v);chunks["E1"].append(fixed(v,p,args.radius))
        for m,net in nets.items():
            z=carrier(p,q,m);ve,r,delta,raw=net(v,z,args.radius)
            chunks[m].append(ve)
            tang=z-(z*v[:,None,:]).sum(-1,keepdim=True)*v[:,None,:]
            diag[m].append(torch.stack([r,delta.abs().mean(1),raw,(raw>args.radius).float(),
                (ve-v).norm(dim=1),z.norm(dim=-1).sum(1),tang.norm(dim=-1).sum(1)],1))
    return {m:torch.cat(z) for m,z in chunks.items()},{m:dict(zip(names,torch.cat(z).mean(0).cpu().tolist())) for m,z in diag.items()}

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
    cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+"_k5_last_contrib_sum2_v1")
    cache.mkdir(parents=True,exist_ok=True)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    try:git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except Exception:git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,knowledge_sha256=digest,complete=False,
        note="Real FSCIL, S5 split and fixed text aggregation. Last-block patch-to-CLS direct contributions, pooled by 2x2 SUM, fixed forward algebra not causal attribution or shared semantic concepts. E2/E3/E4 matched total contribution mass, same scalar gate and LOO training, no KL, no M2. Base networks frozen on increments. FP16 local cache. Query features evaluation only.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    nets={};banks={};rows=[];logs=[];preds={};diag=[];query_bank={m:[] for m in METHODS};query_y=[];query_ids=[]
    for session,end in enumerate(ends):
        lo=ends[session-1] if session else 0
        support=np.concatenate([indices[f"support_{c}"] for c in range(lo,end)])
        g,k,c,y=extract_k5(model,dm,dm.train_data,dm.train_targets,support,args,cache,f"support_s{session}")
        t,desc=text_for(model,dm,knowledge,lo,end,args)
        if session==0:
            for m in ("E2","E3","E4"):
                vn,ls=fit_gate(g,k,c,y,fixed(t,desc,args.radius),args,m);nets[m]=vn
                logs.extend(dict(method=m,**r) for r in ls)
                torch.save(vn.state_dict(),out/(m+"_gate.pt"))
            write_csv(out/"training.csv",logs)
        transformed,sd=transform(g,k,c,nets,args)
        yy=torch.as_tensor(y-lo,device=args.device,dtype=torch.long)
        with torch.no_grad():
            txt={"E0":t,"E1":fixed(t,desc,args.radius)}
            for m in nets:
                txt[m]=txt["E1"]
                diag.append(dict(session=session,method=m,group="support",**sd[m]))
            for m in METHODS:
                v=unit(means(transformed[m],yy,end-lo))
                new=unit(txt[m]+v)
                banks[m]=new if session==0 else torch.cat([banks[m],new])
        del g,k,c,y,transformed
        # Only new query cohort needs encoding; older transformed query features
        # are evaluation-only cache, never read by fit or prototype construction.
        if args.split=="dev":
            ids=np.concatenate([indices[f"query_{c}"] for c in range(lo,end)])
            data,labels=dm.train_data,dm.train_targets
        else:
            labels=np.asarray(dm.test_targets);ids=np.flatnonzero((labels>=lo)&(labels<end));data=dm.test_data
        g,k,c,y=extract_k5(model,dm,data,labels,ids,args,cache,f"{args.split}_query_s{session}")
        transformed,qd=transform(g,k,c,nets,args)
        for m in METHODS:query_bank[m].append(transformed[m].cpu())
        query_y.append(y);query_ids.append(ids)
        for m in nets:diag.append(dict(session=session,method=m,group="query",**qd[m]))
        del g,k,c,transformed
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
    from models.clip.model import VisionTransformer
    torch.manual_seed(9)
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual=VisionTransformer(16,4,32,2,4,16)
        def encode_image(self,x):return self.visual(x)
    model=Toy().eval()
    g,k,c=decompose(model,torch.randn(12,3,16,16))
    assert k.shape==c.shape==(12,4,16)
    mass=c.norm(dim=-1).sum(1)
    t=unit(torch.randn(3,16));y=np.repeat(np.arange(3),4)
    args=SimpleNamespace(seed=1,hidden=16,lr=.001,weight_decay=.0001,epochs=2,train_batch=6,radius=.25,scale=20.,device="cpu")
    Q=torch.linalg.qr(torch.randn(16,16))[0]
    nets={}
    for m in ("E2","E3","E4"):
        z=carrier(k,c,m)
        torch.testing.assert_close(z.norm(dim=-1).sum(1),mass,atol=2e-6,rtol=2e-6)
        net=Gate(16);out,*_=net(g,z,args.radius)
        torch.testing.assert_close(out,g,atol=1e-6,rtol=1e-6)
        net,ls=fit_gate(g.numpy(),k.numpy(),c.numpy(),y,t,args,m);nets[m]=net
        out,r,delta,raw=net(g,z,args.radius)
        assert torch.isfinite(out).all() and float(r.max())<=args.radius+1e-6
        torch.testing.assert_close(net(g@Q,z@Q,args.radius)[0],out@Q,atol=2e-6,rtol=2e-6)
    out,diag=transform(g.numpy(),k.numpy(),c.numpy(),nets,args)
    assert set(out)==set(METHODS)
    print("PASS: native reconstruction, pooled sum, matched mass, zero identity, equivariance, bounded response, LOO training")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/k5_cache");p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--output",default="output/k5_v1");p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--knowledge-root",default=str(ROOT/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--train-batch",type=int,default=128)
    p.add_argument("--hidden",type=int,default=16);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--weight-decay",type=float,default=.0001);p.add_argument("--radius",type=float,default=.25)
    p.add_argument("--scale",type=float,default=20.);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.train_batch,args.hidden,args.lr,args.scale,args.dev_queries,args.batch)<=0 or not 0<args.radius<1 or args.weight_decay<0:p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if args.dataset=="all" and args.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
