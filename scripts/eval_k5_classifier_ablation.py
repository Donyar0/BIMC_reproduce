"""K5 classifier ablation: reuse completed K5-V1 E4 and exact feature caches.
Four feature methods x three classifiers. No training, no image re-encoding,
no coefficient search, no M2. Text-only classification uses no visual
prototype; prior E4 training was fused LOO, not text-only training.
"""
import argparse,hashlib,json,subprocess,time,sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from eval_k5_v1 import Gate,batch,unit,fixed,means,split_ids,text_for,read_knowledge
METHODS=("K0","K1","K2","K4")
HEADS=("TEXT","VISUAL","FUSED")
REPO=Path(__file__).resolve().parents[1]

def uniform(v,c,radius):
    raw=c.sum(1)
    mag=raw.norm(dim=-1,keepdim=True)
    z=raw*(radius/mag.clamp_min(1e-12)).clamp(max=1)
    return unit(v+z),z.norm(dim=-1)

@torch.no_grad()
def transform(g,k,c,net,args):
    banks={m:[] for m in METHODS}
    diag=[]
    for ix in np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/args.train_batch)))):
        v,p,q=batch(g,k,c,ix,args.device)
        u,r=uniform(v,q,args.radius)
        e,rr,delta,raw=net(v,q,args.radius)
        for m,z in zip(METHODS,(v,fixed(v,p,args.radius),u,e)):
            banks[m].append(z)
        diag.append(torch.stack([r,rr,(u-e).norm(dim=1),
            Fcos(u,e),delta.mean(1),delta.std(1,unbiased=False)],1))
    return {m:torch.cat(z) for m,z in banks.items()},dict(zip(
        ("uniform_residual","learned_residual","uniform_learned_chord",
         "uniform_learned_cos","gate_mean","gate_std"),torch.cat(diag).mean(0).cpu().tolist()))

def Fcos(x,y):return (x*y).sum(-1)

def classifiers(t,v):
    return {"TEXT":t,"VISUAL":v,"FUSED":unit(t+v)}

def source_run(ds,args,digest,ends,indices):
    candidates=[Path(args.source_run)] if args.source_run else sorted(
        (Path(args.source_root)/ds).glob(f"{args.split}_seed{args.seed}_*"),reverse=True)
    rejected=[]
    for p in candidates:
        try:
            meta=json.loads((p/"metadata.json").read_text())
            a=meta["args"]
            if not meta["complete"] or meta["dataset"]!=ds or meta["ends"]!=ends or meta["knowledge_sha256"]!=digest:
                raise ValueError("metadata mismatch or incomplete")
            for key in ("split","seed","backbone","dev_queries","radius","hidden"):
                if a[key]!=getattr(args,key):raise ValueError("source setting mismatch: "+key)
            with np.load(p/"indices.npz",allow_pickle=False) as f:
                if set(f.files)!=set(indices) or any(not np.array_equal(f[k],v) for k,v in indices.items()):
                    raise ValueError("support/query split mismatch")
            for name in ("E4_gate.pt","predictions.npz","session.csv"):
                if not (p/name).is_file():raise ValueError("missing "+name)
            return p,meta
        except (OSError,KeyError,ValueError) as ex:
            rejected.append(str(p)+": "+str(ex))
    raise RuntimeError("No matching complete K5-V1 source for "+ds+"\n"+"\n".join(rejected))

def cached(cache,tag,ids,labels):
    h=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:20]
    path=cache/(tag+"_"+h+".npz")
    if not path.is_file():raise FileNotFoundError("Missing K5 cache (no re-encoding in this experiment): "+str(path))
    with np.load(path,allow_pickle=False) as f:
        if not np.array_equal(f["ids"],ids) or not np.array_equal(f["y"],np.asarray(labels)[ids]):
            raise ValueError("Cache IDs/labels mismatch: "+str(path))
        g,k,c,y=f["g"],f["k"],f["c"],f["y"]
    if g.ndim!=2 or k.shape!=c.shape or k.shape!=(len(g),49,g.shape[-1]):
        raise ValueError("Invalid K5 cache shape: "+str(path))
    return g,k,c,y

@torch.no_grad()
def run(ds,args):
    from eval_clip_failure import config,fingerprint,write_csv
    from eval_s1_v1 import metrics
    from datasets.data_manager import DatasetManager
    from models.bimc import load_clip_to_cpu
    import csv
    start=time.monotonic()
    cfg=config(ds,args);dm=DatasetManager(cfg)
    ends=[int(np.max(x))+1 for x in dm.class_index_in_task];base=ends[0]
    if not np.array_equal(np.concatenate(dm.class_index_in_task),np.arange(len(dm.class_names))):raise ValueError("Noncontiguous class IDs")
    if ds=="miniimagenet":
        def order(split):
            with open(Path(dm.root)/"miniimagenet"/"split"/(split+".csv"),newline="") as f:
                r=csv.reader(f);next(r);return list(dict.fromkeys(x[1] for x in r))
        if order("train")!=order("test"):raise ValueError("MiniImageNet label order mismatch")
    knowledge,digest=read_knowledge(Path(args.knowledge_root)/(ds+".json"),dm.class_names)
    indices=split_ids(dm,cfg,args)
    source,old_meta=source_run(ds,args,digest,ends,indices)
    cache=Path(args.cache_dir)/ds/(fingerprint(dm,cfg)+"_k5_last_contrib_sum2_v1")
    print("SOURCE",source,"CACHE",cache,flush=True)
    net=Gate(args.hidden).to(args.device)
    net.load_state_dict(torch.load(source/"E4_gate.pt",map_location=args.device),strict=True)
    net.eval().requires_grad_(False)
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
    out=Path(args.output)/ds/f"{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    try:git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):git=None
    meta=dict(dataset=ds,args=vars(args),ends=ends,git=git,source_run=str(source),
        source_git=old_meta.get("git"),knowledge_sha256=digest,
        checkpoint_sha256=hashlib.sha256((source/"E4_gate.pt").read_bytes()).hexdigest(),
        complete=False,note="Same K5-V1 feature caches and support/query indices. No training or image encoding. K4 E4 was trained with fused LOO objective; pure TEXT/VISUAL are evaluation-only changes. K2 constant +1 gain, same radius. No score fusion or hyperparameter tuning.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    banks={};queries={m:[] for m in METHODS};ys=[];qids=[]
    rows=[];diag=[];checks=[];preds={}
    with np.load(source/"predictions.npz",allow_pickle=False) as prior:
        for s,end in enumerate(ends):
            lo=ends[s-1] if s else 0
            ids=np.concatenate([indices[f"support_{i}"] for i in range(lo,end)])
            g,k,c,y=cached(cache,f"support_s{s}",ids,dm.train_targets)
            t,desc=text_for(model,dm,knowledge,lo,end,args)
            te=fixed(t,desc,args.radius)
            features,d=transform(g,k,c,net,args)
            diag.append(dict(session=s,group="support",**d))
            yy=torch.as_tensor(y-lo,device=args.device,dtype=torch.long)
            for m in METHODS:
                visual=unit(means(features[m],yy,end-lo))
                for h,p in classifiers(t if m=="K0" else te,visual).items():
                    key=f"{m}_{h}"
                    banks[key]=p if s==0 else torch.cat([banks[key],p])
            del g,k,c,y,features
            if args.split=="dev":
                ids=np.concatenate([indices[f"query_{i}"] for i in range(lo,end)])
                labels=dm.train_targets
            else:
                labels=np.asarray(dm.test_targets);ids=np.flatnonzero((labels>=lo)&(labels<end))
            g,k,c,y=cached(cache,f"{args.split}_query_s{s}",ids,labels)
            features,d=transform(g,k,c,net,args)
            diag.append(dict(session=s,group="query",**d))
            for m in METHODS:queries[m].append(features[m].cpu())
            ys.append(y);qids.append(ids)
            del g,k,c,features
            yy=torch.as_tensor(np.concatenate(ys),device=args.device,dtype=torch.long)
            allids=np.concatenate(qids)
            if not np.array_equal(prior[f"y_s{s}"],yy.cpu().numpy()) or not np.array_equal(prior[f"index_s{s}"],allids):
                raise ValueError("Prior evaluation query mismatch")
            for m in METHODS:
                q=torch.cat(queries[m]).to(args.device)
                for h in HEADS:
                    key=f"{m}_{h}"
                    r,p=metrics(q@banks[key].T,yy,base,lo,key,s)
                    rows.append(dict(**r,feature_method=m,classifier=h))
                    pred=p.cpu().numpy();preds[f"{key}_s{s}"]=pred
                    if h=="FUSED" and m in ("K0","K1","K4"):
                        old={"K0":"E0","K1":"E1","K4":"E4"}[m]
                        ref=prior[f"{old}_s{s}"]
                        agreement=float(np.mean(pred==ref)*100)
                        checks.append(dict(session=s,method=key,reference=old,agreement_pct=agreement,
                            old_acc=float(np.mean(ref==yy.cpu().numpy())*100),new_acc=r["acc"]))
                        if agreement<99.9:print("WARNING prior prediction disagreement",checks[-1],flush=True)
            preds[f"y_s{s}"]=yy.cpu().numpy();preds[f"index_s{s}"]=allids
            write_csv(out/"session.csv",rows);write_csv(out/"uniform_diagnostics.csv",diag)
            write_csv(out/"reproduction.csv",checks)
            print(ds,s,{r["method"]:round(r["acc"],3) for r in rows if r["session"]==s},flush=True)
    summary=[]
    for m in METHODS:
        for h in HEADS:
            key=f"{m}_{h}";r=[x for x in rows if x["method"]==key];last=r[-1]
            summary.append(dict(dataset=ds,split=args.split,seed=args.seed,method=key,
                feature_method=m,classifier=h,avg=float(np.mean([x["acc"] for x in r])),
                final=last["acc"],final_base=last["base_acc"],final_novel=last["novel_acc"],
                final_novel_within=last["novel_within"],final_novel_to_base=last["novel_to_base_pct"],
                final_base_to_novel=last["base_to_novel_pct"],session_acc=json.dumps([x["acc"] for x in r])))
    write_csv(out/"summary.csv",summary)
    np.savez_compressed(out/"predictions.npz",**preds)
    np.savez_compressed(out/"indices.npz",**indices)
    torch.save({m:v.cpu() for m,v in banks.items()},out/"classifiers.pt")
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start,
        min_reproduction_agreement=min(r["agreement_pct"] for r in checks))
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("DONE",out,flush=True)
    return summary

def self_test():
    from types import SimpleNamespace
    torch.manual_seed(3)
    v=unit(torch.randn(8,16));k=unit(torch.randn(8,49,16));c=torch.randn_like(k)*.02
    net=Gate(16).eval()
    args=SimpleNamespace(train_batch=4,device="cpu",radius=.25)
    f,d=transform(v.numpy(),k.numpy(),c.numpy(),net,args)
    torch.testing.assert_close(f["K0"],v)
    torch.testing.assert_close(f["K4"],v,atol=1e-6,rtol=1e-6)
    u,r=uniform(v,c,.25)
    assert r.max()<=.250001
    torch.testing.assert_close(uniform(v,torch.zeros_like(c),.25)[0],v,atol=1e-6,rtol=1e-6)
    t=unit(torch.randn(3,16));p=unit(torch.randn(3,16));cls=classifiers(t,p)
    assert set(cls)==set(HEADS)
    torch.testing.assert_close(cls["FUSED"],unit(t+p))
    torch.testing.assert_close(cls["TEXT"],t)
    torch.testing.assert_close(cls["VISUAL"],p)
    assert all(torch.isfinite(x).all() for x in f.values())
    print("PASS: four feature methods, bounded uniform response, three distinct classifiers")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["all","cifar100","cub200","miniimagenet"],default="all")
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--data-root");p.add_argument("--seed",type=int,default=1)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cache-dir",default="output/k5_cache")
    p.add_argument("--source-root",default="output/k5_v1");p.add_argument("--source-run")
    p.add_argument("--output",default="output/k5_classifier_ablation")
    p.add_argument("--dev-queries",type=int,default=30)
    p.add_argument("--knowledge-root",default=str(REPO/"description"/"llm_visual_knowledge_v1"))
    p.add_argument("--train-batch",type=int,default=128);p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--radius",type=float,default=.25);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.dataset=="all" and (args.data_root or args.source_run):p.error("Single dataset required for data-root/source-run")
    if min(args.batch,args.train_batch,args.hidden,args.dev_queries)<=0 or not 0<args.radius<1:p.error("Invalid settings")
    if args.self_test:self_test()
    else:
        from eval_clip_failure import DATASETS,write_csv
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if args.dataset=="all" else [args.dataset]:rows.extend(run(ds,args))
        write_csv(Path(args.output)/f"summary_{args.split}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",rows)
