"""V6: frozen V2-2, analytic response and geometry sensitivity calibration.
Fixed strength, no test-based selection. Only training labels fit calibration.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import torch
import torch.nn.functional as F
from torch import nn
from eval_latent_concept_v2 import AdaptiveSAE
from eval_latent_concept_classification import seed_all, evaluate
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


def normalized(a,d):
    z=a@d
    n=z.norm(dim=-1,keepdim=True)
    if (n<=1e-12).any():
        raise RuntimeError("Zero reconstruction")
    return a/n,z/n


def sym(x):
    return (x+x.T)/2


@torch.no_grad()
def sensitivities(model,x,y,t,w,batch,tau):
    d=F.normalize(model.dictionary,dim=1)
    b,tt=normalized(model(t)[0]*w,d)
    k,dim=d.shape
    gs=d.new_zeros(k); gf=gs.clone()
    js=d.new_zeros(dim,dim); jf=js.clone()
    counts=torch.bincount(y,minlength=len(t)).to(d.dtype)
    for xx,yy in zip(x.split(batch),y.split(batch)):
        a,v=normalized(model(xx)[0]*w,d)
        full=v@tt.T
        same=a@b.T
        q=(full/tau).masked_fill(F.one_hot(yy,len(t)).bool(),-torch.inf).softmax(1)
        p=(F.one_hot(yy,len(t)).to(d.dtype)-q)/(len(t)*counts[yy,None])
        pf=p*full; ps=p*same
        vd=v@d.T; td=tt@d.T
        ab=(a*(p@b)).sum(0)
        gf+=(a*((p@tt)@d.T-pf.sum(1,keepdim=True)*vd)).sum(0)
        gf+=(b*((p.T@v)@d.T-pf.sum(0)[:,None]*td)).sum(0)
        gs+=2*ab-(a*vd*ps.sum(1,keepdim=True)).sum(0)-(b*td*ps.sum(0)[:,None]).sum(0)
        jf+=2*sym(v.T@p@tt)-v.T@(pf.sum(1,keepdim=True)*v)-tt.T@(pf.sum(0)[:,None]*tt)
        js+=2*d.T@(ab[:,None]*d)-v.T@(ps.sum(1,keepdim=True)*v)-tt.T@(ps.sum(0)[:,None]*tt)
    return gs,gf,sym(jf-js),sym(jf)


def scale(r):
    return r/r.max().clamp_min(1e-12)


def response(gs,gf,alpha,target):
    r=gs.relu()*(gf>0) if target else gf.relu()
    return 1+alpha*scale(r)


def geometry(gb,gf,gamma,target):
    lam,u=torch.linalg.eigh(gb if target else gf)
    f=(u*(gf@u)).sum(0)
    r=lam.relu()*(f>0)
    return torch.eye(len(lam),device=u.device,dtype=u.dtype)+gamma*(u*scale(r))@u.T


class Calibrated(nn.Module):
    def __init__(self,base,w,h):
        super().__init__()
        self.base=base
        d=F.normalize(base.dictionary,dim=1)@h.T
        self.register_buffer("d",F.normalize(d,dim=1))
        self.register_buffer("w",w*d.norm(dim=1))

    def forward(self,x):
        a=self.base(x)[0]*self.w
        return a,a@self.d


def load_base(args,dataset,dim):
    paths=sorted((Path(args.baseline_root)/dataset).glob("seed_%d_*/V2-2.pt"%args.seed),reverse=True)
    for path in paths:
        # Only use locally generated, trusted V2 checkpoints.
        ck=torch.load(path,map_location=args.device,weights_only=False)
        old=ck.get("args",{})
        if any(old.get(k)!=getattr(args,k) for k in ("seed","backbone","concepts","rho","tau","epochs")):
            continue
        if ck.get("preserve")!=0 or ck.get("direct")!=0 or ck.get("rho")!=args.rho:
            continue
        m=AdaptiveSAE(dim,args.concepts,min(20,args.concepts),args.rho).to(args.device)
        m.load_state_dict(ck["model"])
        m.eval().requires_grad_(False)
        return m,path
    raise FileNotFoundError("Matching trusted V2-2 checkpoint not found for "+dataset)


def self_test():
    seed_all(1)
    m=AdaptiveSAE(8,32,8,.9).double()
    x=F.normalize(torch.randn(16,8,dtype=torch.double),dim=-1)
    t=F.normalize(torch.randn(4,8,dtype=torch.double),dim=-1)
    y=torch.arange(16)%4
    w=torch.ones(32,dtype=torch.double)
    gs,gf,gb,jf=sensitivities(m,x,y,t,w,16,.07)
    with torch.no_grad():
        d=F.normalize(m.dictionary,dim=1)
        a=m(x)[0]; b=m(t)[0]
        _,v=normalized(a,d); _,tt=normalized(b,d)
        q=((v@tt.T)/.07).masked_fill(F.one_hot(y,4).bool(),-torch.inf).softmax(1)
        p=(F.one_hot(y,4)-q)/16
    u=torch.zeros(32,dtype=torch.double,requires_grad=True)
    e=torch.zeros(8,8,dtype=torch.double,requires_grad=True)
    h=torch.eye(8,dtype=torch.double)+sym(e)
    dh=d@h.T
    aa,v=normalized(a*u.exp()*dh.norm(dim=1),F.normalize(dh,dim=1))
    bb,tt=normalized(b*u.exp()*dh.norm(dim=1),F.normalize(dh,dim=1))
    f=(p*(v@tt.T)).sum(); s=(p*(aa@bb.T)).sum()
    gfa,jfa=torch.autograd.grad(f,(u,e),retain_graph=True)
    gsa,jba=torch.autograd.grad(s,(u,e),retain_graph=True)
    for actual,expected in ((gf,gfa),(gs,gsa),(jf,jfa),(gb,jfa-jba)):
        torch.testing.assert_close(actual,expected,atol=1e-9,rtol=1e-7)
    print("Analytic sensitivity self-test passed",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--backbone",default="ViT-B/16")
    p.add_argument("--data_root",default=None)
    p.add_argument("--cache_dir",default="output/clip_failure_cache")
    p.add_argument("--rebuild_cache",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--train_batch",type=int,default=256)
    p.add_argument("--concepts",type=int,default=4096)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--rho",type=float,default=.9)
    p.add_argument("--tau",type=float,default=.07)
    p.add_argument("--alpha",type=float,default=.5)
    p.add_argument("--gamma",type=float,default=.5)
    p.add_argument("--baseline_root",default="output/latent_concept_v2")
    p.add_argument("--out",default="output/latent_concept_v6")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if min(args.alpha,args.gamma)<0 or args.tau<=0 or args.train_batch<=0:
        p.error("Invalid calibration parameters")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        seed_all(args.seed)
        cfg=config(dataset,args)
        data=features(DatasetManager(cfg),cfg,args)
        def get(k,dtype):
            return torch.as_tensor(data[k],dtype=dtype,device=args.device)
        x,y,test,ty,t=(get("train",torch.float32),get("train_y",torch.long),
                     get("test",torch.float32),get("test_y",torch.long),get("text",torch.float32))
        x,test,t=(F.normalize(v,dim=-1) for v in (x,test,t))
        if set(y.cpu().tolist())!=set(range(len(t))) or int(ty.min())<0 or int(ty.max())>=len(t):
            raise ValueError("Class label mismatch")
        m,path=load_base(args,dataset,x.shape[1])
        out=Path(args.out)/dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        (out/"config.json").write_text(json.dumps(dict(vars(args),dataset=dataset,baseline=str(path)),indent=2))
        one=x.new_ones(args.concepts)
        eye=torch.eye(x.shape[1],device=x.device)
        gs,gf,gb,jf=sensitivities(m,x,y,t,one,args.train_batch,args.tau)
        wf=response(gs,gf,args.alpha,False)
        ws=response(gs,gf,args.alpha,True)
        hf=geometry(gb,jf,args.gamma,False)
        hb=geometry(gb,jf,args.gamma,True)
        # Recompute rival weights and normalized responses after M2.
        _,_,gb2,jf2=sensitivities(m,x,y,t,ws,args.train_batch,args.tau)
        hb2=geometry(gb2,jf2,args.gamma,True)
        rows=[]
        for name,w,h in (("V6-A",one,eye),("V6-B",wf,eye),("V6-C",ws,eye),
                         ("V6-D",one,hf),("V6-E",one,hb),("V6-F",ws,hb2)):
            model=Calibrated(m,w,h).eval()
            row=evaluate(model,test,ty,t,out,name,args)
            row.update(weight_mean=float(w.mean()),weight_max=float(w.max()),
                       weight_active=float((w>1).float().mean()),
                       geometry_shift=float((h-eye).norm()))
            rows.append(row)
            torch.save(dict(w=w.cpu(),h=h.cpu(),baseline=str(path)),out/(name+".pt"))
            write_csv(out/"summary.csv",rows)
            (out/"summary.json").write_text(json.dumps(rows,indent=2))
            print(row,flush=True)
        print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
