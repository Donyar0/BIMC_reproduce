"""V4: tied latent-concept encoder and one guarded geometric correction.
Full-data closed-set classification; no incremental simulation.
A loads archived V2-2 if available; B tied; C tied+correction; D untied+correction.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_latent_concept_v2 import AdaptiveSAE, capacity
from eval_latent_concept_classification import seed_all, evaluate
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


class GeometrySAE(AdaptiveSAE):
    def __init__(self, dim, concepts, rho, tied=False, correction=False):
        super().__init__(dim, concepts, min(20, concepts), rho)
        self.tied = tied
        self.correction = correction
        if tied:
            # Reuse the original bias and dictionary initialization.
            self.encoder.weight.requires_grad_(False)

    def select(self, h):
        v, i = h.sort(dim=-1, descending=True)
        keep = (v.cumsum(-1)-v) < self.rho*v.sum(-1,keepdim=True)
        return torch.zeros_like(h).scatter(-1,i,v*keep)

    def details(self, x):
        d = F.normalize(self.dictionary, dim=1)
        raw = F.linear(x,d,self.encoder.bias) if self.tied else self.encoder(x)
        h = raw.relu()
        v,i = raw.max(-1,keepdim=True)
        fallback = torch.zeros_like(h).scatter(-1,i,F.softplus(v))
        h = torch.where(h.amax(-1,keepdim=True)>0,h,fallback)
        a0 = self.select(h)
        z0 = a0 @ d
        if not self.correction:
            return a0,z0,z0,z0,torch.zeros(len(x),device=x.device,dtype=torch.bool)
        # For G = D D^T in row-dictionary notation, lambda_max(G)
        # equals lambda_max(D^T D). The maximum absolute row sum of
        # the smaller feature-space Gram is a certified upper bound.
        # Detached to avoid optimizing the step-size bound itself.
        with torch.no_grad():
            L = (d.T @ d).abs().sum(-1).max().clamp_min(1e-8)
            eta = 1.0 / L
        candidate = self.select((a0 + eta*((x-z0) @ d.T)).relu())
        z1 = candidate @ d
        # Adaptive selection is not a convex projection; reject any
        # candidate that worsens Euclidean reconstruction or is zero.
        err0 = (x-z0).square().sum(-1)
        err1 = (x-z1).square().sum(-1)
        accept = (err1 <= err0) & candidate.gt(0).any(-1) & (z1.norm(dim=-1)>1e-12)
        a = torch.where(accept[:,None],candidate,a0)
        z = torch.where(accept[:,None],z1,z0)
        return a,z,z0,z1,accept

    def forward(self,x):
        a,z,_,_,_=self.details(x)
        return a,z


def train(x,y,t,args,out,name,tied,correction):
    seed_all(args.seed)
    model=GeometrySAE(x.shape[1],args.concepts,args.rho,tied,correction).to(x.device)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                          lr=args.lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    hist=[]
    for epoch in range(args.epochs):
        model.train()
        total=np.zeros(3)
        for idx in torch.randperm(len(x),device=x.device).split(args.train_batch):
            _,v=model(x[idx]); _,w=model(t)
            rec=((v-x[idx]).square().sum(-1).mean()+(w-t).square().sum(-1).mean())/2
            ce=F.cross_entropy((F.normalize(v,dim=-1)@F.normalize(w,dim=-1).T)/args.tau,y[idx])
            loss=rec+args.cls_weight*ce
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss: "+name)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=np.array([loss.item(),rec.item(),ce.item()])*len(idx)
        sched.step()
        row=dict(zip(("loss","rec","ce"),(total/len(x)).tolist()))
        row["epoch"]=epoch+1
        hist.append(row)
        print(name,row,flush=True)
    write_csv(out/(name+"_train.csv"),hist)
    torch.save(dict(model=model.state_dict(),tied=tied,correction=correction,args=vars(args)),out/(name+".pt"))
    return model.eval()


@torch.no_grad()
def diagnostics(model,x,t,batch):
    result={}
    if not model.tied:
        alignment=F.cosine_similarity(model.encoder.weight,model.dictionary,dim=-1)
        result.update(encoder_dictionary_cos_mean=float(alignment.mean()),
                      encoder_dictionary_cos_median=float(alignment.median()),
                      encoder_dictionary_cos_negative=float((alignment<0).float().mean()))
    for prefix,data in (("visual",x),("text",t)):
        sums=np.zeros(5)
        for xx in data.split(batch):
            _,z,z0,z1,ok=model.details(xx)
            e0=(xx-z0).square().sum(-1)
            e1=(xx-z1).square().sum(-1)
            e=(xx-z).square().sum(-1)
            sums+=np.array([e0.sum().item(),e1.sum().item(),e.sum().item(),
                            ok.sum().item(),(e>e0+1e-6).sum().item()])
        for key,val in zip(("initial_rec","candidate_rec","final_rec","accept_rate","worse_rate"),sums/len(data)):
            result[prefix+"_"+key]=float(val)
    return result


def baseline(x,y,t,args,out,dataset):
    # Reuse only checkpoints with matching training configuration.
    paths=sorted((Path(args.baseline_root)/dataset).glob("seed_%d_*/V2-2.pt"%args.seed),reverse=True)
    keys=("seed","concepts","rho","epochs","lr","tau","cls_weight","backbone","train_batch")
    for path in paths:
        ck=torch.load(path,map_location=x.device,weights_only=True)
        old=ck.get("args",{})
        if any(old.get(k)!=getattr(args,k) for k in keys):
            continue
        model=GeometrySAE(x.shape[1],args.concepts,args.rho).to(x.device)
        model.load_state_dict(ck["model"])
        print("V4-A reused:",path,flush=True)
        (out/"baseline_source.txt").write_text(str(path))
        return model.eval()
    print("Matching V2-2 checkpoint absent; retraining baseline",flush=True)
    return train(x,y,t,args,out,"V4-A",False,False)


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
    p.add_argument("--lr",type=float,default=5e-4)
    p.add_argument("--tau",type=float,default=.07)
    p.add_argument("--cls_weight",type=float,default=1.)
    p.add_argument("--rho",type=float,default=.9)
    p.add_argument("--baseline_root",default="output/latent_concept_v2")
    p.add_argument("--out",default="output/latent_concept_v4")
    args=p.parse_args()
    if not (args.concepts>0 and args.epochs>0 and args.train_batch>0 and 0<args.rho<=1 and args.tau>0 and args.lr>0):
        p.error("Invalid parameters")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        seed_all(args.seed)
        cfg=config(dataset,args)
        data=features(DatasetManager(cfg),cfg,args)
        def get(key,dtype):
            return torch.as_tensor(data[key],dtype=dtype,device=args.device)
        x,y,test,ty,t=(get("train",torch.float32),get("train_y",torch.long),
                     get("test",torch.float32),get("test_y",torch.long),get("text",torch.float32))
        x,test,t=(F.normalize(v,dim=-1) for v in (x,test,t))
        if set(y.cpu().tolist())!=set(range(len(t))) or int(ty.min())<0 or int(ty.max())>=len(t):
            raise ValueError("Class label mismatch")
        out=Path(args.out)/dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        (out/"config.json").write_text(json.dumps(dict(vars(args),dataset=dataset),indent=2))
        rows=[]
        for name,tied,correction in (("V4-A",False,False),("V4-B",True,False),
                                     ("V4-C",True,True),("V4-D",False,True)):
            model=baseline(x,y,t,args,out,dataset) if name=="V4-A" else train(x,y,t,args,out,name,tied,correction)
            row=evaluate(model,test,ty,t,out,name,args)
            row.update(diagnostics(model,test,t,args.train_batch))
            vc,tc=capacity(model,x,t,args.train_batch)
            row.update(train_visual_active=vc,train_text_active=tc)
            rows.append(row)
            write_csv(out/"summary.csv",rows)
            (out/"summary.json").write_text(json.dumps(rows,indent=2))
            print(row,flush=True)
            del model
        print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
