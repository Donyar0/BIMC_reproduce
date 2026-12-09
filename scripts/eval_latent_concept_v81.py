"""V8.1: final coverage test for frozen single-atom completion.
Same V8 candidate statistics and analytic step; remove train-accuracy gate.
Compare unconditional top-ranked completion and CE-only acceptance.
No test-based selection or additional training.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from eval_latent_concept_v6 import load_base, normalized
from eval_latent_concept_v7 import angles, evaluate_all
from eval_latent_concept_classification import seed_all
from eval_clip_failure import config, features, DATASETS, write_csv
from datasets.data_manager import DatasetManager


@torch.no_grad()
def collect(model,x,y,t,batch):
    d=F.normalize(model.dictionary,dim=1)
    b,tt=normalized(model(t)[0],d)
    codes=[]; visual=[]
    for xx in x.split(batch):
        a,v=normalized(model(xx)[0],d)
        codes.append(a.cpu()); visual.append(v.cpu())
    return d,b,tt,torch.cat(codes),torch.cat(visual)


def analytic_step(A,L,rho,angle,cap):
    # Maximize (A+eta*L)/sqrt(1+2*rho*eta+eta^2)
    # on the bounded positive ray. Compare endpoints and interior maximum.
    tangent=(1-rho.square()).clamp_min(0).sqrt()
    den=tangent-np.tan(angle)*rho
    upper=torch.where(den>1e-12,np.tan(angle)/den.clamp_min(1e-12),
                      torch.full_like(den,cap)).clamp(0,cap)
    upper=torch.where(tangent>1e-6,upper,torch.zeros_like(upper))
    n=L-A*rho; m=A-L*rho
    interior=torch.where((n>0)&(m>0),n/m.clamp_min(1e-12),upper)
    interior=torch.minimum(interior,upper)
    candidates=torch.stack((torch.zeros_like(upper),interior,upper),dim=-1)
    vals=(A+L[...,None]*candidates)/(
        1+2*rho[...,None]*candidates+candidates.square()).clamp_min(1e-12).sqrt()
    best=vals.argmax(-1,keepdim=True)
    return candidates.gather(-1,best).squeeze(-1)


@torch.no_grad()
def class_statistics(a,v,y,d,b,tt,args):
    # Use equal class weights, including the negative mixture.
    c=len(b); device=d.device
    y=y.cpu()
    counts=torch.bincount(y,minlength=c).to(device=device,dtype=d.dtype)
    means=d.new_zeros(c,d.shape[0])
    meansv=d.new_zeros(c,d.shape[1])
    for aa,vv,yy in zip(a.split(args.train_batch),v.split(args.train_batch),y.split(args.train_batch)):
        yy=yy.to(device)
        means.index_add_(0,yy,aa.to(device))
        meansv.index_add_(0,yy,vv.to(device))
    means/=counts[:,None]
    meansv/=counts[:,None]
    q=(c*means-means.sum(0))/(c-1)
    qv=(c*meansv-meansv.sum(0))/(c-1)
    # Store three sets of classwise first/second moments. Full tangent
    # variance is computed via feature-space class second moments below.
    direct=q
    indirect=qv@d.T-q
    rho=tt@d.T
    A=(qv*tt).sum(1)
    L=qv@d.T
    gain=L-A[:,None]*rho
    va=d.new_zeros(c,d.shape[0]); vb=va.clone()
    cov=d.new_zeros(c,d.shape[1],d.shape[1])
    for aa,vv,yy in zip(a.split(args.train_batch),v.split(args.train_batch),y.split(args.train_batch)):
        aa=aa.to(device); vv=vv.to(device); yy=yy.to(device)
        h=vv@d.T-aa
        va.index_add_(0,yy,aa.square())
        vb.index_add_(0,yy,h.square())
    for k in range(c):
        z=v[y==k].to(device)
        cov[k]=z.T@z/len(z)
    va/=counts[:,None]; vb/=counts[:,None]
    def pooled_var(mu,second):
        negmu=(mu.sum(0)-mu)/(c-1)
        negsecond=(second.sum(0)-second)/(c-1)
        return (second-mu.square()).clamp_min(0)+(negsecond-negmu.square()).clamp_min(0)
    vs=pooled_var(means,va)
    vh=pooled_var(meansv@d.T-means,vb)
    vf=torch.empty_like(vs)
    total=cov.sum(0)
    for k in range(c):
        tangent=d-rho[k,:,None]*tt[k]
        negmu=(meansv.sum(0)-meansv[k])/(c-1)
        pos=(tangent@cov[k]*tangent).sum(1)-(tangent@meansv[k]).square()
        neg=(tangent@((total-cov[k])/(c-1))*tangent).sum(1)-(tangent@negmu).square()
        vf[k]=pos.clamp_min(0)+neg.clamp_min(0)
    # Fixed variance floor, common across all standardized candidate scores.
    floor=args.var_floor
    rs=direct/(vs+floor).sqrt()
    rb=indirect/(vh+floor).sqrt()
    rf=gain/(vf+floor).sqrt()
    return qv,A,L,rho,gain,rs,rb,rf,direct,indirect


@torch.no_grad()
def propose(b,tt,d,stats,args,mode):
    qv,A,L,rho,gain,rs,rb,rf,direct,indirect=stats
    angle=np.deg2rad(args.angle_deg)
    result=b.clone()
    records=[]
    for c in range(len(b)):
        valid=(b[c]==0)&(gain[c]>0)&((1-rho[c].square())>1e-8)
        if mode=="C":
            score=rs[c]; valid=valid&(direct[c]>0)
        elif mode=="D":
            score=rb[c]; valid=valid&(indirect[c]>0)
        elif mode=="E":
            score=rf[c]
        else:
            # Union of the two evidence sources, same total candidate budget.
            # Half from each, fill duplicate/missing slots by alternating ranks.
            score=None
        if score is not None:
            ranked=score.masked_fill(~valid,-torch.inf).argsort(descending=True)
            cand=[int(j) for j in ranked[:args.candidates] if bool(valid[j])]
        else:
            ss=rs[c].masked_fill(~(valid&(direct[c]>0)),-torch.inf)
            bb=rb[c].masked_fill(~(valid&(indirect[c]>0)),-torch.inf)
            cand=[]
            for j,k in zip(ss.argsort(descending=True)[:args.candidates],
                           bb.argsort(descending=True)[:args.candidates]):
                for i,sc in ((int(j),ss),(int(k),bb)):
                    if len(cand)<args.candidates and i not in cand and bool(torch.isfinite(sc[i])):
                        cand.append(i)
        records.append(cand)
    return result,records


@torch.no_grad()
def accept_candidates(b,tt,d,v,y,stats,candidates,args,policy):
    # Record outcomes even when no candidate is accepted.
    dev=d.device
    vv=v.to(dev); yy=y.to(dev)
    score=vv@tt.T
    c=len(b)
    counts=torch.bincount(yy,minlength=c)
    weights=1/(c*counts[yy].to(vv.dtype))
    labels=torch.arange(len(yy),device=dev)
    result=b.clone(); text=tt.clone()
    qv,A,L,rho,gain,*_=stats
    records=[]
    rejected=dict(zero_step=0,negative_ce=0,nonpositive_net=0,examined=0)
    for k,cand in enumerate(candidates):
        old=score[:,k].clone()
        rival=score.clone()
        rival[:,k]=-torch.inf
        other,other_idx=rival.max(1)
        oldpred=torch.where((old>other)|((old==other)&(k<other_idx)),k,other_idx)
        oldok=oldpred.eq(yy)
        # Other-class logsumexp is fixed for all candidates at this step.
        rest=torch.logsumexp(rival/args.tau,dim=1)
        oldz=torch.logaddexp(rest,old/args.tau)
        best=None
        for j in cand:
            eta=analytic_step(A[k],L[k,j:j+1],rho[k,j:j+1],
                              np.deg2rad(args.angle_deg),args.eta_cap)[0]
            if float(eta)<=1e-9:
                rejected["zero_step"]+=1
                continue
            rejected["examined"]+=1
            new=F.normalize(text[k]+eta*d[j],dim=0)
            ns=vv@new
            pred=torch.where((ns>other)|((ns==other)&(k<other_idx)),k,other_idx)
            ok=pred.eq(yy)
            net=int(ok.sum()-oldok.sum())
            ce_gain=float((weights*(oldz-torch.logaddexp(rest,ns/args.tau)
                       +(yy==k)*(ns-old)/args.tau)).sum())
            rejected["negative_ce"]+=int(ce_gain<0)
            rejected["nonpositive_net"]+=int(net<=0)
            if policy=="top":
                best=((net,ce_gain),j,eta,new,ns)
                break
            if ce_gain>0 and (best is None or ce_gain>best[0][1]):
                best=((net,ce_gain),j,eta,new,ns)
        if best is not None:
            (net,cg),j,eta,new,ns=best
            result[k,j]+=eta
            text[k]=new
            score[:,k]=ns
            records.append(dict(cls=k,atom=j,eta=float(eta),net_train=net,ce_gain=cg,
                                direct=float(stats[-2][k,j]),bridge=float(stats[-1][k,j])))
    return result,records,rejected


@torch.no_grad()
def feature_control(tt,qv,v,y,args,policy):
    # Ordinary class-contrast feature calibration, same angle budget and
    # same in-sample acceptance criterion, but no latent atom restriction.
    vv=v.to(tt.device); yy=y.to(tt.device)
    score=vv@tt.T; text=tt.clone()
    counts=torch.bincount(yy,minlength=len(tt))
    weights=1/(len(tt)*counts[yy].to(vv.dtype))
    ang=np.deg2rad(args.angle_deg)
    records=[]
    for k in range(len(tt)):
        old=score[:,k].clone()
        direction=qv[k]-(qv[k]*tt[k]).sum()*tt[k]
        if float(direction.norm())<=1e-12: continue
        opt_angle=torch.atan2(direction.norm(),(qv[k]*tt[k]).sum())
        theta=min(ang,float(opt_angle))
        new=F.normalize(tt[k]*np.cos(theta)+F.normalize(direction,dim=0)*np.sin(theta),dim=0)
        ns=vv@new
        oldok=score.argmax(1).eq(yy)
        oldce=F.cross_entropy(score/args.tau,yy,reduction="none")
        score[:,k]=ns
        net=int(score.argmax(1).eq(yy).sum()-oldok.sum())
        cg=float((weights*(oldce-F.cross_entropy(score/args.tau,yy,reduction="none"))).sum())
        if policy=="top" or cg>0:
            text[k]=new
            records.append(dict(cls=k,net_train=net,ce_gain=cg,angle_deg=theta*180/np.pi))
        else:
            score[:,k]=old
    return text,records


def self_test():
    A=torch.tensor(.3,dtype=torch.double)
    L=torch.tensor([.35,.1,.5],dtype=torch.double)
    rho=torch.tensor([.6,.2,-.3],dtype=torch.double)
    eta=analytic_step(A,L,rho,.1,.5)
    grid=torch.linspace(0,.5,10001,dtype=torch.double)
    for i in range(len(L)):
        f=(A+grid*L[i])/(1+2*rho[i]*grid+grid.square()).sqrt()
        ang=torch.atan2(grid*(1-rho[i]**2).sqrt(),1+grid*rho[i])
        best=f[ang<=.1].max()
        val=(A+eta[i]*L[i])/(1+2*rho[i]*eta[i]+eta[i]**2).sqrt()
        assert val>=best-1e-7
        assert torch.atan2(eta[i]*(1-rho[i]**2).sqrt(),1+eta[i]*rho[i])<=.1000001
    print("V8 analytic completion self-test passed",flush=True)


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
    p.add_argument("--angle_deg",type=float,default=3.)
    p.add_argument("--eta_cap",type=float,default=.5)
    p.add_argument("--var_floor",type=float,default=1e-6)
    p.add_argument("--candidates",type=int,default=8)
    p.add_argument("--baseline_root",default="output/latent_concept_v2")
    p.add_argument("--out",default="output/latent_concept_v81")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if not (0<args.angle_deg<45 and args.eta_cap>0 and args.var_floor>0
            and args.candidates>0 and args.tau>0):
        p.error("Invalid parameters")
    for dataset in DATASETS if args.dataset=="all" else (args.dataset,):
        seed_all(args.seed)
        cfg=config(dataset,args)
        data=features(DatasetManager(cfg),cfg,args)
        def get(k,dtype): return torch.as_tensor(data[k],dtype=dtype,device=args.device)
        x,y,test,ty,t=(get("train",torch.float32),get("train_y",torch.long),
                      get("test",torch.float32),get("test_y",torch.long),get("text",torch.float32))
        x,test,t=(F.normalize(z,dim=-1) for z in (x,test,t))
        if set(y.cpu().tolist())!=set(range(len(t))) or int(ty.min())<0 or int(ty.max())>=len(t):
            raise ValueError("Class label mismatch")
        model,path=load_base(args,dataset,x.shape[1])
        out=Path(args.out)/dataset/("seed_%d_"%args.seed+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        (out/"config.json").write_text(json.dumps(dict(vars(args),dataset=dataset,baseline=str(path)),indent=2))
        d,b,tt,a,v=collect(model,x,y,t,args.train_batch)
        stats=class_statistics(a,v,y,d,b,tt,args)
        del a
        variants={"V7-A":(b,tt)}
        # Reuse V7 score evaluator (its internal baseline key is V7-A).
        # Rename results immediately after evaluation below.
        train_v=v.to(d.device)
        train_y=y.to(d.device)
        train_full=train_v@tt.T
        logs={"baseline_train_accuracy":float(train_full.argmax(1).eq(train_y).float().mean()*100),
              "baseline_train_count":len(y)}
        print(dataset,"baseline train accuracy",logs["baseline_train_accuracy"],flush=True)
        del train_full
        for policy in ("top","ce"):
            tc,records=feature_control(tt,stats[0],v,y,args,policy)
            name="V81-B-"+policy
            variants[name]=(None,tc)
            logs[name]=dict(accepted=records)
            for mode in "CDEF":
                _,cand=propose(b,tt,d,stats,args,mode)
                bc,records,rejected=accept_candidates(b,tt,d,v,y,stats,cand,args,policy)
                assert (bc>=b).all() and ((bc>b).sum(1)<=1).all()
                assert (angles(tt,normalized(bc,d)[1])<=np.deg2rad(args.angle_deg)+1e-5).all()
                name="V81-"+mode+"-"+policy
                variants[name]=(bc,None)
                logs[name]=dict(candidates=cand,accepted=records,diagnostics=rejected)
                print(dataset,name,"accepted classes",len(records),rejected,flush=True)
        for name,(bc,tc) in variants.items():
            text=normalized(bc,d)[1] if bc is not None else tc
            logs.setdefault(name,{})["train_accuracy"]=float((train_v@text.T).argmax(1).eq(train_y).float().mean()*100)
        (out/"completion.json").write_text(json.dumps(logs,indent=2))
        evaluate_all(model,test,ty,t,d,b,tt,variants,out,args)
        rows=json.loads((out/"summary.json").read_text())
        rows[0]["method"]="V81-A"
        write_csv(out/"summary.csv",rows)
        (out/"summary.json").write_text(json.dumps(rows,indent=2))
        (out/"V7-A_scores.npz").rename(out/"V81-A_scores.npz")
        saved=torch.load(out/"calibrations.pt",map_location="cpu",weights_only=False)
        saved["V81-A"]=saved.pop("V7-A")
        torch.save(saved,out/"calibrations.pt")
        print("Saved:",out,flush=True)


if __name__=="__main__":
    main()
