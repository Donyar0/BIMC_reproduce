"""AREA-inspired task experts for Mini-FSCIL.
Reuse concept-suite LEARN_JOINT base checkpoint. At arrival only current
5-shot supports are used for gradient updates; old class banks are fixed.
Task-specific scores compete over all seen classes; no task ID at inference.
OT variant uses per-query atom transport, not AREA's original router.
"""
import argparse,copy,hashlib,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_clip_failure import config,DATASETS,write_csv
from eval_mini_fscil import BASE,ENDS,load_problem,evaluate_session,unit
from eval_attribute_foundation import dictionary
from eval_mini_fscil_concept_suite import aff,stats,pick,Rule,scores

METHODS=("EXP0","EXP1","EXP2","EXP3","EXP4","EXP5","EXP6","ORACLE_TASK")
TRAINED=("EXP1","EXP2","EXP3","EXP4","EXP5")

class ResidualExpert(nn.Module):
    """Frozen shared rule with task-specific corrections in logit space."""
    def __init__(self,base):
        super().__init__()
        self.base=copy.deepcopy(base).requires_grad_(False)
        self.atom_delta=nn.Linear(6,1)
        self.conf_delta=nn.Linear(7,1)
        self.mix_delta=nn.Parameter(torch.zeros(()))
        for layer in (self.atom_delta,self.conf_delta):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def forward(self,f):
        w,a,b=self.base(f)
        summary=torch.cat((f.mean(1),f[:,:,0].amax(1,keepdim=True)),1)
        w=2*torch.sigmoid(torch.logit((w/2).clamp(1e-5,1-1e-5))+self.atom_delta(f).squeeze(-1))
        a=torch.sigmoid(torch.logit(a.clamp(1e-5,1-1e-5))+self.conf_delta(summary).squeeze(-1))
        b=torch.sigmoid(torch.logit(b.clamp(1e-5,1-1e-5))+self.mix_delta)
        return w,a,b

def frozen(net):
    return copy.deepcopy(net).eval().requires_grad_(False)

def bank_for(S,A,T,TA,D,k):
    return pick(stats(S,A,T,TA,D),D,"LOCAL_PGA",k)

def load_base(root,ds,p,dh,args,device):
    candidates=[]
    for path in Path(root).glob(f"{ds}/seed_{args.seed}_*/metadata.json"):
        info=json.loads(path.read_text())
        if (info.get("complete") and info.get("split_hash")==p["split_hash"]
            and info.get("dictionary_hash")==dh and info.get("args",{}).get("k")==args.k
            and info.get("args",{}).get("steps")==args.base_steps
            and (path.parent/"models.pt").exists()):
            candidates.append(path.parent)
    if not candidates:raise RuntimeError("Run concept suite first with matching seed, k and base steps")
    path=sorted(candidates)[-1]
    net=Rule(True,True).to(device)
    net.load_state_dict(torch.load(path/"models.pt",map_location=device,weights_only=True)["LEARN_JOINT"])
    return frozen(net),path

def score_all(q,qa,banks,nets,shared=None):
    return torch.cat([scores(q,qa,b,"LEARN_JOINT",shared if shared is not None else n)
                      for b,n in zip(banks,nets)],1)

def fit_current(net,tag,old_banks,old_nets,S,A,T,TA,D,args,session):
    net.requires_grad_(True)
    if isinstance(net,ResidualExpert):net.base.requires_grad_(False)
    net.train()
    pars=[p for p in net.parameters() if p.requires_grad]
    anchor=[p.detach().clone() for p in pars]
    opt=torch.optim.AdamW(pars,lr=args.lr,weight_decay=.01)
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,7400,session]))
    y=torch.arange(len(S),device=D.device)+sum(len(b["native"]) for b in old_banks)
    logs=[]
    for step in range(1,args.inc_steps+1):
        # One held-out image from each new class; no self-inclusion.
        ix=[rng.permutation(len(x)) for x in S]
        ss=[x[i[1:]] for x,i in zip(S,ix)];aa=[x[i[1:]] for x,i in zip(A,ix)]
        q=torch.stack([x[i[0]] for x,i in zip(S,ix)])
        qa=torch.stack([x[i[0]] for x,i in zip(A,ix)])
        b=bank_for(ss,aa,T,TA,D,args.k)
        old=score_all(q,qa,old_banks,old_nets,net if tag=="EXP1" else None)
        cur=scores(q,qa,b,"LEARN_JOINT",net)
        s=torch.cat((old,cur),1)
        ce=F.cross_entropy(20*s,y)
        reg=sum((p-a).square().sum() for p,a in zip(pars,anchor))/sum(p.numel() for p in pars)
        loss=ce+.1*reg
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if not torch.isfinite(loss):raise ValueError("Nonfinite expert loss")
        if step==1 or step%50==0 or step==args.inc_steps:
            logs.append(dict(method=tag,session=session,step=step,loss=float(loss.detach()),
                ce=float(ce.detach()),accuracy=float(100*(s.argmax(1)==y).float().mean())))
    return frozen(net),logs

def task_atoms(bank,D,k):
    # Each stored task signature is a distribution over dictionary atoms,
    # independent of query and without retaining historical images.
    mass=D.new_zeros(len(D))
    mass.scatter_add_(0,bank["ix"].flatten(),bank["proto"].flatten().clamp_min(0))
    v,ix=mass.topk(k)
    return D[ix],v/v.sum().clamp_min(1e-8)

def sinkhorn_cost(cost,a,b,eps=.1,iters=30):
    # Batched log-domain balanced transport; no test-batch coupling.
    la=a.clamp_min(1e-12).log();lb=b.clamp_min(1e-12).log()
    K=-cost/eps
    u=torch.zeros_like(la);v=torch.zeros_like(lb)
    for _ in range(iters):
        u=la-torch.logsumexp(K+v[:,None,:],2)
        v=lb-torch.logsumexp(K+u[:,:,None],1)
    plan=(K+u[:,:,None]+v[:,None,:]).exp()
    return (plan*cost).sum((1,2))

def route(qa,D,banks,k):
    a,ix=qa.topk(k,dim=1);a=(a+1e-8)/(a+1e-8).sum(1,keepdim=True)
    x=D[ix];costs=[]
    for bank in banks:
        z,b=task_atoms(bank,D,k);b=(b+1e-8)/(b+1e-8).sum()
        c=(1-x@z.T).clamp(0,2)
        costs.append(sinkhorn_cost(c,a,b.expand(len(a),-1)))
    return torch.stack(costs,1)

@torch.no_grad()
def run(ds,args):
    start=time.monotonic();p=load_problem(ds,args);cfg=config(ds,args)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dh=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+json.dumps(words).encode()).hexdigest()
    D,mi,mt=[torch.as_tensor(v,device=args.device,dtype=torch.float32) for v in (D,mi,mt)]
    base,source=load_base(args.concept_root,ds,p,dh,args,D.device)
    S,Q,T=p["S"],p["Q"],p["T"]
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,args=vars(args),complete=False,split_hash=p["split_hash"],dictionary_hash=dh,
        source=str(source),note="Base LEARN_JOINT reused. EXP0 frozen, EXP1 shared continual update, EXP2 independent random init, EXP3 previous-task init, EXP4 base plus small residual, EXP5 nearest historical task init by native class-centroid cosine, EXP6 EXP4 with per-query semantic atom Sinkhorn cost penalty. ORACLE_TASK is privileged diagnostic only. Current support leave-one-out, old banks as negatives, no historical image replay. No AREA exact reproduction or official test.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    banks=[];experts={m:[] for m in TRAINED};shared=base
    rows=[];preds={};logs=[];routing=[];transfer=[]
    for session,end in enumerate(ENDS):
        lo=ENDS[session-1] if session else 0
        ss=S[lo:end];aa=[aff(x,D,mi) for x in ss];tt=T[lo:end];ta=aff(tt,D,mt)
        b=bank_for(ss,aa,tt,ta,D,args.k)
        if session==0:
            for m in TRAINED:experts[m].append(base)
        else:
            sim=torch.stack([(unit(b["native"].mean(0,keepdim=True))@unit(o["native"].mean(0,keepdim=True)).T).squeeze() for o in banks])
            nearest=int(sim.argmax())
            transfer.append(dict(session=session,source_task=nearest,similarity=float(sim[nearest])))
            initial={"EXP1":copy.deepcopy(shared),"EXP2":Rule(True,True).to(D.device),
                     "EXP3":copy.deepcopy(experts["EXP3"][-1]),"EXP4":ResidualExpert(base).to(D.device),
                     "EXP5":copy.deepcopy(experts["EXP5"][nearest])}
            for m in TRAINED:
                with torch.enable_grad():
                    net,ll=fit_current(initial[m],m,banks,experts[m],ss,aa,tt,ta,D,args,session)
                experts[m].append(net);logs.extend(ll)
                if m=="EXP1":shared=net
        banks.append(b)
        q=torch.cat(Q[:end]);qa=aff(q,D,mi)
        y=np.repeat(np.arange(end),[len(x) for x in Q[:end]])
        task=np.searchsorted(ENDS,y,side="right")
        taskcols=torch.as_tensor(np.searchsorted(ENDS,np.arange(end),side="right"),device=D.device)
        cost=torch.cat([route(x,D,banks,args.ot_k) for x in qa.split(args.chunk)])
        route_pred=cost.argmin(1).cpu().numpy()
        routing.append(dict(session=session,ot_task_accuracy=float(100*(route_pred==task).mean())))
        result={"EXP0":score_all(q,qa,banks,[base]*len(banks)),
                "EXP1":score_all(q,qa,banks,experts["EXP1"],shared)}
        for m in TRAINED[1:]:result[m]=score_all(q,qa,banks,experts[m])
        # Fixed routing strength, not tuned on query outcomes. Scores remain
        # comparable across all tasks, no hard top-task exclusion.
        result["EXP6"]=result["EXP4"]-args.ot_weight*(cost[:,taskcols]-cost.min(1,keepdim=True).values)
        mask=torch.as_tensor(task,device=D.device)[:,None]!=taskcols[None,:]
        result["ORACLE_TASK"]=result["EXP4"].masked_fill(mask,-1e6)
        for m in METHODS:
            rr,pr=evaluate_session(result[m].cpu().numpy(),y,end,m,session)
            rows.extend(rr);preds[f"{m}_s{session}"]=pr
        preds[f"y_s{session}"]=y
        print(ds,session,{r["method"]:round(r["accuracy"],3) for r in rows if r["session"]==session and r["group"]=="all"},flush=True)
        write_csv(out/"session.csv",rows);write_csv(out/"training.csv",logs)
        write_csv(out/"routing.csv",routing);write_csv(out/"transfer.csv",transfer)
    summary=[]
    for m in METHODS:
        a=[r["accuracy"] for r in rows if r["method"]==m and r["group"]=="all"]
        summary.append(dict(dataset=ds,method=m,seed=args.seed,avg=float(np.mean(a)),final=a[-1],
            session_acc=json.dumps(a),split_hash=p["split_hash"],privileged=m=="ORACLE_TASK"))
    write_csv(out/"summary.csv",summary)
    np.savez_compressed(out/"predictions.npz",**preds)
    torch.save({m:[n.state_dict() for n in ns] for m,ns in experts.items()},out/"experts.pt")
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    return summary

def self_test():
    torch.manual_seed(1)
    d=12;D=unit(torch.randn(80,d));mu=torch.zeros(d)
    T=unit(torch.randn(10,d));S=[unit(T[c]+.4*torch.randn(5,d)) for c in range(10)]
    A=[aff(x,D,mu) for x in S];TA=aff(T,D,mu)
    b=bank_for(S[:5],A[:5],T[:5],TA[:5],D,16)
    net=Rule(True,True);r=ResidualExpert(net)
    q=S[0];qa=A[0]
    torch.testing.assert_close(scores(q,qa,b,"LEARN_JOINT",net),scores(q,qa,b,"LEARN_JOINT",r),atol=1e-6,rtol=1e-6)
    from types import SimpleNamespace
    args=SimpleNamespace(lr=.001,seed=1,inc_steps=2,k=16)
    old=frozen(net);snapshot=copy.deepcopy(old.state_dict())
    new,logs=fit_current(r,"EXP4",[b],[old],S[5:],A[5:],T[5:],TA[5:],D,args,1)
    for key,v in snapshot.items():torch.testing.assert_close(old.state_dict()[key],v)
    for key,v in net.state_dict().items():torch.testing.assert_close(new.base.state_dict()[key],v)
    z=route(qa,D,[b],8);assert z.shape==(5,1) and torch.isfinite(z).all()
    torch.testing.assert_close(z[:1],route(qa[:1],D,[b],8),atol=1e-6,rtol=1e-6)
    print("Residual initialization / old expert immutability / current-only update / independent OT PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--base-steps",type=int,default=1800)
    p.add_argument("--inc-steps",type=int,default=200);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--vocab-size",type=int,default=10000);p.add_argument("--k",type=int,default=128)
    p.add_argument("--ot-k",type=int,default=16);p.add_argument("--ot-weight",type=float,default=.2)
    p.add_argument("--chunk",type=int,default=64)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--attribute-cache",default="output/attribute_foundation_cache")
    p.add_argument("--concept-root",default="output/mini_fscil_concept_suite")
    p.add_argument("--output",default="output/mini_fscil_experts")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if min(a.inc_steps,a.base_steps,a.k,a.ot_k,a.chunk,a.lr)<=0 or a.ot_k>a.k or a.k>a.vocab_size or a.ot_weight<0:p.error("Invalid settings")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if a.dataset=="all" else [a.dataset]:rows.extend(run(ds,a))
        write_csv(Path(a.output)/f"summary_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv",rows)
