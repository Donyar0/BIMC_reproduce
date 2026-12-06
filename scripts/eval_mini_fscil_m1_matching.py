"""Mini-FSCIL M1: anchored, learnable image/text concept matching.
Fixed original SpLiCE vocabulary; no sparse reconstruction or new dictionary.
Base-only episodic training, disjoint supports/queries, frozen after base.
No official test scoring, historical replay, M2 or M3.
"""
import argparse, hashlib, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from eval_clip_failure import config, DATASETS, write_csv
from eval_mini_fscil import BASE, ENDS, load_problem, evaluate_session, unit
from eval_attribute_foundation import dictionary

METHODS=("TEXT","VISUAL","NATIVE_FIXED","CONCEPT_FIXED","NATIVE_LEARN","CONCEPT_LEARN","CONCEPT_ALIGN")

class Matcher(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.v=nn.Linear(d,d,bias=False)
        self.t=nn.Linear(d,d,bias=False)
        nn.init.zeros_(self.v.weight);nn.init.zeros_(self.t.weight)
    def forward(self,x,modality):
        return unit(x+(self.v(x) if modality=="v" else self.t(x)))

def code(x,D,mean):
    # Positive affinity to fixed unit semantic atoms, not sparse coefficients.
    # No per-class learned concept identity or learned vocabulary.
    a=(unit(x-mean)@D.T).clamp_min(0)
    return F.normalize(a,dim=-1)

def representation(x,modality,net,D,mi,mt,concept):
    z=x if net is None else net(x,modality)
    if not concept:return z
    a=code(z,D,mi if modality=="v" else mt)
    # Concatenated evidence; norm fixes relative contribution by construction.
    # Raw native input is preserved exactly before final normalization.
    return unit(torch.cat((x,a),dim=-1))

def prototype(v,t):
    return unit(unit(v)+unit(t))

def loss_parts(q,s,t,y,net,D,mi,mt,concept,align):
    zq=representation(q,"v",net,D,mi,mt,concept)
    zs=representation(s.flatten(0,1),"v",net,D,mi,mt,concept).reshape(s.shape[0],s.shape[1],-1)
    zt=representation(t,"t",net,D,mi,mt,concept)
    p=prototype(zs.mean(1),zt)
    scores=zq@p.T
    ce=F.cross_entropy(20*scores,y)
    # Same native feature displacement penalty in every learned arm.
    v=net(q,"v");u=net(t,"t")
    drift=((v-q).square().sum(1).mean()+(u-t).square().sum(1).mean())/2
    anchor=q.new_zeros(());match=q.new_zeros(())
    if concept:
        aq=code(v,D,mi);at=code(u,D,mt)
        av=code(net(s.flatten(0,1),"v"),D,mi).reshape(s.shape[0],s.shape[1],-1)
        # Preserve fixed semantic readout; prevents unconstrained relabeling,
        # but is not ground-truth concept annotation.
        anchor=((aq-code(q,D,mi)).square().sum(1).mean()+
                (at-code(t,D,mt)).square().sum(1).mean())/2
        if align:
            # Class-level cross-modal alignment, not identical per-image codes.
            # Contrast against all other episode classes, both directions.
            m=F.normalize(av.mean(1),dim=1)@at.T
            ids=torch.arange(len(t),device=t.device)
            match=(F.cross_entropy(20*m,ids)+F.cross_entropy(20*m.T,ids))/2
    loss=ce+.1*drift+.1*anchor+(.25*match if align else 0.)
    return loss,ce,drift,anchor,match,scores

def train(S,T,D,mi,mt,args):
    d=T.shape[-1]
    models={m:Matcher(d).to(T.device) for m in METHODS[4:]}
    opts={m:torch.optim.AdamW(n.parameters(),lr=args.lr,weight_decay=.01) for m,n in models.items()}
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,7204]))
    logs=[]
    for step in range(1,args.steps+1):
        # Same random 5-shot or abundant support episode for all arms.
        # All episode classes are actual Mini-FSCIL base classes.
        # No validation query or future class enters the optimizer.
        classes=rng.choice(BASE,10,replace=False)
        shot=5 if step%2 else min(15,min(len(S[c])-5 for c in classes))
        ix=[rng.choice(len(S[c]),shot+5,replace=False) for c in classes]
        s=torch.stack([S[c][i[:shot]] for c,i in zip(classes,ix)])
        q=torch.cat([S[c][i[shot:]] for c,i in zip(classes,ix)])
        t=T[classes];y=torch.arange(len(classes),device=T.device).repeat_interleave(5)
        for m,net in models.items():
            parts=loss_parts(q,s,t,y,net,D,mi,mt,m!="NATIVE_LEARN",m=="CONCEPT_ALIGN")
            loss,ce,drift,anchor,match,scores=parts
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
            opt=opts[m];opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step==1 or step%50==0 or step==args.steps:
                logs.append(dict(method=m,step=step,shot=shot,loss=float(loss.detach()),
                    ce=float(ce.detach()),drift=float(drift.detach()),anchor=float(anchor.detach()),
                    match=float(match.detach()),accuracy=float(100*(scores.argmax(1)==y).float().mean())))
        if step%100==0 or step==args.steps:print("training",step,args.steps,flush=True)
    return models,logs

@torch.no_grad()
def run(ds,args):
    start=time.monotonic();p=load_problem(ds,args)
    cfg=config(ds,args)
    D,mi,mt,words=dictionary(cfg,args,Path(args.attribute_cache))
    dh=hashlib.sha256(D.tobytes()+mi.tobytes()+mt.tobytes()+json.dumps(words).encode()).hexdigest()
    D,mi,mt=[torch.as_tensor(v,device=args.device,dtype=torch.float32) for v in (D,mi,mt)]
    S,Q,T=p["S"],p["Q"],p["T"]
    out=Path(args.output)/ds/f"seed_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    meta=dict(dataset=ds,args=vars(args),complete=False,split_hash=p["split_hash"],
        fingerprint=p["fingerprint"],dictionary_hash=dh,classes=p["classes"].tolist(),
        note="Direct positive affinities to frozen original SpLiCE atoms, not LASSO or validated concept labels. Concatenated native and concept evidence with unit blocks. Shared fixed classifier construction via normalized visual/text class prototype. Matched learned native control uses two identical-size maps. Base-only episodes alternate uniform 5/15-shot (not actual mixed-old-new training). Concept alignment and anchor are exploratory fixed losses. No J1 reproduction, M2 or M3. Official test not scored.")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    # Explicitly re-enable gradient for base fitting inside inference workflow.
    with torch.enable_grad():models,logs=train(S[:BASE],T[:BASE],D,mi,mt,args)
    torch.save({m:n.state_dict() for m,n in models.items()},out/"models.pt")
    write_csv(out/"training.csv",logs)
    bank={m:[] for m in METHODS};rows=[];preds={};diag=[]
    for session,end in enumerate(ENDS):
        lo=ENDS[session-1] if session else 0
        q=torch.cat(Q[:end]);y=np.repeat(np.arange(end),[len(x) for x in Q[:end]])
        for m in METHODS:
            net=models.get(m);concept=m.startswith("CONCEPT")
            if m=="TEXT":new=T[lo:end];zq=q
            elif m=="VISUAL":new=torch.stack([unit(x.mean(0,keepdim=True))[0] for x in S[lo:end]]);zq=q
            else:
                vp=torch.stack([representation(x,"v",net,D,mi,mt,concept).mean(0) for x in S[lo:end]])
                tp=representation(T[lo:end],"t",net,D,mi,mt,concept)
                new=prototype(vp,tp)
                zq=torch.cat([representation(x,"v",net,D,mi,mt,concept) for x in q.split(128)])
                if concept:
                    av=F.normalize(vp[:,T.shape[1]:],dim=1)
                    at=F.normalize(tp[:,T.shape[1]:],dim=1)
                    cm=av@at.T
                    for j,c in enumerate(range(lo,end)):
                        diag.append(dict(method=m,session=session,class_id=c,
                            same_class_concept_cos=float(cm[j,j]),
                            native_concept_cos=float((code(S[c],D,mi).mean(0)*at[j]).sum())))
            bank[m].extend(new.unbind(0))
            scores=zq@torch.stack(bank[m]).T
            rr,pr=evaluate_session(scores.cpu().numpy(),y,end,m,session)
            rows.extend(rr);preds[f"{m}_s{session}"]=pr
        preds[f"y_s{session}"]=y
        print(ds,session,{r["method"]:round(r["accuracy"],3) for r in rows if r["session"]==session and r["group"]=="all"},flush=True)
    summary=[]
    for m in METHODS:
        a=[r["accuracy"] for r in rows if r["method"]==m and r["group"]=="all"]
        summary.append(dict(dataset=ds,method=m,seed=args.seed,avg=float(np.mean(a)),final=a[-1],session_acc=json.dumps(a),split_hash=p["split_hash"]))
    write_csv(out/"summary.csv",summary);write_csv(out/"session.csv",rows);write_csv(out/"concept_diagnostics.csv",diag)
    np.savez_compressed(out/"predictions.npz",**preds)
    meta.update(complete=True,elapsed_seconds=time.monotonic()-start)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    return summary

def self_test():
    torch.manual_seed(1)
    d=16;D=unit(torch.randn(80,d));mi=torch.zeros(d);mt=torch.zeros(d)
    t=unit(torch.randn(BASE,d));S=[unit(t[i]+.3*torch.randn(25,d)) for i in range(BASE)]
    n=Matcher(d)
    x=S[0]
    torch.testing.assert_close(representation(x,"v",n,D,mi,mt,True),representation(x,"v",None,D,mi,mt,True))
    from types import SimpleNamespace
    models,logs=train(S,t,D,mi,mt,SimpleNamespace(seed=1,steps=2,lr=.001))
    assert len(logs)==6
    assert all(net.v.weight.norm()>0 for net in models.values())
    print("Zero-init parity / matched episode training / finite gradients PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=(*DATASETS,"all"),default="all")
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-root");p.add_argument("--backbone",choices=["ViT-B/16"],default="ViT-B/16")
    p.add_argument("--batch",type=int,default=64);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1);p.add_argument("--steps",type=int,default=600)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--vocab-size",type=int,default=10000)
    p.add_argument("--cache-dir",default="output/clip_failure_cache")
    p.add_argument("--attribute-cache",default="output/attribute_foundation_cache")
    p.add_argument("--output",default="output/mini_fscil_m1_matching")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if min(a.steps,a.lr,a.vocab_size,a.batch)<=0:p.error("Invalid settings")
    if a.self_test:self_test()
    else:
        if a.dataset=="all" and a.data_root:p.error("Single dataset required")
        if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
        rows=[]
        for ds in DATASETS if a.dataset=="all" else [a.dataset]:rows.extend(run(ds,a))
        write_csv(Path(a.output)/f"summary_seed{a.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv",rows)
