"""Retrospective diagnostic of Z/D2 discriminative headroom.
Read cached score matrices only. No training, no new predictor, no
test-label fitting. Oracles explicitly use ground truth and are NOT
deployable accuracies or upper bounds on arbitrary score-based methods.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_solution_z_adaptive_fusion import (
    DATASETS,EXPECTED,standard,sig,margin,take,grouped,write
)
from scripts.eval_solution_z_loo_corrected import locate

BRANCHES=("original","z1","z8","dagger")
KS=(1,2,3,5,10)
ERRORS=("correct","cross_only","within_only","both_wrong")
GROUPS=("all","base","novel","current","historical_novel")

def rank(s,y):
    # One-based rank, with the same first-index tie convention as argmax.
    v=take(s,y)[:,None]
    return 1+((s>v)|((s==v)&(np.arange(s.shape[1])[None,:]<y[:,None]))).sum(1)

def group_rank(s,y,B):
    r=np.empty(len(y),np.int64)
    for lo,hi in ((0,B),(B,s.shape[1])):
        m=(y>=lo)&(y<hi)
        if m.any(): r[m]=rank(s[m,lo:hi],y[m]-lo)
    return r

def top_union_size(scores,k):
    idx=np.concatenate([np.argsort(-s,axis=1,kind="stable")[:,:min(k,s.shape[1])] for s in scores],1)
    idx.sort(axis=1)
    return 1+(idx[:,1:]!=idx[:,:-1]).sum(1)

def true_group_pool_size(scores,y,B,k):
    out=np.empty(len(y),np.int64)
    for lo,hi in ((0,B),(B,scores[0].shape[1])):
        m=(y>=lo)&(y<hi)
        if m.any(): out[m]=top_union_size([s[m,lo:hi] for s in scores],k)
    return out

def diagnose(scores,y,B):
    o,a,z,d=[standard(scores[n]) for n in BRANCHES]
    core=standard(scores["bimc"])
    C=o.shape[1]
    ref=.5*(o+d); w=sig(margin(z)-margin(a)); enh=(1-w)*a+w*z
    bs=.25*ref+.75*enh; ns=.75*ref+.25*enh
    b=bs[:,:B].argmax(1)
    n=ns[:,B:].argmax(1)+B if C>B else b
    p=grouped(ref,enh,B)
    z8=grouped(o,z,B)
    assert np.array_equal(p,b if C==B else np.where(take(ns,b)>=take(ns,n),b,n))
    g=(p<B)==(y<B)
    candidate=np.where(y<B,b,n)==y
    ok=p==y
    err={"correct":ok,"cross_only":candidate&~g,"within_only":~candidate&g,"both_wrong":~candidate&~g}
    assert np.array_equal(ok,candidate&g)
    assert np.all(np.stack(list(err.values())).sum(0)==1)
    all_scores=[o,a,z,d]
    ranks=np.stack([rank(s,y) for s in all_scores],1)
    granks=np.stack([group_rank(s,y,B) for s in all_scores],1)
    # D2 uses different class rankings in the two groups, not one
    # global scalar classifier. True-group rank is a diagnostic.
    d2r=group_rank(np.concatenate((bs[:,:B],ns[:,B:]),1),y,B)
    assert np.array_equal(d2r==1,candidate)
    hits=ranks==1; ghits=granks==1
    union=hits.any(1)
    coverage={"D2":(ok,np.ones(len(y))),
              "Z8":(z8==y,np.ones(len(y))),
              "BiMC_dagger":(hits[:,3],np.ones(len(y))),
              "D2_oracle_group_gate":(candidate,np.full(len(y),2 if C>B else 1)),
              "D2_oracle_within_selected_group":(g,np.where(p<B,B,C-B)),
              "oracle_D2_or_Z8":(ok|(z8==y),1+(p!=z8).astype(int)),
              "oracle_D2_or_dagger":(ok|hits[:,3],1+(p!=d.argmax(1)).astype(int)),
              "oracle_D2_or_Z8_or_dagger":(ok|(z8==y)|hits[:,3],1+(z8!=p).astype(int)+((d.argmax(1)!=p)&(d.argmax(1)!=z8)).astype(int))}
    # Global source top-k pools, and true-group pools conditional on
    # perfect knowledge of group membership. These have different costs.
    for k in KS:
        global_hit=(ranks<=k).any(1); group_hit=(granks<=k).any(1)
        size=top_union_size(all_scores,k)
        gsize=true_group_pool_size(all_scores,y,B,k)
        coverage["oracle_4_global_top%d"%k]=(global_hit,size)
        coverage["oracle_4_true_group_top%d"%k]=(group_hit,gsize)
        coverage["oracle_D2_true_group_top%d"%k]=(d2r<=k,np.where(y<B,min(B,k),min(C-B,k)))
        # Explicit union of branch top-k and D2 final decision.
        present=np.zeros(len(y),bool)
        for s in all_scores:
            present |= np.any(np.argsort(-s,axis=1,kind="stable")[:,:min(k,C)]==p[:,None],1)
        coverage["oracle_D2_plus_4_global_top%d"%k]=(ok|global_hit,size+(~present))
    for j,name in enumerate(BRANCHES):
        coverage["direct_"+name]=(hits[:,j],np.ones(len(y)))
        coverage["oracle_group_"+name]=(ghits[:,j],np.full(len(y),2 if C>B else 1))
    coverage["direct_bimc_core"]=(rank(core,y)==1,np.ones(len(y)))
    coverage["oracle_4_core_instead_dagger_top1"]=((ranks[:,:3]==1).any(1)|(rank(core,y)==1),
         top_union_size([o,a,z,core],1))
    # Partition D2 errors into mutually exclusive levels of available
    # evidence; 'all top-5 miss' does not imply fundamentally impossible.
    tiers={"D2_correct":ok,
           "wrong_D2_group_gate_fixable":~ok&candidate,
           "wrong_D2_candidates_global_top1_hit":~ok&~candidate&union,
           "wrong_D2_candidates_only_top3_hit":~ok&~candidate&~union&(ranks.min(1)<=3),
           "wrong_D2_candidates_only_top5_hit":~ok&~candidate&(ranks.min(1)>3)&(ranks.min(1)<=5),
           "wrong_D2_candidates_all_top5_miss":~ok&~candidate&(ranks.min(1)>5)}
    assert np.all(np.stack(list(tiers.values())).sum(0)==1)
    return p,err,tiers,coverage,ranks,granks,d2r

def record(mask,events,base):
    total=int(mask.sum())
    if not total: return None
    count=int((mask&events).sum())
    return dict(**base,total=total,count=count,rate=100*count/total)

def summarize(rows,key,extra=()):
    # Average sessions within each repeat, then average repeats.
    # All-group Avg includes session 0. Base/novel/current/history group
    # averages use incremental sessions only. Final metrics use last session.
    accum={}
    for r in rows:
        if r["group"]!="all" and r["session"]==0: continue
        k=(r["group"],r[key],r["repeat"])
        accum.setdefault(k,[]).append(r)
    repeats={}
    for (g,name,rep),rr in accum.items():
        rr=sorted(rr,key=lambda x:x["session"])
        d={"mean_rate":float(np.mean([r["rate"] for r in rr])),
           "final_rate":rr[-1]["rate"],"event_count":sum(r["count"] for r in rr),
           "total_events":sum(r["total"] for r in rr)}
        for col in extra: d[col]=float(np.mean([r[col] for r in rr]))
        repeats.setdefault((g,name),[]).append(d)
    out=[]
    for (g,name),rr in sorted(repeats.items()):
        d={"group":g,key:name,"repeats":len(rr)}
        for col in rr[0]:
            vals=[r[col] for r in rr]
            d[col]=float(np.sum(vals)) if col in ("event_count","total_events") else float(np.mean(vals))
        d["mean_rate_std"]=float(np.std([r["mean_rate"] for r in rr],ddof=1)) if len(rr)>1 else float("nan")
        out.append(d)
    return out

def run(args,ds,out):
    B,way,ns=EXPECTED[ds]
    source,files=locate(Path(args.root),ds,args.seed,args.repeats)
    dest=out/ds; dest.mkdir()
    covrows=[]; errors=[]; tiersrows=[]; contributions=[]; classes=[]; checks=[]
    for session in range(ns):
        for rep in range(args.repeats):
            f=files[session,rep]
            with np.load(f,allow_pickle=False) as data:
                y=data["y"].astype(np.int64).reshape(-1)
                if int(data["base"])!=B: raise ValueError("Base mismatch "+str(f))
                scores={k:data[k] for k in (*BRANCHES,"bimc")}
            C=B+way*session
            if not len(y) or y.min()<0 or y.max()>=C: raise ValueError("Label mismatch "+str(f))
            if any(v.shape!=(len(y),C) or not np.isfinite(v).all() for v in scores.values()):
                raise ValueError("Invalid score matrix "+str(f))
            p,err,tiers,cov,ranks,granks,d2r=diagnose(scores,y,B)
            saved=source/("pred_s%02d_r%d.npz"%(session,rep))
            if saved.exists():
                with np.load(saved,allow_pickle=False) as data:
                    if not np.array_equal(y,data["y"]): raise ValueError("Saved prediction label order mismatch")
                    names=list(data["names"])
                    if "D2_dual_dynamic" in names:
                        mismatch=int((p!=data["pred"][:,names.index("D2_dual_dynamic")]).sum())
                        checks.append(dict(session=session,repeat=rep,mismatch=mismatch))
            start=B+way*(session-1) if session else B
            masks={"all":np.ones(len(y),bool),"base":y<B,"novel":y>=B,
                   "current":(y>=start)&(session>0),
                   "historical_novel":(y>=B)&(y<start)}
            hits=ranks==1
            n_hits=hits.sum(1)
            for group,m in masks.items():
                if not m.any(): continue
                meta=dict(session=session,repeat=rep,group=group)
                for name,(ev,size) in cov.items():
                    row=record(m,ev,dict(**meta,method=name))
                    row["mean_pool_size"]=float(np.asarray(size)[m].mean())
                    covrows.append(row)
                for name,ev in err.items():
                    errors.append(record(m,ev,dict(**meta,error=name)))
                for name,ev in tiers.items():
                    tiersrows.append(record(m,ev,dict(**meta,tier=name)))
                for k in range(5):
                    contributions.append(record(m,n_hits==k,dict(**meta,metric="exactly_%d_sources_correct"%k)))
                for j,name in enumerate(BRANCHES):
                    contributions.append(record(m,hits[:,j]&(n_hits==1),dict(**meta,metric="unique_"+name)))
                    contributions.append(record(m,(p!=y)&hits[:,j],dict(**meta,metric="rescue_D2_"+name)))
                # Pairwise union and overlap; no inference rule is fitted.
                for i in range(4):
                    for j in range(i+1,4):
                        tag=BRANCHES[i]+"__"+BRANCHES[j]
                        contributions.append(record(m,hits[:,i]|hits[:,j],dict(**meta,metric="union_"+tag)))
                        contributions.append(record(m,hits[:,i]&hits[:,j],dict(**meta,metric="both_"+tag)))
            for cls in np.unique(y):
                m=y==cls
                row=dict(session=session,repeat=rep,class_id=int(cls),group="base" if cls<B else "novel",
                         arrival=0 if cls<B else 1+(int(cls)-B)//way,total=int(m.sum()),
                         d2_correct=int((m&(p==y)).sum()),
                         oracle_group_correct=int((m&(d2r==1)).sum()),
                         oracle_global_top1=int((m&(ranks.min(1)<=1)).sum()),
                         oracle_global_top3=int((m&(ranks.min(1)<=3)).sum()),
                         oracle_global_top5=int((m&(ranks.min(1)<=5)).sum()),
                         oracle_true_group_top1=int((m&(granks.min(1)<=1)).sum()),
                         oracle_true_group_top3=int((m&(granks.min(1)<=3)).sum()))
                for name,ev in err.items(): row[name]=int((m&ev).sum())
                for j,name in enumerate(BRANCHES): row[name+"_correct"]=int((m&hits[:,j]).sum())
                classes.append(row)
        print(ds,"session",session,"/",ns-1,flush=True)
    cs=summarize(covrows,"method",("mean_pool_size",))
    es=summarize(errors,"error"); ts=summarize(tiersrows,"tier")
    write(dest/"oracle_coverage.csv",covrows); write(dest/"oracle_summary.csv",cs)
    write(dest/"error_decomposition.csv",errors); write(dest/"error_summary.csv",es)
    write(dest/"headroom_tiers.csv",tiersrows); write(dest/"headroom_tiers_summary.csv",ts)
    write(dest/"branch_contribution.csv",contributions); write(dest/"branch_summary.csv",summarize(contributions,"metric"))
    write(dest/"class_diagnostics.csv",classes); write(dest/"endpoint_checks.csv",checks)
    mismatch=sum(r["mismatch"] for r in checks)
    (dest/"protocol.json").write_text(json.dumps(dict(source=str(source),seed=args.seed,repeats=args.repeats,
        expected_sessions=ns,endpoint_files_checked=len(checks),endpoint_mismatches=mismatch,
        note="All oracle metrics are label-assisted retrospective coverage, not deployable results.",
        aggregation="mean sessions per repeat then mean repeats; all includes session 0, subgroups exclude session 0",
        counts="Repeated query events, not unique images",branch_order=BRANCHES,topk=KS),indent=2))
    if mismatch: print("WARNING D2 mismatch:",mismatch,flush=True)
    print(ds,"source",source,flush=True)
    for r in cs:
        if r["group"]=="all" and r["method"] in ("D2","D2_oracle_group_gate","D2_oracle_within_selected_group",
                "oracle_D2_plus_4_global_top1","oracle_4_global_top3","oracle_4_global_top5"):
            print(r["method"],"Avg %.4f Final %.4f"%(r["mean_rate"],r["final_rate"]),flush=True)
    return [dict(dataset=ds,**r) for r in cs],[dict(dataset=ds,**r) for r in es],[dict(dataset=ds,**r) for r in ts]

def self_test():
    rng=np.random.default_rng(19)
    for B,C in ((6,6),(6,8),(6,12)):
        x={k:rng.normal(size=(100,C)).astype(np.float32) for k in (*BRANCHES,"bimc")}
        y=rng.integers(0,C,size=100)
        p,e,t,c,r,g,d=diagnose(x,y,B)
        assert all(np.asarray(v[0]).shape==(100,) and np.asarray(v[1]).shape==(100,) for v in c.values())
        assert np.array_equal(c["D2"][0],p==y)
        assert np.all(c["D2"][0]<=c["D2_oracle_group_gate"][0])
        for k in KS:
            assert np.all(c["oracle_4_global_top%d"%k][0]<=c["oracle_4_true_group_top%d"%k][0])
        for k,l in zip(KS,KS[1:]):
            assert np.all(c["oracle_4_global_top%d"%k][0]<=c["oracle_4_global_top%d"%l][0])
        if C==B: assert not e["cross_only"].any() and not e["both_wrong"].any()
    print("Z headroom synthetic checks passed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="output/solution_z_loo_fusion")
    p.add_argument("--output",default="output/solution_z_headroom")
    p.add_argument("--dataset",choices=["all",*DATASETS],default="all")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.repeats<1: p.error("repeats must be positive")
    clock=time.time()
    out=Path(args.output)/datetime.now().strftime("seed_"+str(args.seed)+"_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    c=[]; e=[]; t=[]
    for ds in DATASETS.values() if args.dataset=="all" else (DATASETS[args.dataset],):
        a,b,f=run(args,ds,out); c.extend(a); e.extend(b); t.extend(f)
    write(out/"all_datasets_oracle.csv",c); write(out/"all_datasets_errors.csv",e)
    write(out/"all_datasets_headroom.csv",t)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.time()-clock}))
    print("Results:",out,flush=True)

if __name__=="__main__": main()
